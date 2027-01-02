"""The ACP agent: sessions, the turn loop, approvals and cancel.

Every session is a thread on the background LangGraph server, run in the
folder the editor chose. Turns stream through ``LangGraphServerGateway``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from acp import (
    PROTOCOL_VERSION,
    AuthenticateResponse,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    RequestError,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
)
from acp.interfaces import Client
from acp.schema import (
    AgentCapabilities,
    AllowedOutcome,
    CloseSessionResponse,
    ConfigOptionUpdate,
    ContentToolCallContent,
    CurrentModeUpdate,
    DeleteSessionResponse,
    Implementation,
    ListSessionsResponse,
    McpCapabilities,
    PermissionOption,
    PromptCapabilities,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionDeleteCapabilities,
    SessionListCapabilities,
    SessionResumeCapabilities,
    TerminalAuthMethod,
    ToolCallUpdate,
)

from ..middleware.events import NoOpSink
from ..stream.utils import approval_target
from .options import (
    MODE_ASK,
    MODE_AUTO,
    MODE_IDS,
    config_options,
    initial_mode,
    mode_state,
    model_entries,
    parse_model_value,
    provider_ready,
)
from .translate import (
    _MOUNTS,
    ChildSessions,
    Translator,
    agent_message,
    text,
    tool_kind,
    tool_title,
)

if TYPE_CHECKING:
    from ..backends import ParkedCloseReason

logger = logging.getLogger(__name__)

# JSON-RPC codes the ACP spec names.
_AUTH_REQUIRED = -32000
_INVALID_PARAMS = -32602
_INTERNAL = -32603
_NOT_FOUND = -32002
# Sessions per ``session/list`` page.
_PAGE = 20
# How long ``session/close`` waits for a stopped turn to finish.
_CLOSE_WAIT_SECONDS = 10.0
# How long a prompt waits for another client's run on its thread.
_BUSY_WAIT_SECONDS = 5.0
# How long a prompt waits for the editor's MCP servers before it says so.
_MCP_QUIET_SECONDS = 2.0

_AUTH_METHOD = "evoscientist-onboard"
_ALLOW = "allow"
_ALLOW_SESSION = "allow-session"
_REJECT = "reject"

_ASK_LATER = (
    "Ask applies from your next prompt: this turn started in Auto-approve and "
    "keeps running without asking. Stop it to be asked now."
)
_RUNNING_ELSEWHERE = (
    "\n\n_Another app is running a turn in this conversation. Reopen it once that "
    "turn ends to see the rest; your next message can be sent then._\n\n"
)
_ENDED_ELSEWHERE = (
    "\n\n_Another app finished a turn in this conversation while it opened. "
    "Reopen it to see the rest._\n\n"
)


class _Stopped(Exception):
    """The editor answered a permission request as cancelled."""


@dataclass
class _Session:
    session_id: str
    work_dir: Path
    target: Any
    dirs: Any
    mode: str
    model: tuple[str, str]
    models: list[tuple[str, str]]
    # Said once: at the next prompt, or with a running turn's next event.
    notices: list[str] = field(default_factory=list)
    grants: set[str] = field(default_factory=set)
    turn: asyncio.Task | None = None
    cancelled: bool = False
    unasked: bool = False
    # What the turn waits on, which decides how a cancel stops it.
    phase: str = "run"
    translator: Translator | None = None
    # The turn's sub-agents as child sessions, when the editor shows them.
    children: ChildSessions | None = None
    # The editor's MCP servers, attached on the server.
    mcp: Any = None
    # ``session/close`` has started: no new turn may begin.
    closing: bool = False


# The notices of the session whose turn this is.
_turn_notices: ContextVar[list[str] | None] = ContextVar("turn_notices", default=None)


class _Notices(NoOpSink):
    """Hands what the gateway and the middleware say about a turn (a model
    fallback, lost live events) to the session it runs in."""

    __slots__ = ()

    def emit_notice(self, text: str, style: str = "yellow") -> None:
        notices = _turn_notices.get()
        if notices is not None:
            notices.append(text.strip())

    emit_fallback_notice = emit_notice


def _tool_path(uri: str, work_dir: Path, *, dangerous: bool) -> str:
    """A file URI as the path file tools use, with the lines it points at;
    a URI they do not reach as it is."""
    from urllib.parse import unquote, urlparse

    from ..paths import file_tool_path, host_file_tool_path, normalize_path

    parsed = urlparse(uri)
    # A host other than this machine is a UNC share (file://server/share/...),
    # which only Windows opens as a path.
    host = parsed.netloc if parsed.netloc not in ("", "localhost") else ""
    if parsed.scheme != "file" or (host and os.name != "nt"):
        return uri
    location = unquote(parsed.path)
    path = normalize_path(
        host_file_tool_path(f"//{host}{location}" if host else location)
    )
    if not dangerous and not path.is_relative_to(work_dir):
        return uri
    # The real path: file tools and commands take it with or without the
    # sandbox (``/rel`` would be refused on a sandboxed run).
    tool_path = file_tool_path(path)
    if not dangerous and f"{tool_path}/".startswith(_MOUNTS):
        # A work folder whose real path starts like a route (/skills/...):
        # the route would take that spelling, so name it as before.
        tool_path = "/" + path.relative_to(work_dir).as_posix()
    return f"{tool_path} ({parsed.fragment})" if parsed.fragment else tool_path


def _prompt_text(blocks: list[Any], work_dir: Path, *, dangerous: bool) -> str:
    """The message a prompt's content blocks make."""
    parts: list[str] = []
    for block in blocks:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource_link":
            parts.append(_tool_path(block.uri, work_dir, dangerous=dangerous))
        elif kind == "resource" and hasattr(block.resource, "text"):
            heading = _tool_path(block.resource.uri, work_dir, dangerous=dangerous)
            parts.append(f"{heading}\n```\n{block.resource.text}\n```")
        else:
            raise RequestError(
                _INVALID_PARAMS, f"EvoScientist cannot take {kind} content in a prompt"
            )
    return "\n\n".join(parts)


class EvoScientistAgent:
    """One ACP connection: one editor, many sessions."""

    def __init__(self, config: Any) -> None:
        self._config = config
        self._conn: Client | None = None
        self._sessions: dict[str, _Session] = {}
        self._server: asyncio.Task | None = None
        self._gateway: Any = None
        self._gateway_url = ""
        self._register_lock = asyncio.Lock()
        # Whether the editor shows forms (``elicitation.form``).
        self._forms = False
        # Whether the editor shows sub-agents as child sessions.
        self._subagents = False
        # Said to every session while the server runs older settings.
        self._drift_notice = ""
        # Said to a project's sessions whose commands run without a sandbox,
        # by project key, as the server last answered its registration.
        self._sandbox_notices: dict[str, str | None] = {}
        # Each folder's registration answer, as the call that made it read it.
        self._answers: dict[str, Any] = {}

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    def start_server(self) -> None:
        """Start the background server, or find the running one, without
        delaying ``initialize``."""
        self._server = asyncio.ensure_future(self._serve(None))

    async def _serve(self, folder: Path | None) -> Any:
        """Start or find the server, and register *folder* with it. A request
        cancelled during the call leaves it running: a config read still waits."""
        from ..langgraph_dev import manager
        from ..langgraph_dev.manager import serve_project
        from ..langgraph_dev.registration import prepare_workdir
        from ..paths import Workspace

        def serve() -> Any:
            if folder is not None:
                prepare_workdir(folder)
            result = serve_project(self._config, folder)
            if folder is not None:
                # Read under the lock: the next registration rewrites it.
                self._answers[Workspace(folder).key] = manager.SERVER_EXPOSURE
            return result

        async def call() -> Any:
            try:
                result = await asyncio.to_thread(serve)
            finally:
                self._register_lock.release()
            self._note_drift(result)
            return result

        await self._register_lock.acquire()
        return await asyncio.shield(call())

    def start_when_ready(self) -> None:
        """Start the server now when the model can run; otherwise sign-in
        starts it, so it launches with the new credentials."""
        if provider_ready(self._config, self._config.provider):
            self.start_server()

    async def _ready_gateway(self) -> Any:
        if self._server is None:
            # Never before sign-in: the server reads credentials only at launch.
            await self._take_config()
        try:
            # Shielded: a cancelled ``session/new`` must not cancel the start
            # every session shares.
            result = await asyncio.shield(self._server)
        except Exception as exc:
            self._server = None  # the next session tries again
            raise RequestError(
                _INTERNAL, f"The EvoScientist server could not start: {exc}"
            ) from exc
        if not result.served:
            raise await self._server_error(
                f"The EvoScientist server is not available: {result.error}. "
                "Run `EvoSci server start` in a terminal to see why."
            )
        from ..gateway.runtime import create_runtime_gateways
        from ..langgraph_dev.sdk import (
            configured_langgraph_dev_url,
            langgraph_dev_headers,
        )

        # A server started again may answer at another address.
        url = configured_langgraph_dev_url()
        if url != self._gateway_url:
            self._gateway = create_runtime_gateways(
                backend="langgraph_server",
                base_url=url,
                headers=langgraph_dev_headers(),
                events=_Notices(),
            ).graph_gateway
            self._gateway_url = url
        return self._gateway

    async def _live_gateway(self) -> Any:
        """The gateway, after starting a server that stopped since."""
        from ..langgraph_dev.manager import ask

        gateway = await self._ready_gateway()
        started = self._server
        # A busy server answers late; only a stopped one refuses.
        if await asyncio.to_thread(ask, self._gateway_url) == "refused":
            if self._server is started:
                self._server = None
            gateway = await self._ready_gateway()
        return gateway

    async def _server_error(self, message: str) -> RequestError:
        """Why there is no server. A Claude sign-in that is missing or expired
        is for the editor to offer again."""
        self._server = None  # the next request looks for it again
        problem = await asyncio.to_thread(claude_sign_in_problem, self._config)
        if problem:
            return RequestError(_AUTH_REQUIRED, problem)
        return RequestError(_INTERNAL, message)

    def _note_drift(self, result: Any) -> None:
        """A server found running older settings is mentioned once to every
        session, open or new; one found current again withdraws it."""
        from ..langgraph_dev.manager import owned_by_its_starter
        from ..langgraph_dev.server_record import restart_hint

        notice = ""
        if result.drift:
            # ``EvoSci server stop`` leaves a server with an owner running.
            owned = owned_by_its_starter(result.record)
            notice = (
                "The EvoScientist server still runs older settings. To apply "
                f"the new ones, {restart_hint(not owned)}."
            )
        if not result.served or notice == self._drift_notice:
            return
        for session in self._sessions.values():
            if self._drift_notice in session.notices:
                session.notices.remove(self._drift_notice)
            if notice:
                session.notices.append(notice)
        self._drift_notice = notice

    def _session(self, session_id: str) -> _Session:
        self._refuse_child(session_id)
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError(
                _NOT_FOUND, f"Unknown session {session_id}", {"sessionId": session_id}
            )
        return session

    async def _send(self, session_id: str, update: Any) -> None:
        assert self._conn is not None
        await self._conn.session_update(session_id=session_id, update=update)

    async def _send_notices(self, session: _Session) -> None:
        while session.notices:
            notice = session.notices.pop(0)
            await self._send(session.session_id, agent_message(f"\n\n_{notice}_\n\n"))

    # --- requests -----------------------------------------------------------

    async def initialize(
        self, protocol_version: int, client_capabilities: Any = None, **kwargs: Any
    ) -> InitializeResponse:
        from importlib.metadata import version

        elicitation = getattr(client_capabilities, "elicitation", None)
        self._forms = getattr(elicitation, "form", None) is not None
        self._subagents = getattr(client_capabilities, "subagents", None) is not None
        auth = getattr(client_capabilities, "auth", None)
        auth_methods = []
        if getattr(auth, "terminal", None):
            auth_methods.append(
                TerminalAuthMethod(
                    type="terminal",
                    id=_AUTH_METHOD,
                    name="Set up EvoScientist",
                    description="Choose a model provider and sign in or enter its key.",
                    args=["--onboard"],
                )
            )
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(embedded_context=True),
                mcp_capabilities=McpCapabilities(http=True, sse=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    resume=SessionResumeCapabilities(),
                    close=SessionCloseCapabilities(),
                    delete=SessionDeleteCapabilities(),
                ),
            ),
            auth_methods=auth_methods,
            agent_info=Implementation(
                name="evoscientist",
                title="EvoScientist",
                version=version("EvoScientist"),
            ),
        )

    async def _take_config(self) -> None:
        """Read the config again: a sign-in, which reaches this process only as
        a new session, or ``EvoSci config set`` may have changed it. Require
        credentials for its model and start the server if none was."""
        # A server start reads the variables this replaces.
        async with self._register_lock:
            config = current_config()
            if not provider_ready(config, config.provider):
                raise RequestError(
                    _AUTH_REQUIRED,
                    f"EvoScientist has no credentials for {config.provider}. "
                    "Sign in from the editor, or run `EvoSci onboard` in a terminal.",
                )
            if config != self._config:
                _CONTEXT_SIZES.clear()
            self._config = config
        if self._server is None:
            self.start_server()

    async def authenticate(self, method_id: str, **kwargs: Any) -> AuthenticateResponse:
        """Editors do not send this for a terminal method: they open a session
        again once ``EvoSci acp --onboard`` exits."""
        if method_id != _AUTH_METHOD:
            raise RequestError(_INVALID_PARAMS, f"Unknown auth method {method_id}")
        await self._take_config()
        return AuthenticateResponse()

    async def _open(self, session_id: str, dirs: Any, *, mcp_servers: Any) -> _Session:
        """Hold a session for *session_id*, with the config's mode and model."""
        from ..gateway.types import GraphTarget

        config = self._config
        session = _Session(
            session_id=session_id,
            work_dir=dirs.work_dir,
            target=GraphTarget(**dirs.metadata()),
            dirs=dirs,
            mode=initial_mode(config),
            model=(config.model, config.provider),
            models=await model_entries(config),
            notices=[self._drift_notice] * bool(self._drift_notice),
        )
        if (off := self._sandbox_notices.get(dirs.workspace.key)) is not None:
            session.notices.append(off)
        if mcp_servers:
            from .mcp import SessionMCP, editor_servers

            session.mcp = SessionMCP(
                session_id,
                editor_servers(mcp_servers),
                str(dirs.work_dir),
            )
        previous = self._sessions.get(session_id)
        if previous is not None and previous.mcp is not None:
            # Reopened: the new session attaches its servers again.
            previous.mcp.stop()
        self._sessions[session_id] = session
        return session

    async def new_session(
        self, cwd: str, mcp_servers: list[Any] | None = None, **kwargs: Any
    ) -> NewSessionResponse:
        await self._take_config()
        folder = Path(cwd)
        if not folder.is_absolute():
            raise RequestError(_INVALID_PARAMS, f"cwd must be an absolute path: {cwd}")
        await self._ready_gateway()
        await self._register(folder)
        gateway = await self._ready_gateway()

        from ..cli._constants import build_metadata
        from ..gateway.types import GraphTarget
        from ..paths import SessionDirs, Workspace

        dirs = SessionDirs(Workspace(folder))
        thread_id = await gateway.create_thread(
            GraphTarget(**dirs.metadata()),
            metadata=build_metadata(dirs, self._config.model),
        )
        session = await self._open(thread_id, dirs, mcp_servers=mcp_servers)
        return NewSessionResponse(
            session_id=thread_id,
            modes=mode_state(session.mode),
            config_options=_options(session),
        )

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse:
        session = await self._reopen(cwd, session_id, mcp_servers)
        # Asked before the messages are read, and again after: a call without a
        # result may belong to a run that is under way at either point.
        kept_open = await self._replay(
            session, running=await self._running_elsewhere(session)
        )
        # Asked again for the notice: the run may have paused or ended during the
        # replay.
        running = await self._running_elsewhere(session)
        await self._tell_left_open(session, running=running, kept_open=kept_open)
        return LoadSessionResponse(
            modes=mode_state(session.mode), config_options=_options(session)
        )

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        session = await self._reopen(cwd, session_id, mcp_servers)
        running = await self._running_elsewhere(session)
        await self._tell_left_open(session, running=running)
        return ResumeSessionResponse(
            modes=mode_state(session.mode), config_options=_options(session)
        )

    async def _reopen(
        self, cwd: str, session_id: str, mcp_servers: list[Any] | None
    ) -> _Session:
        """A stored conversation as a session, in the folder it belongs to."""
        from ..paths import SessionDirs, normalize_path

        self._refuse_child(session_id)
        open_session = self._sessions.get(session_id)
        if open_session is not None and open_session.turn is not None:
            # Replacing it would leave its running turn out of reach.
            raise RequestError(
                _INVALID_PARAMS,
                f"Session {session_id} is running a prompt; reopen it once that ends",
            )
        await self._take_config()
        gateway = await self._live_gateway()
        metadata = await gateway.get_thread_metadata(session_id) or {}
        dirs = await asyncio.to_thread(
            SessionDirs.from_stored,
            metadata.get("workspace_dir"),
            metadata.get("run_dir"),
        )
        if dirs is None:
            raise RequestError(
                _NOT_FOUND, f"Unknown session {session_id}", {"sessionId": session_id}
            )
        root = dirs.workspace.root
        if await asyncio.to_thread(normalize_path, cwd) != root:
            raise RequestError(
                _INVALID_PARAMS, f"Session {session_id} belongs to {root}, not {cwd}"
            )
        await self._register(root)
        return await self._open(session_id, dirs, mcp_servers=mcp_servers)

    async def _running_elsewhere(self, session: _Session) -> bool:
        """Whether another app is running a turn on the thread."""
        gateway = await self._ready_gateway()
        return not await gateway.wait_until_idle(
            session.target, session.session_id, timeout=0
        )

    async def _replay(self, session: _Session, *, running: bool) -> bool:
        """Send the stored conversation as the updates a live turn sends.

        Returns whether calls without a result were left open for a run that
        another app had under way.
        """
        from acp.schema import UserMessageChunk

        from ..stream.replay import history_events
        from .translate import text

        gateway = await self._ready_gateway()
        messages = await gateway.get_thread_messages(session.session_id)
        running = running or await self._running_elsewhere(session)
        translator = Translator(session.work_dir, dangerous=self._config.dangerous_mode)
        for event in history_events(messages):
            kind = event.get("type")
            if kind == "user_message":
                # Without an id, an editor joins two messages in a row.
                update: Any = (
                    UserMessageChunk(
                        session_update="user_message_chunk",
                        message_id=str(uuid4()),
                        content=text(event["content"]),
                    )
                    if event.get("content")
                    else agent_message(f"\n\n_{event.get('label')}_\n\n")
                )
                await self._send(session.session_id, update)
            elif kind == "summarization":
                summary = event.get("content") or ""
                await self._send(
                    session.session_id,
                    agent_message(
                        f"_Summary of the earlier conversation:_\n\n{summary}\n\n"
                    ),
                )
            else:
                for update in translator.translate(event):
                    await self._send(session.session_id, update)
        if not running:
            for update in translator.close_open_calls():
                await self._send(session.session_id, update)
        return running

    async def _tell_left_open(
        self, session: _Session, *, running: bool, kept_open: bool = False
    ) -> None:
        """Say that another app is running a turn here, or left one paused, or
        ended one whose calls the replay left open."""
        from ..stream.events import _snapshot_interrupt_ids

        if running:
            await self._send(session.session_id, agent_message(_RUNNING_ELSEWHERE))
            return
        gateway = await self._ready_gateway()
        paused = False
        try:
            snapshot = await gateway.get_state_snapshot(
                session.target, session.session_id
            )
            paused = bool(_snapshot_interrupt_ids(snapshot))
        except Exception:
            logger.warning(
                "Could not read the state of thread %s",
                session.session_id,
                exc_info=True,
            )
        if kept_open and not paused:
            await self._send(session.session_id, agent_message(_ENDED_ELSEWHERE))
        elif paused:
            await self._send(
                session.session_id,
                agent_message(
                    "_This conversation stopped at an approval or a question in "
                    "another app. Your next message closes it as unanswered._\n\n"
                ),
            )

    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, **kwargs: Any
    ) -> ListSessionsResponse:
        from acp.schema import SessionInfo
        from langchain_core.messages import convert_to_messages

        from ..gateway.types import DEFAULT_GRAPH_ID, GraphTarget
        from ..paths import Workspace

        gateway = await self._live_gateway()
        try:
            offset = int(cursor or 0)
        except ValueError as exc:
            raise RequestError(_INVALID_PARAMS, f"Invalid cursor {cursor}") from exc
        metadata: dict[str, Any] = {"graph_id": DEFAULT_GRAPH_ID}
        if cwd:
            workspace = Workspace(Path(cwd))
            metadata["workspace_dir"] = workspace.key
            if not offset:
                await self._restore_threads(workspace)
                gateway = await self._ready_gateway()
        threads = await gateway.thread_store.client.threads.search(
            metadata=metadata,
            limit=_PAGE,
            offset=offset,
            sort_by="updated_at",
            sort_order="desc",
            # The rest of a row is the whole conversation.
            select=["thread_id", "metadata", "updated_at"],
        )
        sessions = []
        for thread in threads:
            thread_metadata = thread.get("metadata") or {}
            workspace_dir = thread_metadata.get("workspace_dir")
            if not workspace_dir:
                continue
            title = None
            # The whole state: after a compaction, ``get_thread_messages`` starts
            # with the summary.
            try:
                values = await gateway.get_state_values(
                    GraphTarget(workspace_dir=workspace_dir), thread["thread_id"]
                )
                messages = convert_to_messages(values.get("messages") or [])
                if not messages:
                    continue  # opened, never used
                title = _title(messages)
            except Exception:
                logger.warning(
                    "Could not read thread %s", thread["thread_id"], exc_info=True
                )
            updated = thread.get("updated_at")
            sessions.append(
                SessionInfo(
                    session_id=thread["thread_id"],
                    cwd=str(Workspace.as_stored(workspace_dir).root),
                    title=title,
                    updated_at=updated.isoformat()
                    if hasattr(updated, "isoformat")
                    else updated,
                )
            )
        return ListSessionsResponse(
            sessions=sessions,
            next_cursor=str(offset + _PAGE) if len(threads) == _PAGE else None,
        )

    def _refuse_child(self, session_id: str) -> None:
        """Requests that name a child session (``<parent>/<instance>``) are the
        parent's to make."""
        if "/" in session_id:
            raise RequestError(
                _INVALID_PARAMS, f"{session_id} is a sub-agent's session"
            )

    async def close_session(
        self, session_id: str, **kwargs: Any
    ) -> CloseSessionResponse:
        self._refuse_child(session_id)
        session = self._sessions.get(session_id)
        if session is not None:
            session.closing = True
        turn = session.turn if session is not None else None
        if session is not None and turn is not None:
            if not session.cancelled and session.phase != "ending":
                session.cancelled = True
                turn.cancel()
            # The turn's last updates go out before close answers.
            try:
                await asyncio.wait({turn}, timeout=_CLOSE_WAIT_SECONDS)
            except asyncio.CancelledError:
                # The editor gave up on closing: the session stays usable.
                session.closing = False
                raise
        self._sessions.pop(session_id, None)
        if session is not None and session.mcp is not None:
            await session.mcp.close()
        return CloseSessionResponse()

    async def delete_session(
        self, session_id: str, **kwargs: Any
    ) -> DeleteSessionResponse:
        await self.close_session(session_id)
        gateway = await self._live_gateway()
        await gateway.delete_thread(session_id)
        return DeleteSessionResponse()

    async def _restore_threads(self, workspace: Any) -> None:
        """Register a registered folder again, which adds the conversations the
        TUI and CLI held in it since."""
        from ..langgraph_dev.registration import (
            RegistrationError,
            ServerUnusableError,
            served_projects,
        )

        try:
            projects = await asyncio.to_thread(served_projects, self._gateway_url)
            if any(
                project["workspace_dir"] == workspace.key and not project.get("missing")
                for project in projects
            ):
                await self._register(workspace.root)
        except (RegistrationError, ServerUnusableError, RequestError):
            logger.warning(
                "Could not register %s; its list may miss conversations",
                workspace.root,
                exc_info=True,
            )

    async def _ensure_server(self, folder: Path) -> None:
        """Start the server again when it stopped since the session opened."""
        from ..langgraph_dev.manager import ask
        from ..langgraph_dev.sdk import configured_langgraph_dev_url
        from ..paths import Workspace

        # A busy server answers late; only a stopped one refuses.
        if await asyncio.to_thread(ask, configured_langgraph_dev_url()) == "refused":
            await self._take_config()
            await self._register(folder)
            # The sessions open in other folders hear its answer for theirs
            # too: it may say another sandbox than the server they opened on.
            others = {
                s.dirs.workspace.key: s.dirs.workspace.root
                for s in self._sessions.values()
            }
            others.pop(Workspace(folder).key, None)
            for other in others.values():
                try:
                    await self._register(other)
                except RequestError:
                    logger.warning(
                        "Could not register %s with the server started again.",
                        other,
                        exc_info=True,
                    )

    async def _register(self, folder: Path) -> None:
        """Register *folder* with the server, which makes its assistant."""
        from ..langgraph_dev.manager import ServerUnusableError
        from ..langgraph_dev.registration import sandbox_off
        from ..paths import Workspace

        try:
            result = await self._serve(folder)
        except ServerUnusableError as exc:
            raise await self._server_error(str(exc)) from exc
        if not result.served:
            raise await self._server_error(
                f"The EvoScientist server cannot serve {folder}: {result.error}"
            )
        # The server just answered this folder's registration; the turns run
        # there, so its sandbox is theirs. Kept, not taken: another
        # registration of the folder may have answered before this read.
        key = Workspace(folder).key
        off = sandbox_off(self._answers.get(key))
        notice = None if off is None else off.message
        said = self._sandbox_notices.get(key)
        self._sandbox_notices[key] = notice
        if notice == said:
            return
        # A server started again may answer otherwise: the open sessions in
        # this folder hear the new one, not the old one, still unsaid.
        for session in self._sessions.values():
            if session.dirs.workspace.key != key:
                continue
            if said in session.notices:
                session.notices.remove(said)
            if notice is not None:
                session.notices.append(notice)

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> SetSessionModeResponse:
        session = self._session(session_id)
        await self._set_mode(session, mode_id)
        await self._send(
            session_id,
            ConfigOptionUpdate(
                session_update="config_option_update",
                config_options=_options(session),
            ),
        )
        return SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        session = self._session(session_id)
        if config_id == "mode" and isinstance(value, str):
            await self._set_mode(session, value)
        elif config_id == "model" and isinstance(value, str):
            try:
                model = parse_model_value(value)
            except ValueError as exc:
                raise RequestError(_INVALID_PARAMS, str(exc)) from exc
            if model not in session.models:
                raise RequestError(_INVALID_PARAMS, f"Unknown model option {value}")
            session.model = model
        else:
            raise RequestError(_INVALID_PARAMS, f"Unknown config option {config_id}")
        return SetSessionConfigOptionResponse(config_options=_options(session))

    async def _set_mode(self, session: _Session, mode: str) -> None:
        if mode not in MODE_IDS:
            raise RequestError(_INVALID_PARAMS, f"Unknown mode {mode}")
        session.mode = mode
        # Picking a mode means it: grants from before do not carry over.
        session.grants.clear()
        await self._send(
            session.session_id,
            CurrentModeUpdate(
                session_update="current_mode_update", current_mode_id=mode
            ),
        )
        if mode == MODE_ASK and session.unasked:
            await self._send(
                session.session_id, agent_message(f"\n\n_{_ASK_LATER}_\n\n")
            )

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        session = self._sessions.get(session_id)
        if (
            session is None
            or session.turn is None
            or session.cancelled
            or session.phase == "ending"
        ):
            return
        session.cancelled = True
        session.turn.cancel()

    async def prompt(
        self, session_id: str, prompt: list[Any], **kwargs: Any
    ) -> PromptResponse:
        session = self._session(session_id)
        if session.closing:
            raise RequestError(_INVALID_PARAMS, f"Session {session_id} is closing")
        if session.turn is not None:
            raise RequestError(
                _INVALID_PARAMS, "A prompt is already running in this session"
            )
        message = _prompt_text(
            prompt, session.work_dir, dangerous=self._config.dangerous_mode
        )
        task = asyncio.current_task()
        assert task is not None
        session.turn, session.cancelled, session.phase = task, False, "start"
        # How the children end that have no result of their own.
        reason, error = "error", "The turn failed"
        try:
            stop_reason = await self._turn(session, message)
            reason = "unknown"
            return PromptResponse(stop_reason=stop_reason)
        except RequestError as exc:
            error = str(exc)
            raise
        except ConnectionError:
            # The editor went away: the SDK fails what we send it.
            await self._stop(session)
            raise
        except (asyncio.CancelledError, _Stopped):
            reason = "cancelled"
            if not session.cancelled:
                # The editor went away mid-turn: stop what runs for it.
                await self._stop(session)
                raise
            # The editor stopped the turn (``session/cancel``), not the
            # connection: answer the prompt instead of dropping it.
            if task.cancelling():
                task.uncancel()
            await self._stop(session)
            return PromptResponse(stop_reason="cancelled")
        finally:
            # The turn stays taken until its last update is sent; a cancel
            # that arrives now has nothing left to stop.
            session.phase = "ending"
            translator, session.translator = session.translator, None
            children, session.children = session.children, None
            try:
                with contextlib.suppress(ConnectionError):
                    await self._send_notices(session)
                    if translator is not None:
                        for update in translator.close_open_calls():
                            await self._send(session_id, update)
                    if children is not None:
                        for to, update in children.finish(reason, error):
                            await self._send(to, update)
            finally:
                session.turn, session.unasked = None, False

    async def _stop(self, session: _Session) -> None:
        """Stop what runs for *session*. When the editor goes away the SDK
        cancels this handler right after its open request fails, so a cancel
        does not cut the stop short."""
        stop = asyncio.ensure_future(self._stop_thread(session))
        cancelled = False
        while not stop.done():
            try:
                await asyncio.wait({stop})
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError

    async def _stop_thread(self, session: _Session) -> None:
        from ..backends import STOP_UNCONFIRMED, close_stopped_pause, stop_thread_runs

        if session.phase in ("start", "late"):
            return  # what runs on the thread is another client's
        try:
            gateway = await self._ready_gateway()
            if session.phase == "permission":
                confirmed = await close_stopped_pause(
                    gateway, session.target, session.session_id
                )
            else:
                confirmed = await stop_thread_runs(
                    gateway, session.target, session.session_id
                )
        except Exception:
            logger.warning(
                "Could not stop thread %s; the next message closes its pause",
                session.session_id,
                exc_info=True,
            )
            confirmed = False
        if not confirmed and session.cancelled:
            session.notices.append(STOP_UNCONFIRMED)

    # --- the turn -----------------------------------------------------------

    async def _turn(self, session: _Session, message: str) -> str:
        from ..backends import HITL_SUPPRESSED_KEY, build_combined_resume
        from ..cli._constants import build_metadata
        from ..gateway.types import PauseNotClosedError, RunRequest, ThreadBusyError

        # A model picked from here on is the next prompt's.
        model, provider = session.model
        await self._ensure_server(session.dirs.workspace.root)
        sid = session.session_id
        await self._wait_for_mcp(session)
        await self._send_notices(session)
        _turn_notices.set(session.notices)
        # A resume carries the mode of the run that paused.
        session.unasked = session.mode == MODE_AUTO
        extra = {
            HITL_SUPPRESSED_KEY: session.unasked,
            "model": model,
            "model_provider": provider,
        }
        translator = Translator(
            session.work_dir,
            context_size=await asyncio.to_thread(_context_size, model, provider),
            dangerous=self._config.dangerous_mode,
        )
        session.translator = translator
        # Waited for here, before the phase changes: a stop during the gateway's
        # own wait would end the other client's run.
        gateway = await self._ready_gateway()
        if not await gateway.wait_until_idle(
            session.target, sid, timeout=_BUSY_WAIT_SECONDS
        ):
            raise RequestError(
                _INTERNAL,
                "A turn is still running in this conversation. Your message was "
                "not sent: send it again once that turn ends.",
            )
        if self._subagents:
            session.children = ChildSessions(sid, translator)
        run_input: Any = message
        # A reject after other answers: those run first, then the turn ends
        # and the pauses left are closed as rejected.
        declined: list[str] | None = None
        while True:
            pauses: dict[str, Mapping[str, Any]] = {}
            gateway = await self._ready_gateway()
            request = RunRequest(
                message=run_input,
                thread_id=sid,
                target=session.target,
                metadata=build_metadata(session.dirs, model),
                configurable_extra=dict(extra),
            )
            session.phase = "run"
            in_text = False
            try:
                async for event in gateway.stream_events(request):
                    # A notice inside the reply could split a word or a code block.
                    was_text, in_text = in_text, event.get("type") == "text"
                    if not (was_text and in_text):
                        await self._send_notices(session)
                    if event.get("type") in ("interrupt", "ask_user"):
                        pauses[str(event.get("interrupt_id"))] = event
                        continue
                    await self._show(session, translator, event)
            except (ThreadBusyError, PauseNotClosedError) as exc:
                raise RequestError(_INTERNAL, str(exc)) from exc
            except (RequestError, ConnectionError):
                raise
            except Exception as exc:
                logger.exception("Turn on thread %s failed", sid)
                raise RequestError(_INTERNAL, f"The turn failed: {exc}") from exc
            if declined is not None:
                await self._close_pauses(session, list(pauses) or declined, "rejected")
                return "end_turn"
            if not pauses:
                return "end_turn"
            answers: dict[str, Any] = {}
            for interrupt_id, event in pauses.items():
                if event.get("type") == "ask_user":
                    if not self._forms:
                        continue
                    session.phase = "question"
                    try:
                        answers[interrupt_id] = await self._ask_form(
                            session, translator, event
                        )
                    except RequestError:
                        # The editor advertised forms but refused one: ask
                        # in messages from now on.
                        logger.warning("The editor refused a form", exc_info=True)
                        self._forms = False
                    continue
                session.phase = "permission"
                decisions = await self._decide(session, translator, event)
                if decisions is None:
                    declined = [i for i in pauses if i not in answers]
                    await self._send_questions(session, [pauses[i] for i in declined])
                    break
                answers[interrupt_id] = {"decisions": decisions}
            if not answers:
                if declined is None:
                    await self._send_questions(session, list(pauses.values()))
                    await self._close_pauses(session, list(pauses), "unanswered")
                else:
                    await self._close_pauses(session, declined, "rejected")
                return "end_turn"
            # It may have been stopped while the editor asked.
            await self._ensure_server(session.dirs.workspace.root)
            # Its notices go out with the resumed run's first event.
            await self._wait_for_mcp(session)
            if (children := session.children) is not None:
                # Resumed runs can wait for a sibling before they report it.
                for interrupt_id in answers:
                    child = children.child_for(pauses[interrupt_id].get("instance_id"))
                    if child:
                        await self._send(*children.state(child, {"state": "running"}))
            run_input = build_combined_resume(answers)

    async def _wait_for_mcp(self, session: _Session) -> None:
        """Let the editor's MCP servers attach before a run starts, and note the
        ones that are not connected."""
        if session.mcp is None:
            return
        ready = asyncio.ensure_future(session.mcp.ready())
        if not (await asyncio.wait({ready}, timeout=_MCP_QUIET_SECONDS))[0]:
            await self._send(
                session.session_id,
                agent_message("\n\n_Connecting the editor's MCP servers…_\n\n"),
            )
        await ready
        if failures := session.mcp.new_failures():
            session.notices.append(
                "These MCP servers are not connected, so their tools are missing "
                "for now: " + "; ".join(failures)
            )

    async def _show(
        self, session: _Session, translator: Translator, event: Mapping[str, Any]
    ) -> None:
        """Send what *event* changes, in a sub-agent's child session if it has
        one."""
        children = session.children
        if children is None or not children.handles(event):
            for update in translator.translate(event):
                await self._send(session.session_id, update)
        if children is not None:
            for to, update in children.translate(event):
                await self._send(to, update)

    async def _show_late_results(self, session: _Session) -> None:
        """Show the results of calls that ended while another one waited for
        the user, when the turn closes that pause instead of resuming it (a
        resumed run's stream brings them)."""
        from ..stream.replay import _LATE_RESULTS_SECONDS, late_results

        translator = session.translator
        assert translator is not None
        # An ``ask_user`` call without an answer is closed as done.
        late = {i for i, name in translator.running.items() if name != "ask_user"}
        if not late:
            return
        # Its own run is over, so a cancel now stops only the read.
        session.phase = "late"
        try:
            # One bound for the gateway and the read.
            async with asyncio.timeout(_LATE_RESULTS_SECONDS):
                gateway = await self._ready_gateway()
                events = await late_results(
                    gateway, session.target, session.session_id, late
                )
        except Exception:
            logger.warning(
                "Could not read the results of thread %s",
                session.session_id,
                exc_info=True,
            )
            return
        for event in events:
            await self._show(session, translator, event)

    async def _ask_form(
        self, session: _Session, translator: Translator, event: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Ask an ``ask_user`` pause's questions as one form; a declined or
        dismissed form resumes as cancelled, and the agent carries on."""
        from acp.schema import AcceptElicitationResponse, ElicitationFormSessionMode

        from .questions import CANCELLED, form_answers, form_schema

        assert self._conn is not None
        questions = [q for q in event.get("questions") or [] if isinstance(q, Mapping)]
        count = len(questions)
        child = (
            session.children.child_for(event.get("instance_id"))
            if session.children
            else None
        )
        response = await self._conn.create_elicitation(
            message="EvoScientist has a question"
            if count == 1
            else f"EvoScientist has {count} questions",
            mode=ElicitationFormSessionMode(
                session_id=child or session.session_id,
                # Without child sessions, a sub-agent's call is shown on its
                # ``task``, as approvals are.
                tool_call_id=(
                    None
                    if child
                    else translator.task_call_for(event.get("instance_id"))
                )
                or event.get("tool_call_id")
                or None,
                requested_schema=form_schema(questions),
            ),
        )
        if isinstance(response, AcceptElicitationResponse):
            return form_answers(questions, response.content)
        return dict(CANCELLED)

    async def _send_questions(
        self, session: _Session, pauses: list[Mapping[str, Any]]
    ) -> None:
        """Send the questions no form showed; the next prompt answers them."""
        from .questions import questions_text

        for event in pauses:
            if event.get("type") == "ask_user":
                await self._send(
                    session.session_id, agent_message(questions_text(event))
                )

    async def _decide(
        self, session: _Session, translator: Translator, event: Mapping[str, Any]
    ) -> list[dict[str, Any]] | None:
        """One decision per action of an approval; ``None`` when the user
        allowed none of the calls they were asked about."""
        from ..backends import is_extra_write_paths_call
        from ..channels.interaction import config_policy_snapshot

        decisions: list[dict[str, Any]] = []
        answers: list[str] = []
        for request in event.get("action_requests") or []:
            # Read for each call: the mode can change while the editor asks.
            settings = _approval_settings(self._config, session.mode)
            decided, _ = config_policy_snapshot([request], settings)
            name = str(request.get("name") or "")
            if decided:
                # Allowed or refused by the config rules; a refusal keeps its
                # reason for the agent.
                decision = decided[0]
            elif (
                session.mode == MODE_AUTO or name in session.grants
            ) and not is_extra_write_paths_call(request):
                # Only a person approves extra_write_paths.
                decision = {"type": "approve"}
            else:
                choice = await self._ask(session, translator, event, request)
                if choice == _ALLOW_SESSION:
                    session.grants.add(name)
                decision = {"type": "reject" if choice == _REJECT else "approve"}
                answers.append(decision["type"])
            decisions.append(decision)
            if decision["type"] == "reject":
                await self._fail_rejected(
                    session, translator, event, request.get("tool_call_id")
                )
        return None if answers and "approve" not in answers else decisions

    async def _fail_rejected(
        self,
        session: _Session,
        translator: Translator,
        event: Mapping[str, Any],
        call_id: Any,
    ) -> None:
        """A rejected call gets no result: end its card now. A sub-agent's
        call is on its child session; folded, it is a line on its ``task``,
        which goes on."""
        children = session.children
        child = children.child_for(event.get("instance_id")) if children else None
        if child is not None:
            for to, update in children.fail_calls(child, [call_id]):
                await self._send(to, update)
        elif not event.get("instance_id"):
            for update in translator.fail_calls([call_id]):
                await self._send(session.session_id, update)

    async def _ask(
        self,
        session: _Session,
        translator: Translator,
        event: Mapping[str, Any],
        request: Mapping[str, Any],
    ) -> str:
        from ..backends import shown_extra_write_paths
        from ..config.settings import HITL_ALWAYS_PROMPT_TOOLS

        assert self._conn is not None
        name = str(request.get("name") or "")
        args = request.get("args") if isinstance(request.get("args"), Mapping) else {}
        extra = shown_extra_write_paths(request)
        title = tool_title(name, args)
        if extra:
            # Also on a sub-agent's call folded onto its task's card. Quoted:
            # a path may hold ", " too (backslashes are escaped already).
            quoted = ", ".join('"' + path.replace('"', '\\"') + '"' for path in extra)
            title += f" (also writes {quoted})"
        # A sub-agent's call is asked in its child session, which showed it;
        # without child sessions it is shown on its ``task``, and only the
        # title changes, so the task card keeps its kind and input.
        child = (
            session.children.child_for(event.get("instance_id"))
            if session.children
            else None
        )
        call_id = None if child else translator.task_call_for(event.get("instance_id"))
        if call_id is not None:
            tool_call = ToolCallUpdate(
                tool_call_id=call_id,
                title=f"{event.get('subagent') or 'sub-agent'}: {title}",
            )
        else:
            target = approval_target(name, dict(args))
            tool_call = ToolCallUpdate(
                tool_call_id=str(
                    request.get("tool_call_id") or event.get("interrupt_id")
                ),
                title=title,
                kind=tool_kind(name),
                raw_input=dict(args),
                # An editor shows only this and the title, which cuts long
                # instructions.
                content=None
                if target in title
                else [ContentToolCallContent(type="content", content=text(target))],
            )
        options = [PermissionOption(option_id=_ALLOW, name="Allow", kind="allow_once")]
        if name not in HITL_ALWAYS_PROMPT_TOOLS and not extra:
            options.append(
                PermissionOption(
                    option_id=_ALLOW_SESSION,
                    # The grant covers the sub-agents too.
                    name=f"Allow {name} for this conversation",
                    kind="allow_always",
                )
            )
        options.append(
            PermissionOption(option_id=_REJECT, name="Reject", kind="reject_once")
        )
        response = await self._conn.request_permission(
            session_id=child or session.session_id,
            tool_call=tool_call,
            options=options,
        )
        outcome = response.outcome
        if not isinstance(outcome, AllowedOutcome):
            session.cancelled = True
            raise _Stopped
        # An id this request did not offer is no approval.
        offered = {option.option_id for option in options}
        return outcome.option_id if outcome.option_id in offered else _REJECT

    async def _close_pauses(
        self, session: _Session, interrupt_ids: list[str], reason: ParkedCloseReason
    ) -> None:
        """Close the pauses the turn ends at once the run's other tasks
        finish, and show how those tasks ended."""
        from ..backends import (
            REJECT_WAIT_NOTICE,
            close_parked_checkpoint,
            is_interrupt_id,
        )

        sid = session.session_id

        async def notify() -> None:
            await self._send(sid, agent_message(f"\n\n_{REJECT_WAIT_NOTICE}_\n\n"))

        session.phase = "closing"
        try:
            await close_parked_checkpoint(
                await self._ready_gateway(),
                session.target,
                sid,
                reason=reason,
                queued=True,
                on_busy=notify,
                # Without real ids nothing tells the pauses apart: close any.
                interrupt_ids=interrupt_ids
                if all(is_interrupt_id(i) for i in interrupt_ids)
                else None,
            )
        except ConnectionError:
            raise
        except Exception:
            logger.warning(
                "Could not close the %s pause on thread %s; the next message closes it",
                reason,
                sid,
                exc_info=True,
            )
        await self._show_late_results(session)


def claude_sign_in_problem(config: Any) -> str:
    """Why *config*'s models cannot use its Claude sign-in; empty when they can
    or use none."""
    from ..ccproxy_manager import check_ccproxy_ready, uses_oauth
    from ..config.settings import providers_in_use

    if uses_oauth(config) and "anthropic" in providers_in_use(config):
        try:
            check_ccproxy_ready()
        except RuntimeError as exc:
            return str(exc)
    return ""


def current_config() -> Any:
    """config.yaml and the environment as they are now, applied as at startup."""
    from ..config import apply_config_to_env, get_effective_config
    from ..config.settings import undo_config_exports
    from ..EvoScientist import _ensure_config

    # ``serve_project`` exports ccproxy's route again when the new config still
    # signs in to Claude.
    undo_config_exports()
    config = get_effective_config()
    apply_config_to_env(config)
    _ensure_config(config)
    return config


def _title(messages: list[Any]) -> str | None:
    """The first thing the user said."""
    from ..sessions import _extract_preview

    return " ".join(_extract_preview(messages, max_len=120).split()) or None


def _approval_settings(config: Any, mode: str) -> Any:
    """The config rules for *mode*: in Ask the allow list, never blanket
    approval."""
    from ..channels.interaction import ApprovalSettings

    settings = ApprovalSettings.from_config(config)
    if mode == MODE_AUTO:
        return replace(settings, auto_approve=True)
    return replace(settings, auto_approve=False, dangerous_mode=False)


def _options(session: _Session) -> list[Any]:
    return config_options(session.mode, session.model, session.models)


_CONTEXT_SIZES: dict[tuple[str, str], int] = {}


def _context_size(name: str, provider: str) -> int | None:
    """Read from the built model: its profile and the smaller window of a
    ChatGPT sign-in are not in the name table. A failed build is tried
    again, since a key may be added later."""
    from ..llm.context_window import get_context_window
    from ..llm.models import get_chat_model

    if (name, provider) not in _CONTEXT_SIZES:
        with contextlib.suppress(Exception):
            size = get_context_window(get_chat_model(name, provider))
            if size:
                _CONTEXT_SIZES[name, provider] = size
    return _CONTEXT_SIZES.get((name, provider))
