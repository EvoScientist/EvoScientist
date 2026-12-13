"""The ACP agent: sessions, the turn loop, approvals and cancel.

Every session is a thread on the background LangGraph server, run in the
folder the editor chose. Turns stream through ``LangGraphServerGateway``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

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
    CurrentModeUpdate,
    DeleteSessionResponse,
    Implementation,
    ListSessionsResponse,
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

from .options import (
    MODE_AUTO,
    MODE_IDS,
    config_options,
    initial_mode,
    mode_state,
    model_entries,
    parse_model_value,
    provider_ready,
)
from .translate import Translator, agent_message, tool_kind, tool_title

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

_AUTH_METHOD = "evoscientist-onboard"
_ALLOW = "allow"
_ALLOW_SESSION = "allow-session"
_REJECT = "reject"
# Tools the config rules always ask about; no grant covers them.
_ALWAYS_ASK = frozenset({"delete", "schedule_task"})

_MCP_GAP = (
    "EvoScientist does not connect the editor's MCP servers yet; this session "
    "uses the MCP servers in EvoScientist's own mcp.yaml."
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
    context_size: int | None
    settings: Any
    # Said once, at the first prompt.
    notices: list[str] = field(default_factory=list)
    grants: set[str] = field(default_factory=set)
    turn: asyncio.Task | None = None
    cancelled: bool = False
    # What the turn waits on, which decides how a cancel stops it.
    phase: str = "run"
    translator: Translator | None = None
    # ``session/close`` has started: no new turn may begin.
    closing: bool = False


def _tool_path(uri: str, work_dir: Path) -> str:
    """A file URI inside the session's folder as the path file tools use;
    any other URI as it is."""
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    from ..paths import normalize_path

    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return uri
    # A host other than this machine is a UNC share (file://server/share/...).
    host = parsed.netloc if parsed.netloc not in ("", "localhost") else ""
    path = normalize_path(
        url2pathname(f"//{host}{parsed.path}" if host else parsed.path)
    )
    if not path.is_relative_to(work_dir):
        return uri
    return "/" + path.relative_to(work_dir).as_posix()


def _prompt_text(blocks: list[Any], work_dir: Path) -> str:
    """The message a prompt's content blocks make."""
    parts: list[str] = []
    for block in blocks:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource_link":
            parts.append(_tool_path(block.uri, work_dir))
        elif kind == "resource" and hasattr(block.resource, "text"):
            heading = _tool_path(block.resource.uri, work_dir)
            parts.append(f"{heading}\n```\n{block.resource.text}\n```")
        else:
            raise RequestError(
                _INVALID_PARAMS, f"EvoScientist cannot take {kind} content in a prompt"
            )
    return "\n\n".join(parts)


def _questions_text(event: Mapping[str, Any]) -> str:
    lines = ["The agent has questions. Answer them in your next message:", ""]
    for i, question in enumerate(event.get("questions") or [], 1):
        line = f"{i}. {question.get('question', '')}"
        choices = [
            str(c.get("value", c) if isinstance(c, Mapping) else c)
            for c in question.get("choices") or []
        ]
        if choices:
            line += f" ({' / '.join(choices)})"
        lines.append(line)
    return "\n".join(lines)


class EvoScientistAgent:
    """One ACP connection: one editor, many sessions."""

    def __init__(self, config: Any) -> None:
        self._config = config
        self._conn: Client | None = None
        self._sessions: dict[str, _Session] = {}
        self._server: asyncio.Task | None = None
        self._gateway: Any = None
        self._register_lock = asyncio.Lock()
        # Whether the editor shows forms (``elicitation.form``).
        self._forms = False
        # What the server start found that the user should know.
        self._server_notices: list[str] = []

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    def start_server(self) -> None:
        """Start the background server, or find the running one, without
        delaying ``initialize``."""
        from ..langgraph_dev.manager import serve_project

        self._server = asyncio.ensure_future(
            asyncio.to_thread(serve_project, self._config, None)
        )

    def start_when_ready(self) -> None:
        """Start the server now when the model can run; otherwise sign-in
        starts it, so it launches with the new credentials."""
        if provider_ready(self._config, self._config.provider):
            self.start_server()

    async def _ready_gateway(self) -> Any:
        if self._gateway is not None:
            return self._gateway
        if self._server is None:
            # Never before sign-in: the server reads credentials only at launch.
            self._require_credentials()
        try:
            # Shielded: a cancelled ``session/new`` must not cancel the start
            # every session shares.
            result = await asyncio.shield(self._server)
        except Exception as exc:
            self._server = None  # the next session tries again
            raise RequestError(
                _INTERNAL, f"The EvoScientist server could not start: {exc}"
            ) from exc
        self._note_drift(result)
        if not result.served:
            self._server = None
            raise RequestError(
                _INTERNAL,
                f"The EvoScientist server is not available: {result.error}. "
                "Run `EvoSci server start` in a terminal to see why.",
            )
        from ..gateway.runtime import create_runtime_gateways
        from ..langgraph_dev.sdk import (
            configured_langgraph_dev_url,
            langgraph_dev_headers,
        )

        self._gateway = create_runtime_gateways(
            backend="langgraph_server",
            base_url=configured_langgraph_dev_url(),
            headers=langgraph_dev_headers(),
        ).graph_gateway
        return self._gateway

    def _note_drift(self, result: Any) -> None:
        """A server running older settings is mentioned to every session,
        open or new."""
        from ..langgraph_dev.manager import CONFIG_DRIFT_MESSAGE

        if not result.drift:
            return
        if CONFIG_DRIFT_MESSAGE not in self._server_notices:
            self._server_notices.append(CONFIG_DRIFT_MESSAGE)
        for session in self._sessions.values():
            if CONFIG_DRIFT_MESSAGE not in session.notices:
                session.notices.append(CONFIG_DRIFT_MESSAGE)

    def _session(self, session_id: str) -> _Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError(_INVALID_PARAMS, f"Unknown session {session_id}")
        return session

    async def _send(self, session_id: str, update: Any) -> None:
        assert self._conn is not None
        await self._conn.session_update(session_id=session_id, update=update)

    # --- requests -----------------------------------------------------------

    async def initialize(
        self, protocol_version: int, client_capabilities: Any = None, **kwargs: Any
    ) -> InitializeResponse:
        from importlib.metadata import version

        elicitation = getattr(client_capabilities, "elicitation", None)
        self._forms = getattr(elicitation, "form", None) is not None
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

    def _credentials_ready(self) -> bool:
        """Whether the configured model can run; re-reads config.yaml when
        not, since onboarding may have run since."""
        if provider_ready(self._config, self._config.provider):
            return True
        self._config = current_config()
        return provider_ready(self._config, self._config.provider)

    def _require_credentials(self) -> None:
        if not self._credentials_ready():
            raise RequestError(
                _AUTH_REQUIRED,
                f"EvoScientist has no credentials for {self._config.provider}. "
                "Sign in from the editor, or run `EvoSci onboard` in a terminal.",
            )
        if self._server is None and self._gateway is None:
            self.start_server()

    async def authenticate(self, method_id: str, **kwargs: Any) -> AuthenticateResponse:
        """After the editor ran ``EvoSci acp --onboard``: take the new config."""
        if method_id != _AUTH_METHOD:
            raise RequestError(_INVALID_PARAMS, f"Unknown auth method {method_id}")
        # The wizard may have changed the provider or model even when the old
        # config could already run: always take the new one.
        self._config = current_config()
        self._require_credentials()
        await self._ready_gateway()
        # Compare the running server with the new config, whenever it started.
        from ..langgraph_dev.manager import serve_project

        self._note_drift(await asyncio.to_thread(serve_project, self._config, None))
        await self._restart_for_sign_in()
        return AuthenticateResponse()

    async def _restart_for_sign_in(self) -> None:
        """A server started before sign-in runs without the new credentials:
        restart it when it is idle. A busy one keeps running, and sessions get
        the notice to restart it."""
        from ..langgraph_dev.manager import CONFIG_DRIFT_MESSAGE

        if CONFIG_DRIFT_MESSAGE not in self._server_notices:
            return
        if not await asyncio.to_thread(_stop_idle_server):
            return
        self._server_notices.remove(CONFIG_DRIFT_MESSAGE)
        for session in self._sessions.values():
            if CONFIG_DRIFT_MESSAGE in session.notices:
                session.notices.remove(CONFIG_DRIFT_MESSAGE)
        self._server = self._gateway = None
        self.start_server()
        await self._ready_gateway()

    def _open(self, session_id: str, dirs: Any, *, mcp_servers: Any) -> _Session:
        """Hold a session for *session_id*, with the config's mode and model."""
        from ..gateway.types import GraphTarget

        config = self._config
        model = (config.model, config.provider)
        session = _Session(
            session_id=session_id,
            work_dir=dirs.work_dir,
            target=GraphTarget(**dirs.metadata()),
            dirs=dirs,
            mode=initial_mode(config),
            model=model,
            context_size=_context_size(model[0]),
            settings=_ask_settings(config),
            notices=[_MCP_GAP] * bool(mcp_servers) + self._server_notices,
        )
        self._sessions[session_id] = session
        return session

    async def new_session(
        self, cwd: str, mcp_servers: list[Any] | None = None, **kwargs: Any
    ) -> NewSessionResponse:
        self._require_credentials()
        folder = Path(cwd)
        if not folder.is_absolute():
            raise RequestError(_INVALID_PARAMS, f"cwd must be an absolute path: {cwd}")
        gateway = await self._ready_gateway()
        await self._register(folder)

        from ..cli._constants import build_metadata
        from ..gateway.types import GraphTarget
        from ..paths import SessionDirs, Workspace

        dirs = SessionDirs(Workspace(folder))
        thread_id = await gateway.create_thread(
            GraphTarget(**dirs.metadata()),
            metadata=build_metadata(dirs, self._config.model),
        )
        session = self._open(thread_id, dirs, mcp_servers=mcp_servers)
        return NewSessionResponse(
            session_id=thread_id,
            modes=mode_state(session.mode),
            config_options=await self._options(session),
        )

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse:
        session = await self._reopen(cwd, session_id, mcp_servers)
        await self._replay(session)
        await self._tell_left_paused(session)
        return LoadSessionResponse(
            modes=mode_state(session.mode), config_options=await self._options(session)
        )

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        session = await self._reopen(cwd, session_id, mcp_servers)
        await self._tell_left_paused(session)
        return ResumeSessionResponse(
            modes=mode_state(session.mode), config_options=await self._options(session)
        )

    async def _reopen(
        self, cwd: str, session_id: str, mcp_servers: list[Any] | None
    ) -> _Session:
        """A stored conversation as a session, in the folder it belongs to."""
        from ..paths import SessionDirs, normalize_path

        open_session = self._sessions.get(session_id)
        if open_session is not None and open_session.turn is not None:
            # Replacing it would leave its running turn out of reach.
            raise RequestError(
                _INVALID_PARAMS,
                f"Session {session_id} is running a prompt; reopen it once that ends",
            )
        self._require_credentials()
        gateway = await self._ready_gateway()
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
        return self._open(session_id, dirs, mcp_servers=mcp_servers)

    async def _replay(self, session: _Session) -> None:
        """Send the stored conversation as the updates a live turn sends."""
        from acp.schema import UserMessageChunk

        from ..stream.replay import history_events
        from .translate import text

        gateway = await self._ready_gateway()
        messages = await gateway.get_thread_messages(session.session_id)
        translator = Translator(session.work_dir)
        for event in history_events(messages):
            kind = event.get("type")
            if kind == "user_message":
                if event.get("content"):
                    update: Any = UserMessageChunk(
                        session_update="user_message_chunk",
                        content=text(event["content"]),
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
        for update in translator.close_open_calls():
            await self._send(session.session_id, update)

    async def _tell_left_paused(self, session: _Session) -> None:
        """A pause another app left open is closed by the next message."""
        from ..stream.events import _snapshot_interrupt_ids

        gateway = await self._ready_gateway()
        try:
            snapshot = await gateway.get_state_snapshot(
                session.target, session.session_id
            )
        except Exception:
            logger.warning(
                "Could not read the state of thread %s",
                session.session_id,
                exc_info=True,
            )
            return
        if _snapshot_interrupt_ids(snapshot):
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

        from ..gateway.types import DEFAULT_GRAPH_ID
        from ..paths import Workspace

        gateway = await self._ready_gateway()
        try:
            offset = int(cursor or 0)
        except ValueError as exc:
            raise RequestError(_INVALID_PARAMS, f"Invalid cursor {cursor}") from exc
        metadata: dict[str, Any] = {"graph_id": DEFAULT_GRAPH_ID}
        if cwd:
            metadata["workspace_dir"] = Workspace(Path(cwd)).key
        threads = await gateway.thread_store.client.threads.search(
            metadata=metadata,
            limit=_PAGE,
            offset=offset,
            sort_by="updated_at",
            sort_order="desc",
        )
        sessions = []
        for thread in threads:
            thread_metadata = thread.get("metadata") or {}
            workspace_dir = thread_metadata.get("workspace_dir")
            if not workspace_dir:
                continue
            messages = await gateway.get_thread_messages(thread["thread_id"])
            updated = thread.get("updated_at")
            sessions.append(
                SessionInfo(
                    session_id=thread["thread_id"],
                    cwd=str(Workspace.as_stored(workspace_dir).root),
                    title=_title(messages),
                    updated_at=updated.isoformat()
                    if hasattr(updated, "isoformat")
                    else updated,
                )
            )
        return ListSessionsResponse(
            sessions=sessions,
            next_cursor=str(offset + _PAGE) if len(threads) == _PAGE else None,
        )

    async def close_session(
        self, session_id: str, **kwargs: Any
    ) -> CloseSessionResponse:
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
        return CloseSessionResponse()

    async def delete_session(
        self, session_id: str, **kwargs: Any
    ) -> DeleteSessionResponse:
        await self.close_session(session_id)
        gateway = await self._ready_gateway()
        await gateway.delete_thread(session_id)
        return DeleteSessionResponse()

    async def _register(self, folder: Path) -> None:
        """Register *folder* with the server, which makes its assistant."""
        from ..langgraph_dev.manager import ServerUnusableError, serve_project
        from ..langgraph_dev.registration import prepare_workdir

        def register() -> Any:
            prepare_workdir(folder)
            return serve_project(self._config, folder)

        async with self._register_lock:
            try:
                result = await asyncio.to_thread(register)
            except ServerUnusableError as exc:
                raise RequestError(_INTERNAL, str(exc)) from exc
        self._note_drift(result)
        if not result.served:
            raise RequestError(
                _INTERNAL,
                f"The EvoScientist server cannot serve {folder}: {result.error}",
            )

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> SetSessionModeResponse:
        session = self._session(session_id)
        self._set_mode(session, mode_id)
        await self._send(
            session_id,
            CurrentModeUpdate(
                session_update="current_mode_update", current_mode_id=mode_id
            ),
        )
        await self._send(
            session_id,
            ConfigOptionUpdate(
                session_update="config_option_update",
                config_options=await self._options(session),
            ),
        )
        return SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        session = self._session(session_id)
        if config_id == "mode" and isinstance(value, str):
            self._set_mode(session, value)
            await self._send(
                session_id,
                CurrentModeUpdate(
                    session_update="current_mode_update", current_mode_id=value
                ),
            )
        elif config_id == "model" and isinstance(value, str):
            try:
                model = parse_model_value(value)
            except ValueError as exc:
                raise RequestError(_INVALID_PARAMS, str(exc)) from exc
            if model != session.model and model not in await model_entries(
                self._config
            ):
                raise RequestError(_INVALID_PARAMS, f"Unknown model option {value}")
            session.model = model
            session.context_size = _context_size(model[0])
        else:
            raise RequestError(_INVALID_PARAMS, f"Unknown config option {config_id}")
        return SetSessionConfigOptionResponse(
            config_options=await self._options(session)
        )

    def _set_mode(self, session: _Session, mode: str) -> None:
        if mode not in MODE_IDS:
            raise RequestError(_INVALID_PARAMS, f"Unknown mode {mode}")
        session.mode = mode
        # Picking a mode means it: grants from before do not carry over.
        session.grants.clear()

    async def _options(self, session: _Session) -> list[Any]:
        return config_options(
            session.mode, session.model, await model_entries(self._config)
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
        message = _prompt_text(prompt, session.work_dir)
        task = asyncio.current_task()
        assert task is not None
        session.turn, session.cancelled, session.phase = task, False, "run"
        try:
            return PromptResponse(stop_reason=await self._turn(session, message))
        except ConnectionError:
            # The editor went away: the SDK fails what we send it.
            await self._stop(session)
            raise
        except (asyncio.CancelledError, _Stopped):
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
            try:
                if translator is not None:
                    with contextlib.suppress(ConnectionError):
                        for update in translator.close_open_calls():
                            await self._send(session_id, update)
            finally:
                session.turn = None

    async def _stop(self, session: _Session) -> None:
        from ..backends import close_stopped_pause, stop_thread_runs

        gateway = await self._ready_gateway()
        try:
            if session.phase == "permission":
                await close_stopped_pause(gateway, session.target, session.session_id)
            else:
                await stop_thread_runs(gateway, session.target, session.session_id)
        except Exception:
            logger.warning(
                "Could not stop thread %s; the next message closes its pause",
                session.session_id,
                exc_info=True,
            )

    # --- the turn -----------------------------------------------------------

    async def _turn(self, session: _Session, message: str) -> str:
        from ..backends import HITL_SUPPRESSED_KEY, build_combined_resume
        from ..cli._constants import build_metadata
        from ..gateway.types import PauseNotClosedError, RunRequest, ThreadBusyError

        gateway = await self._ready_gateway()
        sid = session.session_id
        for notice in session.notices:
            await self._send(sid, agent_message(f"_{notice}_\n\n"))
        session.notices.clear()
        # A resume carries the mode of the run that paused.
        extra = {
            HITL_SUPPRESSED_KEY: session.mode == MODE_AUTO,
            "model": session.model[0],
            "model_provider": session.model[1],
        }
        translator = Translator(session.work_dir, context_size=session.context_size)
        session.translator = translator
        run_input: Any = message
        # A reject after other answers: those run first, then the turn ends
        # and the pauses left are closed as rejected.
        declined: list[str] | None = None
        while True:
            pauses: dict[str, Mapping[str, Any]] = {}
            request = RunRequest(
                message=run_input,
                thread_id=sid,
                target=session.target,
                metadata=build_metadata(session.dirs, session.model[0]),
                configurable_extra=dict(extra),
            )
            session.phase = "run"
            try:
                async for event in gateway.stream_events(request):
                    if event.get("type") in ("interrupt", "ask_user"):
                        pauses[str(event.get("interrupt_id"))] = event
                        continue
                    for update in translator.translate(event):
                        await self._send(sid, update)
            except (ThreadBusyError, PauseNotClosedError) as exc:
                raise RequestError(_INTERNAL, str(exc)) from exc
            except (RequestError, ConnectionError):
                raise
            except Exception as exc:
                logger.exception("Turn on thread %s failed", sid)
                raise RequestError(_INTERNAL, f"The turn failed: {exc}") from exc
            if declined is not None:
                await self._close_declined(session, list(pauses) or declined)
                return "end_turn"
            if not pauses:
                return "end_turn"
            questions = [e for e in pauses.values() if e.get("type") == "ask_user"]
            if questions and not self._forms:
                await self._end_at_questions(session, questions)
                return "end_turn"
            answers: dict[str, Any] = {}
            for interrupt_id, event in pauses.items():
                if event.get("type") == "ask_user":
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
                        await self._end_at_questions(session, questions)
                        return "end_turn"
                    continue
                session.phase = "permission"
                decisions = await self._decide(session, translator, event)
                if decisions is None:
                    declined = [i for i in pauses if i not in answers]
                    break
                answers[interrupt_id] = {"decisions": decisions}
            if not answers:
                await self._close_declined(session, list(pauses))
                return "end_turn"
            run_input = build_combined_resume(answers)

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
        response = await self._conn.create_elicitation(
            message="EvoScientist has a question"
            if count == 1
            else f"EvoScientist has {count} questions",
            mode=ElicitationFormSessionMode(
                session_id=session.session_id,
                # A sub-agent's call is shown on its ``task``, as approvals are.
                tool_call_id=translator.task_call_for(event.get("instance_id"))
                or event.get("tool_call_id")
                or None,
                requested_schema=form_schema(questions),
            ),
        )
        if isinstance(response, AcceptElicitationResponse):
            return form_answers(questions, response.content)
        return dict(CANCELLED)

    async def _end_at_questions(
        self, session: _Session, questions: list[Mapping[str, Any]]
    ) -> None:
        """Without forms, the questions end the turn and the next prompt
        answers them."""
        from ..backends import close_parked_checkpoint

        for event in questions:
            await self._send(session.session_id, agent_message(_questions_text(event)))
        try:
            await close_parked_checkpoint(
                await self._ready_gateway(),
                session.target,
                session.session_id,
                reason="unanswered",
            )
        except Exception:
            logger.warning(
                "Could not close the questions on thread %s; the next message "
                "closes them",
                session.session_id,
                exc_info=True,
            )

    async def _decide(
        self, session: _Session, translator: Translator, event: Mapping[str, Any]
    ) -> list[dict[str, Any]] | None:
        """One decision per action of an approval; ``None`` when the user
        rejected one."""
        from ..channels.interaction import config_policy_snapshot

        decisions: list[dict[str, Any]] = []
        for request in event.get("action_requests") or []:
            decided, _ = config_policy_snapshot([request], session.settings)
            name = str(request.get("name") or "")
            if decided:
                # Allowed or refused by the config rules; a refusal keeps its
                # reason for the agent.
                decisions.append(decided[0])
                continue
            if name in session.grants:
                decisions.append({"type": "approve"})
                continue
            choice = await self._ask(session, translator, event, request)
            if choice == _REJECT:
                return None
            if choice == _ALLOW_SESSION:
                session.grants.add(name)
            decisions.append({"type": "approve"})
        return decisions

    async def _ask(
        self,
        session: _Session,
        translator: Translator,
        event: Mapping[str, Any],
        request: Mapping[str, Any],
    ) -> str:
        assert self._conn is not None
        name = str(request.get("name") or "")
        args = request.get("args") if isinstance(request.get("args"), Mapping) else {}
        title = tool_title(name, args)
        # Without child sessions, a sub-agent's call is shown on its ``task``;
        # only the title changes, so the task card keeps its kind and input.
        call_id = translator.task_call_for(event.get("instance_id"))
        if call_id is not None:
            tool_call = ToolCallUpdate(
                tool_call_id=call_id,
                title=f"{event.get('subagent') or 'sub-agent'}: {title}",
            )
        else:
            tool_call = ToolCallUpdate(
                tool_call_id=str(
                    request.get("tool_call_id") or event.get("interrupt_id")
                ),
                title=title,
                kind=tool_kind(name),
                raw_input=dict(args),
            )
        options = [PermissionOption(option_id=_ALLOW, name="Allow", kind="allow_once")]
        if name not in _ALWAYS_ASK:
            options.append(
                PermissionOption(
                    option_id=_ALLOW_SESSION,
                    name=f"Allow {name} for this session",
                    kind="allow_always",
                )
            )
        options.append(
            PermissionOption(option_id=_REJECT, name="Reject", kind="reject_once")
        )
        response = await self._conn.request_permission(
            session_id=session.session_id,
            tool_call=tool_call,
            options=options,
        )
        outcome = response.outcome
        if not isinstance(outcome, AllowedOutcome):
            session.cancelled = True
            raise _Stopped
        return outcome.option_id

    async def _close_declined(
        self, session: _Session, interrupt_ids: list[str]
    ) -> None:
        """Close the declined pause once the run's other tasks finish."""
        from ..backends import (
            REJECT_WAIT_GAVE_UP_NOTICE,
            REJECT_WAIT_NOTICE,
            REJECT_WAIT_SECONDS,
            close_parked_checkpoint,
            is_interrupt_id,
        )
        from ..gateway.types import ThreadBusyError

        sid = session.session_id

        async def notify() -> None:
            await self._send(sid, agent_message(f"\n\n_{REJECT_WAIT_NOTICE}_\n\n"))

        session.phase = "reject-wait"
        try:
            await close_parked_checkpoint(
                await self._ready_gateway(),
                session.target,
                sid,
                reason="rejected",
                wait_seconds=REJECT_WAIT_SECONDS,
                on_busy=notify,
                # Without real ids nothing tells the pauses apart: close any.
                interrupt_ids=interrupt_ids
                if all(is_interrupt_id(i) for i in interrupt_ids)
                else None,
            )
        except ThreadBusyError:
            await self._send(
                sid, agent_message(f"\n\n_{REJECT_WAIT_GAVE_UP_NOTICE}_\n\n")
            )
        except Exception:
            logger.warning(
                "Could not close the rejected approval on thread %s; the next "
                "message closes it",
                sid,
                exc_info=True,
            )


def _stop_idle_server() -> bool:
    """Stop this data folder's server when nothing runs on it; whether it
    stopped. A server ``EvoSci deploy`` or the desktop app owns is left."""
    from ..deploy.busy import _probe_active_state
    from ..langgraph_dev import manager

    record = manager.read_record(older=True)
    if record is None or manager.owned_by_its_starter(record):
        return False
    # Only a server confirmed idle: a probe that fails keeps it running.
    if _probe_active_state(record.url) != "idle":
        return False
    try:
        return manager.stop_server(keep_owned=True, record=record) is not None
    except manager.ServerKeptError:
        logger.warning("Could not restart the server after sign-in", exc_info=True)
        return False


def current_config() -> Any:
    """config.yaml and the environment as they are now, applied as at startup."""
    import os

    from ..config import apply_config_to_env, get_effective_config
    from ..config.settings import env_origins
    from ..EvoScientist import _ensure_config

    # What this process exported from an earlier config (keys, auth modes,
    # the ccproxy route for Claude sign-in) would override the file as if the
    # user had set it; ``serve_project`` exports ccproxy's again when the new
    # config still signs in to Claude. Variables the user set stay.
    for env_key, origin in env_origins().items():
        if origin.get("source") in ("file", "default", "ccproxy"):
            os.environ.pop(env_key, None)
    config = get_effective_config()
    apply_config_to_env(config)
    _ensure_config(config)
    return config


def _title(messages: list[Any]) -> str | None:
    """The newest thing the user said, as the CLI's session list shows it."""
    from ..gateway.server import _thread_preview

    return _thread_preview(messages) or None


def _ask_settings(config: Any) -> Any:
    """The config rules for Ask mode: the allow list, never blanket approval."""
    from ..channels.interaction import ApprovalSettings

    return replace(ApprovalSettings.from_config(config), auto_approve=False)


def _context_size(model: str) -> int | None:
    from types import SimpleNamespace

    from ..llm.context_window import get_context_window

    return get_context_window(SimpleNamespace(model_name=model, model=model))
