"""Gateway stream events to ACP ``session/update`` payloads.

:class:`Translator` holds one turn's state (which tool calls the editor has
seen, the pending todo list, which ``task`` call a sub-agent runs under) and
turns each event into zero or more updates.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from acp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    ContentToolCallContent,
    FileEditToolCallContent,
    PlanEntry,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
)
from acp.schema import SessionUpdateSessionMessage as SessionMessage
from acp.schema import SessionUpdateSubagentUpdate as SubagentUpdate

from ..stream.utils import BACKGROUND_AGENT_TOOLS, format_tool_compact

SessionUpdate = (
    AgentMessageChunk
    | AgentThoughtChunk
    | ToolCallStart
    | ToolCallProgress
    | AgentPlanUpdate
    | UsageUpdate
)

_KINDS = {
    "read_file": "read",
    "write_file": "edit",
    "edit_file": "edit",
    "delete": "delete",
    "execute": "execute",
    "run_in_background": "execute",
    "ls": "search",
    "glob": "search",
    "grep": "search",
    "tool_search": "search",
    "think_tool": "think",
    "tavily_search": "fetch",
    "web_search": "fetch",
    "fetch_url": "fetch",
}
_PATH_ARGS = ("file_path", "path")
# Sandbox mounts that are not files in the session's folder.
_MOUNTS = ("/skills/", "/memories/")
_PLAN_STATUS = {"pending", "in_progress", "completed"}


def text(content: str) -> TextContentBlock:
    return TextContentBlock(type="text", text=content)


def agent_message(content: str) -> AgentMessageChunk:
    return AgentMessageChunk(
        session_update="agent_message_chunk", content=text(content)
    )


def tool_kind(name: str) -> str:
    return _KINDS.get(name, "other")


def tool_title(name: str, args: Mapping[str, Any]) -> str:
    """What the editor shows for a call: the command, the path, or the name."""
    if name in ("execute", "run_in_background") and args.get("command"):
        return str(args["command"])
    if name == "task" and args.get("subagent_type"):
        return f"task: {args['subagent_type']}"
    if args and (
        tool_kind(name) in ("search", "fetch") or name in BACKGROUND_AGENT_TOOLS
    ):
        return format_tool_compact(name, dict(args))
    for key in _PATH_ARGS:
        if args.get(key):
            return f"{name} {args[key]}"
    if name == "delete" and args.get("paths"):
        return f"delete {', '.join(map(str, args['paths']))}"
    return name


def host_path(path: str, work_dir: Path, *, dangerous: bool = False) -> Path | None:
    """The file a file tool's *path* reaches; ``None`` for a mount or a path
    the sandbox refuses."""
    from deepagents.backends.utils import validate_path

    from ..backends import sandbox_file_path
    from ..paths import PATH_ERRORS, file_tool_path

    if not path:
        return None
    try:
        path = validate_path(file_tool_path(path))
        if f"{path}/".startswith(_MOUNTS):
            return None
        return sandbox_file_path(path, work_dir, dangerous=dangerous)
    except PATH_ERRORS:
        return None


def _output(content: Any) -> str:
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, indent=2)
    except TypeError:
        return str(content)


def diff_hunks(path: str, diff: str) -> list[FileEditToolCallContent]:
    """One ``diff`` item per hunk of a unified *diff*, with its context lines."""
    hunks: list[FileEditToolCallContent] = []
    old: list[str] | None = None
    new: list[str] = []
    # The sides the last diff line went to.
    last: tuple[list[str], ...] = ()
    created = False

    def flush() -> None:
        if old is not None:
            hunks.append(
                FileEditToolCallContent(
                    type="diff",
                    path=path,
                    old_text=None if created and not old else "".join(old),
                    new_text="".join(new),
                )
            )

    # Split at "\n" only: other line separators belong to the line's text.
    for line in re.findall(r"[^\n]*\n|[^\n]+$", diff):
        if line.startswith("@@ "):
            flush()
            created = line.startswith("@@ -0,0 ")
            old, new = [], []
            continue
        if old is None:
            continue
        if line.startswith("\\"):
            # "No newline at end of file": the line before it had none.
            for side in last:
                side[-1] = side[-1].removesuffix("\n")
            continue
        body = line[1:]
        if line.startswith("-"):
            last = (old,)
        elif line.startswith("+"):
            last = (new,)
        else:
            last = (old, new)
        for side in last:
            side.append(body)
    flush()
    return hunks


def file_change_content(
    change: Mapping[str, Any], path: str
) -> list[ContentToolCallContent | FileEditToolCallContent]:
    """What a file tool changed in *path*, as diff items or a line of text."""
    if change.get("deleted"):
        return [ContentToolCallContent(type="content", content=text(f"Deleted {path}"))]
    diff = change.get("diff")
    if isinstance(diff, str) and diff:
        return list(diff_hunks(path, diff))
    if not change.get("truncated"):
        # An empty diff: an empty new file, or a write that changed nothing.
        said = (
            f"Created empty file {path}"
            if change.get("created")
            else f"No change to {path}"
        )
        return [ContentToolCallContent(type="content", content=text(said))]
    added, removed = change.get("added"), change.get("removed")
    summary = f"{path}: too large to show"
    if added is not None and removed is not None:
        summary = f"{path}: +{added} -{removed} lines, too large to show"
    return [ContentToolCallContent(type="content", content=text(summary))]


class Translator:
    """Turns one turn's gateway events into ACP updates."""

    def __init__(
        self,
        work_dir: Path,
        *,
        context_size: int | None = None,
        dangerous: bool = False,
    ) -> None:
        self.work_dir = work_dir
        self.context_size = context_size
        self.dangerous = dangerous
        self._seen: set[str] = set()
        # Calls the editor shows as running: id -> tool name.
        self._open: dict[str, str] = {}
        # Each call's output, kept to send with its diff: an update's content
        # replaces the card's.
        self._outputs: dict[str, list[ContentToolCallContent]] = {}
        self._todos: dict[str, list[dict[str, Any]]] = {}
        # Sub-agent instance -> the ``task`` call it runs under, and that
        # call's lines by inner call: a resumed run sends an inner call again.
        self._task_calls: dict[str, str] = {}
        self._task_lines: dict[str, dict[str, str]] = {}

    def task_call_for(self, instance_id: str | None) -> str | None:
        """The ``task`` tool call a sub-agent's work is shown on."""
        return self._task_calls.get(instance_id or "")

    def _host_path(self, path: str) -> Path | None:
        return host_path(path, self.work_dir, dangerous=self.dangerous)

    def _locations(self, args: Mapping[str, Any]) -> list[ToolCallLocation] | None:
        for key in _PATH_ARGS:
            value = args.get(key)
            if isinstance(value, str):
                real = self._host_path(value)
                return [ToolCallLocation(path=str(real))] if real is not None else None
        return None

    def translate(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        handler = getattr(self, f"_on_{event.get('type')}", None)
        return handler(event) if handler is not None else []

    def _on_text(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        content = event.get("content") or ""
        return [agent_message(content)] if content else []

    def _on_thinking(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        content = event.get("content") or ""
        if not content:
            return []
        return [
            AgentThoughtChunk(
                session_update="agent_thought_chunk", content=text(content)
            )
        ]

    def _on_tool_call(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        call_id = str(event.get("id") or "")
        if not call_id:
            return []
        name = str(event.get("name") or "")
        args = event.get("args") if isinstance(event.get("args"), Mapping) else {}
        if name == "write_todos" and isinstance(args.get("todos"), list):
            self._todos[call_id] = list(args["todos"])
        fields = {
            "tool_call_id": call_id,
            "title": tool_title(name, args),
            "kind": tool_kind(name),
            "raw_input": dict(args),
            "locations": self._locations(args),
            "status": "in_progress",
        }
        self._open[call_id] = name
        if call_id in self._seen:
            # A resumed run sends the call again, a streamed call grows, and a
            # new model attempt may use the ids of the one that failed.
            return [ToolCallProgress(session_update="tool_call_update", **fields)]
        self._seen.add(call_id)
        return [ToolCallStart(session_update="tool_call", **fields)]

    def _on_tool_result(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        call_id = str(event.get("id") or "")
        if not call_id:
            return []
        self._open.pop(call_id, None)
        success = bool(event.get("success", True))
        output = _output(event.get("content"))
        content = (
            [ContentToolCallContent(type="content", content=text(output))]
            if output
            else []
        )
        self._outputs[call_id] = content
        updates: list[SessionUpdate] = [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                status="completed" if success else "failed",
                content=content or None,
            )
        ]
        todos = self._todos.pop(call_id, None)
        if success and todos is not None:
            updates.append(self._plan(todos))
        return updates

    @property
    def running(self) -> Mapping[str, str]:
        """The calls without a result: id -> tool name."""
        return self._open

    def close_open_calls(self, status: str = "failed") -> list[SessionUpdate]:
        """End the calls left running when a turn ends: rejected, stopped or
        cut off. An ``ask_user`` call is done: its questions were sent."""
        updates: list[SessionUpdate] = [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                status="completed" if name == "ask_user" else status,
            )
            for call_id, name in self._open.items()
        ]
        self._open.clear()
        return updates

    def _on_file_change(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        change = event.get("file_change")
        call_id = str(event.get("id") or "")
        if not call_id or not isinstance(change, Mapping) or event.get("instance_id"):
            return []
        sandbox_path = str(change.get("path") or "")
        path = str(self._host_path(sandbox_path) or sandbox_path)
        return [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                content=[
                    *self._outputs.pop(call_id, []),
                    *file_change_content(change, path),
                ],
            )
        ]

    def _plan(self, todos: list[dict[str, Any]]) -> AgentPlanUpdate:
        entries = [
            PlanEntry(
                content=str(todo.get("content") or ""),
                priority="medium",
                status=todo.get("status")
                if todo.get("status") in _PLAN_STATUS
                else "pending",
            )
            for todo in todos
            if isinstance(todo, Mapping)
        ]
        return AgentPlanUpdate(session_update="plan", entries=entries)

    def _on_subagent_start(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        instance_id, call_id = event.get("instance_id"), event.get("tool_call_id")
        if instance_id and call_id:
            self._task_calls[str(instance_id)] = str(call_id)
            self._task_lines.setdefault(str(call_id), {})
        return []

    def _on_subagent_tool_call(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        call_id = self.task_call_for(event.get("instance_id"))
        if call_id is None:
            return []
        name = str(event.get("name") or "")
        args = event.get("args") if isinstance(event.get("args"), Mapping) else {}
        lines = self._task_lines[call_id]
        lines[str(event.get("id"))] = (
            f"{event.get('subagent') or 'sub-agent'}: {tool_title(name, args)}"
        )
        return [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                content=[
                    ContentToolCallContent(
                        type="content", content=text("\n".join(lines.values()))
                    )
                ],
            )
        ]

    def _on_summarization_start(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        return [
            agent_message(
                "\n\n_Summarizing the earlier conversation to free context._\n\n"
            )
        ]

    def _fail_discarded(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        """End the calls a failed model attempt had announced; a sub-agent's are
        lines on its ``task``."""
        if event.get("instance_id"):
            return []
        return self.fail_calls(
            (event.get("discarded") or {}).get("tool_call_ids") or ()
        )

    def fail_calls(self, call_ids: Iterable[Any]) -> list[SessionUpdate]:
        """End calls that get no result."""
        return [
            ToolCallProgress(
                session_update="tool_call_update", tool_call_id=i, status="failed"
            )
            for i in map(str, call_ids)
            if self._open.pop(i, None) is not None
        ]

    def _on_model_output_discarded(
        self, event: Mapping[str, Any]
    ) -> list[SessionUpdate]:
        updates = self._fail_discarded(event)
        if not event.get("instance_id") and event["discarded"].get("text_chars"):
            updates.append(
                agent_message("\n\n_The reply was cut off; answering again._\n\n")
            )
        return updates

    def _on_model_retry(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        updates = self._fail_discarded(event)
        wait = event.get("wait_seconds")
        reason = event.get("reason") or "the model call failed"
        notice = f"\n\n_Retrying: {reason}"
        notice += (
            f" (in {wait:g} s)._\n\n" if isinstance(wait, int | float) else "._\n\n"
        )
        updates.append(agent_message(notice))
        return updates

    def _on_usage_stats(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        used = event.get("input_tokens")
        if not self.context_size or not isinstance(used, int) or used <= 0:
            return []
        return [
            UsageUpdate(
                session_update="usage_update", used=used, size=self.context_size
            )
        ]


class ChildSessions:
    """One turn's sub-agents as child sessions, for editors that show them.

    Each sub-agent a ``task`` call starts is one child session, announced on
    the parent with ``subagent_update``; its text, tool calls and file changes
    go to the child with its own :class:`Translator`. A paused sub-agent's
    child stays open, and the same instance resuming continues it.
    """

    def __init__(self, parent_id: str, parent: Translator) -> None:
        self.parent_id = parent_id
        self._parent = parent
        self._ids: dict[str, str] = {}
        self._translators: dict[str, Translator] = {}
        # ``task`` call -> the child it started.
        self._tasks: dict[str, str] = {}
        # Children announced and not yet idle.
        self._open: set[str] = set()

    def child_for(self, instance_id: Any) -> str | None:
        return self._ids.get(str(instance_id or ""))

    def handles(self, event: Mapping[str, Any]) -> bool:
        """Whether *event* is shown in a child session, not in the parent."""
        if self.child_for(event.get("instance_id")) is not None:
            return True
        # The sub-agents of one ``code_interpreter`` call all come under the
        # first one's id, so they stay on that call's card.
        return (
            event.get("type") == "subagent_start"
            and bool(event.get("instance_id"))
            and self._parent.running.get(str(event.get("tool_call_id"))) == "task"
        )

    def state(self, child_id: str, state: Any) -> tuple[str, SubagentUpdate]:
        """A child's new state, sent on the parent."""
        return self.parent_id, SubagentUpdate(
            session_update="subagent_update", session_id=child_id, state=state
        )

    def translate(self, event: Mapping[str, Any]) -> list[tuple[str, Any]]:
        """``(session id, update)`` pairs for an event of the turn."""
        kind = event.get("type")
        if kind == "tool_result":
            child_id = self._tasks.get(str(event.get("id")))
            return self._finish_task(child_id, event) if child_id in self._open else []
        if not self.handles(event):
            return []
        if kind == "subagent_start":
            return self._start(event)
        child_id = self._ids[str(event["instance_id"])]
        if kind == "subagent_end":
            if event.get("paused"):
                return [self.state(child_id, {"state": "requires_action"})]
            # It still works on the server; the result of its ``task`` ends it.
            if event.get("detached") and child_id in self._open:
                return [self.state(child_id, {"state": "unknown"})]
            return []
        plain = {
            "subagent_text": "text",
            "subagent_tool_call": "tool_call",
            "subagent_tool_result": "tool_result",
            "file_change": "file_change",
            "model_retry": "model_retry",
            "model_output_discarded": "model_output_discarded",
        }.get(str(kind))
        if plain is None:
            return []
        inner = {k: v for k, v in event.items() if k not in ("instance_id", "subagent")}
        updates = self._translators[child_id].translate({**inner, "type": plain})
        return [(child_id, update) for update in updates]

    def _finish_task(
        self, child_id: str, result: Mapping[str, Any]
    ) -> list[tuple[str, Any]]:
        """The child ends as its ``task`` call did."""
        if result.get("success"):
            return self._end(child_id, "end_turn", calls="completed")
        if result.get("ended"):
            return self._end(child_id, "cancelled")
        return self._end(child_id, "error", str(result.get("content") or ""))

    def _end(
        self, child_id: str, stop_reason: str, error: str = "", calls: str = "failed"
    ) -> list[tuple[str, Any]]:
        self._open.discard(child_id)
        state: dict[str, Any] = {"state": "idle", "stop_reason": stop_reason}
        if stop_reason == "error":
            state["error"] = {"code": -32603, "message": error}
        updates = self._translators[child_id].close_open_calls(calls)
        return [(child_id, u) for u in updates] + [self.state(child_id, state)]

    def _start(self, event: Mapping[str, Any]) -> list[tuple[str, Any]]:
        instance_id = str(event["instance_id"])
        child_id = self._ids.get(instance_id)
        if child_id is not None:
            self._open.add(child_id)
            return [self.state(child_id, {"state": "running"})]
        child_id = f"{self.parent_id}/{instance_id}"
        self._ids[instance_id] = child_id
        self._translators[child_id] = Translator(
            self._parent.work_dir, dangerous=self._parent.dangerous
        )
        self._tasks[str(event["tool_call_id"])] = child_id
        self._open.add(child_id)
        description = str(event.get("description") or "")
        updates: list[tuple[str, Any]] = [
            (
                self.parent_id,
                SubagentUpdate(
                    session_update="subagent_update",
                    session_id=child_id,
                    title=str(event.get("name") or "sub-agent"),
                    description=description or None,
                    cwd=str(self._parent.work_dir),
                    state={"state": "running"},
                ),
            )
        ]
        # The task, as each side's transcript holds it: sent in the parent
        # (where editors draw the sub-agent's card) and received in the child,
        # each pointing at the other. Without a description, its name stands
        # in, so it still gets a card.
        task = description or str(event.get("name") or "sub-agent")
        sent, received = f"{child_id}/task-sent", f"{child_id}/task"
        updates += [
            (
                self.parent_id,
                SessionMessage(
                    session_update="session_message",
                    message_id=sent,
                    recipient_session_id=child_id,
                    recipient_message_id=received,
                    content=[text(task)],
                ),
            ),
            (
                child_id,
                SessionMessage(
                    session_update="session_message",
                    message_id=received,
                    sender_session_id=self.parent_id,
                    sender_message_id=sent,
                    content=[text(task)],
                ),
            ),
        ]
        return updates

    def fail_calls(
        self, child_id: str, call_ids: Iterable[Any]
    ) -> list[tuple[str, Any]]:
        """End calls in *child_id* that get no result, such as a rejected one."""
        return [
            (child_id, update)
            for update in self._translators[child_id].fail_calls(call_ids)
        ]

    def finish(self, stop_reason: str, error: str = "") -> list[tuple[str, Any]]:
        """End the children still open when the parent's turn ends; without a
        result after a completed turn, how they ended stays ``unknown``."""
        if stop_reason == "unknown":
            return [
                self.state(child_id, {"state": "unknown"})
                for child_id in sorted(self._open)
            ]
        return [
            update
            for child_id in sorted(self._open)
            for update in self._end(child_id, stop_reason, error)
        ]
