"""Gateway stream events to ACP ``session/update`` payloads.

:class:`Translator` holds one turn's state (which tool calls the editor has
seen, the pending todo list, which ``task`` call a sub-agent runs under) and
turns each event into zero or more updates. It does no I/O.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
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
    "think_tool": "think",
    "tavily_search": "fetch",
    "web_search": "fetch",
    "fetch_url": "fetch",
}
_PATH_ARGS = ("file_path", "path")
# Sandbox mounts that are not files in the session's folder.
_MOUNTS = ("/skills/", "/memories/")
_PLAN_STATUS = {"pending", "in_progress", "completed"}
_HUNK = re.compile(r"^@@ ")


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
    for key in _PATH_ARGS:
        if args.get(key):
            return f"{name} {args[key]}"
    if name == "delete" and args.get("paths"):
        return f"delete {', '.join(map(str, args['paths']))}"
    return name


def host_path(path: str, work_dir: Path) -> Path | None:
    """The real path behind a file tool's *path*; ``None`` for a mount.

    File tools see the session's folder as ``/``, so ``/notes.md`` is
    ``<work_dir>/notes.md``. A Windows drive path is already real.
    """
    if not path or path.startswith(_MOUNTS):
        return None
    if PureWindowsPath(path).drive:
        return Path(path)
    posix = PurePosixPath(path)
    return work_dir.joinpath(*posix.parts[1:] if posix.is_absolute() else posix.parts)


def _locations(
    args: Mapping[str, Any], work_dir: Path
) -> list[ToolCallLocation] | None:
    for key in _PATH_ARGS:
        value = args.get(key)
        if isinstance(value, str):
            real = host_path(value, work_dir)
            return [ToolCallLocation(path=str(real))] if real is not None else None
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

    for line in diff.splitlines(keepends=True):
        if line.startswith("--- ") and old is None:
            continue
        if line.startswith("+++ ") and old is None:
            continue
        if _HUNK.match(line):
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
    change: Mapping[str, Any], work_dir: Path
) -> list[ContentToolCallContent | FileEditToolCallContent]:
    """What a file tool changed, as diff items or a line of text."""
    sandbox_path = str(change.get("path") or "")
    real = host_path(sandbox_path, work_dir)
    path = str(real) if real is not None else sandbox_path
    if change.get("deleted"):
        return [ContentToolCallContent(type="content", content=text(f"Deleted {path}"))]
    diff = change.get("diff")
    if isinstance(diff, str) and diff:
        return list(diff_hunks(path, diff))
    added, removed = change.get("added"), change.get("removed")
    summary = f"{path}: too large to show"
    if added is not None and removed is not None:
        summary = f"{path}: +{added} -{removed} lines, too large to show"
    return [ContentToolCallContent(type="content", content=text(summary))]


class Translator:
    """Turns one turn's gateway events into ACP updates."""

    def __init__(self, work_dir: Path, *, context_size: int | None = None) -> None:
        self.work_dir = work_dir
        self.context_size = context_size
        self._seen: set[str] = set()
        # Calls the editor shows as running: id -> tool name.
        self._open: dict[str, str] = {}
        self._todos: dict[str, list[dict[str, Any]]] = {}
        # Sub-agent instance -> the ``task`` call it runs under, and its lines.
        self._task_calls: dict[str, str] = {}
        self._task_lines: dict[str, list[str]] = {}

    def task_call_for(self, instance_id: str | None) -> str | None:
        """The ``task`` tool call a sub-agent's work is shown on."""
        return self._task_calls.get(instance_id or "")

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
            "locations": _locations(args, self.work_dir),
        }
        self._open[call_id] = name
        if call_id in self._seen:
            # A resumed run sends the call again, and a streamed call grows.
            return [ToolCallProgress(session_update="tool_call_update", **fields)]
        self._seen.add(call_id)
        return [
            ToolCallStart(session_update="tool_call", status="in_progress", **fields)
        ]

    def _on_tool_result(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        call_id = str(event.get("id") or "")
        if not call_id:
            return []
        self._open.pop(call_id, None)
        success = bool(event.get("success", True))
        output = _output(event.get("content"))
        updates: list[SessionUpdate] = [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                status="completed" if success else "failed",
                content=[ContentToolCallContent(type="content", content=text(output))]
                if output
                else None,
            )
        ]
        todos = self._todos.pop(call_id, None)
        if success and todos is not None:
            updates.append(self._plan(todos))
        return updates

    def close_open_calls(self) -> list[SessionUpdate]:
        """End the calls left running when a turn ends: rejected, stopped or
        cut off. An ``ask_user`` call is done: its questions were sent."""
        updates: list[SessionUpdate] = [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                status="completed" if name == "ask_user" else "failed",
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
        return [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                content=file_change_content(change, self.work_dir),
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
            self._task_lines.setdefault(str(call_id), [])
        return []

    def _on_subagent_tool_call(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        call_id = self.task_call_for(event.get("instance_id"))
        if call_id is None:
            return []
        name = str(event.get("name") or "")
        args = event.get("args") if isinstance(event.get("args"), Mapping) else {}
        lines = self._task_lines[call_id]
        lines.append(
            f"{event.get('subagent') or 'sub-agent'}: {tool_title(name, args)}"
        )
        return [
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                content=[
                    ContentToolCallContent(
                        type="content", content=text("\n".join(lines))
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

    def _on_model_retry(self, event: Mapping[str, Any]) -> list[SessionUpdate]:
        discarded = event.get("discarded")
        ids = discarded.get("tool_call_ids") if isinstance(discarded, Mapping) else None
        updates: list[SessionUpdate] = [
            ToolCallProgress(
                session_update="tool_call_update", tool_call_id=str(i), status="failed"
            )
            for i in ids or []
            if str(i) in self._seen
        ]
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
    """Sub-agents as child sessions, for editors that show them.

    Each sub-agent instance is one child session, announced on the parent
    with ``subagent_update``; its text, tool calls and file changes go to the
    child with its own :class:`Translator`. A paused sub-agent's child stays
    open, and the same instance resuming continues it.
    """

    def __init__(self, parent_id: str, work_dir: Path) -> None:
        self.parent_id = parent_id
        self.work_dir = work_dir
        self._ids: dict[str, str] = {}
        self._translators: dict[str, Translator] = {}
        # Children announced and not yet idle.
        self._open: set[str] = set()

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(self._ids.values())

    def child_for(self, instance_id: Any) -> str | None:
        return self._ids.get(str(instance_id or ""))

    def handles(self, event: Mapping[str, Any]) -> bool:
        kind = str(event.get("type") or "")
        return kind.startswith("subagent_") or (
            kind == "file_change" and bool(event.get("instance_id"))
        )

    def state(self, child_id: str, state: Any) -> tuple[str, SubagentUpdate]:
        """A child's new state, sent on the parent."""
        return self.parent_id, SubagentUpdate(
            session_update="subagent_update", session_id=child_id, state=state
        )

    def translate(self, event: Mapping[str, Any]) -> list[tuple[str, Any]]:
        """``(session id, update)`` pairs for a sub-agent event."""
        kind = event.get("type")
        if kind == "subagent_start":
            return self._start(event)
        child_id = self.child_for(event.get("instance_id"))
        if child_id is None:
            return []
        translator = self._translators[child_id]
        if kind == "subagent_end":
            if event.get("paused"):
                return [self.state(child_id, {"state": "requires_action"})]
            self._open.discard(child_id)
            return [(child_id, update) for update in translator.close_open_calls()] + [
                self.state(child_id, {"state": "idle", "stop_reason": "end_turn"})
            ]
        plain = {
            "subagent_text": "text",
            "subagent_tool_call": "tool_call",
            "subagent_tool_result": "tool_result",
            "file_change": "file_change",
        }.get(str(kind))
        if plain is None:
            return []
        inner = {k: v for k, v in event.items() if k not in ("instance_id", "subagent")}
        return [(child_id, u) for u in translator.translate({**inner, "type": plain})]

    def _start(self, event: Mapping[str, Any]) -> list[tuple[str, Any]]:
        instance_id = str(event.get("instance_id") or "")
        if not instance_id:
            return []
        child_id = self._ids.get(instance_id)
        if child_id is not None:
            self._open.add(child_id)
            return [self.state(child_id, {"state": "running"})]
        child_id = f"{self.parent_id}/{instance_id}"
        self._ids[instance_id] = child_id
        self._translators[child_id] = Translator(self.work_dir)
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
                    cwd=str(self.work_dir),
                    state={"state": "running"},
                ),
            )
        ]
        # The task, as each side's transcript holds it: sent in the parent
        # (where editors draw the sub-agent's card) and received in the child,
        # each pointing at the other. A sub-agent first seen on a resume has
        # no description: its name stands in, so it still gets a card.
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

    def finish(self, stop_reason: str) -> list[tuple[str, Any]]:
        """Every child still open goes idle when the parent's turn ends."""
        updates: list[tuple[str, Any]] = []
        for child_id in sorted(self._open):
            updates += [
                (child_id, u) for u in self._translators[child_id].close_open_calls()
            ]
            updates.append(
                self.state(child_id, {"state": "idle", "stop_reason": stop_reason})
            )
        self._open.clear()
        return updates
