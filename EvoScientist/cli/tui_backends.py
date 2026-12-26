"""TUI backend abstractions for streaming output."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..gateway import GraphGateway
from ..stream.display import ReceivedFiles, _run_streaming

if TYPE_CHECKING:
    from ..runtime import AsyncRuntime


class StreamingTUIBackend(Protocol):
    """Protocol for TUI backends that can render agent streaming output."""

    name: str

    def run_streaming(
        self,
        *,
        agent: Any,
        message: str,
        thread_id: str,
        show_thinking: bool,
        interactive: bool,
        on_thinking: Callable[[str], None] | None = None,
        on_todo: Callable[[list[dict]], None] | None = None,
        on_file_write: Callable[[str], None] | None = None,
        work_dir: str | Path | None = None,
        media_dir: str | Path | None = None,
        received_files: ReceivedFiles | None = None,
        routes: dict[str, Any] | None = None,
        dangerous: bool = False,
        on_stream_event: Callable[[str, Any], Any] | None = None,
        status_footer_builder: Callable[[], Any] | None = None,
        metadata: dict | None = None,
        configurable_extra: dict[str, Any] | None = None,
        hitl_prompt_fn: Callable[[list], list[dict] | None] | None = None,
        hitl_outcome_fn: Callable[[list, bool], Any] | None = None,
        queue_close_only: bool = False,
        ask_user_prompt_fn: Callable[[dict], dict] | None = None,
        cancel_scope: str | None = None,
        gateway: GraphGateway,
        runtime: AsyncRuntime | None = None,
        rubric: str | None = None,
        approve_all_at_start: bool = False,
        goal_request: dict[str, Any] | None = None,
        bg_processes: dict[str, dict] | None = None,
        notified_async_runs: dict[str, str] | None = None,
        async_media_runs: dict[str, str] | None = None,
    ) -> str:
        """Run streaming and return final response text."""


@dataclass(slots=True)
class RichStreamingBackend:
    """Default Rich backend wrapper around the existing streaming renderer."""

    name: str = "cli"

    def run_streaming(
        self,
        *,
        agent: Any,
        message: str,
        thread_id: str,
        show_thinking: bool,
        interactive: bool,
        on_thinking: Callable[[str], None] | None = None,
        on_todo: Callable[[list[dict]], None] | None = None,
        on_file_write: Callable[[str], None] | None = None,
        work_dir: str | Path | None = None,
        media_dir: str | Path | None = None,
        received_files: ReceivedFiles | None = None,
        routes: dict[str, Any] | None = None,
        dangerous: bool = False,
        on_stream_event: Callable[[str, Any], Any] | None = None,
        status_footer_builder: Callable[[], Any] | None = None,
        metadata: dict | None = None,
        configurable_extra: dict[str, Any] | None = None,
        hitl_prompt_fn: Callable[[list], list[dict] | None] | None = None,
        hitl_outcome_fn: Callable[[list, bool], Any] | None = None,
        queue_close_only: bool = False,
        ask_user_prompt_fn: Callable[[dict], dict] | None = None,
        cancel_scope: str | None = None,
        gateway: GraphGateway,
        runtime: AsyncRuntime | None = None,
        rubric: str | None = None,
        approve_all_at_start: bool = False,
        goal_request: dict[str, Any] | None = None,
        bg_processes: dict[str, dict] | None = None,
        notified_async_runs: dict[str, str] | None = None,
        async_media_runs: dict[str, str] | None = None,
    ) -> str:
        return _run_streaming(
            agent=agent,
            message=message,
            thread_id=thread_id,
            show_thinking=show_thinking,
            interactive=interactive,
            on_thinking=on_thinking,
            on_todo=on_todo,
            on_file_write=on_file_write,
            work_dir=work_dir,
            media_dir=media_dir,
            received_files=received_files,
            routes=routes,
            dangerous=dangerous,
            on_stream_event=on_stream_event,
            status_footer_builder=status_footer_builder,
            metadata=metadata,
            configurable_extra=configurable_extra,
            hitl_prompt_fn=hitl_prompt_fn,
            hitl_outcome_fn=hitl_outcome_fn,
            queue_close_only=queue_close_only,
            ask_user_prompt_fn=ask_user_prompt_fn,
            cancel_scope=cancel_scope,
            gateway=gateway,
            runtime=runtime,
            rubric=rubric,
            approve_all_at_start=approve_all_at_start,
            goal_request=goal_request,
            bg_processes=bg_processes,
            notified_async_runs=notified_async_runs,
            async_media_runs=async_media_runs,
        )
