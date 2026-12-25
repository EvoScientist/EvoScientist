"""LLMToolSelectorMiddleware configuration for EvoScientist.

Wraps LangChain's built-in ``LLMToolSelectorMiddleware`` with project-specific
defaults. The wrapper reports what it did through an injected
:class:`~EvoScientist.middleware.events.MiddlewareEventSink`; the frontend sink
owns any display state (there are no process-global variables here).

The selector only activates when the agent has more than ``threshold`` tools
(default 42). Below that, the extra LLM call isn't worth the token savings.

Usage::

    from EvoScientist.middleware import create_tool_selector_middleware

    middleware = create_tool_selector_middleware(events=sink)
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AIMessage,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.constants import TAG_NOSTREAM

from ..message_meta import is_pinned_skill
from .events import NO_OP_SINK, MiddlewareEventSink

logger = logging.getLogger(__name__)

# Default threshold: only run tool selection when tools exceed this count.
# Base tools are ~29; selector activates when MCP tools push count above 42.
DEFAULT_TOOL_THRESHOLD = 42
# Every built-in tool, so selection only trims MCP tools (and ``tavily_search``).
# A new built-in tool belongs here too.
DEFAULT_ALWAYS_INCLUDE_TOOLS: frozenset[str] = frozenset(
    {
        # Core
        "think_tool",
        "task",
        "write_todos",
        "skill_manager",
        "ask_user",
        "update_goal",
        "code_interpreter",
        # Files and shell
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "execute",
        "delete",
        # Background processes
        "run_in_background",
        "check_process",
        "list_processes",
        "stop_process",
        # Scheduled tasks
        "schedule_task",
        "list_scheduled_tasks",
        "cancel_scheduled_task",
        # Memory
        "read_memory",
        "record_observation",
        "search_observations",
        # Async sub-agents
        "start_async_task",
        "check_async_task",
        "update_async_task",
        "cancel_async_task",
        "list_async_tasks",
    }
)


class _SelectorFloodDetector(BaseCallbackHandler):
    """Log a WARNING when the selector's model returns an AIMessage with
    an unexpectedly large ``tool_calls`` list — signal of the provider-side
    duplicate-tool_call quirk that motivated the hidden-tag fix.

    Normal selector output is one tool_call to ``ToolSelectionResponse``.
    Anything above :attr:`THRESHOLD` is the pathology we're workarounding.
    Runs regardless of any filtering tag on the model (callbacks fire on
    every invocation; the ``nostream`` tag only stops langgraph's messages
    handler from emitting downstream). Ensures the workaround self-reports
    so we notice if the provider quirk persists / worsens / gets fixed
    upstream.
    """

    THRESHOLD = 5

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    tool_calls = getattr(msg, "tool_calls", None) or []
                    if len(tool_calls) < self.THRESHOLD:
                        continue
                    names = {
                        (
                            tc.get("name")
                            if isinstance(tc, dict)
                            else getattr(tc, "name", "?")
                        )
                        for tc in tool_calls
                    }
                    logger.warning(
                        "tool_selector.flood n_tool_calls=%d names=%s",
                        len(tool_calls),
                        names,
                    )
        except Exception:
            # Observability must never crash the model call. Log at DEBUG so
            # a real bug (e.g. langchain changing the response shape) is
            # recoverable from the trace, while normal operation stays quiet.
            logger.debug("flood detector traversal failed", exc_info=True)


_FLOOD_DETECTOR = _SelectorFloodDetector()


def _coerce_stringified_tools(selection: Any) -> Any:
    # Without forced tool use, some routes return the list as a JSON string.
    if isinstance(selection, dict) and isinstance(selection.get("tools"), str):
        try:
            return {**selection, "tools": json.loads(selection["tools"])}
        except ValueError:
            pass
    return selection


def _names_as_enum(schema: dict[str, Any]) -> dict[str, Any]:
    """The selection schema with the tool names as one ``enum``, their
    descriptions in the field text: as a function declaration on OpenRouter,
    Gemini loses langchain's ``const`` names and then never answers."""
    try:
        field = schema["properties"]["tools"]
        items = field["items"]
        options = items.get("anyOf") or [items]
        names = [option["const"] for option in options]
    except (AttributeError, KeyError, TypeError):
        return schema
    # Indented, so a description's own bullets are not read as more tools.
    listing = "\n".join(
        f"- {option['const']}: "
        + str(option.get("description", "")).replace("\n", "\n  ")
        for option in options
    )
    return {
        **schema,
        "properties": {
            **schema["properties"],
            "tools": {
                **field,
                "description": (
                    f"{field.get('description', '')}\n\nAvailable tools:\n{listing}"
                ).strip(),
                "items": {"type": "string", "enum": names},
            },
        },
    }


class _SelectorModel:
    """The model the selector asks for structured output: hands the selection
    schema on with the tool names as an ``enum``."""

    _shape_reported = False

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def __getattr__(self, name: str) -> Any:
        # Forward what the selector reads besides ``with_structured_output``;
        # dunders stay local so copy/pickle see the wrapper, not the model.
        if name.startswith("__") or name == "_model":
            raise AttributeError(name)
        return getattr(self._model, name)

    def _selection_schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        rewritten = _names_as_enum(schema)
        if rewritten is schema and not self._shape_reported:
            # Otherwise a model that needs the enum stops answering without a trace.
            self._shape_reported = True
            logger.warning(
                "tool_selector.schema_shape rewritten=false; the selection schema "
                "has an unexpected shape and is sent as langchain built it"
            )
        return rewritten

    def with_structured_output(self, schema: dict[str, Any], **kwargs: Any) -> Runnable:
        return self._model.with_structured_output(
            self._selection_schema(schema), **kwargs
        )


class _AutoToolChoiceSelectorModel(_SelectorModel):
    """Selection model for models that reject forced ``tool_choice`` (Claude
    Fable 5.1 / Opus 5.5): binds the schema with ``tool_choice="auto"``."""

    def with_structured_output(self, schema: dict[str, Any], **_: Any) -> Runnable:
        schema = self._selection_schema(schema)
        name = schema.get("title", "ToolSelectionResponse")
        return (
            self._model.bind_tools([schema], tool_choice="auto")
            | JsonOutputKeyToolsParser(key_name=name, first_tool_only=True)
            | RunnableLambda(_coerce_stringified_tools)
        )


def _tool_name(tool: BaseTool | dict[str, Any]) -> str | None:
    if isinstance(tool, BaseTool):
        return tool.name or None
    name = tool.get("name")
    return name if isinstance(name, str) and name else None


def _available_always_include(
    tools: Iterable[BaseTool | dict[str, Any]],
    candidates: frozenset[str],
) -> list[str]:
    """Return mandatory BaseTool names that exist on this request."""
    available_names = {tn for tool in tools if (tn := _tool_name(tool))}
    return sorted(candidates & available_names)


def _without_pinned_skills(request: ModelRequest) -> ModelRequest:
    """Hide pinned skill bodies: the selector queries the last human message."""
    messages = [m for m in request.messages if not is_pinned_skill(m)]
    if len(messages) == len(request.messages):
        return request
    return request.override(messages=messages)


# Error texts of a model that can't be forced to call a tool: most name the
# parameter, OpenRouter also writes "does not support forced tool use".
_FORCED_USE_REFUSALS = ("tool_choice", "forced tool use")


class _ConditionalToolSelectorMiddleware(AgentMiddleware):
    """Wraps LLMToolSelectorMiddleware with a tool-count threshold.

    Skips the selection LLM call when ``len(request.tools) <= threshold``,
    avoiding unnecessary overhead for agents with few tools.

    When selection runs, reports the lifecycle to the injected sink:
    ``on_tool_selection_started`` before the selector call, ``on_tool_selection``
    with the surviving tools once the selector hands off the filtered request,
    and ``on_tool_selection_ended`` when the call finishes (or fails). The sink
    (a frontend one, or :class:`NoOpSink` for subagent / headless stacks) owns
    all display state.
    """

    name = "conditional_tool_selector"

    def __init__(
        self,
        selector_factory: Callable[[list[str]], AgentMiddleware],
        threshold: int = DEFAULT_TOOL_THRESHOLD,
        *,
        always_include: frozenset[str] | None = None,
        events: MiddlewareEventSink | None = None,
        auto_selector_factory: Callable[[list[str]], AgentMiddleware] | None = None,
    ):
        super().__init__()
        self._selector_factory = selector_factory
        self._auto_selector_factory = auto_selector_factory
        self._always_include_names: list[str] = []
        self._threshold = threshold
        self._always_include = always_include or frozenset()
        self._events = events or NO_OP_SINK
        # Agent tools are fixed after graph construction, so the filtered
        # always-include set is stable for this middleware instance.
        self._selector: AgentMiddleware | None = None
        self._auto_selector: AgentMiddleware | None = None
        self._switch_lock = threading.Lock()
        self._fallback_warning_emitted = False
        self._fallback_warning_lock = threading.Lock()

    def _build_selector(self, request: ModelRequest) -> AgentMiddleware:
        with self._switch_lock:
            if self._selector is None:
                self._always_include_names = _available_always_include(
                    request.tools, self._always_include
                )
                self._selector = self._selector_factory(self._always_include_names)
            return self._selector

    def _switch_to_auto_tool_choice(
        self, exc: Exception, failed: AgentMiddleware
    ) -> bool:
        """Install the auto-tool-choice selector when the model rejects forced use.

        Returns True when the failed request should retry with it; never when
        the selector that failed is already the auto one.
        """
        # OpenRouter's str(exc) is generic; the provider message is in ``body``.
        detail = f"{exc} {getattr(exc, 'body', '') or ''}"
        if (
            self._auto_selector_factory is None
            or (self._auto_selector is not None and failed is self._auto_selector)
            or getattr(exc, "status_code", None) != 400
            or not any(text in detail for text in _FORCED_USE_REFUSALS)
        ):
            return False
        with self._switch_lock:
            if self._auto_selector is None:
                logger.info(
                    "tool_selector.auto_tool_choice: forced tool_choice rejected"
                )
                self._auto_selector = self._auto_selector_factory(
                    self._always_include_names
                )
            self._selector = self._auto_selector
        return True

    @staticmethod
    def _selected_names(request: ModelRequest) -> list[str]:
        return [name for tool in request.tools if (name := _tool_name(tool))]

    def _report_selector_failure(self, exc: Exception) -> None:
        """Expose selector degradation once without flooding normal logs."""
        with self._fallback_warning_lock:
            emit_warning = not self._fallback_warning_emitted
            self._fallback_warning_emitted = True
        if emit_warning:
            logger.warning(
                "tool_selector.fallback error_type=%s using_all_tools=true; "
                "details and subsequent failures are logged at DEBUG",
                type(exc).__name__,
            )
        logger.debug("Tool selector failed, using all tools", exc_info=True)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | AIMessage | ExtendedModelResponse:
        if len(request.tools) <= self._threshold:
            return handler(request)

        total = len(request.tools)
        self._events.on_tool_selection_started(total)
        selector_request = _without_pinned_skills(request)

        # Track whether handler was called — if so, any exception is from
        # the downstream model, not the selector, and must propagate.
        _handler_called = False
        _selection_open = True

        def _end_selection() -> None:
            nonlocal _selection_open
            if _selection_open:
                self._events.on_tool_selection_ended()
                _selection_open = False

        def _handler_after_selection(req: ModelRequest) -> ModelResponse:
            nonlocal _handler_called
            _handler_called = True
            # ``req.tools`` is the selector-filtered set here.
            selected = self._selected_names(req)
            self._events.on_tool_selection(selected, total)
            if selected:
                logger.debug("Selected tools: %s", selected)
            _end_selection()
            if selector_request is not request:
                req = req.override(messages=request.messages)
            return handler(req)

        try:
            selector = self._build_selector(request)
            try:
                return selector.wrap_model_call(
                    selector_request, _handler_after_selection
                )
            except Exception as exc:
                if _handler_called or not self._switch_to_auto_tool_choice(
                    exc, selector
                ):
                    raise
                return self._build_selector(request).wrap_model_call(
                    selector_request, _handler_after_selection
                )
        except Exception as exc:
            if _handler_called:
                raise  # Error from downstream model — don't retry
            # The selector is an optimization, so every selector-only failure
            # degrades to all tools. This includes provider failures: the
            # downstream model-fallback middleware may replace the request's
            # primary model, but it cannot replace this selector's fixed
            # auxiliary model. Re-raising here would make a healthy fallback
            # retry the same failed selector and never reach the model call.
            self._report_selector_failure(exc)
            _end_selection()
            return handler(request)
        finally:
            _end_selection()

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage | ExtendedModelResponse:
        if len(request.tools) <= self._threshold:
            return await handler(request)

        total = len(request.tools)
        self._events.on_tool_selection_started(total)
        selector_request = _without_pinned_skills(request)

        _handler_called = False
        _selection_open = True

        def _end_selection() -> None:
            nonlocal _selection_open
            if _selection_open:
                self._events.on_tool_selection_ended()
                _selection_open = False

        async def _handler_after_selection(req: ModelRequest) -> ModelResponse:
            nonlocal _handler_called
            _handler_called = True
            selected = self._selected_names(req)
            self._events.on_tool_selection(selected, total)
            if selected:
                logger.debug("Selected tools: %s", selected)
            _end_selection()
            if selector_request is not request:
                req = req.override(messages=request.messages)
            return await handler(req)

        try:
            selector = self._build_selector(request)
            try:
                return await selector.awrap_model_call(
                    selector_request, _handler_after_selection
                )
            except Exception as exc:
                if _handler_called or not self._switch_to_auto_tool_choice(
                    exc, selector
                ):
                    raise
                return await self._build_selector(request).awrap_model_call(
                    selector_request, _handler_after_selection
                )
        except Exception as exc:
            if _handler_called:
                raise
            self._report_selector_failure(exc)
            _end_selection()
            return await handler(request)
        finally:
            _end_selection()


def create_tool_selector_middleware(
    threshold: int = DEFAULT_TOOL_THRESHOLD,
    *,
    model: BaseChatModel | None = None,
    events: MiddlewareEventSink | None = None,
):
    """Build the conditional ``LLMToolSelectorMiddleware`` wrapper.

    Returns a single-element middleware list (kept as a list so the assembly
    site can splat it) that adaptively selects tools only when
    ``len(tools) > threshold``. The wrapper reports the selection lifecycle to
    ``events``; pass a frontend sink for the main agent, or omit it (subagent /
    headless stacks) to get the silent :class:`NoOpSink`.

    Args:
        model: Chat model for tool selection.  If *None*, the default
            model is resolved via ``_ensure_chat_model()``.
        threshold: Minimum number of tools to trigger selection.
            Default 42.  Set to 0 to always run selection.
        events: Frontend event sink to report selection to.

    Built-in tools (``DEFAULT_ALWAYS_INCLUDE_TOOLS``) are always included:
    the prompts and workflows rely on them, and the selector model never
    picks ``task`` on its own (0/5 complex queries).
    """
    from langchain.agents.middleware import LLMToolSelectorMiddleware

    from .utils import disable_streaming, disable_thinking

    if model is None:
        from EvoScientist.EvoScientist import _ensure_chat_model

        model = _ensure_chat_model()

    # Model-field wiring: the ``nostream`` tag reaches langgraph's messages
    # callback (``pregel/_messages.py:141``), which skips registering the
    # selector's chat-model call so no ``messages/*`` frame is ever emitted
    # for it - WebUI's action panel never sees the (potentially thousands
    # of duplicate) ``ToolSelectionResponse`` tool_calls the provider may
    # produce. ``_FLOOD_DETECTOR`` self-reports when the provider quirk
    # fires. Both propagate via ``CallbackManager.configure`` reading
    # ``self.tags`` / ``self.callbacks`` at ``chat_models.py:746-750`` on
    # every ``invoke`` / ``ainvoke``.
    #
    # Append (rather than replace) so any tags/callbacks the main-agent
    # model may carry are preserved - relevant if a future factory adds
    # e.g. langsmith tracing tags to the base model.
    base = disable_streaming(disable_thinking(model))
    safe_model = base.model_copy(
        update={
            "tags": [*(base.tags or []), TAG_NOSTREAM],
            "callbacks": [*(base.callbacks or []), _FLOOD_DETECTOR],
        }
    )

    system_prompt = (
        "You are selecting tools for a scientific research agent. "
        "Tasks often involve multi-step workflows. "
        "Select tools that cover both the immediate need and "
        "likely follow-up steps. "
        "If the query is broad or all tools seem relevant, "
        "select all of them — filtering is not always necessary."
    )

    def selector_factory(
        always_include: list[str], prompt: str = system_prompt
    ) -> AgentMiddleware:
        selector = LLMToolSelectorMiddleware(
            model=safe_model,
            system_prompt=prompt,
            always_include=always_include,
        )
        # The constructor only accepts a BaseChatModel; selection only calls
        # ``with_structured_output`` on it.
        selector.model = _SelectorModel(safe_model)
        return selector

    # These models keep thinking on, so a low effort keeps selection fast.
    auto_model = safe_model
    if getattr(safe_model, "reasoning_effort", None):
        auto_model = safe_model.model_copy(update={"reasoning_effort": "low"})

    def auto_selector_factory(always_include: list[str]) -> AgentMiddleware:
        # Without a forced call, name the tool in the prompt as well.
        selector = selector_factory(
            always_include,
            system_prompt
            + " Always respond by calling the ToolSelectionResponse tool; "
            "never answer the user directly.",
        )
        selector.model = _AutoToolChoiceSelectorModel(auto_model)
        return selector

    return [
        _ConditionalToolSelectorMiddleware(
            selector_factory=selector_factory,
            threshold=threshold,
            always_include=DEFAULT_ALWAYS_INCLUDE_TOOLS,
            events=events,
            auto_selector_factory=auto_selector_factory,
        ),
    ]
