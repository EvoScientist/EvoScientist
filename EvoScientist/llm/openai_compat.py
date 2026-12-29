"""Reusable behavior for OpenAI-compatible chat model integrations."""

from __future__ import annotations

import functools
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from .patches import _OpenAICompatContent


def _join_call_fragments(
    chunk: ChatGenerationChunk, begun: dict[Any, dict[str, str]]
) -> ChatGenerationChunk:
    """Give every fragment of a streamed call the call's id, and its name only once.

    LangChain joins fragments by index and id, and adds up their names. *begun*:
    the names of the reply's calls so far, by index and id, the latest last.
    """
    for call in getattr(chunk.message, "tool_call_chunks", ()):
        # Without an index it is a whole call.
        names = {} if call["index"] is None else begun.setdefault(call["index"], {})
        if call["id"] and "" in names:
            names[call["id"]] = names.pop("")  # the call began without its id
        begins = call["id"] and (call["name"] or not names)
        if call["id"] not in names and not begins:
            call["id"] = next(reversed(names), "")
        name = names.pop(call["id"], "")
        if call["name"] in ("", name):
            call["name"] = None
        names[call["id"]] = name + (call["name"] or "")
    return chunk


class StreamedCallsMixin:
    """Keep the fragments of a streamed tool call together.

    Some servers send a new id (LM Studio) or the name again with every one.
    """

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        begun: dict[Any, dict[str, str]] = {}
        for chunk in super()._stream(*args, **kwargs):  # type: ignore[attr-defined]
            yield _join_call_fragments(chunk, begun)

    async def _astream(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        begun: dict[Any, dict[str, str]] = {}
        async for chunk in super()._astream(*args, **kwargs):  # type: ignore[attr-defined]
            yield _join_call_fragments(chunk, begun)


class OpenAICompatContentMixin(StreamedCallsMixin):
    """Normalize message content before calling an OpenAI-compatible model."""

    def _content_compat(self) -> _OpenAICompatContent:
        # The normalizer is built once in as_content_compat_model and
        # carried in __dict__, so a copy shares what the model it was
        # copied from learned about the media its endpoint refuses.
        compat = self.__dict__.get("_evosci_content_compat")
        if not isinstance(compat, _OpenAICompatContent):
            profile = getattr(self, "profile", None)
            compat = _OpenAICompatContent(
                profile if isinstance(profile, Mapping) else None,
                hoist_tool_media=True,
            )
            self.__dict__["_evosci_content_compat"] = compat
        return compat

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._content_compat().invoke(
            super()._generate,  # type: ignore[attr-defined]
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return await self._content_compat().ainvoke(
            super()._agenerate,  # type: ignore[attr-defined]
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        yield from self._content_compat().stream(
            super()._stream,  # type: ignore[attr-defined]
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        async for chunk in self._content_compat().astream(
            super()._astream,  # type: ignore[attr-defined]
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        ):
            yield chunk


@functools.cache
def _mixed_class(mixin: type, cls: type) -> type:
    """*mixin* applied to *cls*, keeping the identity that libraries and traces read."""
    return type(cls.__name__, (mixin, cls), {"__module__": cls.__module__})


def mix_in(mixin: type, model: Any) -> bool:
    """Give *model* the methods of *mixin*, if it can take them."""
    cls = type(model)
    if getattr(cls, "_generate", None) is None:
        # Not a chat model, or one whose methods live on the instance: a
        # mixin cannot take those over.
        return False
    if not issubclass(cls, mixin):
        model.__class__ = _mixed_class(mixin, cls)
    return True


def as_content_compat_model(model: Any, *, hoist_tool_media: bool = True) -> Any:
    """Give *model* the OpenAI-compatible content normalization.

    The normalization is a mixin whose methods read ``self``, so a copy of
    the model sends its own settings: a copy of a model whose methods were
    replaced by closures over the original's bound methods sends the
    original's. The normalizer itself is built once, here, and carried in
    the model's ``__dict__``, so a copy shares what the model it was
    copied from learned about the media its endpoint refuses.
    """
    if not mix_in(OpenAICompatContentMixin, model):
        return model
    profile = getattr(model, "profile", None)
    model.__dict__["_evosci_content_compat"] = _OpenAICompatContent(
        profile if isinstance(profile, Mapping) else None,
        hoist_tool_media,
    )
    return model
