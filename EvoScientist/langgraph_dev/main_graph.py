"""Deployed graph entry for the main EvoScientist agent.

``EvoScientist_agent`` is the factory langgraph-api calls on every access to
the main graph (see ``factories``); it returns the graph built for the
access's folders.

Every served graph is upgraded in place to ``_EvoFilteredGraph`` when it is
built, which strips ``PrivateStateAttr``-marked fields
(currently just ``_quickjs_snapshot_payload``) from ``get_state`` /
``get_state_history`` responses. Upstream ``langchain_quickjs`` annotates
the field ``PrivateStateAttr = OmitFromSchema(input=True, output=True)``,
but LangGraph's ``_prepare_state_snapshot`` doesn't honor that on
checkpoint reads — every ``getState`` materializes the delta chain back
into a full ~1.4 MB blob, which the WebUI then downloads. The subclass
closes the gap without touching the middleware's write path, preserving
cross-turn REPL persistence as ``langchain-ai/deepagents#3064`` shipped it.
Its ``astream`` also repairs a thread an earlier run left mid-step before a
run applies new input (``_repair_before_run``), for a queued close
(``CLOSE_PAUSE_KEY``) closes the thread's pause instead of running the agent,
and keeps sub-graph checkpoints out of the ``debug`` stream.
"""

import logging
from collections.abc import Mapping
from contextlib import aclosing
from typing import Any

from langchain_core.runnables import RunnableConfig, ensure_config
from langchain_core.runnables.config import var_child_runnable_config
from langgraph._internal._constants import (
    CONFIG_KEY_CHECKPOINT_ID,
    CONFIG_KEY_CHECKPOINT_MAP,
    CONFIG_KEY_RESUMING,
    CONFIG_KEY_TASK_ID,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, PregelTask, StateSnapshot

from EvoScientist.backends import (
    CLOSE_PAUSE_KEY,
    GATEWAY_STREAM_KEY,
    QUEUED_CLOSE_REASONS,
)
from EvoScientist.sessions import AGENT_NAME
from EvoScientist.stream.events import (
    _recover_interrupted_graph_state,
    _snapshot_interrupt_ids,
    _snapshot_needs_recovery,
)

from .factories import served_graph

logger = logging.getLogger(__name__)

_PRIVATE_STATE_FIELDS = frozenset({"_quickjs_snapshot_payload"})

# Sanity check on the LangGraph internals ``_strip_private`` scrubs. If any
# of these attributes disappear or get renamed in a future upstream bump,
# the assertion fires at import time — the deployment refuses to start,
# instead of silently degrading (the filter would ``.get()`` its way to a
# no-op and the private-field payload would come back on the wire without
# anyone noticing until a user reports slow thread switches again).
#
# Doesn't cover every internal we depend on — ``metadata["writes"]`` /
# ``metadata["counters_since_delta_snapshot"]`` dict keys aren't a canary
# target because ``dict.get`` already tolerates their absence. What we
# canary here is the ``NamedTuple`` field set: renames there would be the
# highest-impact silent regression.
_EXPECTED_SNAPSHOT_FIELDS = frozenset({"values", "metadata", "tasks"})
_EXPECTED_TASK_FIELDS = frozenset({"result", "state"})

_missing_snap = _EXPECTED_SNAPSHOT_FIELDS - set(StateSnapshot._fields)
_missing_task = _EXPECTED_TASK_FIELDS - set(PregelTask._fields)
if _missing_snap or _missing_task:
    raise RuntimeError(
        "LangGraph state shape drifted from the version _strip_private was "
        f"written against. Missing StateSnapshot fields: {_missing_snap or set()}. "
        f"Missing PregelTask fields: {_missing_task or set()}. Review "
        "_strip_private and re-verify against the current upstream shape "
        "before removing this assertion."
    )


def _strip_private(snap):
    """Strip ``PrivateStateAttr``-marked fields from a ``StateSnapshot``.

    Empirically verified against a live history response for a thread with
    a single touched turn: the private field leaks on four surfaces — three
    trivial, one heavy:

    * ``snap.values`` — the materialized channel state exposed as the main
      payload. For DeltaChannels this is the delta chain replayed into full
      bytes (~1.4 MB for the quickjs snapshot). ``get_state`` and every
      history entry.
    * ``snap.metadata['writes']`` — ``{node_name: {channel: value}}`` map of
      the raw writes that produced each checkpoint. On the ``after_agent``
      step that first snapshots the REPL, ``value`` is the encoded write
      record ``("snap", full_bytes)`` ≈ 1.4 MB.
    * ``snap.tasks[*].result`` — the return dict of each completed
      ``PregelTask``. ``after_agent`` returns
      ``{"_quickjs_snapshot_payload": ("snap", bytes)}``; this dict becomes
      the task's ``result`` field, which the API surfaces verbatim under
      ``tasks[*].result`` (``langgraph_api.state:106``). This is the
      dominant leak: 1.7 MB in the last history entry of any thread whose
      most-recent-in-window checkpoint had a snapshot anchor.
    * ``snap.metadata['counters_since_delta_snapshot']`` — DeltaChannel's
      snapshot cadence bookkeeping ``{channel: [count, superstep]}``. Tiny
      (~20 B) but exposes the private field name; strip for cleanliness.
    * ``snap.tasks[*].state`` (nested ``StateSnapshot``) — populated when the
      caller passes ``subgraphs=True``. Repeats all of the above surfaces
      for each subgraph task, so recurse into it. Not exercised by the
      current WebUI (which doesn't pass ``subgraphs=True`` on REST reads),
      but SDK / curl / gRPC callers can.
    """
    if snap is None:
        return snap
    values = {k: v for k, v in snap.values.items() if k not in _PRIVATE_STATE_FIELDS}
    metadata = snap.metadata
    if metadata:
        new_metadata = metadata
        if new_metadata.get("writes"):
            scrubbed_writes = {
                node: {
                    k: v for k, v in ch_writes.items() if k not in _PRIVATE_STATE_FIELDS
                }
                for node, ch_writes in new_metadata["writes"].items()
            }
            new_metadata = {**new_metadata, "writes": scrubbed_writes}
        if new_metadata.get("counters_since_delta_snapshot"):
            scrubbed_counters = {
                k: v
                for k, v in new_metadata["counters_since_delta_snapshot"].items()
                if k not in _PRIVATE_STATE_FIELDS
            }
            new_metadata = {
                **new_metadata,
                "counters_since_delta_snapshot": scrubbed_counters,
            }
        metadata = new_metadata
    tasks = snap.tasks
    if tasks:
        new_tasks = []
        changed = False
        for t in tasks:
            replace_kwargs: dict = {}
            result = getattr(t, "result", None)
            if isinstance(result, dict) and any(
                k in result for k in _PRIVATE_STATE_FIELDS
            ):
                replace_kwargs["result"] = {
                    k: v for k, v in result.items() if k not in _PRIVATE_STATE_FIELDS
                }
            # ``t.state`` is a ``RunnableConfig | StateSnapshot | None`` per
            # ``PregelTask``'s typing. When ``subgraphs=True`` on the caller,
            # this holds the subgraph's fully-materialized ``StateSnapshot`` —
            # which repeats the same four leak surfaces (``values``,
            # ``metadata.writes``, ``metadata.counters_since_delta_snapshot``,
            # ``tasks[*].result/state``). Recurse so the whole tree is clean.
            nested_state = getattr(t, "state", None)
            if isinstance(nested_state, StateSnapshot):
                scrubbed_state = _strip_private(nested_state)
                if scrubbed_state is not nested_state:
                    replace_kwargs["state"] = scrubbed_state
            if replace_kwargs:
                new_tasks.append(t._replace(**replace_kwargs))
                changed = True
            else:
                new_tasks.append(t)
        if changed:
            tasks = tuple(new_tasks)
    return snap._replace(values=values, metadata=metadata, tasks=tasks)


# What a repair checkpoint keeps of the run's ``configurable``. Not ``run_id``:
# LangGraph takes a run whose ``run_id`` is the latest checkpoint's for a
# re-entry and drops its input. ``graph_id`` is what the checkpointer stamps
# and prunes the rows by.
_REPAIR_CONFIG_KEYS = ("thread_id", "checkpoint_ns", "graph_id", "assistant_id")


def _root_write_config(config: RunnableConfig) -> dict | None:
    """The config for state writes of the thread's own run, ``None`` for a
    nested run (a namespace, a parent task, a parent's resume flag).

    It leaves out ``checkpoint_id``, so it reads the latest checkpoint even
    when the run addresses one.
    """
    configurable = config.get("configurable") or {}
    if (
        not configurable.get("thread_id")
        or configurable.get("checkpoint_ns")
        or CONFIG_KEY_TASK_ID in configurable
        or CONFIG_KEY_RESUMING in configurable
    ):
        return None
    return {
        "configurable": {
            key: configurable[key] for key in _REPAIR_CONFIG_KEYS if key in configurable
        }
    }


def _entry_repair_config(input: Any, config: RunnableConfig) -> dict | None:
    """The config to repair the thread with before this run, ``None`` to skip.

    Only new input on the root graph replaces the latest checkpoint's tasks:
    ``None`` and a ``Command`` resume them, and a nested run is not the
    thread's own run.
    """
    if input is None or isinstance(input, Command):
        return None
    return _root_write_config(config)


def _queued_close(input: Any, config: RunnableConfig) -> tuple[dict, dict] | None:
    """The pause close this run asks for (``CLOSE_PAUSE_KEY``) and the config
    to write it with; ``None`` for any other run.

    Only the thread's own run with no input closes: a nested run inherits
    its parent's ``configurable``. Anything else that carries the key is
    refused rather than run as a turn.
    """
    configurable = config.get("configurable") or {}
    if CLOSE_PAUSE_KEY not in configurable:
        return None
    write_config = _root_write_config(config)
    if write_config is None:
        return None
    request = configurable[CLOSE_PAUSE_KEY]
    if input is not None:
        raise ValueError(f"A run with {CLOSE_PAUSE_KEY} takes no input")
    reason = request.get("reason") if isinstance(request, Mapping) else None
    interrupt_ids = (
        request.get("interrupt_ids") if isinstance(request, Mapping) else None
    )
    if reason not in QUEUED_CLOSE_REASONS or not (
        interrupt_ids is None
        or (
            isinstance(interrupt_ids, list)
            and all(isinstance(i, str) for i in interrupt_ids)
        )
    ):
        raise ValueError(
            f"{CLOSE_PAUSE_KEY} takes a reason ({', '.join(QUEUED_CLOSE_REASONS)}) "
            f"and optional interrupt ids, not {request!r}"
        )
    return {"reason": reason, "interrupt_ids": interrupt_ids}, write_config


async def _close_pause(graph: Any, request: dict, config: dict) -> None:
    """Close the thread's pause without another model step, as a run queued
    behind the paused one: the other tasks of its step have finished.

    With interrupt ids, a thread no longer parked at any of them has moved on
    (a resume from another client ran first) and is left as it is: what a
    later run left unfinished is repaired as that run's own interruption.
    Raises when the thread is not left closed.
    """
    thread_id = config["configurable"].get("thread_id")
    if not isinstance(graph.checkpointer, BaseCheckpointSaver):
        raise RuntimeError(f"Thread {thread_id} has no checkpointer to close")
    # Written outside this run: its checkpoints would carry the run's id.
    token = var_child_runnable_config.set(None)
    try:
        snapshot = await graph.aget_state(config)
        pending = _snapshot_interrupt_ids(snapshot)
        wanted = request["interrupt_ids"]
        if wanted is not None and pending.isdisjoint(wanted):
            logger.info(
                "Thread %s is no longer parked at the closed pause (%s; pending: "
                "%s); it is left as it is",
                thread_id,
                ", ".join(sorted(wanted)),
                ", ".join(sorted(pending)) or "none",
            )
            return
        if not await _recover_interrupted_graph_state(
            graph,
            config,
            snapshot=snapshot,
            close_interrupts=True,
            close_reason=request["reason"],
        ):
            raise RuntimeError(f"Could not close the pause on thread {thread_id}")
    finally:
        var_child_runnable_config.reset(token)


async def _repair_before_run(graph: Any, input: Any, config: RunnableConfig) -> bool:
    """Close out a thread an earlier run left mid-step, before new input.

    New input makes LangGraph drop the latest checkpoint's tasks, and with
    them the results of calls that had finished; a run stopped from the
    WebUI or cut by the server gateway leaves exactly that. Same repair as
    the in-process path. A failure is logged and the run goes on.

    A run addressed to an earlier checkpoint forks and is left alone. A run
    addressed to the latest one is repaired: the WebUI's ``useStream``
    sends the thread head's ``checkpoint_id`` with every message. Returns
    whether the head moved, so the run must drop the id it addressed.
    """
    repair_config = _entry_repair_config(input, config)
    if repair_config is None or not isinstance(graph.checkpointer, BaseCheckpointSaver):
        return False
    try:
        snapshot = await graph.aget_state(repair_config)
    except Exception as exc:
        logger.warning(
            "Could not read thread %s before its run to repair it: %s",
            repair_config["configurable"]["thread_id"],
            exc,
        )
        return False
    configurable = config["configurable"]
    addressed = configurable.get(CONFIG_KEY_CHECKPOINT_ID)
    head = (snapshot.config or {}).get("configurable", {}).get(CONFIG_KEY_CHECKPOINT_ID)
    run_id = configurable.get("run_id")
    if (
        (addressed and addressed != head)
        or not _snapshot_needs_recovery(snapshot)
        or (run_id is not None and (snapshot.metadata or {}).get("run_id") == run_id)
    ):
        return False
    token = var_child_runnable_config.set(None)
    try:
        await _recover_interrupted_graph_state(graph, repair_config, snapshot=snapshot)
    finally:
        var_child_runnable_config.reset(token)
    return bool(addressed)


def _without_checkpoint(config: RunnableConfig) -> RunnableConfig:
    """``config`` addressed to the thread's latest checkpoint."""
    configurable = {
        key: value
        for key, value in config["configurable"].items()
        if key not in (CONFIG_KEY_CHECKPOINT_ID, CONFIG_KEY_CHECKPOINT_MAP)
    }
    return {**config, "configurable": configurable}


class _EvoFilteredGraph(CompiledStateGraph):
    """Filters ``PrivateStateAttr``-marked state fields from checkpoint reads,
    and repairs a thread left mid-step before a run applies new input
    (``astream``, which every langgraph-api run path reaches).

    ``Pregel.copy`` uses ``self.__class__(**attrs)`` so this subclass
    survives the ``graph_obj.copy(update=...)`` call in
    ``langgraph_api.graph.get_graph`` that binds the checkpointer / store
    before yielding to endpoint handlers.

    **Known gap — streaming paths.** The filtering covers only ``get_state``
    / ``get_state_history``; the ``astream`` override leaves the fields in.
    On this compiled graph,
    ``self.output_channels`` correctly excludes ``_quickjs_snapshot_payload``
    (respects ``OmitFromSchema(output=True)``), but
    ``self.stream_channels_asis`` includes it alongside other private
    fields (``jump_to``, ``_summarization_event``) — the two lists are
    built by ``langgraph.graph.state``'s graph builder and only the first
    checks the output schema. So a client streaming with
    ``stream_mode="values"`` or ``stream_mode="events"`` (which fall back
    to ``stream_channels_asis`` when ``output_keys`` is ``None``) can pull
    the anchor blob in per-run event data. Empirically the WebUI's
    ``stream_mode=["updates"]`` path is clean, so this is transient per-run
    rather than the persistent per-getState download this PR targets.
    Filter here first; extend into the stream layer if a client relying on
    ``values`` / ``events`` reports it.
    """

    async def aget_state(self, config, *, subgraphs=False):
        return _strip_private(await super().aget_state(config, subgraphs=subgraphs))

    def get_state(self, config, *, subgraphs=False):
        return _strip_private(super().get_state(config, subgraphs=subgraphs))

    async def aget_state_history(self, config, **kw):
        async for snap in super().aget_state_history(config, **kw):
            yield _strip_private(snap)

    def get_state_history(self, config, **kw):
        for snap in super().get_state_history(config, **kw):
            yield _strip_private(snap)

    async def astream(self, input, config=None, **kw):
        # ``ensure_config`` adds a parent run's config, which marks a nested run.
        ensured = ensure_config(config)
        close = _queued_close(input, ensured)
        if close is not None:
            await _close_pause(self, *close)
            return
        if await _repair_before_run(self, input, ensured):
            # Left on the pre-repair checkpoint, the run would undo the repair.
            config = _without_checkpoint(
                {**(config or {}), "configurable": ensured["configurable"]}
            )
        for_gateway = GATEWAY_STREAM_KEY in ensured["configurable"]
        if for_gateway:
            # langgraph-api drops this mode from what it asks the graph for.
            kw["stream_mode"] = [*kw["stream_mode"], "tools"]
        async with aclosing(super().astream(input, config, **kw)) as stream:
            async for chunk in stream:
                match chunk:
                    # langgraph-api < 0.19 reads a chat's status from the last
                    # checkpoint, even a finished sub-agent's, so a waiting chat
                    # would read idle.
                    case ((_, *_), "debug", {"type": "checkpoint"}):
                        continue
                    # The server keeps all that a run streams. A step's input is
                    # the whole conversation, and each piece of a message comes
                    # with all of the run's metadata.
                    case (namespace, "tasks", {"input": _} as task) if for_gateway:
                        chunk = (namespace, "tasks", {**task, "input": None})
                    case (namespace, "messages", (message, metadata)) if for_gateway:
                        metadata = {"lc_source": metadata.get("lc_source")}
                        chunk = (namespace, "messages", (message, metadata))
                yield chunk


# The main agent works in the access's project and run folder: a run on a
# thread bound to another one is refused (see ``folder_check``).
EvoScientist_agent = served_graph(AGENT_NAME)


__all__ = ["EvoScientist_agent"]
