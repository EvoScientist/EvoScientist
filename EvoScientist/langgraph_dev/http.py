"""Custom HTTP routes mounted alongside the langgraph dev server.

The langgraph-api host supports a top-level ``http`` key in
``langgraph.json`` that names an ASGI app to mount on the same
process as the graph. It hosts the project registry and registration
(``/api/workspaces``), the settings and local-secret routes, the
AutoSkills reconcile, draft review and Run now, and the model registry the
WebUI's ``/model`` picker needs.

Why this lives here and not as a separate sidecar: the WebUI talks to
``EvoSci deploy``'s langgraph endpoint anyway, so one server keeps the
WebUI's fetch logic simple — no extra port to configure.

The app's middleware, :class:`~EvoScientist.langgraph_dev.boundary.BrowserBoundary`,
wraps every route of the server, langgraph-api's included: langgraph-api runs a
custom app's middleware outside its own.

Why Starlette and not FastAPI: ``langgraph_api`` already depends on
Starlette; adding FastAPI would pull in pydantic v1-vs-v2 reconciliation
the deploy doesn't need. The routes here have no input models, just JSON
bodies, so the lower-level surface is sufficient.

Lightweight by design — module-level imports stick to ``config``,
``llm.models`` (registry only; no chat-model construction), and
Starlette itself. Nothing on this surface should pull the agent into
memory.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from typing import TYPE_CHECKING

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from EvoScientist.config import get_effective_config
from EvoScientist.langgraph_dev import (
    server_ccproxy,
    server_home,
    server_record,
    workspace_move,
    workspace_setup,
)
from EvoScientist.langgraph_dev.boundary import (
    BOUNDARY_ENV,
    BrowserBoundary,
    Trust,
    tunnel_host,
)
from EvoScientist.llm.models import list_model_picker_entries
from EvoScientist.local_secret import (
    instance_id,
    load_local_secret,
    require_local_secret,
)
from EvoScientist.memory.autoskills.schedule import AUTOSKILL_SETTINGS

if TYPE_CHECKING:
    from EvoScientist.paths import Workspace

logger = logging.getLogger(__name__)


async def get_models(_request: Request) -> JSONResponse:
    """Return the model registry as ``{entries, default}``.

    ``entries`` preserves the registry order so the WebUI picker can
    rank providers per short name the same way the backend would.
    Mirrors the TUI ``/model`` picker by appending locally-pulled
    Ollama models when ``ollama_base_url`` is configured — same
    ``discover_ollama_models()`` call, same 1.5-s timeout, same
    fail-soft semantics (the probe returns ``[]`` on any error, never
    raises) — and by listing the models a configured ``custom-openai``
    endpoint actually serves (``GET {base_url}/models``). A successful
    listing replaces the static ``custom-openai`` defaults in place; a
    failed or empty probe leaves them. The TUI's "Custom Ollama
    model…" sentinel is intentionally omitted — that's a widget-specific
    input affordance, not part of the registry surface.

    ``default`` reflects the deployment's currently-configured fallback
    (``config.yaml``'s ``model`` / ``provider`` — what ``/model reset``
    would land on). Returned even when the configured pair isn't in
    the registry, so the picker can still label it.

    Uses ``get_effective_config()`` (not ``load_config()``) so env-var
    overrides like ``OLLAMA_BASE_URL`` and ``CUSTOM_OPENAI_BASE_URL``
    from ``_ENV_MAPPINGS`` are honored — matching the deploy's actual
    model-building behavior.
    Offloaded to a thread because ``get_effective_config()`` reads the
    config file, blocking I/O that langgraph-dev's ``blockbuster``
    middleware refuses on the async event loop (would surface as a 500).
    """
    cfg = await asyncio.to_thread(get_effective_config)
    entries = [
        {"name": name, "model_id": model_id, "provider": provider}
        for name, model_id, provider in await list_model_picker_entries(
            getattr(cfg, "ollama_base_url", None),
            include_custom_ollama=False,
            custom_openai_base_url=getattr(cfg, "custom_openai_base_url", None),
            custom_openai_api_key=getattr(cfg, "custom_openai_api_key", None),
        )
    ]
    return JSONResponse(
        {
            "entries": entries,
            "default": {"name": cfg.model, "provider": cfg.provider},
        }
    )


async def get_teams(request: Request) -> JSONResponse:
    """Return installed expert skills as ``{teams: [...]}`` for the WebUI gallery.

    A "team" in the WebUI vocabulary is an installed expert skill — a skill
    directory carrying a sibling ``EXPERT.md``. The response is a curated,
    gallery-safe projection.

    Backend implementation details (system prompt, tool list, source tier,
    filesystem path, tags) are intentionally NOT projected. The gallery only needs
    identity + descriptor fields to render the card; anything richer
    belongs in a dedicated info endpoint.

    Sourced from ``list_expert_skills(include_system=True)`` so
    first-party experts shipped as builtin skills surface alongside
    workspace/global installs.

    Offloaded to a thread because the skill loader does synchronous
    filesystem walking + yaml parsing, which langgraph-dev's
    ``blockbuster`` middleware refuses on the async event loop.

    Response shape (each entry): ``{name, description}`` — the WebUI gallery
    consumes these.

    The ``workspace_dir`` query parameter names the project whose installs
    count: ``400`` without it or when it is not a readable absolute path,
    ``404`` when that project is not served.
    """
    from EvoScientist.langgraph_dev.folder_check import read_workspace_or_none
    from EvoScientist.tools.skills_manager import list_expert_skills

    requested = request.query_params.get("workspace_dir")
    if requested is None:
        return JSONResponse({"error": "workspace_dir_required"}, status_code=400)
    workspace = await asyncio.to_thread(read_workspace_or_none, requested)
    if workspace is None:
        return JSONResponse({"error": "invalid_path"}, status_code=400)
    if not await asyncio.to_thread(_served, workspace):
        return JSONResponse({"error": "not_served"}, status_code=404)

    experts = await asyncio.to_thread(list_expert_skills, True, workspace=workspace)
    teams = [{"name": info.name, "description": info.description} for info in experts]
    return JSONResponse({"teams": teams})


async def get_bg_process_status(request: Request) -> JSONResponse:
    """Return a background process's live status for the client-side reader.

    Background processes launched by ``run_in_background`` live in THIS server
    process's registry (the served main graph runs here), so their exit is only
    observable here. The CLI's ``bg_processes`` state reader polls this route to
    detect completion across the process boundary, mirroring how the async-task
    reader polls run status. ``process_id`` is a query param; ``status`` is one of
    ``running`` / ``success`` / ``error`` / ``interrupted`` / ``unknown`` (untracked id).

    Offloaded to a thread: reading the registry takes a ``threading.Lock`` and does
    a ``Popen.poll()`` syscall, which langgraph-dev's ``blockbuster`` middleware
    refuses on the async event loop.
    """
    from EvoScientist import background

    process_id = request.query_params.get("process_id", "")
    status = await asyncio.to_thread(background.poll_status, process_id)
    return JSONResponse({"status": status})


async def get_bg_processes_running(_request: Request) -> JSONResponse:
    """Return every background process still running in THIS server, across all
    threads, as ``{"running": [{"process_id", "name"}, ...]}``.

    A caller about to restart or stop the backend polls this first: a
    restart / stop tree-kills all bg children, so the caller waits for or
    confirms stopping them and names each. Scoped to all threads (not one origin thread)
    because the restart affects every bg job in the backend. Offloaded to a
    thread for the same reason as :func:`get_bg_process_status` (registry lock +
    ``Popen.poll()`` syscall, which blockbuster refuses on the event loop).
    """
    from EvoScientist import background

    records = await asyncio.to_thread(background.running_records)
    running = [{"process_id": r["process_id"], "name": r["name"]} for r in records]
    return JSONResponse({"running": running})


async def get_bg_process_check(request: Request) -> JSONResponse:
    """Return the status text and state mirror for a process owned by this server.

    The local graph's check_process tool uses the mirror to persist terminal
    state, so resuming the thread does not repeatedly announce the same exit.
    The local secret is required because the response includes commands and logs.
    Registry access and log-tail reads run outside the async event loop.
    """
    if (denied := require_local_secret(request)) is not None:
        return denied

    from EvoScientist import background

    process_id = request.query_params.get("process_id", "")
    thread_id = request.query_params.get("thread_id") or None

    text, record = await asyncio.to_thread(
        background.check, process_id, thread_id=thread_id
    )
    return JSONResponse({"text": text, "record": record})


async def post_policy(request: Request) -> JSONResponse:
    """Resolve HITL decisions for action requests, for non-Python clients.

    The one source of truth is ``channels.interaction.resolve_config_decisions``
    (the same chokepoint Python clients call in-process), evaluated against THIS
    server's own config — the caller never mirrors auto_approve / dangerous_mode
    / allow_list, which is exactly the part that drifted in client-side ports.

    Pure policy — no agent, no graph, no side effects.

    Body: ``{"action_requests": list[dict]}`` (the same action request objects
    the interrupt delivers). Response: ``{"decisions": list[dict] | null}`` —
    a full per-request decisions list when config clears every request, or
    ``null`` when a human decision is needed (the client then prompts and
    hands its own decisions to the resume payload). The decisions shape is
    what ``build_hitl_resume`` consumes, so the non-null response can be
    forwarded verbatim.
    """
    from EvoScientist.channels.interaction import resolve_config_decisions

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)
    action_requests = None
    if isinstance(body, dict):
        candidate = body.get("action_requests")
        if isinstance(candidate, list) and all(isinstance(r, dict) for r in candidate):
            action_requests = candidate
    if action_requests is None:
        return JSONResponse(
            {"error": "'action_requests' (list of objects) is required"},
            status_code=400,
        )
    # resolve_config_decisions reads config from disk (load_config), which
    # blockbuster refuses on the dev-server event loop - offload like every
    # other blocking read this file serves.
    decisions = await asyncio.to_thread(resolve_config_decisions, action_requests)
    return JSONResponse({"decisions": decisions})


def _served(workspace: Workspace) -> bool:
    from EvoScientist.langgraph_dev.folder_check import is_served
    from EvoScientist.langgraph_dev.registry import REGISTRY

    return is_served(workspace, REGISTRY)


def _registered_projects() -> list[dict[str, object]]:
    from pathlib import Path

    from EvoScientist.langgraph_dev.assistants import folder_name
    from EvoScientist.langgraph_dev.registry import REGISTRY

    return [
        {
            "workspace_dir": key,
            "name": folder_name(key),
            "missing": not Path(key).is_dir(),
        }
        for key in REGISTRY.registered()
    ]


async def list_workspaces(_request: Request) -> JSONResponse:
    """Return the registered projects as ``{"workspaces": [{workspace_dir,
    name, missing}]}``; ``name`` is the folder's label, which ends the names
    of its workspace assistants (``<graph> · <name>``), and two projects can
    share it (``workspace_dir`` tells them apart); ``missing`` marks a project
    whose folder no longer exists."""
    projects = await asyncio.to_thread(_registered_projects)
    return JSONResponse({"workspaces": projects})


async def register_workspace(request: Request) -> JSONResponse:
    """Register the project in the body's ``workspace_dir`` and set it up.

    Answers once its setup is done (see
    :func:`~EvoScientist.langgraph_dev.workspace_setup.register_workspace`),
    with ``{"workspace_dir": <key>, "host": <bind address>, "tunnel":
    <bool>}`` (whether it has a public tunnel): the client warns when the
    server, which serves every project, can be reached from other machines.
    ``sandbox`` is the sandbox the project's sessions get in this server
    (:func:`~EvoScientist.sandbox.message.answer`), left out when it cannot
    be read. A folder that does not exist is
    refused, and never created; a setup that fails answers ``500`` (a project
    that was not registered stays unregistered). Needs the local secret.
    """
    from EvoScientist.langgraph_dev.folder_check import read_workspace_or_none
    from EvoScientist.paths import SessionDirs

    if (denied := require_local_secret(request)) is not None:
        return denied
    try:
        body = await request.json()
    except ValueError:
        body = None
    value = body.get("workspace_dir") if isinstance(body, dict) else None
    workspace = await asyncio.to_thread(read_workspace_or_none, value)
    if workspace is None:
        return JSONResponse({"error": "invalid_path"}, status_code=400)
    # How the server can be reached from other machines, read before the
    # setup so nothing fails once the project is registered: the bind address
    # the manager resolved into its configuration, and the tunnel its
    # boundary lets requests through.
    cfg = await asyncio.to_thread(get_effective_config)
    exposure = {"host": cfg.langgraph_dev_host, "tunnel": tunnel_host() is not None}
    # Before the setup, whose chat graph build then reads the same cached
    # state, with the config the graphs were built with (a dangerous_mode set
    # since then applies after a restart).
    from EvoScientist.EvoScientist import _ensure_config

    graphs_cfg = await asyncio.to_thread(_ensure_config)
    sandbox = await asyncio.to_thread(
        _sandbox_answer, workspace, graphs_cfg.dangerous_mode
    )
    try:
        async with workspace_setup.registration_lock():
            if (refused := await _moving_away(workspace)) is not None:
                return refused
            await workspace_setup.register_workspace(SessionDirs(workspace))
    except workspace_setup.FolderMissingError:
        return JSONResponse({"error": "folder_missing"}, status_code=400)
    except Exception as exc:
        logger.exception("Could not set %s up.", workspace.key)
        return JSONResponse(
            {"error": "setup_failed", "detail": str(exc)}, status_code=500
        )
    answer = {"workspace_dir": workspace.key} | exposure
    if sandbox is not None:
        answer["sandbox"] = sandbox
    return JSONResponse(answer)


def _sandbox_answer(workspace: Workspace, dangerous: bool) -> dict | None:
    """The sandbox of *workspace*'s sessions in this server, for the client
    to show; None, which leaves it out, when its folder is missing or the
    state cannot be read."""
    from EvoScientist.backends import session_sandbox_state
    from EvoScientist.paths import SessionDirs
    from EvoScientist.sandbox import message

    if not workspace.root.is_dir():
        return None
    try:
        state = session_sandbox_state(SessionDirs(workspace), dangerous=dangerous)
        return message.answer(state)
    except Exception:
        logger.warning(
            "Could not read the sandbox of %s.", workspace.key, exc_info=True
        )
        return None


async def _moving_away(workspace: Workspace) -> JSONResponse | None:
    """``409 move_pending`` for the folder a move not done yet leaves."""
    from EvoScientist.langgraph_dev.registry import REGISTRY

    pending = await asyncio.to_thread(REGISTRY.pending_move)
    if pending is None or not workspace_move.same_key(pending[0], workspace.key):
        return None
    return JSONResponse(
        {
            "error": "move_pending",
            "detail": f"{pending[0]} is being moved to {pending[1]}; finish the "
            "move first.",
        },
        status_code=409,
    )


async def move_workspace(request: Request) -> JSONResponse:
    """Move the registered project ``old`` to the folder ``new`` (the body's
    fields), or finish its move when one was cut short: its threads,
    scheduled tasks, assistants, memory and AutoSkills proposals follow it
    (see :mod:`~EvoScientist.langgraph_dev.workspace_move`). Answers once it
    is done with ``{"workspace_dir", "threads", "tasks", "memory",
    "proposals", "warnings", "resumed", "moved"}`` (``resumed``: it
    finished, or repeated, a move asked before; ``moved`` False: it moved
    nothing, as the old folder is a project again). A move that cannot be made answers
    ``409`` with ``error`` naming why and ``detail``; a folder that cannot be
    read ``400 invalid_path``; a failure ``500 move_failed`` with ``detail``
    and, when it could be read, ``pending`` (whether the move waits to be
    finished). Needs the local secret.
    """
    from EvoScientist.langgraph_dev.folder_check import read_workspace_or_none

    if (denied := require_local_secret(request)) is not None:
        return denied
    try:
        body = await request.json()
    except ValueError:
        body = None
    fields = body if isinstance(body, dict) else {}
    old = await asyncio.to_thread(read_workspace_or_none, fields.get("old"))
    new = await asyncio.to_thread(read_workspace_or_none, fields.get("new"))
    if old is None or new is None:
        return JSONResponse({"error": "invalid_path"}, status_code=400)
    try:
        async with workspace_setup.registration_lock():
            report = await workspace_move.move_project(old, new)
    except workspace_move.MoveRefusedError as exc:
        return JSONResponse({"error": exc.code, "detail": str(exc)}, status_code=409)
    except Exception as exc:
        from EvoScientist.langgraph_dev.registry import REGISTRY

        logger.exception("Could not move %s to %s.", old.key, new.key)
        failed: dict[str, object] = {"error": "move_failed", "detail": str(exc)}
        # Whether a move waits to be finished; unknown when the registry
        # cannot be read either, and the client says it may.
        with contextlib.suppress(Exception):
            pending = await asyncio.to_thread(REGISTRY.pending_move)
            failed["pending"] = pending is not None
        return JSONResponse(failed, status_code=500)
    return JSONResponse(
        {
            "workspace_dir": report.workspace_dir,
            "threads": report.threads,
            "tasks": report.tasks,
            "memory": report.memory,
            "proposals": report.proposals,
            "warnings": report.warnings,
            "resumed": report.resumed,
            "moved": report.moved,
        }
    )


async def ensure_ccproxy(request: Request) -> JSONResponse:
    """Start the server's ccproxy for a session that found nothing answering
    on ``ccproxy_port``: ``{"serving": <bool>, "detail": <why not, or
    null>}``. Needs the local secret."""
    if (denied := require_local_secret(request)) is not None:
        return denied
    detail = await asyncio.to_thread(server_ccproxy.ensure_for_session)
    return JSONResponse({"serving": detail is None, "detail": detail})


async def reconcile_autoskills(request: Request) -> JSONResponse:
    """Reconcile every served project's AutoSkills cron with the server's
    configuration, after a client changed it: ``{"projects": <count>,
    "failed": [<reason>, ...]}``. Needs the local secret."""
    if (denied := require_local_secret(request)) is not None:
        return denied
    try:
        async with workspace_setup.registration_lock():
            count, failed = await workspace_setup.reconcile_autoskills_everywhere()
    except Exception as exc:
        logger.exception("Could not reconcile AutoSkills.")
        return JSONResponse(
            {"error": "reconcile_failed", "detail": str(exc)}, status_code=500
        )
    return JSONResponse({"projects": count, "failed": failed})


async def list_autoskill_proposals(request: Request) -> Response:
    """Every served project's AutoSkills drafts, with their files and a pending
    draft's texts (:func:`~EvoScientist.langgraph_dev.autoskills_api.list_drafts`)."""
    from EvoScientist.langgraph_dev import autoskills_api

    status, body = await asyncio.to_thread(
        autoskills_api.list_drafts_body, request.query_params.get("status") or None
    )
    return Response(body, status_code=status, media_type="application/json")


async def get_autoskill_proposal_file(request: Request) -> Response:
    """One file of a draft as text; ``installed=1`` reads the installed copy
    the approval would start from, for an update's diff."""
    from EvoScientist.langgraph_dev import autoskills_api

    status, body = await asyncio.to_thread(
        autoskills_api.read_draft_file,
        request.path_params["proposal_id"],
        request.query_params.get("path", ""),
        installed=request.query_params.get("installed") == "1",
    )
    if isinstance(body, str):
        return Response(body, media_type="text/plain; charset=utf-8")
    return JSONResponse(body, status_code=status)


async def _json_object(request: Request) -> dict | None:
    """The request's JSON object (an empty body counts as one), or None."""
    raw = await request.body()
    try:
        body = json.loads(raw) if raw.strip() else {}
    except (ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) else None


async def _decide_on_proposal(request: Request, action: str) -> JSONResponse:
    """Approve, reject or revert one AutoSkills draft; needs the local secret.

    See :func:`~EvoScientist.langgraph_dev.autoskills_api.decide`.
    """
    from EvoScientist.langgraph_dev import autoskills_api

    if (denied := require_local_secret(request)) is not None:
        return denied
    body = await _json_object(request)
    if body is None:
        return JSONResponse({"error": "invalid_body"}, status_code=400)
    status, payload = await asyncio.to_thread(
        autoskills_api.decide,
        request.path_params["proposal_id"],
        action,
        scope=body.get("scope"),
        expected_updated_at=body.get("expected_updated_at"),
        expected_content_digest=body.get("expected_content_digest"),
    )
    return JSONResponse(payload, status_code=status)


async def approve_autoskill_proposal(request: Request) -> JSONResponse:
    return await _decide_on_proposal(request, "approve")


async def reject_autoskill_proposal(request: Request) -> JSONResponse:
    return await _decide_on_proposal(request, "reject")


async def revert_autoskill_proposal(request: Request) -> JSONResponse:
    return await _decide_on_proposal(request, "revert")


async def post_autoskills_run(request: Request) -> JSONResponse:
    """Run AutoSkills now for the project in the body's ``workspace_dir``;
    needs the local secret. See
    :func:`~EvoScientist.langgraph_dev.autoskills_api.run_now`."""
    from EvoScientist.langgraph_dev import autoskills_api

    if (denied := require_local_secret(request)) is not None:
        return denied
    body = await _json_object(request)
    if body is None:
        return JSONResponse({"error": "invalid_body"}, status_code=400)
    status, payload = await autoskills_api.run_now(body.get("workspace_dir"))
    return JSONResponse(payload, status_code=status)


async def _unregister(workspace: Workspace) -> JSONResponse:
    from EvoScientist.langgraph_dev import server_crons, server_runs
    from EvoScientist.langgraph_dev.registry import REGISTRY

    if not await asyncio.to_thread(REGISTRY.is_registered, workspace.key):
        return JSONResponse({"error": "not_registered"}, status_code=404)
    crons = await server_crons.project_crons(workspace)
    if enabled := server_crons.enabled_user_crons(crons):
        return JSONResponse(
            {
                "error": "enabled_user_crons",
                "cron_ids": [str(cron["cron_id"]) for cron in enabled],
            },
            status_code=409,
        )
    was_set_up = workspace.key in workspace_setup.SET_UP
    try:
        await server_crons.delete_crons(
            [cron["cron_id"] for cron in server_crons.system_crons(crons)]
        )
        await workspace_setup.unregister_workspace(workspace)
        await server_runs.cancel_project_runs(workspace)
    except BaseException:
        await workspace_setup.restore_registration(workspace, was_set_up=was_set_up)
        raise
    return JSONResponse({"workspace_dir": workspace.key})


async def unregister_workspace(request: Request) -> JSONResponse:
    """Unregister the project in the workspace_dir query parameter.

    Pending and running runs on its assistants and bound legacy threads are
    interrupted (the stop is requested before the response, but a worker may
    still be finishing). Its folder, threads, assistants and user crons all stay;
    its AutoSkills and proactive crons are deleted (their reconciles recreate
    them). A run may already be partly interrupted if deletion or cancellation
    fails; in that case registration is restored and the request answers 500.
    A disconnected client does not stop the server from completing this
    request. Refused (409) while it has an enabled user cron, also when its
    folder is missing: a client disables or deletes those first. Waits for a
    registration in progress. Needs the local secret.
    """
    from EvoScientist.langgraph_dev.folder_check import read_workspace_or_none

    if (denied := require_local_secret(request)) is not None:
        return denied
    workspace = await asyncio.to_thread(
        read_workspace_or_none, request.query_params.get("workspace_dir")
    )
    if workspace is None:
        return JSONResponse({"error": "invalid_path"}, status_code=400)
    try:
        async with workspace_setup.registration_lock():
            return await _unregister(workspace)
    except Exception as exc:
        logger.exception("Could not unregister %s.", workspace.key)
        return JSONResponse(
            {"error": "unregister_failed", "detail": str(exc)}, status_code=500
        )


async def get_settings(_request: Request) -> JSONResponse:
    """Return the configuration for the WebUI's wizard and settings page.

    Secret values are never in the body (each reads as ``{"set", "hint"?}``),
    so no local secret is needed. The body is built by
    :func:`~EvoScientist.langgraph_dev.settings_api.read_settings`.
    """
    from EvoScientist.langgraph_dev import settings_api

    return JSONResponse(await asyncio.to_thread(settings_api.read_settings))


async def patch_settings(request: Request) -> JSONResponse:
    """Update one or more settings; needs the local secret.

    Validates every field first and writes nothing if one fails. See
    :func:`~EvoScientist.langgraph_dev.settings_api.patch_settings`.
    """
    from EvoScientist.langgraph_dev import settings_api

    if (denied := require_local_secret(request)) is not None:
        return denied
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"errors": {"body": "invalid JSON"}}, status_code=400)
    status, payload = await asyncio.to_thread(settings_api.patch_settings, body)
    if status == 200 and isinstance(body, dict) and AUTOSKILL_SETTINGS & set(body):
        # Every project's AutoSkills cron follows the server's settings, in
        # the background: the save does not wait for a registration in
        # progress.
        _reconcile_in_background()
    return JSONResponse(payload, status_code=status)


# Settings-triggered reconciles, kept until done so they are not
# garbage-collected.
_reconciles: set[asyncio.Task] = set()


def _reconcile_in_background() -> None:
    async def reconcile() -> None:
        try:
            async with workspace_setup.registration_lock():
                await workspace_setup.reconcile_autoskills_everywhere()
        except Exception:
            # The settings are saved; each project's next setup reconciles it.
            logger.exception("Could not reconcile AutoSkills after a settings change.")

    task = asyncio.create_task(reconcile())
    _reconciles.add(task)
    task.add_done_callback(_reconciles.discard)


async def post_settings_test_key(request: Request) -> JSONResponse:
    """Check a key (and a base URL) without saving it; needs the local secret,
    since a ``base_url`` makes the server call an address from the request."""
    from EvoScientist.langgraph_dev import settings_api

    if (denied := require_local_secret(request)) is not None:
        return denied
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"errors": {"body": "invalid JSON"}}, status_code=400)
    status, payload = await asyncio.to_thread(settings_api.check_key_request, body)
    return JSONResponse(payload, status_code=status)


async def get_instance(_request: Request) -> JSONResponse:
    """The public name of this server's local secret
    (:func:`~EvoScientist.local_secret.instance_id`), so a client can tell a
    different server on the port before sending its secret. Public, it does
    not prove the server holds the secret."""
    return JSONResponse({"instance": instance_id()})


async def verify_local_secret(request: Request) -> Response:
    """``204`` when the request carries the local secret, ``403`` otherwise, so
    a client can check the value it read."""
    if (denied := require_local_secret(request)) is not None:
        return denied
    return Response(status_code=204)


async def put_thread_mcp(request: Request) -> JSONResponse:
    """Connect an editor session's MCP servers for the thread in the path.

    The body is ``{"servers": [<mcp.yaml-style entries with a name>], "cwd":
    <folder for stdio servers>}``. Answers once each server connected or
    failed, with ``{"servers": {name: status}}``. Held in memory only
    (``mcp.session_sets``). Needs the local secret.
    """
    from EvoScientist.mcp import session_sets

    if (denied := require_local_secret(request)) is not None:
        return denied
    try:
        body = await request.json()
    except ValueError:
        body = None
    servers = body.get("servers") if isinstance(body, dict) else None
    if not isinstance(servers, list) or not all(
        isinstance(s, dict) and isinstance(s.get("name"), str) for s in servers
    ):
        return JSONResponse({"error": "invalid_servers"}, status_code=400)
    cwd = body.get("cwd") if isinstance(body.get("cwd"), str) else None
    statuses = await session_sets.attach(request.path_params["thread_id"], servers, cwd)
    return JSONResponse({"servers": statuses})


async def delete_thread_mcp(request: Request) -> JSONResponse:
    """Close the thread's editor MCP servers now. Needs the local secret."""
    from EvoScientist.mcp import session_sets

    if (denied := require_local_secret(request)) is not None:
        return denied
    await session_sets.detach(request.path_params["thread_id"])
    return JSONResponse({"closed": True})


async def renew_thread_mcp(request: Request) -> JSONResponse:
    """Keep the thread's editor MCP servers for another lease.

    Answers like the ``PUT``, with each server's status now. ``404`` when the
    thread has none: the server restarted, or the lease was over. Needs the
    local secret.
    """
    from EvoScientist.mcp import session_sets

    if (denied := require_local_secret(request)) is not None:
        return denied
    statuses = session_sets.renew(request.path_params["thread_id"])
    if statuses is None:
        return JSONResponse({"error": "no_mcp_servers"}, status_code=404)
    return JSONResponse({"servers": statuses})


@contextlib.asynccontextmanager
async def _lifespan(_app: Starlette):
    # langgraph-api runs this inside its own lifespan, after it loaded the
    # graphs and started its cron scheduler and run workers, and before it
    # serves requests; the file I/O goes to a thread because blockbuster
    # refuses it on the event loop.
    # First: runs that start meanwhile wait for it, and the server marks
    # itself serving only once ccproxy serves.
    await asyncio.to_thread(server_ccproxy.start_serving)
    await asyncio.to_thread(load_local_secret)
    # Before the setups: a move cut short re-points the threads and tasks
    # they set up.
    async with workspace_setup.registration_lock():
        await workspace_move.resume_pending_move()
    await workspace_setup.set_up_at_start()
    async with workspace_setup.registration_lock():
        await workspace_move.move_again_where_lost()
    await asyncio.to_thread(server_record.mark_serving)
    try:
        yield
    finally:
        from EvoScientist.EvoScientist import close_mcp_tools
        from EvoScientist.mcp import session_sets

        # Not waited for: langgraph-api ends and saves the runs only after this.
        close_mcp_tools()
        await session_sets.close_all()
        if server_ccproxy.needed():
            await asyncio.to_thread(server_ccproxy.request_stop)


def _build_app() -> Starlette:
    """The custom app, then the boundary's variables removed from the environment.

    Both are read by then (langgraph-api imports its config before this app,
    and the guard keeps its ``Trust``); the agent's commands, such as a
    ``langgraph dev`` of the user's own project, must not inherit them.
    """
    app = Starlette(
        lifespan=_lifespan,
        # Read when langgraph-api imports this app: LANGGRAPH_API_URL is set by
        # then, and a workspace ``.env`` merged later cannot change it.
        middleware=[Middleware(BrowserBoundary, trust=Trust.from_env())],
        routes=[
            Route("/api/models", get_models, methods=["GET"]),
            Route("/api/teams", get_teams, methods=["GET"]),
            Route("/api/bg_process_status", get_bg_process_status, methods=["GET"]),
            Route("/api/bg_process_check", get_bg_process_check, methods=["GET"]),
            Route(
                "/api/bg_processes/running", get_bg_processes_running, methods=["GET"]
            ),
            Route("/api/policy", post_policy, methods=["POST"]),
            Route("/api/workspaces", list_workspaces, methods=["GET"]),
            Route("/api/workspaces", register_workspace, methods=["POST"]),
            Route("/api/workspaces", unregister_workspace, methods=["DELETE"]),
            Route("/api/workspaces/move", move_workspace, methods=["POST"]),
            Route("/api/autoskills/reconcile", reconcile_autoskills, methods=["POST"]),
            Route("/api/autoskills/run", post_autoskills_run, methods=["POST"]),
            Route(
                "/api/autoskills/proposals", list_autoskill_proposals, methods=["GET"]
            ),
            Route(
                "/api/autoskills/proposals/{proposal_id}/file",
                get_autoskill_proposal_file,
                methods=["GET"],
            ),
            Route(
                "/api/autoskills/proposals/{proposal_id}/approve",
                approve_autoskill_proposal,
                methods=["POST"],
            ),
            Route(
                "/api/autoskills/proposals/{proposal_id}/reject",
                reject_autoskill_proposal,
                methods=["POST"],
            ),
            Route(
                "/api/autoskills/proposals/{proposal_id}/revert",
                revert_autoskill_proposal,
                methods=["POST"],
            ),
            Route("/api/ccproxy/ensure", ensure_ccproxy, methods=["POST"]),
            Route("/api/instance", get_instance, methods=["GET"]),
            Route("/api/local-secret/verify", verify_local_secret, methods=["GET"]),
            Route("/api/settings", get_settings, methods=["GET"]),
            Route("/api/threads/{thread_id}/mcp", put_thread_mcp, methods=["PUT"]),
            Route(
                "/api/threads/{thread_id}/mcp", delete_thread_mcp, methods=["DELETE"]
            ),
            Route(
                "/api/threads/{thread_id}/mcp/renew", renew_thread_mcp, methods=["POST"]
            ),
            Route("/api/settings", patch_settings, methods=["PATCH"]),
            Route("/api/settings/test-key", post_settings_test_key, methods=["POST"]),
        ],
    )
    os.environ.pop("CORS_CONFIG", None)
    os.environ.pop(BOUNDARY_ENV, None)
    return app


# langgraph-api imports this app before its runtime loads the store, so the
# server (the process working in the server home) takes its data folder's lock,
# records itself for its clients, ends a ccproxy its predecessor left and backs
# the store up first (quickly: langgraph-api times this import); anything else
# importing this module does not.
if server_home.serves_from_home():
    server_home.hold_server_lock()
    server_ccproxy.start(server_record.write_record())
    server_home.back_up_store()
app = _build_app()
