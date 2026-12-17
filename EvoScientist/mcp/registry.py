"""MCP server registry — marketplace index from EvoSkills.

Provides MCP server definitions used by:
- ``/install-mcp`` (interactive browser and direct install)
- ``EvoSci onboard`` (initial setup wizard, filters by ``onboarding`` tag)
- ``EvoSci mcp install`` (CLI command)

Server definitions live in ``EvoSkills/mcp/`` as individual YAML files.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .. import uv_tool
from ..git_cli import clone_repo as _clone_repo

logger = logging.getLogger(__name__)

# Sentinel for function-local caches that legitimately store ``None``.
_UNSET = object()


# =============================================================================
# Data model
# =============================================================================


@dataclass
class MCPServerEntry:
    """Unified representation of an MCP server."""

    name: str
    label: str = ""
    description: str = ""
    tags: list[str] = field(default_factory=list)
    # Connection
    transport: str = "stdio"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    url: str | None = None
    headers: dict[str, str] | None = None
    # Environment & dependencies
    env: dict[str, str] | None = None
    env_key: str | None = None
    env_hint: str = ""
    env_optional: bool = False
    pip_package: str | None = None

    def __post_init__(self) -> None:
        if not self.label:
            self.label = self.name


# =============================================================================
# Pip / dependency helpers
# =============================================================================


def _bare_package_name(package: str) -> str:
    """Extract the bare package name from a PEP 508 requirement string.

    Strips extras (``[...]``), version specifiers (``>=``, ``==``, etc.),
    and environment markers (``; ...``).
    """
    return re.split(r"[\[><=!~;]", package, maxsplit=1)[0].strip()


def pip_install_hint() -> str:
    """Human-readable install command for error messages.

    In EvoScientist's uv tool environment it installs into that environment
    with ``uv pip``: a hand-written ``uv tool install --with`` would have to
    repeat the version, extras and constraints the receipt records, or it
    drops them.
    """
    uv = uv_tool.find_uv()
    if uv_tool.tool_env() is not None and uv:
        # PowerShell runs a quoted path only after the call operator.
        call = "& " if sys.platform == "win32" else ""
        return f'{call}"{uv}" pip install --python "{sys.executable}"'
    if shutil.which("uv"):
        return "uv pip install"
    return "pip install"


def _uv_tool_bin_dir() -> Path | None:
    """Return uv's tool bin directory — where ``uv tool install`` places
    symlinks (typically ``~/.local/bin``). ``None`` when uv isn't
    available or the query fails.

    Cached for the lifetime of the process.
    """
    cached = getattr(_uv_tool_bin_dir, "_cached", _UNSET)
    if cached is not _UNSET:
        return cached  # type: ignore[return-value]
    result: Path | None = None
    uv = uv_tool.find_uv()
    if uv:
        try:
            proc = subprocess.run(
                [uv, "tool", "dir", "--bin"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            if proc.returncode == 0:
                path = proc.stdout.strip()
                if path:
                    result = Path(path)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    _uv_tool_bin_dir._cached = result  # type: ignore[attr-defined]
    return result


def _uv_tool_bin(command: str) -> Path | None:
    """Return the executable path for *command* in ``uv tool dir --bin``
    if it exists, else ``None``."""
    tool_bin = _uv_tool_bin_dir()
    if tool_bin is None:
        return None
    cand = tool_bin / command
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    if os.name == "nt":
        cand_exe = cand.with_suffix(".exe")
        if cand_exe.is_file():
            return cand_exe
    return None


def _uv_env(uv: str) -> dict[str, str]:
    """The environment to run *uv* in, with the configured mirror, as for
    ``EvoSci update``."""
    from ..config import load_config

    return uv_tool.uv_environment(uv, load_config().mirror)


def _uv_tool_reinstall_cmd(
    uv: str, receipt: uv_tool.Receipt, package: str, constraints: Path | None
) -> list[str]:
    """The ``uv tool install`` that adds *package* and keeps what the receipt
    records: EvoScientist's version (or the source it came from) and extras,
    the Python, every ``--with`` requirement and, through *constraints*, the
    constraints. A package already in the receipt keeps its recorded spec.
    EvoScientist's own extras (``evoscientist[telegram]``) join its own
    requirement: a second evoscientist entry would make the receipt one that
    ``EvoSci update`` refuses."""
    from importlib.metadata import version

    from packaging.requirements import Requirement

    own_entry = dict(receipt.own)
    bare = uv_tool.normalize(_bare_package_name(package))
    if bare == uv_tool.PACKAGE:
        added = sorted(set(Requirement(package).extras) - set(receipt.extras))
        if added and "editable" in own_entry:
            raise uv_tool.ReceiptError(
                f"cannot add extras {added} to an editable EvoScientist install"
            )
        own_entry["extras"] = receipt.extras + added
    extras = own_entry.get("extras") or []
    if "editable" in own_entry:
        own = ["--editable", uv_tool.requirement_string(own_entry)]
    elif receipt.source is not None:
        own = [uv_tool.requirement_string(own_entry)]
    else:
        suffix = f"[{','.join(extras)}]" if extras else ""
        own = [f"EvoScientist{suffix}=={version('EvoScientist')}"]
    managed = uv_tool.runs_on_managed_python(uv)
    if managed is None:
        raise RuntimeError("uv cannot tell which kind of Python the environment uses")
    cmd = [uv, "tool", "install", "-q", "--python", uv_tool.python_request(receipt)]
    # Stay on the kind of interpreter the environment has: uv prefers its
    # own Python when one is installed.
    cmd.append("--managed-python" if managed else "--no-managed-python")
    if constraints is not None:
        # By name, run from its folder: uv splits a -c path at spaces
        # (astral-sh/uv#12639).
        cmd += ["-c", constraints.name]
    cmd += receipt.with_args()
    if bare != uv_tool.PACKAGE and all(
        uv_tool.normalize(e["name"]) != bare for e in receipt.others
    ):
        cmd += ["--with", package]
    return cmd + own


def _install_with_uv_tool_env(package: str) -> bool:
    """Install *package* into EvoScientist's uv tool environment via ``--with``.

    Only in a uv tool environment on macOS and Linux; otherwise returns False
    and the caller falls back. The package is recorded in uv's receipt, so
    ``EvoSci update`` keeps it. On Windows the running ``EvoSci`` keeps the
    environment's files open, and a replace that fails halfway leaves it
    broken, so the fallback (``uv pip install``) is used there.
    """
    if sys.platform == "win32":
        return False
    env = uv_tool.tool_env()
    uv = uv_tool.find_uv()
    if env is None or uv is None:
        return False
    constraints: Path | None = None
    # One finally for the temp constraints file, whichever step fails.
    try:
        try:
            receipt = uv_tool.read_receipt(env)
            lines = receipt.constraint_lines()
            if lines:
                fd, name = tempfile.mkstemp(prefix="evosci-constraints-", suffix=".txt")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
                constraints = Path(name)
            cmd = _uv_tool_reinstall_cmd(uv, receipt, package, constraints)
            # It resolves the whole environment again: through the same
            # certificates and mirrors as EvoSci update.
            uv_env = _uv_env(uv)
        except Exception as exc:  # the caller falls back to pip
            logger.info(f"Not adding {package} with uv tool install --with: {exc}")
            return False
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            cwd=constraints.parent if constraints is not None else None,
            env=uv_env,
        )
        if result.returncode == 0:
            import importlib

            importlib.invalidate_caches()
            return True
        logger.info(
            f"uv tool install --with {package} failed (exit {result.returncode}); "
            f"falling back: {result.stderr.strip()}"
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.info(f"uv tool install --with {package} errored ({exc}); falling back")
    finally:
        if constraints is not None:
            constraints.unlink(missing_ok=True)
    return False


def _install_via_pip(package: str) -> bool:
    """Install *package* into the active venv via ``uv pip`` or ``pip``.

    Importable from the current interpreter on success. Not durable under
    ``uv sync`` — the reconcile will remove anything not in the lockfile.
    """
    commands: list[tuple[list[str], dict[str, str] | None]] = []
    # The uv the install scripts recorded first: on Windows a script install
    # has no uv on PATH, and its environment has no pip.
    uv = uv_tool.find_uv()
    if uv:
        commands.append(
            (
                [uv, "pip", "install", "--python", sys.executable, "-q", package],
                _uv_env(uv),
            )
        )
    commands.append(([sys.executable, "-m", "pip", "install", "-q", package], None))
    for cmd, cmd_env in commands:
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, env=cmd_env
            )
            if result.returncode == 0:
                import importlib

                importlib.invalidate_caches()
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return False


def install_library(package: str) -> bool:
    """Install a package that will be imported from the active environment.

    Strategy:

    1. **uv tool env** (macOS and Linux): ``uv tool install`` again with the
       receipt's version, extras, Python, constraints and ``--with``
       packages plus ``--with <pkg>`` — the package lands in evosci's
       isolated env, is importable from it and recorded in the receipt.
    2. **Fallback**: ``uv pip install`` / ``pip install`` into the active
       venv. Not durable under ``uv sync``, but there's no better option
       for libraries outside a uv tool env.

    Does not use standalone ``uv tool install <pkg>`` — that creates an
    isolated env the caller can't import from.
    """
    if _install_with_uv_tool_env(package):
        return True
    return _install_via_pip(package)


class ToolInstallError(Exception):
    """A command-line tool could not be installed in its own environment.
    The message says what failed and what to do."""


# Why a failed MCP server install has no fallback into EvoScientist's
# environment.
_OWN_ENV_NOTE = (
    "It is not installed into EvoScientist's environment instead, where it "
    "could change EvoScientist's dependencies (such as mcp)."
)


def install_cli_tool(package: str, *, verify_command: str) -> None:
    """Install *package*, whose deliverable is the command *verify_command*,
    in an environment of its own with ``uv tool install <pkg>``. The command
    lands in ``uv tool dir --bin``, where :func:`_resolve_command_path` finds
    it.

    Never into EvoScientist's environment: there the package resolves next to
    EvoScientist's pinned dependencies, so it can change them (an MCP server
    that pins ``mcp<2`` downgrades ``mcp``) or settle on an old release of
    itself that declares no such bound and fails at runtime.

    Raises :class:`ToolInstallError` when uv is missing, the install fails
    (with uv's error), or it installs no *verify_command*.
    """
    uv = uv_tool.find_uv()
    if uv is None:
        raise ToolInstallError(
            f"Installing {package} needs uv, which gives it an environment of "
            "its own, and uv was not found. Install uv "
            "(https://docs.astral.sh/uv/getting-started/installation/)."
        )
    try:
        result = subprocess.run(
            [uv, "tool", "install", "-q", package],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            env=_uv_env(uv),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolInstallError(
            f"`uv tool install {package}` did not run: {exc}"
        ) from exc
    if result.returncode != 0:
        raise ToolInstallError(
            f"`uv tool install {package}` failed (exit {result.returncode}):\n"
            f"{result.stderr.strip()}"
        )
    import importlib

    importlib.invalidate_caches()
    # `uv tool install` silently produces no command when the package has
    # no console script. Look in the uv tool bin dir, not PATH, which under
    # `uv run` resolves stale `.venv/bin/` copies first.
    if _uv_tool_bin(verify_command) is None:
        raise ToolInstallError(
            f"`uv tool install {package}` installed no `{verify_command}` "
            f"command in {_uv_tool_bin_dir() or 'uv tool dir --bin'}."
        )


def _resolve_command_path(command: str) -> str:
    """Resolve a command to its full path after pip installation.

    Resolution order:

    1. Absolute path — return as-is.
    2. ``uv tool dir --bin`` — prefer this over any ``.venv/bin/``
       shadow. ``uv run`` puts the project venv first on PATH, so a
       stale venv copy of a package (from an earlier ``uv pip install``
       that's since been superseded by ``uv tool install``) would
       otherwise mask the durable location.
    3. PATH — ``shutil.which``.
    4. Current interpreter's ``bin/`` — handles uv tool envs where a
       newly installed binary isn't on PATH but lives alongside the
       tool's Python executable.

    Returns the full absolute path if found, otherwise the original string.
    """
    if os.path.isabs(command):
        return command
    tool_bin = _uv_tool_bin(command)
    if tool_bin is not None:
        return str(tool_bin)
    found = shutil.which(command)
    if found:
        return found
    candidate = Path(sys.executable).parent / command
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    if os.name == "nt":
        candidate_exe = candidate.with_suffix(".exe")
        if candidate_exe.is_file():
            return str(candidate_exe)
    return command


# =============================================================================
# Marketplace index (YAML files in EvoSkills/mcp/)
# =============================================================================

_MARKETPLACE_CACHE: dict[str, tuple[float, list[MCPServerEntry]]] = {}
_MARKETPLACE_TTL = 600  # 10 minutes


def parse_marketplace_yaml(path: Path) -> MCPServerEntry:
    """Parse a single marketplace YAML file into an MCPServerEntry."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    tags = data.get("tags", [])
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]

    return MCPServerEntry(
        name=data.get("name", path.stem),
        label=data.get("label", data.get("name", path.stem)),
        description=data.get("description", ""),
        tags=tags,
        transport=data.get("transport", "stdio"),
        command=data.get("command"),
        args=data.get("args", []),
        url=data.get("url"),
        headers=data.get("headers"),
        env=data.get("env"),
        env_key=data.get("env_key"),
        env_hint=data.get("env_hint", ""),
        env_optional=data.get("env_optional", False),
        pip_package=data.get("pip_package"),
    )


def _scan_mcp_dir(mcp_root: Path) -> list[MCPServerEntry]:
    """Scan a directory for ``*.yaml`` MCP server definitions."""
    entries: list[MCPServerEntry] = []
    if not mcp_root.is_dir():
        return entries
    for yaml_file in sorted(mcp_root.glob("*.yaml")):
        try:
            entries.append(parse_marketplace_yaml(yaml_file))
        except Exception as exc:
            logger.warning(
                "Failed to parse marketplace MCP %s: %s", yaml_file.name, exc
            )
    return entries


def fetch_marketplace_index(
    repo: str = "EvoScientist/EvoSkills",
    ref: str | None = None,
    path: str = "mcp",
) -> list[MCPServerEntry]:
    """Fetch MCP server definitions from the marketplace.

    Shallow-clones the EvoSkills repo and scans ``{path}/*.yaml``.
    Results are cached for 10 minutes.
    """
    cache_key = f"{repo}:{ref or 'default'}:{path}"
    now = time.monotonic()
    cached = _MARKETPLACE_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _MARKETPLACE_TTL:
        return cached[1]

    entries: list[MCPServerEntry] = []
    with tempfile.TemporaryDirectory(prefix="evoscientist-mcp-browse-") as tmp:
        clone_dir = os.path.join(tmp, "repo")
        _clone_repo(repo, ref, clone_dir)
        mcp_root = Path(clone_dir) / path if path else Path(clone_dir)
        entries = _scan_mcp_dir(mcp_root)

    _MARKETPLACE_CACHE[cache_key] = (now, entries)
    return entries


# =============================================================================
# Installation logic
# =============================================================================


def install_mcp_server(
    entry: MCPServerEntry,
    *,
    print_fn: Callable[[str, str], None] | None = None,
) -> bool:
    """Install a single MCP server to the user config.

    Handles:
    1. ``env_key``: prints hint, warns if env var is not set
    2. ``pip_package``: a server with a ``command`` goes into an environment
       of its own (:func:`install_cli_tool`)
    3. Calls ``add_mcp_server()`` to persist to ``mcp.yaml``

    Args:
        entry: Server definition to install.
        print_fn: Output callback ``(text, style)`` for status messages.

    Returns:
        True on success.
    """
    from .client import add_mcp_server

    if print_fn is None:

        def print_fn(text: str, style: str = "") -> None:
            from ..stream.console import console

            console.print(f"[{style}]{text}[/{style}]" if style else text)

    # Env key hints
    if entry.env_key:
        if entry.env_optional:
            print_fn(f"  {entry.env_hint}", "dim")
        else:
            print_fn(f"  \u26a0 Requires {entry.env_key}", "yellow")
            if entry.env_hint:
                print_fn(f"  {entry.env_hint}", "dim")
            if not os.environ.get(entry.env_key):
                print_fn(
                    f"  Set it before running EvoScientist: export {entry.env_key}=...",
                    "dim",
                )

    # Pip package
    if entry.pip_package:
        print_fn(f"  Installing {entry.pip_package}...", "dim")
        if entry.command:
            try:
                install_cli_tool(entry.pip_package, verify_command=entry.command)
            except ToolInstallError as exc:
                print_fn(f"  Failed: {exc}\n  {_OWN_ENV_NOTE}", "red")
                return False
        elif not install_library(entry.pip_package):
            print_fn(f"  Failed: {pip_install_hint()} {entry.pip_package}", "red")
            return False

    # Add to mcp.yaml
    try:
        if entry.url and entry.transport != "stdio":
            add_mcp_server(
                entry.name,
                entry.transport,
                url=entry.url,
                headers=entry.headers,
            )
        else:
            resolved_cmd = (
                _resolve_command_path(entry.command) if entry.command else entry.command
            )
            add_mcp_server(
                entry.name,
                entry.transport,
                command=resolved_cmd,
                args=entry.args,
                env=entry.env,
            )
        return True
    except Exception as exc:
        print_fn(f"  Failed to add {entry.name}: {exc}", "red")
        return False


def find_server_by_name(
    name: str, servers: list[MCPServerEntry]
) -> MCPServerEntry | None:
    """Case-insensitive name lookup in a server list."""
    name_lower = name.lower()
    return next((s for s in servers if s.name.lower() == name_lower), None)


def get_all_tags(servers: list[MCPServerEntry]) -> set[str]:
    """Collect all unique tags (lowercased) from a server list."""
    return {t.lower() for s in servers for t in s.tags}


def get_installed_names() -> set[str]:
    """Return the set of server names already in the user MCP config."""
    from .client import _load_user_config

    return set(_load_user_config().keys())


def install_mcp_servers(
    entries: list[MCPServerEntry],
    *,
    print_fn: Callable[[str, str], None] | None = None,
) -> int:
    """Install multiple MCP servers, returning the count of successes."""
    count = 0
    for entry in entries:
        if install_mcp_server(entry, print_fn=print_fn):
            if print_fn:
                print_fn(f"Configured: {entry.name}", "green")
            count += 1
        elif print_fn:
            print_fn(f"Failed: {entry.name}", "red")
    return count


def _command_package(command: str) -> str | None:
    """The installed distribution whose console script is *command*."""
    from importlib.metadata import entry_points

    for ep in entry_points(group="console_scripts", name=command):
        if ep.dist is not None:
            return ep.dist.name
    return None


def move_servers_out_of_tool_env(
    report: Callable[[str], None] = lambda _message: None,
) -> list[str]:
    """Give each stdio MCP server that an older EvoScientist installed into
    its own uv tool environment (``uv tool install --with``) an environment of
    its own, and point ``mcp.yaml`` at the new command. *report* gets a line
    before each install. Returns one line per server: moved, or why not and
    how to try again.

    Such a server resolved next to EvoScientist's pinned dependencies and can
    end up on a release that does not run with them (``arxiv-mcp-server``
    0.6.1 on mcp 2). ``EvoSci update`` replays the receipt's ``--with``
    entries, so the package stays in the environment; only ``mcp.yaml``
    stops using it.
    """
    from .client import _load_user_config, edit_mcp_server

    env = uv_tool.tool_env()
    if env is None:
        return []
    try:
        receipt = uv_tool.read_receipt(env)
    except uv_tool.ReceiptError:
        return []
    added = {uv_tool.normalize(e["name"]): e for e in receipt.others}
    lines: list[str] = []
    for name, server in _load_user_config().items():
        if not isinstance(server, dict) or server.get("transport") != "stdio":
            continue
        command = server.get("command")
        if not (
            isinstance(command, str)
            and os.path.isabs(command)
            and uv_tool.is_under_env(command)
        ):
            continue
        path = Path(command)
        # Console scripts are named without the launcher's .exe on Windows.
        script = (
            path.stem
            if sys.platform == "win32" and path.suffix.lower() == ".exe"
            else path.name
        )
        package = _command_package(script)
        entry = added.get(uv_tool.normalize(package)) if package else None
        if entry is None:
            continue
        report(f"Moving MCP server {name!r} to an environment of its own")
        try:
            # The receipt's requirement keeps its extras, version and source.
            install_cli_tool(uv_tool.requirement_string(entry), verify_command=script)
            new_command = _resolve_command_path(script)
            edit_mcp_server(name, command=new_command)
        except (
            ToolInstallError,
            uv_tool.ReceiptError,
            OSError,
            KeyError,
            ValueError,
        ) as exc:
            lines.append(
                f"Could not move the MCP server {name!r} ({package}) out of "
                f"EvoScientist's environment, where it may not work with "
                f"EvoScientist's dependencies: {exc}\n"
                "To try again: EvoSci setup --stage server"
            )
            continue
        lines.append(
            f"Moved the MCP server {name!r} ({package}) to an environment of "
            f"its own: {new_command}"
        )
    return lines
