"""The macOS launcher: commands run under Seatbelt (``sandbox-exec``).

Only writes and signals are confined; reads, the network and the GPU stay as
they are outside. ``sandbox-exec`` execs the shell in place, and when it cannot
apply the profile it says why and runs nothing. So a command never runs without
the sandbox, and there is no start to confirm.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

from .launcher import Wrapped, make_missing_folders
from .scope import (
    EVO_ROLES,
    LISTED_ROLES,
    Entry,
    Role,
    WriteScope,
    is_kept,
    way,
)
from .state import Code, Note, Reason

# By its full path: a command could put another one on PATH.
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_PROBE_TIMEOUT = 10.0
# sandbox-exec's exit code when macOS refuses to apply a profile.
_CANNOT_APPLY = 71
# A command may remove these and make them again (a clone, a new venv). They are
# looked up once per session, so a link in their place opens nothing.
_MAY_BE_REMADE = (Role.GIT, Role.AGENT_ENV)

# The last rule that matches decides. PyTorch's OpenMP library registers itself
# in a file in /tmp and warns on every run when it cannot. ps is setuid, and
# macOS runs no setuid program in a sandbox; outside it, ps still only reads.
_BASE = """\
(version 1)
(allow default)
(deny file-write*)
(allow file-write*
  (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty")
  (literal "/dev/ptmx") (regex #"^/dev/(fd/|ttys)")
  (regex #"^/private/tmp/__KMP_REGISTERED_LIB_"))
(deny signal)
(allow signal (target same-sandbox) (signal-number 0))
(allow process-exec (literal "/bin/ps") (with no-sandbox))
"""


class Seatbelt:
    """The launcher for macOS (see :class:`~.launcher.Launcher`)."""

    name = "seatbelt"
    skipped: tuple[Reason, ...] = ()

    def probe(self) -> Reason | None:
        try:
            result = subprocess.run(
                [SANDBOX_EXEC, "-p", _BASE, "/bin/sh", "-c", ":"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_PROBE_TIMEOUT,
            )
        except FileNotFoundError:
            return Reason(
                Code.SANDBOX_EXEC_MISSING,
                f"{SANDBOX_EXEC}, which macOS ships, is missing.",
            )
        except subprocess.TimeoutExpired:
            failure = f"did not start /bin/sh within {_PROBE_TIMEOUT:g} s"
        except OSError as exc:
            failure = f"could not be run: {exc}"
        else:
            if result.returncode == 0:
                return None
            if result.returncode == _CANNOT_APPLY:
                return Reason(
                    Code.ALREADY_SANDBOXED,
                    "EvoScientist runs inside another sandbox, and macOS does "
                    "not start a second one there. To get EvoScientist's own, "
                    "start it outside that sandbox, for example from Terminal "
                    "(run `EvoSci server stop` first, so the background server "
                    "restarts too).",
                )
            said = result.stderr.decode("utf-8", errors="replace").strip()
            failure = f"exits {result.returncode} at start: {said}"
        return Reason(Code.SANDBOX_EXEC_FAILED, f"{SANDBOX_EXEC} {failure}")

    def check(self, scope: WriteScope) -> tuple[Note, ...]:
        return ()

    def refusal(self, scope: WriteScope) -> None:
        """Nothing to refuse: a rule names a path, which need not exist and
        may be a link."""

    def wrap(self, argv: list[str], scope: WriteScope, cwd: Path) -> Wrapped:
        make_missing_folders(
            e
            for e in (*scope.writable, *scope.reopened)
            if e.role not in _MAY_BE_REMADE
        )
        return Wrapped([SANDBOX_EXEC, *arguments(scope), *argv])


def arguments(scope: WriteScope) -> list[str]:
    """``sandbox-exec``'s options that confine a command to ``scope``.

    The paths are parameters, so no name is read as part of a rule. A rule goes
    by the path, not the file. So the last rule keeps in place all that the scope
    was built from: otherwise a command could rename the folder of a not-writable
    file and change it there, or leave a link where a writable folder was, which
    the next start would follow.
    """
    rules, names = [_BASE], {}

    def rule(action: str, match: str, paths: Iterable[Path]) -> None:
        filters = " ".join(
            f'({match} (param "{names.setdefault(path, f"P{len(names)}")}"))'
            for path in dict.fromkeys(paths)
        )
        if filters:  # without one, a rule applies to every path
            rules.append(f"({action} {filters})\n")

    reopened, extras = _paths(scope.reopened), _paths(scope.extra)
    evo = _paths(e for e in scope.protected if e.role in EVO_ROLES)
    # A rule denies the path, not a mount that covers the workspace: only a
    # listed file's target is left to the link itself. EvoScientist's folders
    # stay denied even when one leads to the workspace, since the next start
    # reads them there.
    protected = [
        e for e in scope.protected if e.role not in LISTED_ROLES or is_kept(e, scope)
    ]
    # A not-writable path inside a writable-again folder (`~/.bashrc` linked
    # into the research environment) is denied again after it.
    again = [
        p
        for p in _paths(protected)
        if not _inside(p, extras) and not {*p.parents}.isdisjoint(reopened)
    ]
    rule("allow file-write*", "subpath", _paths(scope.writable))
    rule("deny file-write*", "subpath", _paths(protected))
    rule("allow file-write*", "subpath", reopened)
    rule("deny file-write*", "subpath", again)
    if extras:
        rule("allow file-write*", "subpath", extras)
        rule("deny file-write*", "subpath", evo)
        rule("allow file-write*", "subpath", reopened)
        rule("deny file-write*", "subpath", again)
        rule("allow file-write*", "subpath", [x for x in extras if _inside(x, again)])

    # An extra path opens what lies in it, apart from EvoScientist's folders.
    fixed = [
        part
        for entry in (*scope.writable, *scope.protected, *scope.reopened)
        if entry.role not in _MAY_BE_REMADE
        and (_inside(entry.path, evo) or not _inside(entry.path, extras))
        for part in way(entry.link or entry.path)
    ]
    rule("deny file-write-create file-write-unlink", "literal", fixed)
    params = [f"-D{name}={path}" for path, name in names.items()]
    return ["-p", "".join(rules), *params]


def _paths(entries: Iterable[Entry]) -> list[Path]:
    return [e.path for e in entries]


def _inside(path: Path, roots: Iterable[Path]) -> bool:
    return not {path, *path.parents}.isdisjoint(roots)
