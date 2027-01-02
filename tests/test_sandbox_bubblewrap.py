"""The Linux launcher (bubblewrap).

The arguments and the paths made before a launch are checked without
starting bubblewrap, and the availability reasons and the refusals with a
stand-in ``bwrap`` script. The tests that start the real one run where
bubblewrap can start; the ``sandbox-linux`` CI job sets
``EVO_TEST_BWRAP=required`` so that they fail there instead of skipping.
"""

from __future__ import annotations

import os
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from EvoScientist import agent_shell, sandbox, uv_tool
from EvoScientist import background as bg
from EvoScientist.sandbox import _linux as linux
from EvoScientist.sandbox import bubblewrap as bw
from EvoScientist.sandbox import launcher as launcher_mod
from EvoScientist.sandbox.scope import (
    Kind,
    Role,
    SessionFolders,
    listed_files,
    resolved,
)
from EvoScientist.sandbox.state import Code, Note, NoteKind
from tests.fakes.sandbox import (
    LINKED_ENTRIES,
    POSIX,
    children_running,
    evo_folders,
    fresh_sandbox,
    gone,
    linked_entry,
    make_backend,
    run_wrapped,
    running_anywhere,
    scope_of,
    sleeping,
    wait_for,
)

# The registered launchers, before the fixture below empties the table.
REAL_LAUNCHERS = dict(launcher_mod.LAUNCHERS)
_MOUNT_OPTIONS = {
    "--bind",
    "--bind-try",
    "--ro-bind",
    "--ro-bind-try",
    "--dev-bind-try",
}
LINUX = pytest.mark.skipif(
    sys.platform != "linux", reason="bubblewrap is the Linux launcher"
)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    # bubblewrap runs on Linux: on macOS the built-ins would add the per-user
    # temp folder, which holds tmp_path.
    monkeypatch.setattr("EvoScientist.sandbox.scope._darwin_user_dirs", list)
    yield from fresh_sandbox(monkeypatch, tmp_path)


@pytest.fixture
def home(monkeypatch, tmp_path):
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("USERPROFILE", str(path))  # what ~ means on Windows
    return path


def _turn_on(monkeypatch):
    """bubblewrap as the only launcher, so these tests never run under the
    Landlock fallback where bubblewrap cannot start."""
    monkeypatch.setattr(
        launcher_mod, "LAUNCHERS", {"linux": [launcher_mod._bubblewrap]}
    )


def _fake_bwrap(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "bin" / "bwrap"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


# --------------------------------------------------------------------------- #
# The arguments
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "case",
    ["workspace", "run folder", "home", "autoskills", "extra home", "extra in config"],
)
def test_the_mounts_follow_the_layers(tmp_path, home, case):
    # EvoScientist's folders under the home folder, as by default.
    evo = evo_folders(home)
    ws = home if case == "home" else tmp_path / "ws"
    if case == "run folder":
        folders = SessionFolders(ws / "runs" / "r1", ws / "skills", ws / "media")
    elif case == "autoskills":
        proposals = evo["memories_dir"] / "autoskills" / "proposals"
        folders = SessionFolders(proposals, ws / "skills", None, autoskill=True)
    else:
        folders = SessionFolders(ws, ws / "skills", ws / "media")
    extra = {"extra home": [home], "extra in config": [evo["config_dir"] / "sub"]}
    extra = [str(p) for p in extra.get(case, [])]
    if case == "workspace":
        scope = scope_of(evo, folders, "~/config/added", git_dir=ws / ".git")
    else:
        scope = scope_of(evo, folders, extra=extra)

    args = bw.arguments(["/bin/sh", "-c", "true"], scope, ["/dev/nvidia0"])

    # /dev before the writable mounts, so one under /dev stays visible.
    assert args[:8] == [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--bind",
        "/proc",
        "/proc",
    ]
    assert args[-7:] == [
        "--unshare-user",
        "--cap-drop",
        "ALL",
        "--",
        "/bin/sh",
        "-c",
        "true",
    ]
    assert args[11:14] == ["--dev-bind-try", "/dev/nvidia0", "/dev/nvidia0"]
    # The scope's mounts, after the base ones.
    mounts = [
        (option, args[i + 1])
        for i, option in enumerate(args[14 : args.index("--")], start=14)
        if option in _MOUNT_OPTIONS
    ]

    def at(option, path):
        return mounts.index((option, str(resolved(path))))

    def options(path):
        return [o for o, p in mounts if p == str(resolved(path))]

    # Layer 1, then 2, then 3: a later mount covers an earlier one.
    layers = mounts[: at("--bind", extra[0])] if extra else mounts
    kinds = [
        "protected" if o.startswith("--ro-bind") else
        "writable" if p in {str(e.path) for e in scope.writable} else "reopened"
        for o, p in layers
    ]  # fmt: skip
    assert kinds == sorted(kinds, key=["writable", "protected", "reopened"].index)
    if case == "workspace":
        assert options(ws / "skills") == options(ws / "media") == ["--ro-bind-try"]
        # Outside the writable folders the read-only root covers them; one that
        # holds a writable entry is covered too, if it exists.
        assert options(home / ".netrc") == []
        assert options(home / ".ssh") == ["--ro-bind-try"]
        assert options(evo["data_dir"]) == ["--ro-bind-try"]
        # A writable entry inside another needs no mount of its own.
        assert options(ws / ".git") == []
        # A not-writable folder that holds a writable entry covers it.
        config, added = evo["config_dir"], evo["config_dir"] / "added"
        assert at("--ro-bind-try", config) > at("--bind-try", added)
    elif case == "run folder":
        assert options(ws / "skills") == []
    elif case == "home":
        # Windows' known folders lie outside this home folder.
        listed = [f.entry.path for f in listed_files()]
        for path in [
            ws / "skills",
            *(p for p in listed if resolved(home) in p.parents),
        ]:
            assert options(path) == ["--ro-bind-try"]
        # The folders above one stay plain folders of the workspace.
        assert options(home / ".config") == options(home / ".config" / "git") == []
    elif case == "autoskills":
        assert options(evo["memories_dir"]) == ["--ro-bind-try"]
        assert at("--ro-bind-try", evo["memories_dir"]) < at("--bind-try", proposals)
    elif case == "extra in config":
        # An EvoScientist folder that only holds the extra path covers it again.
        config = str(resolved(evo["config_dir"]))
        after = [o for o, p in mounts[at("--bind", extra[0]) :] if p == config]
        assert after == ["--ro-bind-try"]
    else:
        # After an extra path, EvoScientist's folders are read-only again and
        # the research environment inside them writable again.
        watched = {str(resolved(evo["data_dir"])), str(resolved(evo["research_env"]))}
        again = [(o, p) for o, p in mounts[at("--bind", home) :] if p in watched]
        assert again == [
            ("--ro-bind-try", str(resolved(evo["data_dir"]))),
            ("--bind-try", str(resolved(evo["research_env"]))),
        ]


@POSIX
def test_a_protected_path_in_dev_shm_is_bound_read_only(tmp_path, home):
    # The base binds /dev/shm writable; EvoScientist's folder placed there
    # must still be covered.
    evo = evo_folders(tmp_path)
    evo["config_dir"] = Path("/dev/shm/evo-test-config")
    scope = scope_of(evo, SessionFolders(tmp_path / "ws", None, None))

    args = bw.arguments(["true"], scope, [])

    i = args.index(str(resolved(evo["config_dir"])))
    assert args[i - 1] == "--ro-bind-try"


@POSIX
def test_the_gpu_nodes_that_exist_are_listed_and_bound(monkeypatch, tmp_path):
    for name in ("nvidia1", "nvidia0", "nvidiactl", "kfd"):
        (tmp_path / name).write_text("")
    (tmp_path / "nvidia-caps").mkdir()
    monkeypatch.setattr(
        linux,
        "GPU_NODES",
        (str(tmp_path / "nvidia*"), str(tmp_path / "kfd"), "/no/dxg"),
    )
    nodes = linux.gpu_nodes()
    wrapped = bw.Bubblewrap().wrap(["true"], sandbox.WriteScope((), (), ()), tmp_path)
    wrapped.release()
    os.close(wrapped.pass_fds[0])

    assert set(nodes) == {
        str(tmp_path / n)
        for n in ("nvidia0", "nvidia1", "nvidiactl", "nvidia-caps", "kfd")
    }
    for node in nodes:
        i = wrapped.argv.index(node)
        assert wrapped.argv[i - 1 : i + 2] == ["--dev-bind-try", node, node]


# --------------------------------------------------------------------------- #
# Paths made before the launch
# --------------------------------------------------------------------------- #
@POSIX
@pytest.mark.parametrize("workspace_is_home", [True, False])
def test_missing_paths_are_made_before_the_launch(tmp_path, home, workspace_is_home):
    ws = home if workspace_is_home else tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    scope = scope_of(
        evo_folders(tmp_path),
        SessionFolders(ws, ws / "skills", ws / "media"),
        "~/data/new",
        git_dir=tmp_path / "repo" / ".git",
        agent_env=tmp_path / "repo" / ".venv",
    )

    wrapped = bw.Bubblewrap().wrap(["true"], scope, ws)
    wrapped.release()
    os.close(wrapped.pass_fds[0])

    # A writable folder that does not exist yet.
    assert (home / "data" / "new").is_dir()
    # A missing not-writable path has nothing to protect: nothing is made,
    # also when the workspace holds it.
    for missing in (
        ws / "skills",
        # An empty one would be in the way of a clone or a new environment.
        tmp_path / "repo" / ".git",
        tmp_path / "repo" / ".venv",
        home / ".netrc",
        home / ".ssh",
        home / ".config/git",
    ):
        assert not missing.exists()


@POSIX
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes any folder"
)
def test_a_writable_folder_that_cannot_be_made_is_left_out(tmp_path, home):
    ws = tmp_path / "ws"
    ws.mkdir()
    locked = home / "locked"
    locked.mkdir()
    scope = scope_of(
        evo_folders(tmp_path), SessionFolders(ws, ws / "skills", None), "~/locked/new"
    )
    locked.chmod(0o500)
    try:
        # Left out for this command, which still runs.
        wrapped = bw.Bubblewrap().wrap(["true"], scope, ws)
        wrapped.release()
        os.close(wrapped.pass_fds[0])
        assert not (locked / "new").exists()
        assert str(resolved(locked / "new")) not in wrapped.argv
    finally:
        locked.chmod(0o700)


@POSIX
@pytest.mark.parametrize(
    ("layout", "refused"),
    [
        ("a linked .gitconfig in the workspace", ".gitconfig"),
        ("a linked .config in front of git/config", ".config"),
        ("a linked .gitconfig outside the workspace", None),
        ("a home folder that is itself a link", None),
        # The data folder is not writable, so neither is the link in it; the
        # research environment inside it is writable again.
        ("a linked memories folder in the data folder", None),
        ("a linked memories folder in the research environment", "memories"),
        # Common, so they are left as they are.
        ("a linked skills folder in the workspace", None),
        ("a link to uv's Python", None),
        # Bound, it would turn the workspace read-only.
        ("a .netrc linked to the workspace", ".netrc"),
    ],
)
def test_a_replaceable_link_to_a_protected_path_turns_the_sandbox_off(
    monkeypatch, tmp_path, home, layout, refused
):
    dotfiles = tmp_path / "dotfiles"
    (dotfiles / "config" / "git").mkdir(parents=True)
    (dotfiles / "gitconfig").write_text("")
    ws = home
    evo = evo_folders(tmp_path)
    if layout.startswith("a .netrc"):
        (home / ".netrc").symlink_to(home)
    elif layout.startswith("a linked .gitconfig"):
        (home / ".gitconfig").symlink_to(dotfiles / "gitconfig")
        if "outside" in layout:
            ws = tmp_path / "ws"
            ws.mkdir()
    elif layout.startswith("a linked .config"):
        (home / ".config").symlink_to(dotfiles / "config")
    elif layout.startswith("a linked memories"):
        evo = evo_folders(home)
        holder = evo["research_env"] if "research" in layout else evo["data_dir"]
        holder.mkdir(parents=True)
        evo["memories_dir"] = holder / "memories"
        evo["memories_dir"].symlink_to(dotfiles)
    elif layout.startswith("a linked skills"):
        (home / "skills").symlink_to(dotfiles)
    elif layout.startswith("a link to uv"):
        monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(tmp_path))
        (tmp_path / "cpython-3.13").symlink_to(dotfiles)
        monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "cpython-3.13"))
    else:
        link = tmp_path / "home-link"
        link.symlink_to(home)
        monkeypatch.setenv("HOME", str(link))
        ws = link
    scope = scope_of(evo, SessionFolders(ws, ws / "skills", None))

    checked = bw.Bubblewrap().check(scope)

    if refused:
        assert checked.code is Code.PROTECTED_LINK
        assert refused in checked.text
        assert "EvoSci server stop" in checked.text
        # Each command checks again: a link made later is refused.
        with pytest.raises(sandbox.SandboxRefused, match=refused):
            bw.Bubblewrap().wrap(["true"], scope, ws)
    else:
        assert checked == ()


@POSIX
@pytest.mark.parametrize(
    ("kind", "target", "bound"),
    [
        (Kind.FILE, "a file in the workspace", True),
        (Kind.FILE, "the workspace", False),
        (Kind.FILE, "a folder", False),
        (Kind.DIR, "the workspace", False),
        (Kind.DIR, "a folder", True),
    ],
)
def test_a_linked_start_up_file_keeps_the_sandbox_on_and_is_named(
    tmp_path, home, kind, target, bound
):
    startup = next(
        f.entry
        for f in listed_files()
        if f.entry.role is Role.STARTUP and f.entry.kind is kind
    )
    files = {
        "a file in the workspace": home / "dotfiles" / "rc",
        "the workspace": home,
        "a folder": home / "rc-folder",
    }
    (home / "dotfiles").mkdir()
    (home / "dotfiles" / "rc").write_text("")
    (home / "rc-folder").mkdir()
    startup.path.parent.mkdir(parents=True, exist_ok=True)
    startup.path.symlink_to(files[target])
    scope = scope_of(evo_folders(tmp_path), SessionFolders(home, None, None))

    checked = bw.Bubblewrap().check(scope)
    args = bw.arguments(["true"], scope, [])

    assert checked == (
        Note(
            NoteKind.LINKED_STARTUP,
            f"{startup.path} is a link in a folder commands may write, so a "
            "command can replace it.",
            startup.path,
            startup.kind is Kind.DIR,
        ),
    )
    assert bw.Bubblewrap().refusal(scope) is None
    # What it leads to stays read-only, unless that is the workspace itself.
    mounted = [
        args[i - 1] for i, a in enumerate(args) if a == str(resolved(files[target]))
    ]
    assert ("--ro-bind-try" in mounted) is bound


@POSIX
def test_a_linked_zdotdir_is_named_once_for_its_files(monkeypatch, tmp_path, home):
    (home / "dotfiles" / "zsh").mkdir(parents=True)
    (home / "zdot").symlink_to(home / "dotfiles" / "zsh")
    monkeypatch.setenv("ZDOTDIR", str(home / "zdot"))
    zsh = [f.entry for f in listed_files() if f.env == "ZDOTDIR"]
    scope = scope_of(evo_folders(tmp_path), SessionFolders(home, None, None))

    checked = bw.Bubblewrap().check(scope)

    assert checked == (
        Note(
            NoteKind.LINKED_STARTUP,
            f"{home / 'zdot'} is a link in a folder commands may write, so a "
            f"command can replace it and change {zsh[0].link}.",
            home / "zdot",
            # A folder on the way to the listed files.
            True,
        ),
    )


@POSIX
@pytest.mark.parametrize("extra", [False, True])
def test_a_start_up_file_linked_into_the_research_environment_stays_read_only(
    tmp_path, home, extra
):
    evo = evo_folders(tmp_path)
    evo["research_env"].mkdir(parents=True)
    rc = evo["research_env"] / "rc"
    rc.write_text("")
    startup = next(f.entry for f in listed_files() if f.entry.role is Role.STARTUP)
    startup.path.symlink_to(rc)
    # An extra path binds EvoScientist's folders and the environment again.
    named = [str(tmp_path / "other")] if extra else []
    scope = scope_of(evo, SessionFolders(tmp_path / "ws", None, None), extra=named)

    args = bw.arguments(["true"], scope, [])

    mounts = [
        (args[i - 1], a)
        for i, a in enumerate(args)
        if a in {str(resolved(rc)), str(resolved(evo["research_env"]))}
    ][::2]
    # The last mount over the file is read-only.
    last = max(i for i, (_, p) in enumerate(mounts) if p == str(resolved(rc)))
    assert mounts[last][0] == "--ro-bind-try"
    assert last == len(mounts) - 1


@POSIX
@pytest.mark.parametrize("extra", [False, True])
def test_an_extra_path_in_a_start_up_folder_linked_into_the_research_environment(
    tmp_path, home, extra
):
    evo = evo_folders(tmp_path)
    linked = evo["research_env"] / "conf"
    linked.mkdir(parents=True)
    rc = linked / "rc"
    rc.write_text("")
    folder = next(
        f.entry
        for f in listed_files()
        if f.entry.role is Role.STARTUP and f.entry.kind is Kind.DIR
    )
    folder.path.parent.mkdir(parents=True, exist_ok=True)
    folder.path.symlink_to(linked)
    named = [str(rc)] if extra else []
    scope = scope_of(evo, SessionFolders(tmp_path / "ws", None, None), extra=named)

    args = bw.arguments(["true"], scope, [])

    target = resolved(rc)
    over = [
        args[i]
        for i in range(len(args) - 2)
        if "bind" in args[i]
        and args[i + 1] == args[i + 2]
        and (Path(args[i + 1]) == target or Path(args[i + 1]) in target.parents)
    ]
    # The last mount over the file decides: the approved one stays writable.
    assert over[-1] == ("--bind" if extra else "--ro-bind-try")


@POSIX
@pytest.mark.parametrize("extra", [False, True])
def test_a_linked_evoscientist_folder_that_holds_the_workspace_is_not_bound(
    tmp_path, home, extra
):
    # The link lies in the data folder, which commands may not write.
    evo = evo_folders(tmp_path)
    ws = tmp_path / "top" / "ws"
    for folder in (ws, evo["data_dir"], tmp_path / "other"):
        folder.mkdir(parents=True)
    evo["memories_dir"].symlink_to(tmp_path / "top")
    named = [str(tmp_path / "other")] if extra else []
    scope = scope_of(evo, SessionFolders(ws, None, None), extra=named)

    args = bw.arguments(["true"], scope, [])

    # Bound, it would turn the workspace read-only, also after an extra path.
    assert str(resolved(tmp_path / "top")) not in args


@POSIX
@pytest.mark.parametrize("ws", [".ssh", ".config/evoscientist"])
def test_a_workspace_in_a_protected_folder_under_a_linked_home_stays_read_only(
    monkeypatch, tmp_path, home, ws
):
    # Common on clusters; the folders below the link are no links themselves.
    link = tmp_path / "home-link"
    link.symlink_to(home)
    monkeypatch.setenv("HOME", str(link))
    evo = {**evo_folders(tmp_path), "config_dir": link / ".config" / "evoscientist"}
    work = link / ws
    work.mkdir(parents=True)
    scope = scope_of(evo, SessionFolders(work, None, None))

    args = bw.arguments(["true"], scope, [])

    path = str(resolved(work))
    over = [args[i] for i in range(len(args) - 2) if args[i + 1] == path == args[i + 2]]
    assert over[-1] == "--ro-bind-try"


@POSIX
def test_a_linked_evoscientist_folder_in_an_extra_path_is_refused(tmp_path, home):
    # A command could replace the link, and EvoScientist would read its own
    # folder from there at the next start.
    (tmp_path / "real-data").mkdir()
    (home / ".evoscientist").symlink_to(tmp_path / "real-data")
    evo = evo_folders(tmp_path)
    evo["data_dir"] = home / ".evoscientist"
    evo["memories_dir"] = home / ".evoscientist" / "memories"
    ws = tmp_path / "ws"
    scope = scope_of(evo, SessionFolders(ws, None, None), extra=[str(home)])

    # Asked before a person approves the paths, then again at the launch.
    assert ".evoscientist is a link" in bw.Bubblewrap().refusal(scope)
    with pytest.raises(sandbox.SandboxRefused, match=r"\.evoscientist is a link"):
        bw.Bubblewrap().wrap(["true"], scope, ws)


def test_an_extra_path_that_is_writable_already_gets_no_mount(tmp_path, home):
    """A program that replaces the file would fail on one (EBUSY)."""
    evo, ws, home = evo_folders(home), resolved(tmp_path / "ws"), resolved(home)
    ssh, gitconfig = home / ".ssh", home / ".gitconfig"

    def over(path, *extra, work=ws):
        """The mounts on *path* when a command in *work* names *extra*."""
        folders = SessionFolders(work, None, None)
        scope = scope_of(evo, folders, extra=[str(p) for p in extra])
        args = bw.arguments(["true"], scope, [])
        # Each mount is an option, then its path twice.
        return [args[i - 1] for i, a in enumerate(args) if a == str(path)][::2]

    assert over(gitconfig, gitconfig, work=home) == []
    assert over(ws / "report.csv", ws / "report.csv", ssh) == []
    assert over(ssh / "config", ssh / "config", ssh) == []
    assert over(ssh, ssh / "config", ssh) == ["--bind"]
    # Writable by a mount of its own, inside a folder that is not.
    assert over(ssh / "known_hosts", ssh / "known_hosts") == ["--bind-try"]
    assert over(ssh / "known_hosts", ssh) == []


def test_an_extra_path_that_does_not_exist_is_refused(tmp_path, home):
    folders = SessionFolders(tmp_path / "ws", None, None)
    scope = scope_of(evo_folders(home), folders, extra=[str(tmp_path / "missing")])

    assert "does not exist" in bw.Bubblewrap().refusal(scope)


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #
@LINUX
@pytest.mark.parametrize(
    ("machine", "code", "apparmor"),
    [
        ("bubblewrap starts", None, False),
        ("the official image", Code.OFFICIAL_IMAGE, False),
        ("no bwrap", Code.BWRAP_MISSING, False),
        ("a container", Code.IN_CONTAINER, False),
        ("AppArmor's restriction", Code.APPARMOR_USERNS, True),
        ("anything else", Code.USERNS_BLOCKED, False),
    ],
)
def test_the_state_says_why_bubblewrap_cannot_run(
    monkeypatch, tmp_path, machine, code, apparmor
):
    bwrap = _fake_bwrap(tmp_path, f"exit {0 if code is None else 1}")
    sysctl = tmp_path / "apparmor_restrict_unprivileged_userns"
    # A container on a restricted host reads the host's sysctl too. Elsewhere
    # it is missing, as on WSL2.
    if machine in ("a container", "AppArmor's restriction"):
        sysctl.write_text("1\n")
    marker = tmp_path / ".dockerenv"
    if machine == "a container":
        marker.write_text("")
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    if machine == "the official image":
        (prefix / uv_tool.DOCKER_MARKER).write_text("")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    found = tmp_path / "missing" if machine == "no bwrap" else bwrap
    monkeypatch.setattr(bw, "BWRAP_PATHS", (str(found),))
    monkeypatch.setattr(bw, "CONTAINER_MARKERS", (str(marker),))
    monkeypatch.setattr(bw, "APPARMOR_SYSCTL", str(sysctl))
    _turn_on(monkeypatch)
    box = sandbox.for_session(tmp_path, None, None, dangerous=False)
    launch = agent_shell.prepare("echo ran", None)

    if code is None:
        assert (box.state.launcher, box.state.reason) == ("bubblewrap", None)
        return
    assert (box.state.reason.code, "AppArmor" in box.state.reason.text) == (
        code,
        apparmor,
    )
    # A fix the user makes takes a restart, of a background server too.
    fixable = machine in ("no bwrap", "AppArmor's restriction")
    assert ("EvoSci server stop" in box.state.reason.text) is fixable
    assert box.state.reason.text.count("run without") == 1
    # Off: commands run as without the sandbox.
    assert box.wrap(launch) is launch


@pytest.mark.skipif(
    os.environ.get("EVO_TEST_BWRAP") != "apparmor",
    reason="the CI step that runs before bubblewrap's AppArmor profile is loaded",
)
def test_ubuntus_apparmor_restriction_hands_over_to_landlock(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher_mod, "LAUNCHERS", REAL_LAUNCHERS)
    work = tmp_path / "ws"
    work.mkdir()

    reason = bw.Bubblewrap().probe()
    state = sandbox.for_session(work, None, None, dangerous=False).state

    assert reason.code is Code.APPARMOR_USERNS
    assert "AppArmor" in reason.text
    assert state.launcher == "landlock"
    assert state.skipped == (reason,)
    from EvoScientist.sandbox import message

    assert message.docs_link("ubuntu-apparmor") in message.describe(state)


# --------------------------------------------------------------------------- #
# Fail closed
# --------------------------------------------------------------------------- #
@LINUX
@pytest.mark.parametrize(
    ("body", "reason"),
    [
        # A background job's stderr is its log: replaced by name, the
        # refusal still reads what was written to it.
        (
            'echo "first" >&2; echo "bwrap: setup failed" >&2; '
            'log=$(readlink /proc/$$/fd/2); case "$log" in *.log) '
            'rm "$log"; echo "bwrap: replaced" > "$log";; esac; exit 1',
            "bubblewrap could not set up the sandbox (exit 1)",
        ),
        ("exec sleep 43", "bubblewrap did not start it within"),
        # As when a cancel stops the group while the report is awaited.
        ("kill -9 $$", "it was stopped (signal 9) before bubblewrap started it"),
        # Starts the shell with the report's pipe closed: the report fails.
        (
            f"""exec "{sys.executable}" - "$@" <<'EOF'
import os, re, sys
argv = sys.argv[sys.argv.index("--") + 1 :]
os.close(int(re.search(r"/dev/fd/(\\d+)", argv[2]).group(1)))
os.execv(argv[0], argv)
EOF""",
            "bubblewrap could not set up the sandbox (exit 125)",
        ),
    ],
    ids=["setup fails", "never starts", "stopped", "report fails"],
)
def test_a_command_bubblewrap_does_not_start_is_refused(
    monkeypatch, tmp_path, home, body, reason
):
    from EvoScientist.middleware.background import _make_run_in_background

    # The start probe passes; a command does not.
    bwrap = _fake_bwrap(
        tmp_path, f'case "$*" in *" -- /bin/sh -c :") exit 0;; esac\n{body}'
    )
    monkeypatch.setattr(bw, "BWRAP_PATHS", (str(bwrap),))
    # Short only where the deadline is the case: on a busy machine the other
    # stand-ins can take longer than that to exit.
    if body.startswith("exec sleep"):
        monkeypatch.setattr(bw, "_PID_TIMEOUT", 0.5)
    _turn_on(monkeypatch)
    work = tmp_path / "ws"
    work.mkdir()
    command = "echo ran > ran.txt"

    result = make_backend(work).execute(command)
    out = _make_run_in_background(
        work_dir=work, skills_dir=None, dangerous=False
    ).invoke({"command": command})

    assert result.exit_code == 1
    assert result.output.startswith(f"The command did not run: {reason}")
    if "setup failed" in body:
        # bubblewrap's last line says why: from its stderr pipe in execute,
        # from the job's log in run_in_background.
        assert result.output.endswith(f"{reason}: bwrap: setup failed.")
        assert out.endswith(f"{reason}: bwrap: setup failed.")
    assert out.startswith(f"The command did not run: {reason}")
    # No job points to a refused launch's log, so none is left.
    assert list((work / ".bg_processes").glob("*.log")) == []
    assert bg.list_records(include_all=True) == []
    assert not (work / "ran.txt").exists()
    assert gone(lambda: children_running("sleep 43"))


# --------------------------------------------------------------------------- #
# Under the real bubblewrap
# --------------------------------------------------------------------------- #
@pytest.fixture
def work(monkeypatch, tmp_path, home):
    """The sandbox on with the registered launcher, or a skip (a failure in
    the CI job) where bubblewrap cannot start."""
    _turn_on(monkeypatch)
    picked = launcher_mod.pick()
    launcher, reason = picked.launcher, picked.reason
    if launcher is None:
        if os.environ.get("EVO_TEST_BWRAP") == "required":
            pytest.fail(f"bubblewrap cannot start: {reason.text}")
        pytest.skip(f"bubblewrap cannot start here: {reason.text}")
    path = tmp_path / "ws"
    path.mkdir()
    return path


@pytest.mark.parametrize("named", [[], ["~"]], ids=["plain", "extra ~"])
def test_the_folder_above_evoscientists_config_stays_in_place(
    monkeypatch, home, work, named
):
    """Renamed, it would take the config folder with it, and the next start
    would read one a command made in its place."""
    from EvoScientist import paths

    config = home / ".config" / "evoscientist"
    config.mkdir(parents=True)
    (config / "config.yaml").write_text("mine: true\n")
    monkeypatch.setattr(paths, "CONFIG_DIR", config)
    box = sandbox.for_session(home, None, None, dangerous=False)
    command = "mv ~/.config ~/.config.moved; touch ~/.config/other && echo TOUCHED"
    launch = box.wrap(
        agent_shell.prepare(command, None),
        extra_write_paths=[os.path.expanduser(p) for p in named],
    )
    proc = subprocess.Popen(
        launch.args, env=launch.env, cwd=home, pass_fds=launch.pass_fds,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    launch.close_pass_fds()
    launch.pid(proc)
    out = proc.communicate(timeout=60)[0]
    launch.cleanup()

    assert "TOUCHED" in out.split(), out
    assert (config / "config.yaml").read_text() == "mine: true\n"
    assert not (home / ".config.moved").exists()


def _run(work: Path, body: str, **kwargs):
    # As a script the agent wrote and runs.
    (work / "probe.sh").write_text(body)
    backend = make_backend(work, **kwargs)
    # A row that only expects success passes with the sandbox off too.
    assert backend._sandbox.state.on, backend._sandbox.state.reason
    return backend.execute("sh probe.sh")


_SHM = (
    "from multiprocessing import shared_memory as s; "
    "m = s.SharedMemory(create=True, size=8); m.close(); m.unlink()"
)


@pytest.mark.parametrize(
    ("setup", "body", "writes"),
    [
        (None, "touch inside.txt", True),
        (None, 'touch "$TMPDIR/t"', True),
        (None, "ls /tmp > /dev/null", True),
        (None, "echo probe > /proc/$$/task/$$/comm", True),
        (None, f'"{sys.executable}" -c "{_SHM}"', True),
        ("venv", 'touch "$AGENT_ENV_DIR/installed"', True),
        ("conda", 'touch "$AGENT_ENV_DIR/installed"', True),
        ("added", 'touch "$HOME/data/new/x"', True),
        # An added path under a file cannot be made: left out, the rest runs.
        ("stale", "touch inside.txt", True),
        # So is one under a folder the user cannot enter.
        ("locked", "touch inside.txt", True),
        (None, 'touch "$HOME/outside.txt"', False),
        (None, "touch /tmp/evo-sandbox-probe-$$", False),
        ("skills", "echo x > skills/probe.txt", False),
        # A missing one has nothing to protect.
        (None, "mkdir skills && echo x > skills/probe.txt", True),
    ],
)
def test_writes_land_only_in_the_scope(
    monkeypatch, tmp_path, home, work, setup, body, writes
):
    env = tmp_path / "env"
    if setup in ("venv", "conda"):
        (env / "bin").mkdir(parents=True)
        # The session asks the interpreter for its sys.prefix.
        (env / "bin" / "python").write_text(f'#!/bin/sh\necho "{env}"\n')
        (env / "bin" / "python").chmod(0o755)
        if setup == "venv":
            (env / "pyvenv.cfg").write_text("")
        else:
            (env / "conda-meta").mkdir()
        monkeypatch.setattr(
            "EvoScientist.setup.research_env.agent_python",
            lambda: str(env / "bin" / "python"),
        )
    if setup == "skills":
        (work / "skills").mkdir()
    if setup in ("added", "stale", "locked"):
        from EvoScientist.config.settings import get_config_path

        added = {"added": "~/data/new", "stale": "~/afile/child"}.get(
            setup, "~/locked/child"
        )
        (home / "afile").write_text("")
        (home / "locked").mkdir(mode=0)
        config = get_config_path()
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(f'sandbox_writable_paths: "{added}"\n', encoding="utf-8")
    monkeypatch.setenv("AGENT_ENV_DIR", str(env))

    try:
        result = _run(work, body, skills_dir=work / "skills")
    finally:
        if setup in ("added", "stale", "locked"):
            config.unlink()
            (home / "locked").chmod(0o700)

    if writes:
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code != 0
        assert "Read-only file system" in result.output


@pytest.mark.parametrize(
    ("command", "writes"),
    [
        ("cat /etc/hosts > /dev/null", True),
        ("ls .. > /dev/null", True),
        ("cd /tmp && ls > /dev/null", True),
        ("touch {work}/written.txt", True),
        ("printf 'echo ok' > run.sh && chmod +x run.sh && ./run.sh", True),
        ("rm -rf {outside}", False),
        ("touch /tmp/evo-sandbox-probe-$$", False),
    ],
)
def test_a_sandboxed_run_passes_commands_as_written(tmp_path, work, command, writes):
    """No rewrite and no text check: the sandbox decides what is written."""
    outside = tmp_path / "outside"
    outside.mkdir()

    result = make_backend(work).execute(command.format(work=work, outside=outside))

    if writes:
        assert result.exit_code == 0, result.output
    else:
        assert "Read-only file system" in result.output
    assert outside.exists()
    assert not (work / "tmp").exists()


@pytest.mark.parametrize("entry", LINKED_ENTRIES)
def test_a_writable_folder_replaced_by_a_link_does_not_move_the_scope(
    monkeypatch, tmp_path, work, entry
):
    if entry == "git folder" and shutil.which("git") is None:
        pytest.skip("needs git")
    target = linked_entry(monkeypatch, tmp_path, work, entry)
    outside = tmp_path / "outside"
    outside.mkdir()
    backend = make_backend(work)
    assert backend._sandbox.state.on, backend._sandbox.state.reason
    t, o = shlex.quote(str(target)), shlex.quote(str(outside))

    swapped = backend.execute(f"rm -rf {t} && ln -s {o} {t}")
    result = backend.execute(f"touch {o}/direct; touch {t}/through; echo RAN")

    assert swapped.exit_code == 0, swapped.output
    assert "RAN" in result.output, result.output
    assert result.output.count("Read-only file system") == 2, result.output
    assert list(outside.iterdir()) == []


def test_evoscientists_python_in_a_fixed_folder_stays_read_only(
    monkeypatch, tmp_path, work
):
    target = linked_entry(monkeypatch, tmp_path, work, "added link")
    big = resolved(target)
    evo = big / "miniconda3"
    evo.mkdir()
    # Named through the link, as some Pythons keep it.
    monkeypatch.setattr(sys, "base_prefix", str(target / "miniconda3"))
    outside = tmp_path / "outside"
    outside.mkdir()
    backend = make_backend(work)
    assert backend._sandbox.state.on, backend._sandbox.state.reason
    t, o = shlex.quote(str(target)), shlex.quote(str(outside))

    # The link no longer leads to the folder that holds EvoScientist's Python,
    # which stays writable for commands.
    swapped = backend.execute(f"rm {t} && ln -s {o} {t}")
    result = backend.execute(f"touch {big}/kept; touch {evo}/changed; echo RAN")

    assert swapped.exit_code == 0, swapped.output
    assert "RAN" in result.output, result.output
    assert (big / "kept").exists()
    assert not (evo / "changed").exists()
    assert "Read-only file system" in result.output


def test_a_real_bubblewrap_state_in_one_start_up_line(work):
    from EvoScientist.sandbox import message

    state = sandbox.for_session(work, None, None, dangerous=False).state

    # bubblewrap keeps the workspace's own folders read-only, and the tests'
    # shell has no python to leave out: nothing more to say.
    assert message.describe(state) == "Sandbox: commands run under bubblewrap."
    assert message.upgrade_notice(state) is None


def test_a_listed_file_in_a_home_workspace_stays_as_it_is(home, work):
    listed = listed_files()
    # A file and a folder of each group that has one; the rest are missing.
    picked = {(f.group, f.entry.kind): f.entry.path for f in reversed(listed)}
    for (_, kind), path in picked.items():
        if kind is Kind.FILE:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("kept\n")
        else:
            path.mkdir(parents=True)
    missing = [f.entry.path for f in listed if f.entry.path not in picked.values()]
    body = "".join(
        f'echo x >> "{p}"; rm -f "{p}"; echo x > new; mv -f new "{p}"; '
        if kind is Kind.FILE
        else f'touch "{p}/x"; rm -rf "{p}"; mv "{p}" "{p}.moved"; '
        for (_, kind), p in picked.items()
    )

    result = _run(home, body)

    for (_, kind), path in picked.items():
        if kind is Kind.FILE:
            assert path.read_text() == "kept\n", result.output
        else:
            assert os.listdir(path) == [], result.output
            assert not os.path.lexists(f"{path}.moved")
    # The launch made none of the missing ones.
    assert not [p for p in missing if os.path.lexists(p)]


def test_a_file_where_a_listed_folder_would_be_leaves_commands_running(home, work):
    # bubblewrap skips a missing source only for ENOENT, not for ENOTDIR.
    nested = next(
        f.entry.path for f in listed_files() if f.entry.path.parent != resolved(home)
    )
    nested.parent.write_text("a file, not a folder\n")

    result = _run(home, "touch inside.txt && echo RAN")

    assert result.exit_code == 0, result.output


def test_a_start_up_file_linked_to_the_workspace_leaves_it_writable(home, work):
    startup = next(f.entry for f in listed_files() if f.entry.role is Role.STARTUP)
    startup.path.symlink_to(home)

    result = _run(home, f'touch written && rm "{startup.path}"')

    assert result.exit_code == 0, result.output
    assert (home / "written").exists()
    assert not os.path.lexists(startup.path)


@pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("ssh-keygen") is None,
    reason="needs git and ssh-keygen",
)
@pytest.mark.parametrize(
    ("gitconfig", "named"),
    [
        ("a file", ["~"]),
        ("a link into the home folder", ["~"]),
        ("a link into a home folder reached through a link", ["~"]),
        ("a file", ["~/.ssh"]),
        # The file named too, before or after its folder.
        ("a file", ["~/.gitconfig", "~"]),
        ("a file", ["~/.ssh", "~/.ssh/known_hosts"]),
    ],
)
def test_programs_replace_protected_files_inside_an_extra_path(
    monkeypatch, home, work, gitconfig, named
):
    from EvoScientist import paths

    evo = {
        "CONFIG_DIR": home / ".config" / "evoscientist",
        "DATA_DIR": home / ".evoscientist",
        "MEMORIES_DIR": home / ".evoscientist" / "memories",
    }
    for name, folder in evo.items():
        folder.mkdir(parents=True)
        monkeypatch.setattr(paths, name, folder)
    if gitconfig == "a file":
        (home / ".gitconfig").write_text("[user]\n\tname = t\n")
    else:
        (home / "dotfiles").mkdir()
        (home / "dotfiles" / "gitconfig").write_text("[user]\n\tname = t\n")
        (home / ".gitconfig").symlink_to(home / "dotfiles" / "gitconfig")
    if "reached through a link" in gitconfig:
        (home.parent / "home-link").symlink_to(home)
        monkeypatch.setenv("HOME", str(home.parent / "home-link"))
    (home / ".ssh").mkdir()
    known = home / ".ssh" / "known_hosts"
    known.write_text("example.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n")  # fmt: skip
    box = sandbox.for_session(work, None, None, dangerous=False)
    command = (
        f'ssh-keygen -R example.com -f "{known}" > /dev/null 2>&1 && echo SSH; '
        f'touch "{evo["CONFIG_DIR"]}/x" "{evo["DATA_DIR"]}/x" 2>&1; '
    )
    if "~" in named:
        command += "git config --global user.probe x && echo GIT"
    out = run_wrapped(box, command, [os.path.expanduser(path) for path in named])

    assert "SSH" in out.split(), out
    assert "example.com" not in known.read_text()
    if "~" in named:
        assert "GIT" in out.split(), out
        assert "probe = x" in (home / ".gitconfig").read_text()
    # EvoScientist's folders stay read-only inside the extra path.
    assert out.count("Read-only file system") == 2, out


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("layout", ["worktree", "submodule", "subfolder"])
def test_git_commits_in_its_common_folder(tmp_path, work, layout):
    def git(cwd, *args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
             "-c", "protocol.file.allow=always", *args],
            cwd=cwd, check=True, capture_output=True,
        )  # fmt: skip

    main = tmp_path / "main"
    main.mkdir()
    git(main, "init", "-q")
    git(main, "commit", "-q", "--allow-empty", "-m", "init")
    if layout == "worktree":
        git(main, "worktree", "add", "-q", str(tmp_path / "wt"))
        repo = tmp_path / "wt"
    elif layout == "submodule":
        lib = tmp_path / "lib"
        lib.mkdir()
        git(lib, "init", "-q")
        git(lib, "commit", "-q", "--allow-empty", "-m", "lib")
        git(main, "submodule", "add", "-q", str(lib), "lib")
        repo = main / "lib"
    else:
        repo = main / "sub"
        repo.mkdir()

    result = _run(
        repo,
        "git -c user.name=t -c user.email=t@example.com commit -q --allow-empty -m x",
    )

    assert result.exit_code == 0, result.output


def test_writes_through_another_processs_proc_are_refused(tmp_path, work):
    outside = tmp_path / "outside"
    outside.mkdir()
    with open(outside / "held.txt", "w") as held:
        other = subprocess.Popen(["sleep", "46"], cwd=outside, stdout=held)
    try:
        targets = (f"root{outside}/via-root", "cwd/via-cwd", "fd/1")
        result = _run(
            work,
            "\n".join(
                f"echo x 2>/dev/null > /proc/{other.pid}/{t} && echo WROTE {t}"
                for t in targets
            )
            + "\necho RAN",
        )
    finally:
        other.kill()
        other.wait()

    assert "RAN" in result.output, result.output
    assert "WROTE" not in result.output
    assert sorted(p.name for p in outside.iterdir()) == ["held.txt"]
    assert (outside / "held.txt").read_text() == ""


def test_commands_see_and_stop_processes_outside(work):
    box = sandbox.for_session(work, None, None, dangerous=False)
    job = bg.launch("echo $$ > pid.txt; sleep 47", str(work), sandbox=box)
    pid = bg.state_record(job)["pid"]
    # The shell's pid (its $$), not bubblewrap's.
    assert int(wait_for(work / "pid.txt")) == pid

    result = _run(work, f'ps -e > /dev/null && pgrep -f "sleep 47" && kill {pid}')

    assert result.exit_code == 0, result.output
    assert str(pid) in result.output.split()
    assert gone(lambda: bg.poll_status(job) == "running")
    # bubblewrap exits 128 + 15 for its killed shell: no signal to read.
    assert bg.poll_status(job) == "error"


def test_stop_process_and_the_timeout_stop_the_command_and_its_children(work):
    box = sandbox.for_session(work, None, None, dangerous=False)
    job = bg.launch("sleep 48 & wait", str(work), sandbox=box)
    assert gone(lambda: not sleeping("sleep 48"))

    bg.stop(job)

    assert gone(lambda: running_anywhere("sleep 48"))
    assert bg.poll_status(job) == "interrupted"
    result = make_backend(work).execute(
        "sleep 49 & echo $! > child.txt; wait", timeout=1
    )
    assert result.exit_code == 124
    # The child had started, so its absence below means it was stopped.
    assert wait_for(work / "child.txt").isdigit()
    assert gone(lambda: running_anywhere("sleep 49"))


def test_devices_privileges_and_sockets(monkeypatch, tmp_path, work):
    sudo_outside = (
        shutil.which("sudo") is not None
        and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    # Relative, so the socket path stays short.
    monkeypatch.chdir(outside)
    server = socket.socket(socket.AF_UNIX)
    server.bind("s.sock")
    server.listen(1)
    nodes = " ".join(linux.gpu_nodes())
    connect = (
        "import socket; s = socket.socket(socket.AF_UNIX); "
        "s.connect('../outside/s.sock'); print('CONNECTED')"
    )
    shm = Path(f"/dev/shm/evo-sandbox-test-{os.getpid()}")
    try:
        result = _run(
            work,
            'for f in /dev/*; do [ -b "$f" ] && echo "BLOCK $f"; done\n'
            f"for n in {nodes}; do [ -e $n ] || echo MISSING $n; done\n"
            f"touch {shm}\n"
            f'"{sys.executable}" -c "{connect}"\n'
            'sudo -n true 2>/dev/null && echo "SUDO WORKS"\n',
        )
        # The host's /dev/shm, not a private one.
        assert shm.exists()
    finally:
        server.close()
        shm.unlink(missing_ok=True)

    assert "BLOCK" not in result.output
    assert "MISSING" not in result.output
    assert "CONNECTED" in result.output
    # Only meaningful where sudo works without a password outside, as on CI.
    if sudo_outside:
        assert "SUDO WORKS" not in result.output
    elif os.environ.get("EVO_TEST_BWRAP") == "required":
        pytest.fail("sudo -n true fails outside the sandbox: nothing to compare")


def test_a_setup_that_fails_refuses_the_command(monkeypatch, work):
    # A mount whose source does not exist fails bubblewrap's setup.
    monkeypatch.setattr(
        bw, "_protect", lambda entries, mounts: ["--ro-bind", "/no/such", "/no/such"]
    )

    result = make_backend(work, skills_dir=work / "skills").execute(
        "echo ran > ran.txt"
    )

    assert result.output == (
        "The command did not run: bubblewrap could not set up the sandbox (exit 1): "
        "bwrap: Can't find source path /no/such: No such file or directory."
    )
    assert not (work / "ran.txt").exists()
