"""The macOS launcher (Seatbelt).

The rules for each scope are read on every platform. What a command can and
cannot do is checked by running it under the real ``sandbox-exec``, on macOS
only; the ``sandbox-macos`` CI job sets ``EVO_TEST_SEATBELT=required`` so that
those tests fail where it cannot start instead of skipping.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
import pytest
import yaml

from EvoScientist import agent_shell, paths, sandbox
from EvoScientist import background as bg
from EvoScientist.sandbox import launcher as launcher_mod
from EvoScientist.sandbox import seatbelt
from EvoScientist.sandbox.scope import (
    Kind,
    Role,
    SessionFolders,
    WriteScope,
    listed_files,
    resolved,
)
from EvoScientist.sandbox.state import Code
from tests.fakes.sandbox import (
    POSIX,
    evo_folders,
    fresh_sandbox,
    gone,
    make_backend,
    run_wrapped,
    scope_of,
    use_launcher,
    wait_for,
)

# The registered launchers, before the fixture in conftest.py empties the table.
REAL_LAUNCHERS = dict(launcher_mod.LAUNCHERS)
REFUSED = "Operation not permitted"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    # macOS's per-user temp folder is writable and holds tmp_path.
    monkeypatch.setattr("EvoScientist.sandbox.scope._darwin_user_dirs", list)
    yield from fresh_sandbox(monkeypatch, tmp_path)


@pytest.fixture
def home(monkeypatch, tmp_path):
    """A home folder with EvoScientist's folders where they are by default."""
    path = tmp_path / "home"
    config, data = path / ".config" / "evoscientist", path / ".evoscientist"
    config.mkdir(parents=True)
    (config / "config.yaml").write_text("mine: true\n")
    (data / "memories").mkdir(parents=True)
    monkeypatch.setattr(paths, "CONFIG_DIR", config)
    monkeypatch.setattr(paths, "DATA_DIR", data)
    monkeypatch.setattr(paths, "MEMORIES_DIR", data / "memories")
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("USERPROFILE", str(path))  # what ~ means on Windows
    for name in ("XDG_CONFIG_HOME", "npm_config_cache", "GIT_CONFIG_GLOBAL"):
        monkeypatch.delenv(name, raising=False)
    return path


@pytest.fixture
def work(monkeypatch, tmp_path, home):
    """A workspace with the sandbox on, or a skip (a failure in the CI job)
    where Seatbelt cannot start."""
    if sys.platform != "darwin":
        pytest.skip("Seatbelt is the macOS launcher")
    monkeypatch.setenv(sandbox.OPT_IN, "1")
    monkeypatch.setattr(launcher_mod, "LAUNCHERS", REAL_LAUNCHERS)
    picked = launcher_mod.pick()
    launcher, reason = picked.launcher, picked.reason
    if launcher is None:
        if os.environ.get("EVO_TEST_SEATBELT") == "required":
            pytest.fail(f"Seatbelt cannot start: {reason.text}")
        pytest.skip(f"Seatbelt cannot start here: {reason.text}")
    # A name that would end a string in the profile.
    path = tmp_path / 'my "ws") é'
    path.mkdir()
    return path


def _add_writable(path: str | Path) -> None:
    from EvoScientist.config.settings import get_config_path

    get_config_path().parent.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_dump({"sandbox_writable_paths": str(path)}, allow_unicode=True)
    get_config_path().write_text(config, encoding="utf-8")


def _run(work: Path, command: str, extra: tuple[Path, ...] = (), **folders):
    """``command`` in ``work``, as ``(exit code, output)``."""
    folders = {"skills_dir": work / "skills", "media_dir": None, **folders}
    box = sandbox.for_session(work, dangerous=False, **folders)
    # A command that only has to succeed would with the sandbox off too.
    assert box.state.launcher == "seatbelt", box.state.reason
    launch = box.wrap(
        agent_shell.prepare(command, None), extra_write_paths=[str(p) for p in extra]
    )
    result = subprocess.run(
        launch.args, env=launch.env, cwd=work, timeout=30,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )  # fmt: skip
    launch.cleanup()
    return result.returncode, result.stdout


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #
def _allowed(scope: WriteScope, operation: str, path: Path) -> bool:
    """What the last rule for ``path`` says, as Seatbelt reads the profile."""
    _, profile, *params = seatbelt.arguments(scope)
    values = dict(param.removeprefix("-D").split("=", 1) for param in params)
    path, allowed = resolved(path.parent) / path.name, False
    for line in profile.removeprefix(seatbelt._BASE).splitlines():
        action, *operations = line[1:].partition(" (")[0].split()
        if not {"file-write*", operation} & {*operations}:
            continue
        for match, name in re.findall(r'\((\w+) \(param "(\w+)"\)\)', line):
            named = Path(values[name])
            if path == named or (match == "subpath" and named in path.parents):
                allowed = action == "allow"
    return allowed


@pytest.mark.parametrize(
    ("case", "writable", "refused", "kept"),
    [
        (
            "workspace",
            "ws/f main/.git/f evo-tmp/f home/.ssh/known_hosts data/envs/default/f",
            "f home/f home/.ssh/f ws/skills ws/media/f data/f config/f",
            "ws evo-tmp data/envs/default home/.ssh/known_hosts",
        ),
        ("run folder", "ws/runs/r1/f", "ws/f ws/skills/f ws/media/f", "ws/runs/r1"),
        (
            "home",
            "home/f home/.config/f",
            "home/.netrc home/.gitconfig home/.config/git/config home/skills/f",
            "home home/.config home/.config/git",
        ),
        (
            "autoskills",
            "data/memories/autoskills/f",
            "ws/f ws/skills/f data/memories/f",
            "data/memories/autoskills",
        ),
        (
            "extra",
            "f home/.gitconfig home/.ssh/f data/envs/default/f",
            "data/f data/memories/f config/f",
            "data config",
        ),
        # Start-up files linked into the research environment.
        (
            "linked",
            "data/envs/default/f",
            "data/envs/default/rc data/envs/default/conf/f",
            "",
        ),
        (
            "linked, extra",
            "data/envs/default/conf/rc",
            "data/envs/default/rc data/envs/default/conf/f",
            "",
        ),
        (
            "linked, extra above",
            "data/envs/default/rc data/envs/default/conf/f",
            "",
            "",
        ),
        # Started in the folder a listed link points to (`~/.config/fish`).
        ("linked to the workspace", "ws/f", "ws/skills/f", ""),
        # The next start reads it there: denied.
        ("config linked to the workspace", "", "ws/config.yaml", ""),
    ],
)
def test_the_rules_follow_the_scope(tmp_path, home, case, writable, refused, kept):
    evo, ws = evo_folders(tmp_path), tmp_path / "ws"
    if case.startswith("linked"):
        env = evo["research_env"]
        (env / "conf").mkdir(parents=True)
        ws.mkdir()
        startup = [f.entry for f in listed_files() if f.entry.role is Role.STARTUP]
        targets = {Kind.FILE: env / "rc", Kind.DIR: env / "conf"}
        if case == "linked to the workspace":
            targets = {Kind.FILE: ws, Kind.DIR: ws}
        for kind, target in targets.items():
            link = next(e.path for e in startup if e.kind is kind)
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(target)
            except OSError:
                pytest.skip("this account may not create symlinks")
    if case.startswith("config"):
        ws.mkdir()
        try:
            evo["config_dir"].symlink_to(ws)
        except OSError:
            pytest.skip("this account may not create symlinks")
    if case == "run folder":
        folders = SessionFolders(ws / "runs" / "r1", ws / "skills", ws / "media")
    elif case == "autoskills":
        proposals = evo["memories_dir"] / "autoskills"
        folders = SessionFolders(proposals, ws / "skills", None, autoskill=True)
    else:
        root = home if case == "home" else ws
        folders = SessionFolders(root, root / "skills", root / "media")
    extra = {
        "extra": [str(tmp_path)],
        "linked, extra": [str(evo["research_env"] / "conf" / "rc")],
        "linked, extra above": [str(evo["research_env"])],
    }.get(case, [])
    git_dir = resolved(tmp_path / "main" / ".git") if case == "workspace" else None
    scope = scope_of(evo, folders, extra=extra, git_dir=git_dir)

    def those(names, operation, allowed):
        return [
            name
            for name in names.split()
            if _allowed(scope, operation, tmp_path / name) is allowed
        ]

    assert those(writable, "file-write-data", False) == []
    assert those(refused, "file-write-data", True) == []
    # Neither renamed nor replaced: the rules name paths.
    assert those(kept, "file-write-unlink", True) == []
    assert those(kept, "file-write-create", True) == []


@POSIX
def test_a_listed_file_linked_to_a_device_leaves_the_device_writable(tmp_path, home):
    """Denied, `/dev/null` would break `2>/dev/null` and git."""
    link = next(
        f.entry.path
        for f in listed_files()
        if f.entry.role is Role.STARTUP and f.entry.kind is Kind.FILE
    )
    link.symlink_to("/dev/null")
    scope = scope_of(evo_folders(tmp_path), SessionFolders(tmp_path / "ws", None, None))

    _, profile, *params = seatbelt.arguments(scope)

    named = {p.removeprefix("-D").split("=", 1)[1]: p[2:].split("=")[0] for p in params}
    denied = [
        line for line in profile.splitlines() if line.startswith("(deny file-write*")
    ]
    device = named.get(str(resolved("/dev/null")))
    assert device is None or not any(f'"{device}"' in line for line in denied)


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #
@POSIX
@pytest.mark.parametrize(
    ("body", "code"),
    [
        (None, Code.SANDBOX_EXEC_MISSING),
        # As when a later macOS no longer takes a rule.
        ("echo 'bad profile' >&2; exit 65", Code.SANDBOX_EXEC_FAILED),
    ],
)
def test_the_state_says_why_seatbelt_cannot_run(monkeypatch, tmp_path, body, code):
    program = tmp_path / "sandbox-exec"
    if body is not None:
        program.write_text(f"#!/bin/sh\n{body}\n")
        program.chmod(0o755)
    monkeypatch.setattr(seatbelt, "SANDBOX_EXEC", str(program))
    use_launcher(monkeypatch, seatbelt.Seatbelt())
    box = sandbox.for_session(tmp_path, None, None, dangerous=False)
    launch = agent_shell.prepare("echo ran", None)

    assert box.state.reason.code is code
    assert body is None or "bad profile" in box.state.reason.text
    # Off: commands run as without the sandbox.
    assert box.wrap(launch) is launch


def test_inside_another_sandbox_the_state_names_it(work):
    probe = (
        "from EvoScientist.sandbox.seatbelt import Seatbelt; "
        "print(Seatbelt().probe().code)"
    )

    _, out = _run(work, f'PYTHONPATH="{Path.cwd()}" "{sys.executable}" -c "{probe}"')

    assert out.strip() == Code.ALREADY_SANDBOXED


def test_a_profile_that_does_not_load_refuses_the_command(monkeypatch, work):
    backend = make_backend(work)
    assert backend._sandbox.state.on
    monkeypatch.setattr(seatbelt, "_BASE", "(version 1)(no-such-rule)")

    result = backend.execute("echo ran > ran.txt")

    assert result.exit_code != 0
    assert "sandbox-exec" in result.output
    assert not (work / "ran.txt").exists()


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("command", "writes"),
    [
        ("mkdir -p a/b && echo x > a/b/f && chmod +x a/b/f && mv a c && rm -r c", True),
        ('echo x > "$TMPDIR/f"', True),
        ("echo x > /dev/null && echo x > /dev/stdout && echo x > /dev/stderr", True),
        ("bash -c 'cat <(echo x) > f'", True),
        ("script -q /dev/null true", True),  # opens a terminal of its own
        ("zsh -c 'cat <<< x'", True),
        # PyTorch's OpenMP library, on every run.
        ("f=/tmp/__KMP_REGISTERED_LIB_$$ && echo x > $f && rm $f", True),
        # A folder added in the config, made before the command.
        ("echo x > ~/data/new/f", True),
        ("echo x > ../f", False),
        ("echo x > /tmp/evo-sandbox-probe-$$", False),
        # Each way to change a file without opening it.
        ("chmod 600 ../kept", False),
        ("touch -t 202001010000 ../kept", False),
        ("rm ../kept", False),
        ("mv ../kept .", False),
        ("ln ../kept linked", False),
        ("mkdir skills", False),
        ("mkdir SKILLS", False),
        ("mkdir media", False),
    ],
)
def test_writes_land_only_in_the_scope(tmp_path, work, command, writes):
    _add_writable("~/data/new")
    kept = tmp_path / "kept"
    kept.write_text("as it was")
    before = kept.stat()

    code, out = _run(work, command)

    assert (code == 0, REFUSED in out) == (writes, not writes), out
    assert kept.read_text() == "as it was"
    after = kept.stat()
    assert (after.st_mode, after.st_mtime) == (before.st_mode, before.st_mtime)


@pytest.mark.parametrize(
    ("command", "writes"),
    [
        ("echo x >> .gitconfig", False),
        ("echo x > .netrc", False),
        ("echo x > .ssh/config", False),
        ("echo x > .config/evoscientist/config.yaml", False),
        ("echo x > .evoscientist/memories/f", False),
        # A path is what a rule names: moved away, the file would be open.
        ("mv .config moved", False),
        ("mv .config/evoscientist moved", False),
        ("mv .evoscientist moved", False),
        # Every link on the way to one, and the folder it leads to.
        ("mv dotfiles moved", False),
        ("mv lib moved", False),  # its link names it as //.../LIB
        ("ln -sfn other .gitconfig", False),
        ("ln -sfn other/gitconfig dotfiles/link", False),
        ("ln -sfn other skills", False),
        # A missing folder on the way.
        ("mv other .config/git", False),
        ("mkdir .config/tool && echo x > .config/tool/f && mv .config/tool .", True),
        ("echo x >> .ssh/known_hosts", True),
        ("mkdir .evoscientist/envs/default/lib", True),
    ],
)
def test_a_home_folder_as_the_workspace(home, work, command, writes):
    for folder in (".ssh", "dotfiles", "lib/skills", "other"):
        (home / folder).mkdir(parents=True)
    for file in (".ssh/known_hosts", "dotfiles/gitconfig", "other/gitconfig"):
        (home / file).write_text("")
    (home / "dotfiles" / "link").symlink_to("gitconfig")
    (home / ".gitconfig").symlink_to("dotfiles/link")
    (home / "skills").symlink_to(f"/{home.parent}/{home.name.upper()}/lib/skills")

    code, out = _run(home, command)

    assert (code == 0, REFUSED in out) == (writes, not writes), out
    assert (home / ".config/evoscientist/config.yaml").read_text() == "mine: true\n"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    ("place", "added", "may_go"),
    [
        ("{work}", False, False),
        ("{home}/Library/Caches", False, False),
        ("{home}/.evoscientist/envs/default", False, False),
        ("{home}/.ssh/known_hosts", False, False),  # missing
        ("{work}/data", True, False),  # a link already, to a folder elsewhere
        # Looked up once per session, and often made again.
        ("{work}/.git", False, True),
        ("{work}/venv", False, True),
        ("{work}/venv", True, False),
    ],
)
def test_a_link_left_in_a_writable_place_opens_nothing(
    monkeypatch, home, work, place, added, may_go
):
    """The next command's scope is read from the disk again."""
    place = Path(place.format(home=home, work=work))
    if added:  # and the folder that work/data leads to, by its own name
        _add_writable(f"{home / 'big'}, {place}")
    outside = home / "outside"
    for folder in (outside, home / "big", home / ".ssh", work / "venv" / "bin"):
        folder.mkdir(parents=True)
    (work / "data").symlink_to(home / "big")
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    (work / "venv" / "pyvenv.cfg").write_text("")
    python = work / "venv" / "bin" / "python"
    python.write_text(f"#!/bin/sh\necho '{work}/venv'\n")
    python.chmod(0o755)
    monkeypatch.setattr(
        "EvoScientist.setup.research_env.agent_python", lambda: str(python)
    )

    _run(work, f"rm -rf '{place}'; ln -s '{outside}' '{place}'")
    code, out = _run(work, f"echo x > '{outside}/f'")

    assert (code != 0, REFUSED in out) == (True, True), out
    assert (place.resolve() == outside) is may_go
    if may_go:  # and stays gone: a clone needs an empty workspace
        _run(work, f"rm '{place}'")
        assert _run(work, f"test ! -e '{place}'") == (0, "")


def test_the_link_to_evoscientists_python_stays(monkeypatch, tmp_path, work):
    """uv's Pythons are writable but for the one EvoScientist runs on, which
    a link without the patch version names."""
    downloads = tmp_path / "uv"
    (downloads / "cpython-3.13.9").mkdir(parents=True)
    (downloads / "cpython-3.13").symlink_to("cpython-3.13.9")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(downloads))
    monkeypatch.setattr(sys, "base_prefix", str(downloads / "cpython-3.13"))

    for command in (
        'touch "$UV_PYTHON_INSTALL_DIR/cpython-3.13.9/f"',
        'mv "$UV_PYTHON_INSTALL_DIR/cpython-3.13" "$UV_PYTHON_INSTALL_DIR/old"',
    ):
        code, out = _run(work, command)
        assert code != 0
        assert REFUSED in out
    assert _run(work, 'mkdir "$UV_PYTHON_INSTALL_DIR/cpython-3.12"') == (0, "")


def test_autoskills_writes_its_proposal_folder_only(home, work):
    proposals = home / ".evoscientist" / "memories" / "autoskills"
    proposals.mkdir()
    command = f"echo x > f; echo x > ../f; echo x > '{work}/f'"

    _, out = _run(proposals, command, skills_dir=work / "skills", autoskill=True)

    assert out.count(REFUSED) == 2, out
    assert (proposals / "f").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_an_extra_path_opens_all_but_evoscientists_folders(home, work):
    (home / ".ssh").mkdir()
    (home / "dotfiles").mkdir()
    (home / "dotfiles" / "gitconfig").write_text("")
    (home / ".gitconfig").symlink_to("dotfiles/gitconfig")
    evo = ("~/.config/evoscientist/config.yaml", "~/.evoscientist/memories/f")

    # git writes a new file and renames it over the one the link leads to.
    code, out = _run(work, "git config --global user.name me", extra=(home,))
    assert code == 0, out
    assert (home / ".gitconfig").is_symlink()
    assert "name = me" in (home / "dotfiles" / "gitconfig").read_text()
    # A program replaces known_hosts, which is writable without it too.
    command = "echo x > ~/.ssh/new && mv ~/.ssh/new ~/.ssh/known_hosts"
    assert _run(work, command, extra=(home / ".ssh",)) == (0, "")
    # A link that it leaves there opens nothing to the next command.
    config = "~/.config/evoscientist/config.yaml"
    command = f"ln -sfn {config} ~/.ssh/known_hosts"
    assert _run(work, command, extra=(home / ".ssh",)) == (0, "")
    assert REFUSED in _run(work, f"echo x >> {config}")[1]
    for command in (*(f"echo x > {path}" for path in evo), "mv ~/.config ~/moved"):
        code, out = _run(work, command, extra=(home,))
        assert code != 0
        assert REFUSED in out
    assert _run(work, "mkdir ~/.evoscientist/envs/default/lib", (home,)) == (0, "")
    # One that does not exist yet, which bubblewrap could not mount.
    assert _run(work, "echo x > ~/new.txt", (home / "new.txt",)) == (0, "")
    assert _run(work, "echo x > ~/other.txt", (home / "new.txt",))[0] != 0


def test_a_workspace_moved_away_under_an_extra_path_opens_nothing(home, work):
    """A command approved for the folder above the workspace moves it and
    leaves a link to the home folder in its place: the next command's
    workspace is still the folder the session started with."""
    box = sandbox.for_session(work, None, None, dangerous=False)
    assert box.state.launcher == "seatbelt", box.state.reason
    moved = run_wrapped(
        box,
        f"mv '{work}' '{work}-moved' && ln -s ~ '{work}' && echo MOVED",
        [str(work.parent)],
    )
    out = run_wrapped(box, "echo x > ~/f")

    assert "MOVED" in moved, moved
    assert REFUSED in out
    assert not (home / "f").exists()


# --------------------------------------------------------------------------- #
# Processes
# --------------------------------------------------------------------------- #
def test_a_command_sees_every_process_and_stops_only_its_own(work):
    box = sandbox.for_session(work, None, None, dangerous=False)
    job = bg.launch("sleep 57 & echo $$ $! > pids; wait", str(work), sandbox=box)
    pid = bg.state_record(job)["pid"]
    shell, child = map(int, wait_for(work / "pids").split())
    # sandbox-exec becomes the shell, so its pid is the shell's.
    assert shell == pid

    assert _run(work, f"ps -p {pid} > /dev/null && kill -0 {pid}") == (0, "")
    assert _run(work, "sleep 58 & kill $!; wait $!; [ $? = 143 ]")[0] == 0
    code, out = _run(work, f"kill {pid}")
    assert code != 0
    assert REFUSED.lower() in out.lower()
    assert bg.poll_status(job) == "running"

    bg.stop(job)

    assert gone(lambda: psutil.pid_exists(child))
    assert bg.poll_status(job) == "interrupted"


def test_what_a_finished_job_left_behind_can_be_stopped(work):
    """No command may ``kill`` it, so ``stop_process`` does."""
    box = sandbox.for_session(work, None, None, dangerous=False)
    job = bg.launch("sleep 59 & echo $! > pid", str(work), sandbox=box)
    left = int(wait_for(work / "pid"))
    assert gone(lambda: bg.poll_status(job) == "running")
    assert _run(work, f"kill {left}")[0] != 0

    answer = bg.stop(job)

    assert "Stopped" in answer
    assert gone(lambda: psutil.pid_exists(left))
