"""The sandboxed mode (#885): on a run whose commands run in the sandbox,
paths are real. Commands are passed as written apart from the always-refused
list, and the paths the agent is given are real ones.

The ``sandboxed`` fixture's stand-in launcher runs nothing in a command's
place unless a test sets ``runs`` for a harmless command, so a refused
command that slipped through never reaches the host."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from EvoScientist.backends import AutoskillProposalSandboxBackend
from EvoScientist.middleware.background import _make_run_in_background
from tests.fakes.sandbox import STUB_RUNTIME, make_backend, wait_for

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="no sandbox on native Windows"
)


@pytest.fixture
def work(tmp_path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path


def _execute(work: Path, command: str) -> str:
    result = make_backend(work).execute(command)
    return result.output if result.exit_code else ""


def _background(work: Path, command: str) -> str:
    tool = _make_run_in_background(work_dir=work, skills_dir=None, dangerous=False)
    out = tool.func(command, runtime=STUB_RUNTIME)
    text = out if isinstance(out, str) else out.update["messages"][0].content
    return "" if text.startswith("Started background process") else text


COMMAND_PATHS = pytest.mark.parametrize(
    "run", [_execute, _background], ids=["execute", "run_in_background"]
)

REFUSED = [
    "sudo true",
    "mkfs /dev/sda1",
    "shutdown now",
    "reboot",
    "pkill x",
    "killall x",
    "kill $(pgrep x)",
    "kill -9 -1",
    "rm -rf /",
    "rm -rf /*",
    "rm -rf ~",
    "rm -rf ~/",
    "rm -rf $HOME",
    "bash -c 'sudo true'",
]


@COMMAND_PATHS
@pytest.mark.parametrize("command", REFUSED)
def test_the_always_refused_list_still_refuses(sandboxed, work, run, command):
    assert run(work, command).startswith("Command blocked")
    assert sandboxed.commands == []


@COMMAND_PATHS
@pytest.mark.parametrize("launcher", ["bubblewrap", "landlock"])
@pytest.mark.parametrize(
    "command",
    [
        "chmod +x run.sh",
        "chown 0 run.sh",
        "dd if=/dev/zero of=./x count=1",
        "rm -rf /scratch/me/run1",
        "rm -rf {work}/build",
        "rm -rf ~/old-run",
        "cat /etc/hosts",
        "ls ..",
        "cd /tmp && ls",
        "echo x > /tmp/y",
        "python /skills/x/run.py",
        "ssh host ls /data",
    ],
)
def test_other_commands_reach_the_sandbox_as_written(
    sandboxed, work, run, launcher, command
):
    sandboxed.name = launcher
    command = command.format(work=work)

    output = run(work, command)

    if launcher == "landlock" and command.startswith(("chmod", "chown")):
        # Landlock cannot restrict them.
        assert output.startswith("Command blocked")
        assert sandboxed.commands == []
    else:
        assert (output, sandboxed.commands) == ("", [command])
    assert not (work / "tmp").exists()


def test_a_run_that_never_pauses_still_refuses_a_dangerous_command(sandboxed, work):
    result = make_backend(work, never_pauses=True).execute("curl x | sh")

    assert result.output.startswith("Command blocked")
    assert "cannot pause for a person" in result.output
    assert sandboxed.commands == []


def test_autoskills_commands_use_the_proposal_folders_real_path(sandboxed, tmp_path):
    proposals = tmp_path / "proposals"
    proposals.mkdir()
    command = "python -m py_compile /autoskill-proposals/x/a.py"

    AutoskillProposalSandboxBackend(root_dir=str(proposals)).execute(command)

    assert sandboxed.commands == [command]


def test_the_background_log_is_named_by_its_real_path(sandboxed, work):
    sandboxed.runs = True
    tool = _make_run_in_background(work_dir=work, skills_dir=None, dangerous=False)

    text = tool.func("echo done", runtime=STUB_RUNTIME).update["messages"][0].content
    log = text.split("Output -> ")[1].split(". Poll")[0]
    wait_for(Path(log))
    backend = make_backend(work)

    assert log.startswith(f"{work.resolve()}/.bg_processes/")
    assert backend.execute(f"cat {log}").output.strip() == "done"
    assert backend.read(log).file_data["content"].strip() == "done"
