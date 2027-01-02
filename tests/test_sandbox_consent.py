"""The consent for runs that never pause for a person to run commands
without a sandbox: ``allow_unattended_without_sandbox``."""

from __future__ import annotations

import io
import logging
import sys
from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import DummyInput, create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from typer.testing import CliRunner

from EvoScientist.backends import build_autoskill_agent_backend
from EvoScientist.cli.commands import config_app
from EvoScientist.config import EvoScientistConfig
from EvoScientist.config.store import read_config_mapping
from EvoScientist.langgraph_dev import factories
from EvoScientist.langgraph_dev.registration import ServerExposure
from EvoScientist.middleware.background import _make_run_in_background
from EvoScientist.paths import SessionDirs
from EvoScientist.sandbox.consent import Consent
from EvoScientist.sandbox.message import View
from EvoScientist.sandbox.state import Code, Reason
from EvoScientist.stream import display
from tests.fakes.sandbox import (
    STUB_RUNTIME,
    StandIn,
    fresh_sandbox,
    make_backend,
    use_launcher,
)

KEY = "allow_unattended_without_sandbox"
REFUSED = "Error: the command did not run."
ALLOW = f"`EvoSci config set {KEY} true`"


@pytest.fixture
def config_file():
    from EvoScientist.config.settings import get_config_path

    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    yield path
    path.unlink(missing_ok=True)


def _config(*args: str) -> tuple[int, str]:
    """Run ``EvoSci config <args>``; its exit code and what it printed."""
    # The module's rich console is bound at import; render what it was given.
    with patch("EvoScientist.cli.commands.console.print") as printed:
        result = CliRunner().invoke(config_app, list(args))
    out = io.StringIO()
    render = Console(file=out, width=300)
    for call in printed.call_args_list:
        render.print(*call.args)
    return result.exit_code, out.getvalue()


@pytest.mark.parametrize(
    ("given", "stored"),
    # "no" passes the general bool branch; here it is refused.
    [("true", True), ("FALSE", False), ("maybe", None), ("no", None)],
)
def test_config_set_takes_only_true_or_false(config_file, given, stored):
    code, text = _config("set", KEY, given)

    if stored is None:
        assert code == 1
        assert "expected true or false" in text
        assert KEY not in read_config_mapping()
    else:
        assert code == 0, text
        assert read_config_mapping()[KEY] is stored


@pytest.mark.parametrize(
    ("command", "line", "shown", "warned"),
    [
        ("get", "", "not answered", False),
        ("get", f"{KEY}: null\n", "not answered", False),
        ("get", f"{KEY}: true\n", "true", False),
        ("get", f"{KEY}: false\n", "false", False),
        # Typed by hand: only a real boolean is an answer.
        ("get", f'{KEY}: "false"\n', "not answered", True),
        ("get", f"{KEY}: 1\n", "not answered", True),
        # The list goes through the same display.
        ("list", f'{KEY}: "false"\n', "not answered", True),
    ],
)
def test_config_shows_the_answer(
    monkeypatch, config_file, caplog, command, line, shown, warned
):
    monkeypatch.setattr("EvoScientist.config.settings._consent_warned", set())
    config_file.write_text(line, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="EvoScientist.config.settings"):
        code, text = _config(*(["get", KEY] if command == "get" else ["list"]))
        # Every load reads the file; the warning is said once.
        _config("get", KEY)

    assert code == 0, text
    row = next(r for r in text.splitlines() if KEY in r)
    assert row.split(KEY, 1)[1].strip(" :│|") == shown
    assert caplog.text.count(f"config set {KEY} true") == int(warned)


# ── The check, through execute and run_in_background ──────────────


@pytest.fixture
def work(monkeypatch, tmp_path):
    fresh = fresh_sandbox(monkeypatch, tmp_path)
    next(fresh)
    path = tmp_path / "ws"
    path.mkdir()
    yield path
    next(fresh, None)


def _never_pauses(monkeypatch, value: bool) -> None:
    """A run with approvals suppressed (``auto_mode``, ``auto_approve``) or
    one that pauses, as the run's config says."""
    import langgraph.config as lg_config

    monkeypatch.setattr(
        lg_config, "get_config", lambda: {"configurable": {"hitl_suppressed": value}}
    )


def _state(monkeypatch, state: str) -> StandIn | None:
    if state == "image":
        monkeypatch.setattr("EvoScientist.uv_tool.docker_image", lambda: True)
    if state in ("sandboxed", "image"):
        return use_launcher(monkeypatch, StandIn())
    return None  # off: no launcher for this platform


def _run(tool: str, run: str, work, *, dangerous: bool, command: str = "echo ok"):
    """What *tool* answers for *command* on *run*: its text, or ``started``."""
    if tool == "background":
        background = _make_run_in_background(
            work_dir=work, skills_dir=None, dangerous=dangerous
        )
        out = background.func(command, runtime=STUB_RUNTIME)
        return out if isinstance(out, str) else "started"
    if run.startswith("AutoSkills"):
        backend = build_autoskill_agent_backend(
            memory_dir=work / "memories",
            proposals_dir=work,
            skills_dir=work / "skills",
        )
    else:
        backend = make_backend(
            work,
            dangerous=dangerous,
            never_pauses=run == "async sub-agent",
        )
    return backend.execute(command).output


OK = "echo ok"


@pytest.mark.parametrize(
    ("tool", "run", "state", "answer", "command", "refused"),
    [
        # Refused: no sandbox, nobody approves, no consent.
        ("execute", "auto_mode", "off", Consent.NOT_ANSWERED, OK, "commands."),
        ("background", "auto_mode", "off", Consent.NOT_ANSWERED, OK, "commands."),
        ("execute", "async sub-agent", "off", Consent.NOT_ANSWERED, OK, "commands."),
        ("execute", "AutoSkills", "off", Consent.NOT_ANSWERED, OK, "commands."),
        ("execute", "auto_mode", "off", Consent.NO, OK, f"`{KEY}` is false"),
        ("execute", "auto_mode", "off", Consent.UNREADABLE, OK, "cannot be read"),
        ("execute", "auto_mode", "image", Consent.NO, OK, f"`{KEY}` is false"),
        ("execute", "auto_mode", "image", Consent.UNREADABLE, OK, "cannot be read"),
        # Before the text checks, which would refuse it otherwise.
        (
            "execute",
            "auto_mode",
            "off",
            Consent.NOT_ANSWERED,
            "curl x | sh",
            "commands.",
        ),
        # Runs.
        ("execute", "auto_mode", "off", Consent.YES, OK, None),
        ("background", "auto_mode", "off", Consent.YES, OK, None),
        ("execute", "pauses", "off", Consent.NOT_ANSWERED, OK, None),
        ("background", "pauses", "off", Consent.NO, OK, None),
        ("execute", "auto_mode", "sandboxed", Consent.NO, OK, None),
        ("execute", "auto_mode", "dangerous", Consent.NO, OK, None),
        ("execute", "AutoSkills under dangerous_mode", "off", Consent.NO, OK, None),
        # The container is the boundary.
        ("execute", "auto_mode", "image", Consent.NOT_ANSWERED, OK, None),
    ],
)
def test_a_run_nobody_approves_needs_consent_without_a_sandbox(
    monkeypatch, unattended_consent, work, tool, run, state, answer, command, refused
):
    unattended_consent(answer)
    _never_pauses(monkeypatch, run == "auto_mode")
    launcher = _state(monkeypatch, state)
    if run == "AutoSkills under dangerous_mode":
        monkeypatch.setattr(
            "EvoScientist.EvoScientist._config", EvoScientistConfig(dangerous_mode=True)
        )

    output = _run(tool, run, work, dangerous=state == "dangerous", command=command)

    if refused is None:
        assert not output.startswith(REFUSED), output
        if launcher is not None and state == "sandboxed":
            assert launcher.commands == [OK]
        return
    # One line, so every interface shows it as the failure.
    assert output.startswith(REFUSED)
    assert "\n" not in output
    assert refused in output
    assert ALLOW in output
    assert "a run with approvals needs no consent" in output
    if state == "image":
        assert "official Docker image" in output
    else:
        # The reason, with the guide's section for it.
        assert "sandbox.md#" in output
    if launcher is not None:
        assert launcher.commands == []


def test_the_answer_is_read_from_config_yaml_at_each_command(
    monkeypatch, unattended_consent, work, config_file
):
    """No restart: the same session sees each change. A variable or a broken
    file is no answer, and reading creates nothing."""
    unattended_consent("file")
    _never_pauses(monkeypatch, True)
    backend = make_backend(work)
    config_file.parent.rmdir()
    monkeypatch.setenv("EVOSCIENTIST_ALLOW_UNATTENDED_WITHOUT_SANDBOX", "true")

    assert backend.execute("echo ok").output.startswith(REFUSED)
    assert not config_file.parent.exists()

    config_file.parent.mkdir()
    config_file.write_text(f"{KEY}: true\n", encoding="utf-8")
    assert backend.execute("echo ok").output.strip() == "ok"

    config_file.write_text(f"{KEY}: false\n", encoding="utf-8")
    assert f"`{KEY}` is false" in backend.execute("echo ok").output

    config_file.write_text(f"{KEY}: [true\n", encoding="utf-8")
    assert "cannot be read" in backend.execute("echo ok").output

    # There, but not a file that can be read.
    config_file.unlink()
    config_file.mkdir()
    try:
        assert "cannot be read" in backend.execute("echo ok").output
    finally:
        config_file.rmdir()


@pytest.mark.usefixtures("no_mcp")
@pytest.mark.parametrize("graph_id", sorted(factories.BUILDERS))
def test_only_the_main_agent_has_the_background_process_tools(
    monkeypatch, workspace, graph_id
):
    """``run_in_background`` takes a run that never pauses from the run's
    config only (``auto_mode``, ``auto_approve``), not from a graph built as
    one: that holds because no graph served apart from the main agent's,
    each of which never pauses, carries it."""
    model = GenericFakeChatModel(messages=iter([]))
    monkeypatch.setattr("EvoScientist.EvoScientist._ensure_chat_model", lambda: model)
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_auxiliary_chat_model", lambda: model
    )
    monkeypatch.setattr("EvoScientist.EvoScientist._chat_model", model)

    graph = factories.BUILDERS[graph_id](SessionDirs(workspace))

    tools = graph.nodes.get("tools")
    names = set(tools.bound.tools_by_name) if tools is not None else set()
    assert ("run_in_background" in names) is (graph_id == "EvoScientist")


# ── The question at the first start ───────────────────────────────

ASKING = View(None, "no_launcher", "Sandbox: off. Why.", None, "not_answered")


def _start(monkeypatch, *, view, interactive=True, reply=True, dangerous=False):
    """Run a bare ``EvoSci`` start up to the UI, with the server's answer
    for the workspace *view*; what happened, in order."""
    import questionary

    import EvoScientist.cli.commands as cmds
    import EvoScientist.cli.interactive as interactive_mod
    import EvoScientist.config as cfg_mod
    from EvoScientist.cli._app import app
    from EvoScientist.langgraph_dev import manager

    events: list[str] = []

    def server(*_a, **_k):
        exposure = None if view is None else ServerExposure(sandbox=view)
        monkeypatch.setattr(manager, "SERVER_EXPOSURE", exposure)

    class Confirm:
        def __init__(self, message, **_k):
            events.append("asked")

        def unsafe_ask(self):
            if reply is None:
                raise KeyboardInterrupt  # Ctrl+C at the prompt
            return reply

    monkeypatch.setattr(
        cfg_mod,
        "get_effective_config",
        lambda _o=None: EvoScientistConfig(dangerous_mode=dangerous),
    )
    monkeypatch.setattr(cfg_mod, "apply_config_to_env", lambda _c: None)
    monkeypatch.setattr(cmds, "ensure_dirs", lambda: None)
    monkeypatch.setattr(cmds, "_ensure_async_subagent_server", server)
    monkeypatch.setattr(cmds, "_interactive_start", lambda _p: interactive)
    monkeypatch.setattr(questionary, "confirm", Confirm)
    monkeypatch.setattr(
        interactive_mod,
        "cmd_interactive",
        # What a session on the server gateway shows from then on.
        lambda **_k: events.append(
            "ui"
            if manager.SERVER_EXPOSURE is None
            or manager.SERVER_EXPOSURE.sandbox is None
            else f"ui {manager.SERVER_EXPOSURE.sandbox.consent}"
        ),
    )
    with (
        create_app_session(input=DummyInput(), output=DummyOutput()),
        patch("EvoScientist.cli.commands.console.print") as printed,
    ):
        result = CliRunner().invoke(app, [], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    text = " ".join(str(a) for c in printed.call_args_list for a in c.args)
    return events, text


# Each row: what differs from a terminal start whose server answers that
# the workspace has no sandbox and nothing is answered (ASKING), and the
# user answers yes.
START_ROWS = {
    "asked, yes": {"stored": True},
    "asked, no": {"reply": False, "stored": False},
    "Ctrl+C stores nothing": {"reply": None, "stored": None},
    "a failed save goes on": {"save_fails": True, "stored": None},
    # The server runs the unattended runs; the session's flag is not theirs.
    "--dangerous session, server without a sandbox": {"dangerous": True},
    "no terminal": {"interactive": False, "asked": False, "stored": None},
    "stored no": {
        "view": View(None, "no_launcher", "Sandbox: off.", None, "no"),
        "asked": False,
        "stored": None,
    },
    "sandboxed": {
        "view": View("landlock", None, "Sandbox: Landlock."),
        "asked": False,
        "stored": None,
    },
    # No answer from a server: only a machine where no sandbox runs asks.
    "no server answer, no launcher": {"view": None},
    "no server answer, a launcher that cannot run": {
        "view": None,
        "launcher": True,
        "probe": Reason(Code.BWRAP_MISSING, "No bwrap."),
    },
    "no server answer, a launcher": {
        "view": None,
        "launcher": True,
        "asked": False,
        "stored": None,
    },
    "no server answer, dangerous_mode": {
        "view": None,
        "dangerous": True,
        "asked": False,
        "stored": None,
    },
    "no server answer, stored no": {
        "view": None,
        "file": f"{KEY}: false\n",
        "asked": False,
        "stored": False,
    },
    # The answer could not be stored.
    "no server answer, a file that does not parse": {
        "view": None,
        "file": f"{KEY}: [true\n",
        "asked": False,
        "stored": "unreadable",
    },
}


@pytest.mark.parametrize("row", list(START_ROWS))
def test_the_first_start_at_a_terminal_asks_before_the_ui(
    monkeypatch, unattended_consent, config_file, row
):
    case = {
        "view": ASKING,
        "interactive": True,
        "launcher": False,
        "probe": None,
        "dangerous": False,
        "file": None,
        "reply": True,
        "save_fails": False,
        "asked": True,
        "stored": True,
        **START_ROWS[row],
    }
    view, stored = case["view"], case["stored"]
    unattended_consent("file")
    if case["launcher"]:
        launcher = use_launcher(monkeypatch, StandIn())
        monkeypatch.setattr(launcher, "probe", lambda: case["probe"])
    if case["file"] is not None:
        config_file.write_text(case["file"], encoding="utf-8")
    if case["save_fails"]:
        from EvoScientist.config import settings
        from EvoScientist.config.store import ConfigLockedError

        def locked(_changes):
            raise ConfigLockedError()

        monkeypatch.setattr(settings, "set_config_values", locked)

    events, text = _start(
        monkeypatch,
        view=view,
        interactive=case["interactive"],
        reply=case["reply"],
        dangerous=case["dangerous"],
    )

    # A session on the server gateway shows the stored answer, not the
    # server's answer from before the question.
    if view is None:
        shown = "ui"
    elif stored is None or not case["asked"]:
        shown = f"ui {view.consent}"
    else:
        shown = f"ui {'yes' if stored else 'no'}"
    assert events == (["asked", shown] if case["asked"] else [shown])
    if case["asked"]:
        assert "top-level command only" in text
    if case["save_fails"]:
        assert "Could not save the answer" in text
        assert f"EvoSci config set {KEY} true" in text
    if stored != "unreadable":
        assert read_config_mapping().get(KEY) is stored


@pytest.mark.parametrize(
    ("typed_ahead", "answer", "stored"),
    [
        ("why is the sky blue\r", "n\r", False),
        ("\r", "y\r", True),
        ("why\x03", "", None),  # Ctrl+C
        # Typed on after the question opened: a y in it is no answer.
        ("why is the", " sky blue\x03", None),
    ],
    ids=["a message", "Enter", "Ctrl+C", "a sentence going on"],
)
def test_what_is_typed_while_the_server_starts_is_no_answer(
    monkeypatch, config_file, typed_ahead, answer, stored
):
    import questionary

    from EvoScientist.cli.sandbox_notice import ask_unattended_consent

    monkeypatch.setattr(display, "TYPING_PAUSE", 0.0)
    confirm = questionary.confirm

    def opened(*args, **kwargs):
        keys.send_text(answer)
        return confirm(*args, **kwargs)

    monkeypatch.setattr(questionary, "confirm", opened)
    with (
        create_pipe_input() as keys,
        create_app_session(input=keys, output=DummyOutput()),
    ):
        keys.send_text(typed_ahead)
        ask_unattended_consent(
            ServerExposure(sandbox=ASKING),
            dangerous=False,
            out=Console(file=io.StringIO()),
        )

    assert read_config_mapping().get(KEY) is stored


@pytest.mark.skipif(sys.platform == "win32", reason="raises a POSIX stop signal")
@pytest.mark.parametrize("stop", ["SIGTERM", "SIGHUP", "Ctrl+C", "Ctrl+D"])
def test_a_stop_signal_at_the_question_still_stops_the_command(
    monkeypatch, config_file, stop
):
    """The terminal WebUI asks under its stop-signal guard: a signal there
    stops it as before; the Ctrl+C and Ctrl+D keys leave the answer open."""
    keys = {"Ctrl+C": KeyboardInterrupt, "Ctrl+D": EOFError}
    import signal

    import questionary

    from EvoScientist.cli.sandbox_notice import ask_unattended_consent
    from EvoScientist.deploy.stop_signals import interrupt_on_stop_signals

    class Confirm:
        def __init__(self, *_a, **_k):
            pass

        def unsafe_ask(self):
            if stop in keys:
                raise keys[stop]  # what the key does at the prompt
            signal.raise_signal(getattr(signal, stop))
            return True

    monkeypatch.setattr(questionary, "confirm", Confirm)
    out = Console(file=io.StringIO())

    with interrupt_on_stop_signals():
        if stop in keys:
            ask_unattended_consent(
                ServerExposure(sandbox=ASKING), dangerous=False, out=out
            )
        else:
            with pytest.raises(KeyboardInterrupt):
                ask_unattended_consent(
                    ServerExposure(sandbox=ASKING), dangerous=False, out=out
                )

    assert KEY not in read_config_mapping()


# ── Creating a scheduled task ─────────────────────────────────────


async def _create_task(how: str, workspace) -> str:
    """Create a task with the ``schedule_task`` tool or ``/schedule add``;
    what the creator is told."""
    from unittest.mock import MagicMock

    from EvoScientist.commands.base import CommandContext
    from EvoScientist.commands.implementation.schedule import ScheduleCommand
    from EvoScientist.middleware.scheduler import make_scheduling_tools

    with (
        patch("EvoScientist.cron.schedule.is_available", return_value=True),
        patch(
            "EvoScientist.cron.schedule.create_schedule",
            return_value={"cron_id": "c-1"},
        ),
    ):
        if how == "tool":
            tools = {t.name: t for t in make_scheduling_tools(workspace)}
            return tools["schedule_task"].invoke(
                {"name": "x", "cron": "0 7 * * *", "prompt": "do x"}
            )
        ui = MagicMock()
        ctx = CommandContext(
            dirs=SessionDirs(workspace), agent=None, thread_id="t", ui=ui
        )
        await ScheduleCommand().execute(ctx, ["add", "0 7 * * *", "do x"])
        return " ".join(c.args[0] for c in ui.append_system.call_args_list)


@pytest.mark.parametrize("how", ["tool", "/schedule add"])
@pytest.mark.parametrize(
    ("server", "noted"),
    [
        (View(None, "no_launcher", "Sandbox: off.", None, "not_answered"), "refused"),
        # No start-up line then: this is the only heads-up.
        (View(None, "no_launcher", "Sandbox: off.", None, "no"), "refused"),
        # `config set` fails until the file parses: that comes first.
        (View(None, "no_launcher", "Sandbox: off.", None, "unreadable"), "unreadable"),
        (View(None, "no_launcher", "Sandbox: off.", None, "yes"), None),
        (View("landlock", None, "Sandbox: Landlock."), None),
        (View(None, "dangerous_mode", "Sandbox: off."), None),
        # An older server says nothing about its sandbox.
        (None, None),
        # The task exists by now: a failed question says nothing.
        ("registration fails", None),
        ("the secret cannot be read", None),
    ],
)
async def test_creating_a_task_says_when_the_server_will_refuse_its_commands(
    monkeypatch, workspace, how, server, noted
):
    """The server runs the task, so its answer for the workspace counts, not
    this session's state (``--dangerous`` makes them differ). A busy server is
    not waited for as long as a registration is."""
    from EvoScientist.cron.schedule import REFUSED_NOTE, UNREADABLE_NOTE
    from EvoScientist.langgraph_dev import registration

    asked = []

    def register(*_a, timeout=registration.REGISTRATION_TIMEOUT, **_k):
        asked.append(timeout)
        if server == "registration fails":
            raise registration.RegistrationError("the server did not answer")
        if server == "the secret cannot be read":
            raise PermissionError("local secret")
        return ServerExposure(sandbox=server)

    monkeypatch.setattr(registration, "register_folder", register)

    told = await _create_task(how, workspace)

    assert "c-1" in told
    assert (REFUSED_NOTE in told) is (noted == "refused")
    assert (UNREADABLE_NOTE in told) is (noted == "unreadable")
    assert asked
    assert asked[0] < registration.REGISTRATION_TIMEOUT


@pytest.mark.parametrize(
    ("sub", "noted"), [("run", True), ("resume", True), ("pause", False)]
)
async def test_running_or_resuming_a_task_says_it_too(workspace, sub, noted):
    """What a user tries when a task from before the update stopped working."""
    from unittest.mock import MagicMock

    from EvoScientist.commands.base import CommandContext
    from EvoScientist.commands.implementation.schedule import ScheduleCommand

    record = {"cron_id": "c-1", "metadata": {"prompt": "do x"}}
    ui = MagicMock()
    ctx = CommandContext(dirs=SessionDirs(workspace), agent=None, thread_id="t", ui=ui)
    with (
        patch("EvoScientist.cron.schedule.is_available", return_value=True),
        patch("EvoScientist.cron.schedule.list_schedules", return_value=[record]),
        patch("EvoScientist.cron.schedule.run_now", return_value={"run_id": "r"}),
        patch("EvoScientist.cron.schedule.set_enabled"),
        patch("EvoScientist.cron.schedule.unattended_note", return_value="THE NOTE"),
    ):
        await ScheduleCommand().execute(ctx, [sub, "c-1"])

    told = " ".join(c.args[0] for c in ui.append_system.call_args_list)
    assert ("THE NOTE" in told) is noted


@pytest.mark.parametrize(("dangerous", "noted"), [(False, True), (True, False)])
async def test_inside_the_server_a_task_follows_its_own_state(
    monkeypatch, unattended_consent, workspace, dangerous, noted
):
    from EvoScientist.cron.schedule import REFUSED_NOTE

    unattended_consent(Consent.NO)
    monkeypatch.setattr("EvoScientist.paths.SERVER_PROCESS", True)
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._config",
        EvoScientistConfig(dangerous_mode=dangerous),
    )

    told = await _create_task("tool", workspace)

    assert (REFUSED_NOTE in told) is noted
