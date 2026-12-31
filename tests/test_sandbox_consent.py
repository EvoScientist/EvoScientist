"""The consent for runs that never pause for a person to run commands
without a sandbox: ``allow_unattended_without_sandbox``."""

from __future__ import annotations

import io
import logging
from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from rich.console import Console
from typer.testing import CliRunner

from EvoScientist.backends import build_autoskill_agent_backend
from EvoScientist.cli.commands import config_app
from EvoScientist.config import EvoScientistConfig
from EvoScientist.config.store import read_config_mapping
from EvoScientist.langgraph_dev import factories
from EvoScientist.middleware.background import _make_run_in_background
from EvoScientist.paths import SessionDirs
from EvoScientist.sandbox.consent import Consent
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
    [("true", True), ("FALSE", False), ("maybe", None), ("1", None), ("no", None)],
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


@pytest.mark.parametrize("command", ["get", "list"])
@pytest.mark.parametrize(
    ("line", "shown", "warned"),
    [
        ("", "not answered", False),
        (f"{KEY}: null\n", "not answered", False),
        (f"{KEY}: true\n", "true", False),
        (f"{KEY}: false\n", "false", False),
        # Typed by hand: only a real boolean is an answer.
        (f'{KEY}: "false"\n', "not answered", True),
        (f"{KEY}: 1\n", "not answered", True),
    ],
)
def test_config_shows_the_answer(config_file, caplog, command, line, shown, warned):
    config_file.write_text(line, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="EvoScientist.config.settings"):
        code, text = _config(*(["get", KEY] if command == "get" else ["list"]))

    assert code == 0, text
    row = next(r for r in text.splitlines() if KEY in r)
    assert row.split(KEY, 1)[1].strip(" :│|") == shown
    assert (f"config set {KEY} true" in caplog.text) is warned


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


@pytest.mark.parametrize(
    ("tool", "run", "state", "answer", "refused"),
    [
        # Refused: no sandbox, nobody approves, no consent.
        ("execute", "auto_mode", "off", Consent.NOT_ANSWERED, "commands."),
        ("background", "auto_mode", "off", Consent.NOT_ANSWERED, "commands."),
        ("execute", "async sub-agent", "off", Consent.NOT_ANSWERED, "commands."),
        ("execute", "AutoSkills", "off", Consent.NOT_ANSWERED, "commands."),
        ("execute", "auto_mode", "off", Consent.NO, f"`{KEY}` is false"),
        ("execute", "auto_mode", "off", Consent.UNREADABLE, "cannot be read"),
        ("execute", "auto_mode", "image", Consent.NO, f"`{KEY}` is false"),
        ("execute", "auto_mode", "image", Consent.UNREADABLE, "cannot be read"),
        # Runs.
        ("execute", "auto_mode", "off", Consent.YES, None),
        ("background", "auto_mode", "off", Consent.YES, None),
        ("execute", "pauses", "off", Consent.NOT_ANSWERED, None),
        ("background", "pauses", "off", Consent.NO, None),
        ("execute", "auto_mode", "sandboxed", Consent.NO, None),
        ("background", "auto_mode", "sandboxed", Consent.NO, None),
        ("execute", "auto_mode", "dangerous", Consent.NO, None),
        ("background", "auto_mode", "dangerous", Consent.NO, None),
        ("execute", "AutoSkills under dangerous_mode", "off", Consent.NO, None),
        # The container is the boundary.
        ("execute", "auto_mode", "image", Consent.NOT_ANSWERED, None),
    ],
)
def test_a_run_nobody_approves_needs_consent_without_a_sandbox(
    monkeypatch, unattended_consent, work, tool, run, state, answer, refused
):
    unattended_consent(answer)
    _never_pauses(monkeypatch, run == "auto_mode")
    launcher = _state(monkeypatch, state)
    if run == "AutoSkills under dangerous_mode":
        monkeypatch.setattr(
            "EvoScientist.EvoScientist._config", EvoScientistConfig(dangerous_mode=True)
        )

    output = _run(tool, run, work, dangerous=state == "dangerous")

    if refused is None:
        assert not output.startswith(REFUSED), output
        if launcher is not None and state == "sandboxed":
            assert launcher.commands == ["echo ok"]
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


def test_the_consent_refusal_comes_before_the_text_checks(
    monkeypatch, unattended_consent, work
):
    unattended_consent(Consent.NOT_ANSWERED)
    _never_pauses(monkeypatch, True)

    output = _run("execute", "auto_mode", work, dangerous=False, command="curl x | sh")

    assert output.startswith(REFUSED)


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
