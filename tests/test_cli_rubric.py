"""--rubric option: parsing, validation, overrides and exit code."""

from __future__ import annotations

import logging
import re
from itertools import pairwise

import pytest
import typer

from EvoScientist.cli.commands import (
    RUBRIC_UNMET_EXIT_CODE,
    _resolve_rubric_option,
    _rubric_exit_code,
    _rubric_exit_notice,
    _single_shot_agent_config,
)


def _plain(output: str) -> str:
    """CLI output without colour codes, which a CI terminal gets."""
    return re.sub(r"\x1b\[[0-9;]*m", "", output)


def test_no_option_means_no_rubric():
    assert _resolve_rubric_option(None, prompt=None) is None


def test_at_path_expands_the_home_directory(tmp_path, monkeypatch):
    (tmp_path / "c.md").write_text("- home", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # where Windows takes ~ from
    assert _resolve_rubric_option("@~/c.md", prompt="go") == "- home"


def test_missing_file_and_directory_are_refused(tmp_path):
    with pytest.raises(typer.BadParameter, match="could not read"):
        _resolve_rubric_option(f"@{tmp_path / 'nope.md'}", prompt="go")
    with pytest.raises(typer.BadParameter, match="could not read"):
        _resolve_rubric_option(f"@{tmp_path}", prompt="go")


@pytest.mark.parametrize(
    ("rubric", "result", "expected"),
    [
        (None, "needs_revision", None),
        ("- a", "satisfied", None),
        ("- a", "max_iterations_reached", RUBRIC_UNMET_EXIT_CODE),
        ("- a", None, RUBRIC_UNMET_EXIT_CODE),  # the run ended without a verdict
    ],
)
def test_exit_code(rubric, result, expected):
    assert _rubric_exit_code(rubric, result) == expected
    assert RUBRIC_UNMET_EXIT_CODE == 3


def test_background_dispatch_switch_also_covers_experts(tmp_path):
    from types import SimpleNamespace

    from EvoScientist.paths import Workspace
    from EvoScientist.subagents.expert_container_async import (
        build_expert_async_subagent_specs,
    )

    cfg = SimpleNamespace(enable_async_subagents=False)
    assert build_expert_async_subagent_specs(cfg, workspace=Workspace(tmp_path)) == []


def _invoke(monkeypatch, argv, config=None):
    """Run the CLI up to get_effective_config and return (overrides, result)."""
    from typer.testing import CliRunner

    import EvoScientist.config as cfg_mod
    from EvoScientist.cli._app import app

    captured: dict[str, object] = {}

    class _Stop(Exception):
        pass

    def _grab(overrides):
        captured["overrides"] = dict(overrides)
        if config is None:
            raise _Stop
        return config

    monkeypatch.setattr(cfg_mod, "get_effective_config", _grab)
    monkeypatch.setattr(cfg_mod, "apply_config_to_env", lambda _config: None)
    result = CliRunner().invoke(app, argv, catch_exceptions=True)
    return captured.get("overrides"), result


def test_the_process_config_keeps_the_users_background_dispatch(monkeypatch):
    overrides, _result = _invoke(monkeypatch, ["-p", "go", "--rubric", "- a"])
    assert "enable_async_subagents" not in overrides


def test_only_the_agents_copy_turns_background_dispatch_off():
    from EvoScientist.config import EvoScientistConfig

    config = EvoScientistConfig()
    agent_config = _single_shot_agent_config(config, "- a")
    assert agent_config is not config
    assert agent_config.enable_async_subagents is False
    assert config.enable_async_subagents is True
    assert _single_shot_agent_config(config, None) is config


def _single_shot(monkeypatch, tmp_path, *, load_agent, verdict=None):
    """Run ``-p go --rubric`` up to the agent load (or through a stubbed turn)."""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    import EvoScientist.cli.commands as cmd_mod
    import EvoScientist.cli.interactive as interactive_mod
    import EvoScientist.gateway as gateway_mod
    import EvoScientist.sessions as sessions_mod
    from EvoScientist.config import EvoScientistConfig
    from EvoScientist.langgraph_dev.manager import _server_config_fingerprint

    config = EvoScientistConfig(ui_backend="cli")
    seen: dict[str, object] = {"plain": _server_config_fingerprint(config)}

    @asynccontextmanager
    async def _checkpointer():
        yield MagicMock()

    gateways = SimpleNamespace(
        graph_gateway=SimpleNamespace(create_thread=AsyncMock(return_value="t1"))
    )
    seen["create_thread"] = gateways.graph_gateway.create_thread
    monkeypatch.setattr(
        cmd_mod,
        "_ensure_async_subagent_server",
        lambda cfg, **_kwargs: seen.update(server=_server_config_fingerprint(cfg)),
    )
    monkeypatch.setattr(
        cmd_mod, "_load_agent", lambda **kwargs: load_agent(seen, kwargs)
    )
    monkeypatch.setattr(cmd_mod, "_wait_for_memory_workers", lambda *_a, **_k: None)
    monkeypatch.setattr(interactive_mod, "cmd_run", lambda *_a, **_k: verdict)
    monkeypatch.setattr(sessions_mod, "get_checkpointer", _checkpointer)
    monkeypatch.setattr(
        gateway_mod, "create_runtime_gateways_for_config", lambda *_a, **_k: gateways
    )
    _overrides, result = _invoke(
        monkeypatch,
        ["-p", "go", "--rubric", "- a", "--workdir", str(tmp_path / "ws")],
        config=config,
    )
    return config, seen, result


def test_a_graded_run_does_not_make_the_running_server_look_out_of_date(
    monkeypatch, tmp_path
):
    """The server check gets the user's own settings; only the agent's differ."""

    class _Loaded(Exception):
        pass

    def _load(seen, kwargs):
        seen["agent"] = kwargs["config"]
        raise _Loaded

    config, seen, _result = _single_shot(monkeypatch, tmp_path, load_agent=_load)

    assert seen["server"] == seen["plain"]
    assert seen["agent"].enable_async_subagents is False
    assert config.enable_async_subagents is True


def test_a_single_shot_thread_is_created_with_its_folders(monkeypatch, tmp_path):
    """The thread is created with its folders: the refresh before each run
    writes only a bound thread's folders, and the WebUI and the proactive gate
    read a thread's folders from its metadata."""
    from EvoScientist.paths import Workspace

    class _Loaded(Exception):
        pass

    def _load(seen, kwargs):
        raise _Loaded

    _config, seen, _result = _single_shot(monkeypatch, tmp_path, load_agent=_load)

    ((target,), _kwargs) = seen["create_thread"].call_args
    assert target.workspace_dir == Workspace(tmp_path / "ws").key


@pytest.mark.parametrize(
    ("verdict", "line"),
    [
        (None, "The run stopped before the acceptance criteria were checked"),
        (
            "grader_error",
            "The acceptance criteria could not be checked: the grader failed",
        ),
        ("max_iterations_reached", "Acceptance criteria not met"),
    ],
)
def test_the_exit_line_says_whether_the_run_was_graded(
    monkeypatch, tmp_path, verdict, line
):
    import io
    from unittest.mock import MagicMock

    from EvoScientist.stream.console import console

    # The turn runs on the runtime's own thread, out of reach of a capture.
    printed = io.StringIO()
    monkeypatch.setattr(console, "file", printed)
    _config, _seen, result = _single_shot(
        monkeypatch, tmp_path, load_agent=lambda *_a: MagicMock(), verdict=verdict
    )

    assert result.exit_code == RUBRIC_UNMET_EXIT_CODE
    shown = " ".join(_plain(printed.getvalue()).split())
    assert f"{line} (exit code 3)." in shown
    assert ("not met" in shown) is (verdict == "max_iterations_reached")


def test_a_rubric_that_could_not_be_evaluated_does_not_say_not_met():
    notice = _rubric_exit_notice("failed", RUBRIC_UNMET_EXIT_CODE)
    assert notice == "The acceptance criteria could not be evaluated (exit code 3)."


GRADER = "deepagents.middleware.rubric"


@pytest.fixture
def console_log(monkeypatch):
    """Installs the CLI's log handler at a level; returns what it prints to."""
    import io
    from types import SimpleNamespace

    from rich.console import Console

    import EvoScientist.config as cfg_mod
    from EvoScientist.cli import commands

    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level

    def install(log_level: str) -> io.StringIO:
        printed = io.StringIO()
        # rich ignores a width alone on a dumb terminal.
        console = Console(file=printed, width=2000, height=25)
        config = SimpleNamespace(log_level=log_level)
        monkeypatch.setattr(commands, "console", console)
        monkeypatch.setattr(cfg_mod, "get_effective_config", lambda *_a: config)
        commands._configure_logging()
        return printed

    yield install
    root.handlers[:] = handlers
    root.setLevel(level)


def _log_failure(logger: str, message: str) -> None:
    try:
        raise RuntimeError("boom\n  in a second line")
    except RuntimeError:
        logging.getLogger(logger).exception(message)


class UnreadableError(Exception):
    def __str__(self):
        raise AttributeError("status_code")


def _while_handling(exc: Exception) -> Exception:
    exc.__context__ = ConnectionError("refused")
    return exc


def _fail_a_tool(*chain: Exception | None) -> None:
    """A tool raises the first error, which was raised from the next, and so on."""
    from types import SimpleNamespace

    from EvoScientist.middleware.tool_error_handler import ToolErrorHandlerMiddleware

    for raised, cause in pairwise(chain):
        raised.__cause__ = cause

    def tool(_request):
        raise chain[0]

    request = SimpleNamespace(tool_call={"name": "task", "args": {}, "id": "c1"})
    ToolErrorHandlerMiddleware().wrap_tool_call(request, tool)


@pytest.mark.parametrize(
    ("fail", "line"),
    [
        (
            lambda: _log_failure(GRADER, "RubricMiddleware grader failed (m)"),
            "RubricMiddleware grader failed (m): RuntimeError: boom in a second line",
        ),
        (
            lambda: _log_failure(GRADER, "RubricMiddleware coverage retry raised"),
            "RubricMiddleware coverage retry raised: RuntimeError: boom in a second line",
        ),
        (
            lambda: _fail_a_tool(FileNotFoundError("my  notes.txt")),
            "Tool 'task' raised an exception: FileNotFoundError: my  notes.txt",
        ),
        (
            # A text is printed once, also when the wrapper has hidden the key in it.
            lambda: _fail_a_tool(
                RuntimeError("<redacted> failed"),
                OSError("sk-lab-123456\n failed"),
                TimeoutError("no answer"),
            ),
            "Tool 'task' raised an exception: RuntimeError: <redacted> failed"
            " Caused by: TimeoutError: no answer",
        ),
        (
            # A text that the message holds too, and errors without a text.
            lambda: _fail_a_tool(
                ExceptionGroup("all", [KeyError("task"), OSError(), TimeoutError()])
            ),
            "Tool 'task' raised an exception: ExceptionGroup: all (3 sub-exceptions)"
            " Caused by: KeyError: 'task' Caused by: OSError Caused by: TimeoutError",
        ),
        (
            # Raised while handling another error, without ``from``.
            lambda: _fail_a_tool(_while_handling(RuntimeError("fetch failed"))),
            "Tool 'task' raised an exception: RuntimeError: fetch failed"
            " Caused by: ConnectionError: refused",
        ),
        (
            # Raised ``from None``, which hides the other error.
            lambda: _fail_a_tool(_while_handling(RuntimeError("fetch failed")), None),
            "Tool 'task' raised an exception: RuntimeError: fetch failed",
        ),
        (
            # Cut inside the password, the URL would no longer look like one.
            lambda: _fail_a_tool(
                ValueError(f"{'x' * 940} http://me:{'p' * 99}@proxy/ {'y' * 5_000}")
            ),
            f"Tool 'task' raised an exception: ValueError: {'x' * 940}"
            " http://***@pro... (truncated)",
        ),
    ],
)
def test_a_handled_failure_takes_one_line_on_the_console_only(
    console_log, caplog, monkeypatch, fail, line
):
    monkeypatch.setenv("LAB_API_KEY", "sk-lab-123456")
    printed = console_log("WARNING")
    # First, so its formatting leaves the traceback's text on the record.
    logging.getLogger().handlers.insert(0, caplog.handler)
    fail()
    assert _plain(printed.getvalue()).strip() == line
    record = caplog.records[0]
    assert line.startswith(f"{record.getMessage()}: ")
    assert record.exc_info is not None


def test_a_failure_that_cannot_be_read_is_printed_in_full(console_log):
    printed = console_log("WARNING")
    _fail_a_tool(UnreadableError())
    assert "<exception str() failed>" in _plain(printed.getvalue())


def test_a_handled_failure_logged_without_its_exception_is_printed(console_log):
    printed = console_log("WARNING")
    logging.getLogger(GRADER).error("RubricMiddleware grader failed (m)")
    assert _plain(printed.getvalue()).strip() == "RubricMiddleware grader failed (m)"


@pytest.mark.parametrize(
    ("log_level", "logger", "message"),
    [
        ("DEBUG", GRADER, "RubricMiddleware grader failed (m)"),
        ("WARNING", GRADER, "on_evaluation callback raised"),
        ("WARNING", "EvoScientist.cli", "RubricMiddleware grader failed (m)"),
    ],
)
def test_the_console_keeps_every_other_traceback(
    console_log, log_level, logger, message
):
    printed = console_log(log_level)
    _log_failure(logger, message)
    output = _plain(printed.getvalue())
    assert message in output
    assert "in _log_failure" in output


def test_rubric_without_prompt_is_a_usage_error(monkeypatch):
    overrides, result = _invoke(monkeypatch, ["--rubric", "- a"])
    assert overrides is None  # refused before the config is even loaded
    assert result.exit_code == 2
    assert "requires -p" in _plain(result.output)


def test_rubric_is_refused_on_the_server_gateway(monkeypatch):
    from types import SimpleNamespace

    config = SimpleNamespace(
        gateway_backend="langgraph_server",
        gateway_backend_single_shot="inherit",
    )
    _overrides, result = _invoke(
        monkeypatch, ["-p", "go", "--rubric", "- a"], config=config
    )
    assert result.exit_code == 2
    assert "local gateway" in _plain(result.output)


def test_run_streaming_hands_the_rubric_to_the_renderer(monkeypatch):
    """``-p --rubric`` reaches the renderer, so the run is graded."""
    from EvoScientist.cli import tui_runtime

    seen: dict[str, object] = {}

    class _Backend:
        def run_streaming(self, **kwargs):
            seen.update(kwargs)
            return "ok"

    monkeypatch.setattr(tui_runtime, "get_backend", lambda *_a, **_k: _Backend())

    result = tui_runtime.run_streaming(
        ui_backend="tui",
        agent=object(),
        message="go",
        thread_id="t",
        show_thinking=False,
        interactive=False,
        gateway=object(),
        rubric="- a",
    )

    assert result == "ok"
    assert seen["rubric"] == "- a"
