"""Tests for CLI serve/channel glue behavior."""

from __future__ import annotations

import os
import signal
from types import SimpleNamespace

import pytest

import EvoScientist.ccproxy_manager as ccproxy_mod
from EvoScientist.cli import commands
from EvoScientist.paths import SessionDirs, Workspace
from tests.fakes.serve import run_serve_once, serve_config


def test_serve_workdir_has_highest_priority(monkeypatch, tmp_path):
    cfg_ws = tmp_path / "cfg_ws"
    cli_ws = tmp_path / "cli_ws"
    config = serve_config(default_workdir=str(cfg_ws), channel_send_thinking=True)

    order, captured = run_serve_once(
        monkeypatch,
        config,
        workdir=str(cli_ws),
    )

    expected = str(cli_ws.resolve())
    assert captured["work_dir"] is None
    assert captured["workspace"] == Workspace(expected)
    assert captured["dirs"] == SessionDirs(Workspace(expected))
    assert captured["media_dir"] == Workspace(expected).media_dir
    assert cli_ws.is_dir()
    assert ("ensure_dirs", None) in order


def test_serve_loads_the_agent_for_the_gateway_it_built(monkeypatch, tmp_path):
    import EvoScientist.gateway as gateway_mod

    built = []
    create = gateway_mod.create_runtime_gateways_for_config

    def _create(*args, **kwargs):
        built.append(create(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(gateway_mod, "create_runtime_gateways_for_config", _create)

    _, captured = run_serve_once(
        monkeypatch, serve_config(default_workdir=str(tmp_path))
    )

    assert len(built) == 1
    assert captured["load_graph_gateway"] is built[0].graph_gateway


@pytest.mark.parametrize("on_server", [False, True])
def test_serve_says_it_loads_the_agent_only_when_it_builds_one(
    monkeypatch, tmp_path, on_server
):
    import EvoScientist.gateway as gateway_mod
    from EvoScientist.gateway.server import LangGraphServerGateway
    from tests.fakes.common import FakeGraphGateway

    gateway = FakeGraphGateway(generated_thread_ids=["t1"])
    if on_server:
        gateway.execute_gateway = object.__new__(LangGraphServerGateway)
    monkeypatch.setattr(
        gateway_mod,
        "create_runtime_gateways_for_config",
        lambda *_a, **_k: SimpleNamespace(graph_gateway=gateway),
    )
    printed: list[str] = []
    print_ = commands.console.print
    monkeypatch.setattr(
        commands.console,
        "print",
        lambda *a, **k: (printed.append(str(a[0]) if a else ""), print_(*a, **k)),
    )

    run_serve_once(monkeypatch, serve_config(default_workdir=str(tmp_path)))

    assert ("[dim]Loading agent...[/dim]" in printed) is not on_server


def test_serve_uses_config_default_workdir_when_no_cli_workdir(monkeypatch, tmp_path):
    cfg_ws = tmp_path / "cfg_ws"
    config = serve_config(default_workdir=str(cfg_ws), channel_send_thinking=True)

    _, captured = run_serve_once(monkeypatch, config)

    expected = str(cfg_ws.resolve())
    assert captured["work_dir"] is None
    assert captured["workspace"] == Workspace(expected)
    assert captured["dirs"] == SessionDirs(Workspace(expected))


def test_serve_uses_cwd_when_no_workdir_config(monkeypatch, tmp_path):
    cwd = str(tmp_path.resolve())
    config = serve_config(default_workdir="", channel_send_thinking=True)

    _, captured = run_serve_once(
        monkeypatch,
        config,
        cwd=cwd,
    )

    assert captured["work_dir"] is None
    assert captured["workspace"] == Workspace(cwd)
    assert captured["dirs"] == SessionDirs(Workspace(cwd))


def test_serve_channel_thinking_respects_config_and_no_thinking(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())

    _, captured_default = run_serve_once(
        monkeypatch,
        serve_config(default_workdir=ws, channel_send_thinking=True),
    )
    assert captured_default["send_thinking"] is True

    _, captured_cfg_off = run_serve_once(
        monkeypatch,
        serve_config(default_workdir=ws, channel_send_thinking=False),
    )
    assert captured_cfg_off["send_thinking"] is False

    _, captured_cli_off = run_serve_once(
        monkeypatch,
        serve_config(default_workdir=ws, channel_send_thinking=True),
        no_thinking=True,
    )
    assert captured_cli_off["send_thinking"] is False


def test_serve_debug_sets_log_level_and_channel_trace(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws, channel_send_thinking=True)
    configure_calls: list[tuple[str | None, str | None]] = []
    monkeypatch.delenv("EVOSCIENTIST_LOG_LEVEL", raising=False)
    monkeypatch.delenv("EVOSCIENTIST_CHANNEL_DEBUG_TRACING", raising=False)

    monkeypatch.setattr(
        commands,
        "_configure_logging",
        lambda: configure_calls.append(
            (
                os.environ.get("EVOSCIENTIST_LOG_LEVEL"),
                os.environ.get("EVOSCIENTIST_CHANNEL_DEBUG_TRACING"),
            )
        ),
    )

    _, captured = run_serve_once(
        monkeypatch,
        config,
        workdir=ws,
        debug=True,
    )

    assert captured["cli_overrides"] == {
        "log_level": "DEBUG",
        "channel_debug_tracing": True,
    }
    assert configure_calls == [("DEBUG", "true")]


def test_serve_host_flag_narrows_or_widens_backend_bind(monkeypatch, tmp_path):
    """`EvoSci serve --host` must reach langgraph_dev_host — the flag was
    silently dropped before, leaving the backend bind config-only."""
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws)

    _, captured = run_serve_once(monkeypatch, config, workdir=ws, host="0.0.0.0")

    assert captured["cli_overrides"] == {"langgraph_dev_host": "0.0.0.0"}
    # The effective config carrying the override must be the one handed to the
    # backend launcher — not just recorded in the overrides dict.
    assert captured["ensure_config"].langgraph_dev_host == "0.0.0.0"


def test_serve_host_flag_is_stripped(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws)

    _, captured = run_serve_once(
        monkeypatch, config, workdir=ws, host="  192.168.1.5  "
    )

    assert captured["cli_overrides"] == {"langgraph_dev_host": "192.168.1.5"}


def test_serve_blank_host_flag_leaves_config_defaults(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws)

    _, captured = run_serve_once(monkeypatch, config, workdir=ws, host="   ")

    assert captured["cli_overrides"] == {}


def test_serve_auto_approve_only_sets_auto_approve(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws, enable_ask_user=True)

    _, captured = run_serve_once(
        monkeypatch,
        config,
        workdir=ws,
        auto_approve=True,
    )

    assert captured["cli_overrides"] == {"auto_approve": True}


def test_serve_auto_mode_implies_auto_approve_and_disables_ask_user(
    monkeypatch, tmp_path
):
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws, enable_ask_user=True)

    _, captured = run_serve_once(
        monkeypatch,
        config,
        workdir=ws,
        auto_mode=True,
        ask_user=True,
    )

    assert captured["cli_overrides"] == {
        "auto_mode": True,
        "auto_approve": True,
        "enable_ask_user": False,
    }


def test_serve_dangerous_sets_dangerous_mode(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws)

    _, captured = run_serve_once(
        monkeypatch,
        config,
        workdir=ws,
        dangerous=True,
    )

    assert captured["cli_overrides"] == {"dangerous_mode": True}


def test_serve_sigterm_cancels_active_message_scope_before_shutdown(
    monkeypatch, tmp_path
):
    handlers = {}
    message = commands.ChannelMessage(
        msg_id="message-1",
        content="run a long command",
        sender="user",
        channel_type="telegram",
        chat_id="chat-1",
    )

    class _OneMessageQueue:
        def get(self, timeout=None):
            return message

    def _fake_signal(signum, handler):
        previous = handlers.get(signum, signal.SIG_DFL)
        handlers[signum] = handler
        return previous

    cancelled_scopes = []

    def _fake_process_message(*args, **kwargs):
        handlers[signal.SIGTERM](signal.SIGTERM, None)

    monkeypatch.setattr(signal, "signal", _fake_signal)
    monkeypatch.setattr(
        "EvoScientist.stream.display.request_stream_cancel",
        cancelled_scopes.append,
    )

    run_serve_once(
        monkeypatch,
        serve_config(default_workdir=str(tmp_path)),
        message_queue=_OneMessageQueue(),
        process_message=_fake_process_message,
    )

    assert cancelled_scopes == ["channel:telegram:chat-1:message-1"]


def test_serve_sigint_cancels_active_message_scope_before_interrupt(
    monkeypatch, tmp_path
):
    handlers = {}
    message = commands.ChannelMessage(
        msg_id="message-2",
        content="run a long command",
        sender="user",
        channel_type="telegram",
        chat_id="chat-2",
    )

    class _OneMessageQueue:
        def get(self, timeout=None):
            return message

    def _fake_signal(signum, handler):
        previous = handlers.get(signum, signal.SIG_DFL)
        handlers[signum] = handler
        return previous

    cancelled_scopes = []

    def _fake_process_message(*args, **kwargs):
        handlers[signal.SIGINT](signal.SIGINT, None)

    monkeypatch.setattr(signal, "signal", _fake_signal)
    monkeypatch.setattr(
        "EvoScientist.stream.display.request_stream_cancel",
        cancelled_scopes.append,
    )

    run_serve_once(
        monkeypatch,
        serve_config(default_workdir=str(tmp_path)),
        message_queue=_OneMessageQueue(),
        process_message=_fake_process_message,
    )

    assert cancelled_scopes == ["channel:telegram:chat-2:message-2"]


def test_serve_says_where_its_dangerous_flag_applies(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    noted: list = []
    monkeypatch.setattr(commands, "_print_dangerous_flag_note", noted.append)

    run_serve_once(monkeypatch, serve_config(default_workdir=ws), workdir=ws)

    assert noted == ["local"]


def test_serve_with_anthropic_oauth_uses_server_ccproxy(monkeypatch, tmp_path):
    """The server starts ccproxy; the session only points at it."""
    pointed: list[int] = []
    monkeypatch.setattr(ccproxy_mod, "uses_oauth", lambda _config: True)
    monkeypatch.setattr(ccproxy_mod, "setup_ccproxy_env", pointed.append)
    ws = str((tmp_path / "ws").resolve())
    config = serve_config(default_workdir=ws)
    config.ccproxy_port = 8123

    run_serve_once(monkeypatch, config, workdir=ws)

    assert pointed == [8123]


def test_configure_logging_caps_credential_url_loggers(monkeypatch):
    """`EvoSci serve --debug` must not print channel credentials.

    Telegram's Bot API embeds the bot token in the URL path and DingTalk/WeCom
    send access_token as a query parameter, so the loggers that print request
    URLs must stay above that level even when the root logger is at DEBUG.
    """
    import logging
    from types import SimpleNamespace

    import EvoScientist.config as cfg_mod
    from EvoScientist.channels.logging_caps import CREDENTIAL_URL_LOGGERS
    from EvoScientist.cli.commands import _configure_logging

    root = logging.getLogger()
    root_handlers, root_level = root.handlers[:], root.level
    try:
        for name in CREDENTIAL_URL_LOGGERS:
            logging.getLogger(name).setLevel(logging.NOTSET)

        monkeypatch.setattr(
            cfg_mod,
            "get_effective_config",
            lambda *_a: SimpleNamespace(log_level="DEBUG"),
        )
        _configure_logging()
        # The level each library logs its request URL at.
        url_log_levels = {
            "httpx": logging.INFO,
            "telegram": logging.DEBUG,
            "websockets": logging.DEBUG,
            "slack_sdk": logging.DEBUG,
        }
        for name, level in url_log_levels.items():
            assert not logging.getLogger(name).isEnabledFor(level)
    finally:
        root.handlers[:] = root_handlers
        root.setLevel(root_level)


def test_configure_logging_scrubs_url_secrets_from_errors_and_warnings(monkeypatch):
    """Exception text from a library can quote a ticketed URL at ERROR level."""
    import io
    import logging
    from types import SimpleNamespace

    from rich.console import Console

    import EvoScientist.cli.commands as commands
    import EvoScientist.config as cfg_mod

    buffer = io.StringIO()
    monkeypatch.setattr(commands, "console", Console(file=buffer, width=500))
    monkeypatch.setattr(
        cfg_mod,
        "get_effective_config",
        lambda *_a: SimpleNamespace(log_level="DEBUG"),
    )
    root = logging.getLogger()
    root_handlers, root_level = root.handlers[:], root.level
    try:
        commands._configure_logging()
        log = logging.getLogger("slack_sdk.socket_mode.aiohttp")
        try:
            raise TimeoutError("Connection timeout to host wss://gw/link?ticket=t1")
        except TimeoutError as e:
            log.exception(f"Failed to connect (error: {e}); Retrying...")
        log.warning("proxy http://user:proxy-secret@proxy:3128 is slow")
    finally:
        root.handlers[:] = root_handlers
        root.setLevel(root_level)

    output = buffer.getvalue()
    assert "Failed to connect" in output
    assert "is slow" in output
    assert "ticket=t1" not in output
    assert "proxy-secret" not in output


def test_configure_logging_redacts_registered_secrets(monkeypatch):
    """Warnings are printed by the handler itself, errors by RichHandler."""
    import io
    import logging
    from types import SimpleNamespace

    from rich.console import Console

    import EvoScientist.cli.commands as commands
    import EvoScientist.config as cfg_mod
    from EvoScientist.channels.logging_caps import register_secret

    buffer = io.StringIO()
    monkeypatch.setattr(commands, "console", Console(file=buffer, width=500))
    monkeypatch.setattr(
        cfg_mod,
        "get_effective_config",
        lambda *_a: SimpleNamespace(log_level="DEBUG"),
    )
    root = logging.getLogger()
    root_handlers, root_level = root.handlers[:], root.level
    try:
        commands._configure_logging()
        register_secret("123456:FAKE-bot-token")
        log = logging.getLogger("telegram.ext")
        log.warning("retrying with token 123456:FAKE-bot-token")
        try:
            raise RuntimeError("The token `123456:FAKE-bot-token` was rejected")
        except RuntimeError:
            log.exception("Channel telegram error")
    finally:
        root.handlers[:] = root_handlers
        root.setLevel(root_level)

    output = buffer.getvalue()
    assert "retrying with token ***" in output
    assert "Channel telegram error" in output
    assert "FAKE-bot-token" not in output
