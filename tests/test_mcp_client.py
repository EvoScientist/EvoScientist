"""Tests for EvoScientist.mcp module."""

import asyncio
import contextlib
import logging
import os
import re
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from EvoScientist import paths
from EvoScientist.mcp import client as mcp_client
from EvoScientist.mcp.client import (
    _build_connections,
    _filter_tools,
    _interpolate_env,
    _resolve_command,
    _route_tools,
    add_mcp_server,
    edit_mcp_server,
    load_mcp_config,
    load_mcp_tools,
    parse_mcp_add_args,
    parse_mcp_edit_args,
    remove_mcp_server,
)
from EvoScientist.runtime import AsyncRuntime, AsyncRuntimeError


def _lower_keys(env: dict[str, str]) -> dict[str, str]:
    return {k.lower(): v for k, v in env.items()}


# ---- _interpolate_env ----


class TestInterpolateEnv:
    def test_multiple_vars(self, monkeypatch):
        monkeypatch.setenv("HOST", "localhost")
        monkeypatch.setenv("PORT", "8080")
        assert _interpolate_env("${HOST}:${PORT}") == "localhost:8080"

    def test_missing_var_returns_empty(self, monkeypatch):
        monkeypatch.delenv("NONEXISTENT_VAR_XYZ", raising=False)
        assert _interpolate_env("${NONEXISTENT_VAR_XYZ}") == ""


# ---- load_mcp_config ----


@pytest.fixture
def mcp_config_file(monkeypatch, tmp_path):
    """Point USER_MCP_CONFIG to a temp file for isolated testing."""
    cfg = tmp_path / "mcp.yaml"
    monkeypatch.setattr("EvoScientist.mcp.client.USER_MCP_CONFIG", cfg)
    return cfg


class TestLoadMcpConfig:
    def test_missing_file_returns_empty(self, mcp_config_file):
        # File doesn't exist yet
        assert load_mcp_config() == {}

    def test_valid_file_parses(self, mcp_config_file):
        mcp_config_file.write_text(
            textwrap.dedent("""\
            my-server:
              transport: stdio
              command: echo
              args: ["hello"]
              cwd: ""
        """)
        )
        result = load_mcp_config()
        assert "my-server" in result
        assert result["my-server"]["transport"] == "stdio"
        assert result["my-server"]["cwd"] == ""

    def test_empty_file_returns_empty(self, mcp_config_file):
        mcp_config_file.write_text("")
        assert load_mcp_config() == {}

    def test_env_var_interpolation(self, mcp_config_file, monkeypatch):
        monkeypatch.setenv("TEST_TOKEN", "tok_abc")
        mcp_config_file.write_text(
            textwrap.dedent("""\
            my-server:
              transport: http
              url: "http://localhost:8080/mcp"
              headers:
                Authorization: "Bearer ${TEST_TOKEN}"
        """)
        )
        result = load_mcp_config()
        assert result["my-server"]["headers"]["Authorization"] == "Bearer tok_abc"

    @pytest.mark.parametrize(
        ("bad_entry", "field"),
        [
            ("newsrv:\n", "newsrv"),
            ("newsrv:\n  transport: stdio\n  command:\n", "command"),
            (
                "newsrv:\n  transport: stdio\n  command: echo\n  expose_to:\n",
                "expose_to",
            ),
            ("newsrv:\n  transport: stdio\n  command: 123\n", "command"),
            ("newsrv:\n  transport: stdio\n  command: echo\n  env: [A=1]\n", "env"),
            (
                "newsrv:\n  transport: stdio\n  command: echo\n  expose_to: 5\n",
                "expose_to",
            ),
            ("newsrv:\n  transport: stdio\n  command: echo\n  tools: 5\n", "tools"),
            (
                "newsrv:\n  transport: stdio\n  command: echo\n  tools: 'read_*'\n",
                "tools",
            ),
            ("newsrv:\n  transport: [stdio]\n  command: echo\n", "transport"),
            (
                "newsrv:\n  transport: stdio\n  command: echo\n  tools: [null]\n",
                "tools",
            ),
            (
                "newsrv:\n  transport: stdio\n  command: echo\n  expose_to: [{main: null}]\n",
                "expose_to",
            ),
        ],
    )
    def test_malformed_entry_skipped_others_load(
        self, mcp_config_file, caplog, bad_entry, field
    ):
        from EvoScientist.mcp.client import skipped_mcp_servers

        mcp_config_file.write_text(
            "good:\n  transport: stdio\n  command: echo\n" + bad_entry
        )
        with caplog.at_level(logging.WARNING):
            result = load_mcp_config()
        assert list(result) == ["good"]
        assert _build_connections(result)["good"]["transport"] == "stdio"
        assert _route_tools(result, {"good": []}) == {"main": []}
        messages = [r.getMessage() for r in caplog.records]
        assert any("newsrv" in m and field in m for m in messages)
        assert list(skipped_mcp_servers()) == ["newsrv"]

    def test_websocket_entry_skipped_and_reported(self, mcp_config_file):
        from EvoScientist.mcp.client import skipped_mcp_servers

        mcp_config_file.write_text(
            "good:\n  transport: stdio\n  command: echo\n"
            "ws:\n  transport: websocket\n  url: ws://localhost:8765\n"
        )
        assert list(load_mcp_config()) == ["good"]
        assert list(skipped_mcp_servers()) == ["ws"]

    @pytest.mark.parametrize("field", ["tools", "env", "headers", "description"])
    def test_null_optional_field_keeps_server(self, mcp_config_file, field):
        from EvoScientist.mcp.client import skipped_mcp_servers

        mcp_config_file.write_text(
            f"srv:\n  transport: stdio\n  command: echo\n  {field}:\n"
        )
        result = load_mcp_config()
        assert list(result) == ["srv"]
        assert _build_connections(result)["srv"]["transport"] == "stdio"
        assert _route_tools(result, {"srv": ["t"]}) == {"main": ["t"]}
        assert skipped_mcp_servers() == {}


# ---- _build_connections ----


# ---- _resolve_command ----


class TestResolveCommand:
    def test_absolute_path_returned_as_is(self, tmp_path):
        """Absolute paths are never modified, even if the file doesn't exist."""
        fake = str(tmp_path / "mytool")
        assert _resolve_command(fake) == fake

    def test_found_on_path(self):
        """Commands found via shutil.which are returned as full paths."""
        result = _resolve_command("python")
        # Cross-platform: ``shutil.which`` may return ``python.exe`` /
        # ``python3.exe`` (case may differ). Match the basename stem
        # case-insensitively rather than pinning the suffix.
        assert Path(result).stem.lower() in ("python", "python3")
        assert result != "python"  # resolved, not the bare name

    @pytest.mark.skipif(os.name == "nt", reason="finds commands by PATHEXT")
    def test_relative_command_made_absolute(self, tmp_path, monkeypatch):
        """The stdio transport looks up a relative command again, on the
        event loop, where ``langgraph dev`` refuses the disk access."""
        tool = tmp_path / "srv.sh"
        tool.write_text("#!/bin/sh\n")
        tool.chmod(0o755)
        monkeypatch.chdir(tmp_path)

        assert Path(_resolve_command("./srv.sh")) == tool

    @pytest.mark.skipif(os.name != "nt", reason="Windows executable lookup")
    def test_windows_venv_exe_found_next_to_python(self, tmp_path, monkeypatch):
        """A venv console script on Windows is ``<name>.exe``."""
        (tmp_path / "my-mcp-tool.exe").write_text("")
        monkeypatch.setattr("shutil.which", lambda _: None)
        monkeypatch.setattr(
            "EvoScientist.mcp.client.sys.executable", str(tmp_path / "python.exe")
        )

        assert _resolve_command("my-mcp-tool") == str(tmp_path / "my-mcp-tool.exe")

    def test_found_in_python_bin(self, tmp_path, monkeypatch):
        """Falls back to sys.executable's directory when not in PATH."""

        # Create a fake executable next to sys.executable
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake_exe = bin_dir / "my-mcp-tool"
        fake_exe.write_text("#!/bin/sh\n")
        fake_exe.chmod(0o755)

        monkeypatch.setattr("shutil.which", lambda _: None)
        monkeypatch.setattr(
            "EvoScientist.mcp.client.sys.executable", str(bin_dir / "python")
        )

        assert _resolve_command("my-mcp-tool") == str(fake_exe)

    def test_node_command_is_never_taken_from_the_current_directory(
        self, tmp_path, monkeypatch
    ):
        """The launch agrees with the Node check: an ``npx`` in the current
        directory is not the one on PATH."""
        cwd = _fake_npx(tmp_path / "project")
        on_path = _fake_npx(tmp_path / "bin")
        monkeypatch.chdir(cwd)
        monkeypatch.setenv("PATH", os.pathsep.join([".", str(on_path)]))
        assert Path(_resolve_command("npx")).parent == on_path

    def test_node_command_with_a_folder_part_is_not_looked_up_on_path(
        self, tmp_path, monkeypatch
    ):
        """``node_modules/.bin/npx`` names a file, not a program on PATH."""
        on_path = tmp_path / "bin"
        _fake_npx(on_path / "node_modules" / ".bin")
        _fake_npx(tmp_path / "node_modules" / ".bin")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", str(on_path))
        name = "npx.cmd" if os.name == "nt" else "npx"
        command = f"node_modules/.bin/{name}"
        # The file mcp.yaml names, read against the current directory.
        assert Path(_resolve_command(command)) == tmp_path / command

    def test_not_found_returns_original(self, monkeypatch):
        """Returns the original command when not found anywhere (let OS report the error)."""
        monkeypatch.setattr("shutil.which", lambda _: None)
        monkeypatch.setattr(
            "EvoScientist.mcp.client.sys.executable", "/nonexistent/bin/python"
        )
        assert _resolve_command("unknown-tool-xyz") == "unknown-tool-xyz"


class TestBuildConnections:
    def test_stdio_connection(self):
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "server"],
            }
        }
        conns = _build_connections(config)
        assert "fs" in conns
        assert conns["fs"]["transport"] == "stdio"
        assert conns["fs"]["command"].endswith("npx") or conns["fs"][
            "command"
        ].lower().endswith("npx.cmd")
        assert conns["fs"]["args"] == ["-y", "server"]

    def test_stdio_with_env(self, monkeypatch):
        for var in (
            "http_proxy",
            "https_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
            "no_proxy",
            "NO_PROXY",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "NODE_EXTRA_CA_CERTS",
            "NODE_USE_SYSTEM_CA",
            "NODE_USE_ENV_PROXY",
        ):
            monkeypatch.delenv(var, raising=False)
        # An npx server also gets the host's npm network settings.
        from EvoScientist.setup import _install
        from EvoScientist.setup.node import NPM_NETWORK_VARS

        for var in NPM_NETWORK_VARS:
            monkeypatch.delenv(var, raising=False)
            monkeypatch.delenv(var.upper(), raising=False)
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": {"FOO": "bar"},
            }
        }
        conns = _build_connections(config)
        expected = {"FOO": "bar", "PATH": _install.clean_path()}
        if os.name == "nt":
            expected["NoDefaultCurrentDirectoryInExePath"] = "1"
        assert conns["fs"]["env"] == expected

    def test_stdio_forwards_proxy_and_cert_env(self, monkeypatch):
        """Proxy and CA bundle env vars are forwarded to stdio subprocesses."""
        monkeypatch.setenv("https_proxy", "http://proxy:3128")
        monkeypatch.setenv("SSL_CERT_FILE", "/etc/ssl/certs/ca.crt")
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        conns = _build_connections(config)
        assert conns["fs"]["env"]["https_proxy"] == "http://proxy:3128"
        assert conns["fs"]["env"]["SSL_CERT_FILE"] == "/etc/ssl/certs/ca.crt"

    def test_stdio_user_env_overrides_forwarded(self, monkeypatch):
        """User-configured env takes precedence over auto-forwarded values."""
        monkeypatch.setenv("https_proxy", "http://host-proxy:3128")
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": {"https_proxy": "http://user-proxy:9000"},
            }
        }
        conns = _build_connections(config)
        assert conns["fs"]["env"]["https_proxy"] == "http://user-proxy:9000"

    @pytest.fixture
    def node_rules(self, monkeypatch, tmp_path):
        """The Node rules' inputs: mirror, configured registry, private Node;
        ``npx`` resolves to an absolute path whether or not this host has one."""
        from EvoScientist.setup import node as setup_node

        monkeypatch.setattr(
            "EvoScientist.mcp.client._resolve_command",
            lambda command, _path=None: str(tmp_path / "bin" / command),
        )

        state = {"mirror": "default", "registry": None, "private": False}
        monkeypatch.setattr(setup_node, "configured_mirror", lambda: state["mirror"])
        monkeypatch.setattr(
            setup_node, "configured_npm_registry", lambda _e, _x: state["registry"]
        )
        monkeypatch.setattr(setup_node, "is_private", lambda _c: state["private"])
        for name in (
            "http_proxy",
            "https_proxy",
            "no_proxy",
            "node_use_system_ca",
            "node_use_env_proxy",
        ):
            monkeypatch.delenv(name, raising=False)
            monkeypatch.delenv(name.upper(), raising=False)
        return state

    def test_npx_server_gets_the_npm_network_settings(self, monkeypatch, node_rules):
        monkeypatch.setenv("npm_config_cafile", "/ca.pem")
        monkeypatch.setenv("npm_config_prefix", "/somewhere")
        monkeypatch.setenv("NODE_OPTIONS", "--x")
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        # Windows stores environment names in upper case; npm reads them
        # without case, so compare names that way.
        env = _lower_keys(_build_connections(config)["fs"]["env"])
        assert env["npm_config_cafile"] == "/ca.pem"
        assert "npm_config_prefix" not in env
        assert "node_options" not in env

    def test_npx_server_gets_npmmirror_under_cn(self, node_rules):
        node_rules["mirror"] = "cn"
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert env["npm_config_registry"] == "https://registry.npmmirror.com/"

    def test_npx_server_keeps_the_users_registry_under_cn(
        self, monkeypatch, node_rules
    ):
        node_rules["mirror"] = "cn"
        node_rules["registry"] = "https://registry.yarnpkg.com/"
        monkeypatch.setenv("npm_config_registry", "https://registry.yarnpkg.com/")
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        env = _lower_keys(_build_connections(config)["fs"]["env"])
        assert env["npm_config_registry"] == "https://registry.yarnpkg.com/"

    def test_private_npx_server_gets_the_proxy_switch(self, monkeypatch, node_rules):
        node_rules["private"] = True
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert env["NODE_USE_ENV_PROXY"] == "1"
        assert env["NODE_USE_SYSTEM_CA"] == "1"
        assert env["NO_PROXY"] == "localhost,127.0.0.1,::1,[::1]"

    def test_an_unresolved_npx_asks_no_npm_for_a_registry(
        self, monkeypatch, node_rules, tmp_path
    ):
        """With no npx found there is no folder to read npm from; a bare name
        would make the lookup try the current directory."""
        from EvoScientist.setup import node as setup_node

        node_rules["mirror"] = "cn"
        asked: list = []
        monkeypatch.setattr(
            setup_node, "configured_npm_registry", lambda e, x: asked.append(x)
        )
        monkeypatch.setattr(
            "EvoScientist.mcp.client._resolve_command",
            lambda command, _path=None: command,
        )
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        # No env at all when nothing is forwarded (as on a bare Windows host).
        env = _lower_keys(_build_connections(config)["fs"].get("env", {}))
        assert asked == []
        assert "npm_config_registry" not in env

    def test_private_npx_server_keeps_the_users_system_ca_choice(
        self, monkeypatch, node_rules
    ):
        """The MCP SDK passes a fixed set of variables, so the user's opt-out
        has to be forwarded for the rule to see it."""
        node_rules["private"] = True
        monkeypatch.setenv("NODE_USE_SYSTEM_CA", "0")
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert env["NODE_USE_SYSTEM_CA"] == "0"

    def test_private_npx_server_keeps_the_users_proxy_switch(
        self, monkeypatch, node_rules
    ):
        node_rules["private"] = True
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
        monkeypatch.setenv("NODE_USE_ENV_PROXY", "0")
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert env["NODE_USE_ENV_PROXY"] == "0"

    def test_server_env_wins_over_the_node_rules(self, monkeypatch, node_rules):
        node_rules.update(mirror="cn", private=True)
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": {
                    "npm_config_registry": "https://own.example/",
                    "NODE_USE_ENV_PROXY": "0",
                },
            }
        }
        env = _build_connections(config)["fs"]["env"]
        assert env["npm_config_registry"] == "https://own.example/"
        assert env["NODE_USE_ENV_PROXY"] == "0"

    def test_server_env_socks_proxy_leaves_the_switch_off(
        self, monkeypatch, node_rules
    ):
        """The switch is decided on what the server gets, its own env included."""
        node_rules["private"] = True
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": {"https_proxy": "socks4://127.0.0.1:1080"},
            }
        }
        assert "NODE_USE_ENV_PROXY" not in _build_connections(config)["fs"]["env"]

    def test_registry_is_asked_with_the_servers_own_env(self, monkeypatch, node_rules):
        """A server's own ``.npmrc`` (``npm_config_userconfig`` or ``HOME`` in
        mcp.yaml) decides its registry, so no npmmirror is forced over it."""
        from EvoScientist.setup import node as setup_node

        node_rules["mirror"] = "cn"
        asked: list[dict] = []

        def configured(env, _exe):
            asked.append(dict(env))
            if env.get("npm_config_userconfig") == "/srv/.npmrc":
                return "https://private.example/"
            return None

        monkeypatch.setattr(setup_node, "configured_npm_registry", configured)
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": {"npm_config_userconfig": "/srv/.npmrc"},
            }
        }
        env = _lower_keys(_build_connections(config)["fs"]["env"])
        assert asked[0]["npm_config_userconfig"] == "/srv/.npmrc"
        assert "npm_config_registry" not in env

    @pytest.mark.parametrize(
        "user_env", [{"HTTPS_PROXY": None}, {"NO_PROXY": None}, {True: "x"}]
    )
    def test_server_env_that_is_not_text_still_builds_every_server(
        self, monkeypatch, node_rules, user_env
    ):
        """A key with no value in ``mcp.yaml`` loads as None, ``ON:`` as True."""
        node_rules["private"] = True
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": user_env,
            },
            "py": {"transport": "stdio", "command": "uvx", "args": ["x"]},
        }
        conns = _build_connections(config)
        assert sorted(conns) == ["fs", "py"]
        assert user_env.items() <= conns["fs"]["env"].items()

    def test_other_servers_get_no_node_rules(self, monkeypatch, node_rules, tmp_path):
        node_rules.update(mirror="cn", private=True)
        monkeypatch.setenv("npm_config_cafile", "/ca.pem")
        config = {"py": {"transport": "stdio", "command": "uvx", "args": ["x"]}}
        conn = _build_connections(config)["py"]
        assert conn["command"] == str(tmp_path / "bin" / "uvx")
        env = conn.get("env", {})
        assert "npm_config_registry" not in env
        assert "npm_config_cafile" not in env
        assert "PATH" not in env

    @pytest.mark.parametrize("command", ["node", "npx", "npm"])
    def test_node_server_gets_path_without_empty_or_relative_entries(
        self, monkeypatch, node_rules, tmp_path, command
    ):
        """Node stdio servers get a cleaned PATH where relative entries are dropped."""
        first = str(tmp_path / "opt" / "node24" / "bin")
        second = str(tmp_path / "usr" / "bin")
        monkeypatch.setenv(
            "PATH",
            os.pathsep.join(["", ".", "bin", "./node_modules/.bin", first, second]),
        )
        config = {"fs": {"transport": "stdio", "command": command, "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert env["PATH"] == os.pathsep.join([first, second])

    @pytest.mark.parametrize(
        ("windows", "command", "expected"),
        [(True, "npx", "1"), (True, "uvx", None), (False, "npx", None)],
        ids=["windows-node", "windows-other", "posix-node"],
    )
    def test_node_server_no_default_current_directory_on_windows_only(
        self, monkeypatch, node_rules, windows, command, expected
    ):
        """On Windows Node servers do not resolve programs from the current directory."""
        monkeypatch.setattr(mcp_client, "_WINDOWS", windows)
        config = {"srv": {"transport": "stdio", "command": command, "args": []}}
        env = _build_connections(config)["srv"].get("env", {})
        assert env.get("NoDefaultCurrentDirectoryInExePath") == expected

    @pytest.mark.parametrize(
        "key",
        ["NoDefaultCurrentDirectoryInExePath", "nodefaultcurrentdirectoryinexepath"],
    )
    def test_windows_node_server_keeps_no_default_current_directory_from_mcp_yaml(
        self, monkeypatch, node_rules, key
    ):
        """A configured value wins as written, whatever its capitalization."""
        monkeypatch.setattr(mcp_client, "_WINDOWS", True)
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": {key: "0"},
            }
        }
        env = _build_connections(config)["fs"]["env"]
        assert env[key] == "0"
        assert [
            env_key
            for env_key in env
            if env_key.upper() == "NODEFAULTCURRENTDIRECTORYINEXEPATH"
        ] == [key]

    @pytest.mark.parametrize("path_key", ["PATH", "Path"])
    def test_node_server_keeps_its_own_path_from_mcp_yaml(
        self, monkeypatch, tmp_path, path_key
    ):
        """A configured PATH in mcp.yaml env is preserved as written."""
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setattr(
            mcp_client.sys, "executable", str(tmp_path / "nowhere" / "python")
        )
        host_bin = _fake_npx(tmp_path / "usr" / "bin")
        own_bin = _fake_npx(tmp_path / "own")
        monkeypatch.setenv("PATH", os.pathsep.join([".", str(host_bin)]))
        own = os.pathsep.join(["", ".", "./node_modules/.bin", str(own_bin)])
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": [],
                "env": {path_key: own},
            }
        }
        conns = _build_connections(config)
        env = conns["fs"]["env"]
        assert env[path_key] == own
        if os.name == "nt":
            assert [k for k in env if k.upper() == "PATH"] == [path_key]
            assert Path(conns["fs"]["command"]).parent == own_bin
        elif path_key == "Path":
            # On POSIX, Path does not mask PATH, so PATH is cleaned from host
            # and command lookup ignores Path in favor of host PATH.
            assert env["PATH"] == str(host_bin)
            assert Path(conns["fs"]["command"]).parent == host_bin
        else:
            assert env["PATH"] == own
            assert Path(conns["fs"]["command"]).parent == own_bin

    def test_http_connection(self):
        config = {
            "api": {
                "transport": "http",
                "url": "http://localhost:8080/mcp",
                "headers": {"Authorization": "Bearer xxx"},
            }
        }
        conns = _build_connections(config)
        assert conns["api"]["transport"] == "http"
        assert conns["api"]["url"] == "http://localhost:8080/mcp"
        assert conns["api"]["headers"]["Authorization"] == "Bearer xxx"

    def test_sse_connection(self):
        config = {
            "sse-srv": {
                "transport": "sse",
                "url": "http://localhost:9090/sse",
            }
        }
        conns = _build_connections(config)
        assert conns["sse-srv"]["transport"] == "sse"
        assert conns["sse-srv"]["url"] == "http://localhost:9090/sse"

    def test_mixed_transports(self):
        config = {
            "a": {"transport": "stdio", "command": "cmd", "args": []},
            "b": {"transport": "http", "url": "http://x"},
            "c": {"transport": "unknown"},
        }
        conns = _build_connections(config)
        assert set(conns.keys()) == {"a", "b"}


# ---- stdio server stderr (issue #418) ----


class _FakeTextualStderr:
    """Stand-in for ``textual.app._PrintCapture``.

    Mirrors the TUI's redirected stderr: a file-like object whose ``fileno()``
    returns ``-1`` (no real OS handle), which makes ``subprocess.Popen`` fail
    with ``OSError: [Errno 9] Bad file descriptor`` when it is passed as
    ``stderr``.
    """

    def write(self, data):
        return len(data)

    def flush(self):  # pragma: no cover - trivial
        pass

    def fileno(self):  # pragma: no cover - exercised via the helper
        return -1

    def isatty(self):
        return True


class TestStdioLogFile:
    """A stdio MCP server gets a stderr with a real fd (issue #418), even
    when the parent's ``sys.stderr`` is a redirected stream with no fileno."""

    def test_bad_fileno_rejected(self):
        from EvoScientist.mcp.client import _stdio_errlog_is_usable

        assert _stdio_errlog_is_usable(_FakeTextualStderr()) is False

    def test_fileno_raising_rejected(self):
        from EvoScientist.mcp.client import _stdio_errlog_is_usable

        class _Raises:
            def fileno(self):
                raise OSError("no fileno")

        assert _stdio_errlog_is_usable(_Raises()) is False

    def test_missing_fileno_rejected(self):
        from EvoScientist.mcp.client import _stdio_errlog_is_usable

        assert _stdio_errlog_is_usable(object()) is False

    def test_closed_fd_rejected(self):
        """A closed stream may still report its former positive fd; the helper
        must reject it via os.fstat so subprocess.Popen doesn't fail later."""
        from EvoScientist.mcp.client import _stdio_errlog_is_usable

        r, w = os.pipe()
        # Capture the descriptor number, then close both ends. The stub
        # below still reports ``r`` (now closed) from fileno(), exercising
        # the os.fstat branch rather than the ValueError path.
        stale_fd = r
        os.close(r)
        os.close(w)

        class _StaleFd:
            """Reports a positive fd number that is no longer open."""

            def fileno(self):
                return stale_fd

        assert _stdio_errlog_is_usable(_StaleFd()) is False

    def test_real_stderr_accepted(self):

        from EvoScientist.mcp.client import _stdio_errlog_is_usable

        # sys.__stderr__ is the original console handle; usable unless the
        # process is a GUI host (pythonw). Skip there since there's nothing
        # usable to assert.
        if getattr(sys, "__stderr__", None) is None:
            pytest.skip("no console stderr in this host")
        assert _stdio_errlog_is_usable(sys.__stderr__) is True

    def test_log_file_is_the_console_stderr_when_usable(self):
        if not mcp_client._stdio_errlog_is_usable(getattr(sys, "__stderr__", None)):
            pytest.skip("no console stderr in this host")
        assert mcp_client._stdio_log_file() is sys.__stderr__

    def test_log_file_without_console_is_devnull(self, monkeypatch):
        """Under a GUI host even ``sys.__stderr__`` has no fd."""
        monkeypatch.setattr(sys, "__stderr__", _FakeTextualStderr())
        assert mcp_client._stdio_log_file() == Path(os.devnull)

    @pytest.mark.usefixtures("mcp_client_imported")
    def test_stdio_client_gets_the_log_file_cwd_and_no_keep_alive(self, tmp_path):
        client = mcp_client._fastmcp_client(
            {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-V"],
                "env": {"KEY": "value"},
                "cwd": str(tmp_path),
            }
        )

        transport = client.transport
        assert transport.log_file == mcp_client._stdio_log_file()
        assert transport.keep_alive is False
        assert transport.env == {"KEY": "value"}
        assert transport.cwd == str(tmp_path)

    @pytest.mark.parametrize(
        ("transport", "kind"),
        [
            ("http", "StreamableHttpTransport"),
            ("streamable_http", "StreamableHttpTransport"),
            ("sse", "SSETransport"),
        ],
    )
    @pytest.mark.usefixtures("mcp_client_imported")
    def test_url_client_keeps_its_transport_and_headers(self, transport, kind):
        headers = {"Authorization": "Bearer token"}
        connection = {"url": "http://localhost:1/mcp", "headers": headers}
        target = mcp_client._fastmcp_client(
            {"transport": transport, **connection}
        ).transport
        assert type(target).__name__ == kind
        assert {"url": target.url, "headers": target.headers} == connection


# ---- cut-off stdio discovery ----

# Answers tools/list, then keeps running after its stdin closes, so the SDK's
# 2s "wait for exit" never ends on its own.
_STUBBORN_STDIO_SERVER = textwrap.dedent(
    """
    import json, os, sys, time

    pidfile = sys.argv[1]
    with open(pidfile, "w") as f:
        f.write(str(os.getpid()))

    def send(msg):
        sys.stdout.write(json.dumps(msg) + "\\n")
        sys.stdout.flush()

    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "stubborn", "version": "0"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": "ping", "inputSchema": {"type": "object"}}]}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": {}})

    open(pidfile + ".stdin-closed", "w").close()
    while True:
        time.sleep(1)
    """
)


class TestCutOffStdioDiscoveryKillsServer:
    """A stdio server whose discovery is cut short, or that ignores its stdin
    closing, is killed rather than left running (#580)."""

    async def test_deadline_during_shutdown_does_not_hang(self, tmp_path, monkeypatch):
        """End to end with a real subprocess: the time limit runs out once the
        server sees its stdin close, inside the SDK's wait for it to exit."""
        import asyncio

        import psutil

        from EvoScientist.mcp import client as mcp_client

        script = tmp_path / "stubborn_server.py"
        script.write_text(_STUBBORN_STDIO_SERVER)
        pidfile = tmp_path / "server.pid"
        config = {
            "stubborn": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(script), str(pidfile)],
            }
        }
        limit = 60.0
        deadlines: list[asyncio.Timeout] = []
        real_timeout = asyncio.timeout

        def recording_timeout(delay):
            timeout = real_timeout(delay)
            if delay == limit:
                deadlines.append(timeout)
            return timeout

        monkeypatch.setattr(asyncio, "timeout", recording_timeout)
        load = asyncio.create_task(mcp_client._load_tools(config, timeout=limit))
        closed = tmp_path / "server.pid.stdin-closed"
        async with asyncio.timeout(30):
            while not closed.exists() and not load.done():
                await asyncio.sleep(0.01)
        (deadline,) = deadlines
        deadline.reschedule(asyncio.get_running_loop().time())

        result = await asyncio.wait_for(load, timeout=15)

        assert result == {"stubborn": []}
        # The kill can still be finishing when ``_load_tools`` returns, so
        # wait for the process to go away rather than check it only once.
        pid = int(pidfile.read_text())
        try:
            psutil.Process(pid).wait(timeout=5)
        except psutil.NoSuchProcess:
            pass  # Already gone.
        except psutil.TimeoutExpired:
            pytest.fail(f"stdio server {pid} is still running after the kill")

    async def test_sdk_timeout_kills_once_without_logging(self, tmp_path, caplog):
        """End to end with no time limit: the SDK's own 2s wait runs out on a
        server that ignores stdin closing. The server must be killed, and the
        kill must not log anything."""
        import asyncio
        import logging

        import psutil

        from EvoScientist.mcp import client as mcp_client

        script = tmp_path / "stubborn_server.py"
        script.write_text(_STUBBORN_STDIO_SERVER)
        pidfile = tmp_path / "server.pid"
        config = {
            "stubborn": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(script), str(pidfile)],
            }
        }
        caplog.set_level(logging.WARNING)

        result = await asyncio.wait_for(mcp_client._load_tools(config), timeout=15)

        assert [tool.name for tool in result["stubborn"]] == ["ping"]
        pid = int(pidfile.read_text())
        try:
            psutil.Process(pid).wait(timeout=5)
        except psutil.NoSuchProcess:
            pass  # Already gone.
        except psutil.TimeoutExpired:
            pytest.fail(f"stdio server {pid} is still running after the kill")
        if sys.platform != "darwin":
            assert [r.getMessage() for r in caplog.records] == []


# ---- _filter_tools ----


def _make_tool(name: str):
    """Create a minimal mock tool with a .name attribute."""
    return SimpleNamespace(name=name)


class TestOwnedRuntimeLoading:
    def test_reuses_caller_runtime_for_discovery(self, monkeypatch):
        executions: list[tuple[str, asyncio.AbstractEventLoop]] = []
        tool = _make_tool("search")

        async def fake_load(_config, *, on_progress=None, timeout=None):
            executions.append(
                (threading.current_thread().name, asyncio.get_running_loop())
            )
            return {"server": [tool]}

        monkeypatch.setattr("EvoScientist.mcp.client._load_tools", fake_load)
        config = {"server": {"transport": "http", "url": "http://example.test"}}

        with AsyncRuntime(thread_name="test-mcp-runtime") as runtime:
            first = load_mcp_tools(config, runtime=runtime)
            second = load_mcp_tools(config, runtime=runtime)

        assert first == {"main": [tool]}
        assert second == {"main": [tool]}
        assert [thread for thread, _loop in executions] == [
            "test-mcp-runtime",
            "test-mcp-runtime",
        ]
        assert executions[0][1] is executions[1][1]

    def test_direct_caller_gets_a_scoped_runtime(self, monkeypatch):
        execution: dict[str, object] = {}

        async def fake_load(_config, *, on_progress=None, timeout=None):
            execution["thread"] = threading.current_thread().name
            execution["loop"] = asyncio.get_running_loop()
            return {"server": []}

        monkeypatch.setattr("EvoScientist.mcp.client._load_tools", fake_load)
        config = {"server": {"transport": "http", "url": "http://example.test"}}

        assert load_mcp_tools(config) == {"main": []}
        assert execution["thread"] == "evosci-mcp-runtime"
        assert isinstance(execution["loop"], asyncio.AbstractEventLoop)
        assert not any(
            thread.name == "evosci-mcp-runtime" and thread.is_alive()
            for thread in threading.enumerate()
        )

    async def test_direct_caller_does_not_hide_running_loop_violation(self):
        config = {"server": {"transport": "http", "url": "http://example.test"}}

        with pytest.raises(AsyncRuntimeError, match=r"await aload_mcp_tools\(config"):
            load_mcp_tools(config)


class TestFilterTools:
    def test_none_allowlist_passes_all(self):
        tools = [_make_tool("a"), _make_tool("b"), _make_tool("c")]
        assert _filter_tools(tools, None) == tools

    def test_allowlist_filters(self):
        tools = [_make_tool("a"), _make_tool("b"), _make_tool("c")]
        result = _filter_tools(tools, ["a", "c"])
        assert [t.name for t in result] == ["a", "c"]

    def test_empty_allowlist_filters_all(self):
        tools = [_make_tool("a"), _make_tool("b")]
        assert _filter_tools(tools, []) == []

    def test_empty_tools_list(self):
        assert _filter_tools([], ["a"]) == []
        assert _filter_tools([], None) == []

    # Wildcard tests

    def test_wildcard_star_suffix(self):
        """Test *_exa pattern matching."""
        tools = [
            _make_tool("web_search_exa"),
            _make_tool("get_code_context_exa"),
            _make_tool("company_research_exa"),
            _make_tool("unrelated_tool"),
        ]
        result = _filter_tools(tools, ["*_exa"])
        assert [t.name for t in result] == [
            "web_search_exa",
            "get_code_context_exa",
            "company_research_exa",
        ]

    def test_wildcard_question_mark(self):
        """Test ? matches single character."""
        tools = [
            _make_tool("tool_1"),
            _make_tool("tool_2"),
            _make_tool("tool_10"),
        ]
        result = _filter_tools(tools, ["tool_?"])
        assert [t.name for t in result] == ["tool_1", "tool_2"]

    def test_wildcard_character_class(self):
        """Test [seq] matches characters in sequence."""
        tools = [
            _make_tool("tool_a"),
            _make_tool("tool_b"),
            _make_tool("tool_c"),
            _make_tool("tool_d"),
        ]
        result = _filter_tools(tools, ["tool_[abc]"])
        assert [t.name for t in result] == ["tool_a", "tool_b", "tool_c"]

    def test_wildcard_mixed_with_exact(self):
        """Test mixing wildcard and exact patterns."""
        tools = [
            _make_tool("web_search_exa"),
            _make_tool("get_code_context_exa"),
            _make_tool("specific_tool"),
            _make_tool("another_tool"),
        ]
        result = _filter_tools(tools, ["*_exa", "specific_tool"])
        assert [t.name for t in result] == [
            "web_search_exa",
            "get_code_context_exa",
            "specific_tool",
        ]

    def test_wildcard_overlapping_patterns(self):
        """Test overlapping patterns don't duplicate results."""
        tools = [_make_tool("tool_abc"), _make_tool("tool_xyz")]
        result = _filter_tools(tools, ["tool_*", "*_abc"])
        # Should include each tool only once
        assert [t.name for t in result] == ["tool_abc", "tool_xyz"]


# ---- _route_tools ----


class TestRouteTools:
    def test_default_routes_to_main(self):
        config = {"srv": {"transport": "stdio"}}
        server_tools = {"srv": [_make_tool("x")]}
        result = _route_tools(config, server_tools)
        assert "main" in result
        assert [t.name for t in result["main"]] == ["x"]
        assert _route_tools(config, {"srv": []}) == {"main": []}

    def test_expose_to_named_agent(self):
        config = {"srv": {"transport": "stdio", "expose_to": ["code-agent"]}}
        server_tools = {"srv": [_make_tool("x"), _make_tool("y")]}
        result = _route_tools(config, server_tools)
        assert "code-agent" in result
        assert "main" not in result
        assert [t.name for t in result["code-agent"]] == ["x", "y"]

    def test_expose_to_multiple_agents(self):
        config = {"srv": {"transport": "stdio", "expose_to": ["main", "code-agent"]}}
        server_tools = {"srv": [_make_tool("x")]}
        result = _route_tools(config, server_tools)
        assert [t.name for t in result["main"]] == ["x"]
        assert [t.name for t in result["code-agent"]] == ["x"]

    def test_tool_filter_applied(self):
        config = {"srv": {"transport": "stdio", "tools": ["b"]}}
        server_tools = {"srv": [_make_tool("a"), _make_tool("b"), _make_tool("c")]}
        result = _route_tools(config, server_tools)
        assert [t.name for t in result["main"]] == ["b"]

    def test_multiple_servers(self):
        config = {
            "s1": {"transport": "stdio", "expose_to": ["main"]},
            "s2": {"transport": "http", "expose_to": ["research-agent"]},
        }
        server_tools = {
            "s1": [_make_tool("a")],
            "s2": [_make_tool("b")],
        }
        result = _route_tools(config, server_tools)
        assert [t.name for t in result["main"]] == ["a"]
        assert [t.name for t in result["research-agent"]] == ["b"]

    def test_expose_to_string_not_list(self):
        config = {"srv": {"transport": "stdio", "expose_to": "debug-agent"}}
        server_tools = {"srv": [_make_tool("x")]}
        result = _route_tools(config, server_tools)
        assert "debug-agent" in result


# ---- add_mcp_server / remove_mcp_server ----


@pytest.fixture
def user_mcp_dir(tmp_path, monkeypatch):
    """Redirect user MCP config to a temp directory."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "mcp.yaml"
    monkeypatch.setattr("EvoScientist.mcp.client.USER_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr("EvoScientist.mcp.client.USER_MCP_CONFIG", cfg_file)
    monkeypatch.setattr(
        "EvoScientist.mcp.client._ensure_node_for_stdio", lambda _config: None
    )
    return cfg_file


class TestAddMcpServer:
    def test_add_stdio_server(self, user_mcp_dir):
        entry = add_mcp_server(
            "fs", "stdio", command="npx", args=["-y", "server", "/tmp"]
        )
        assert entry["transport"] == "stdio"
        assert entry["command"] == "npx"
        assert entry["args"] == ["-y", "server", "/tmp"]
        # Verify persisted
        data = yaml.safe_load(user_mcp_dir.read_text())
        assert "fs" in data

    def test_add_http_server(self, user_mcp_dir):
        entry = add_mcp_server(
            "api",
            "http",
            url="http://localhost:8080/mcp",
            headers={"Authorization": "Bearer tok"},
        )
        assert entry["url"] == "http://localhost:8080/mcp"
        assert entry["headers"]["Authorization"] == "Bearer tok"

    def test_add_sse_server(self, user_mcp_dir):
        entry = add_mcp_server("sse-srv", "sse", url="http://localhost:9090/sse")
        assert entry["transport"] == "sse"

    def test_add_websocket_server_raises(self, user_mcp_dir):
        with pytest.raises(ValueError, match=re.escape(mcp_client._WEBSOCKET_GONE)):
            add_mcp_server("ws", "websocket", url="ws://localhost:8765")
        assert not user_mcp_dir.exists()

    def test_add_with_tools_and_expose_to(self, user_mcp_dir):
        entry = add_mcp_server(
            "fs",
            "stdio",
            command="npx",
            args=[],
            tools=["read_file"],
            expose_to=["main", "code-agent"],
        )
        assert entry["tools"] == ["read_file"]
        assert entry["expose_to"] == ["main", "code-agent"]

    def test_add_replaces_existing(self, user_mcp_dir):
        add_mcp_server("srv", "stdio", command="old")
        add_mcp_server("srv", "http", url="http://new")
        data = yaml.safe_load(user_mcp_dir.read_text())
        assert data["srv"]["transport"] == "http"

    def test_add_invalid_transport_raises(self, user_mcp_dir):
        with pytest.raises(ValueError, match="Unknown transport"):
            add_mcp_server("bad", "carrier_pigeon", url="coo://rooftop")

    def test_stdio_without_command_raises(self, user_mcp_dir):
        with pytest.raises(ValueError, match="requires a command"):
            add_mcp_server("bad", "stdio")

    def test_http_without_url_raises(self, user_mcp_dir):
        with pytest.raises(ValueError, match="requires a url"):
            add_mcp_server("bad", "http")

    def test_add_with_env(self, user_mcp_dir):
        entry = add_mcp_server(
            "fs", "stdio", command="npx", args=[], env={"FOO": "bar"}
        )
        assert entry["env"] == {"FOO": "bar"}

    def test_add_ensures_node_before_reading(self, user_mcp_dir, monkeypatch):
        from EvoScientist.mcp import client as mcp_client

        user_mcp_dir.write_text("bad: null\n")
        calls = []

        def ensure_node(config):
            calls.append((config, "fs" in yaml.safe_load(user_mcp_dir.read_text())))
            with user_mcp_dir.open("a") as f:
                f.write("api:\n  transport: http\n  url: http://x/mcp\n")

        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", ensure_node)
        add_mcp_server("fs", "stdio", command="npx", args=[])
        saved = yaml.safe_load(user_mcp_dir.read_text())
        assert calls == [({"fs": saved["fs"]}, False)]
        assert "api" in saved


class TestRemoveMcpServer:
    def test_remove_existing(self, user_mcp_dir):
        add_mcp_server("fs", "stdio", command="npx")
        assert remove_mcp_server("fs") is True
        data = yaml.safe_load(user_mcp_dir.read_text()) or {}
        assert "fs" not in data

    def test_remove_nonexistent(self, user_mcp_dir):
        assert remove_mcp_server("nope") is False

    def test_remove_preserves_others(self, user_mcp_dir):
        add_mcp_server("a", "stdio", command="cmd1")
        add_mcp_server("b", "http", url="http://x")
        remove_mcp_server("a")
        data = yaml.safe_load(user_mcp_dir.read_text())
        assert "a" not in data
        assert "b" in data


# ---- _parse_mcp_add_args (CLI arg parser) ----


class TestParseMcpAddArgs:
    def test_stdio_basic(self):
        r = parse_mcp_add_args(["fs", "npx", "-y", "server", "/tmp"])
        assert r["name"] == "fs"
        assert r["transport"] == "stdio"
        assert r["command"] == "npx"
        assert r["args"] == ["-y", "server", "/tmp"]

    def test_http_auto_detected(self):
        r = parse_mcp_add_args(["api", "http://localhost:8080/mcp"])
        assert r["transport"] == "http"
        assert r["url"] == "http://localhost:8080/mcp"

    def test_https_auto_detected(self):
        r = parse_mcp_add_args(["api", "https://example.com/mcp"])
        assert r["transport"] == "http"
        assert r["url"] == "https://example.com/mcp"

    def test_ws_target_refused_when_added(self, user_mcp_dir):
        with pytest.raises(ValueError, match=re.escape(mcp_client._WEBSOCKET_GONE)):
            add_mcp_server(**parse_mcp_add_args(["ws", "ws://localhost:9090"]))
        assert not user_mcp_dir.exists()

    def test_explicit_transport_override(self):
        r = parse_mcp_add_args(["srv", "https://example.com/sse", "--transport", "sse"])
        assert r["transport"] == "sse"
        assert r["url"] == "https://example.com/sse"

    def test_explicit_transport_short_flag(self):
        r = parse_mcp_add_args(["srv", "https://x", "-T", "sse"])
        assert r["transport"] == "sse"

    def test_tools_flag(self):
        r = parse_mcp_add_args(["srv", "http://x", "--tools", "a,b"])
        assert r["tools"] == ["a", "b"]

    def test_expose_to_flag(self):
        r = parse_mcp_add_args(["srv", "http://x", "--expose-to", "main,code-agent"])
        assert r["expose_to"] == ["main", "code-agent"]

    def test_header_flag(self):
        r = parse_mcp_add_args(
            ["srv", "http://x", "--header", "Authorization:Bearer tok"]
        )
        assert r["headers"] == {"Authorization": "Bearer tok"}

    def test_env_flag(self):
        r = parse_mcp_add_args(["srv", "cmd", "--env", "FOO=bar"])
        assert r["env"] == {"FOO": "bar"}

    def test_too_few_tokens_raises(self):
        with pytest.raises(ValueError, match="Usage"):
            parse_mcp_add_args(["fs"])

    def test_double_dash_ignored(self):
        r = parse_mcp_add_args(["srv", "npx", "--", "-y", "pkg"])
        assert r["command"] == "npx"
        assert r["args"] == ["-y", "pkg"]
        assert "--" not in r["args"]

    def test_env_ref_flag(self):
        r = parse_mcp_add_args(["srv", "cmd", "--env-ref", "FOO"])
        assert r["env"] == {"FOO": "${FOO}"}

    def test_env_ref_and_env_combined(self):
        r = parse_mcp_add_args(
            ["srv", "cmd", "--env", "DEBUG=true", "--env-ref", "API_KEY"]
        )
        assert r["env"] == {"DEBUG": "true", "API_KEY": "${API_KEY}"}

    def test_missing_command_or_url_raises(self):
        with pytest.raises(ValueError, match="command or URL is required"):
            parse_mcp_add_args(["fs", "--tools", "a"])


# ---- edit_mcp_server ----


class TestEditMcpServer:
    def test_edit_tools(self, user_mcp_dir):
        add_mcp_server("fs", "stdio", command="npx", tools=["read_file"])
        edit_mcp_server("fs", tools=["write_file", "list_dir"])
        saved = yaml.safe_load(user_mcp_dir.read_text())["fs"]
        assert saved["tools"] == ["write_file", "list_dir"]
        assert saved["command"] == "npx"

        edit_mcp_server("fs", tools=None)
        saved = yaml.safe_load(user_mcp_dir.read_text())["fs"]
        assert "tools" not in saved
        assert saved["command"] == "npx"

    def test_edit_url(self, user_mcp_dir):
        add_mcp_server("api", "http", url="http://old:8080/mcp")
        entry = edit_mcp_server("api", url="http://new:9090/mcp")
        assert entry["url"] == "http://new:9090/mcp"
        assert entry["transport"] == "http"  # unchanged

    def test_edit_nonexistent_raises(self, user_mcp_dir):
        with pytest.raises(KeyError, match="not found"):
            edit_mcp_server("nope", tools=["a"])

    def test_edit_invalid_transport_raises(self, user_mcp_dir):
        add_mcp_server("fs", "stdio", command="npx")
        with pytest.raises(ValueError, match="Unknown transport"):
            edit_mcp_server("fs", transport="carrier_pigeon")

    def test_edit_removes_required_field_raises(self, user_mcp_dir):
        add_mcp_server("fs", "stdio", command="npx")
        with pytest.raises(ValueError, match="requires a command"):
            edit_mcp_server("fs", command=None)

    def test_edit_preserves_unrelated_fields(self, user_mcp_dir):
        add_mcp_server(
            "fs",
            "stdio",
            command="npx",
            args=["-y", "srv"],
            tools=["a"],
            expose_to=["main"],
        )
        entry = edit_mcp_server("fs", expose_to=["code-agent"])
        assert entry["tools"] == ["a"]
        assert entry["args"] == ["-y", "srv"]
        assert entry["expose_to"] == ["code-agent"]

    def test_edit_ensures_node_before_saving(self, user_mcp_dir, monkeypatch):
        from EvoScientist.mcp import client as mcp_client

        user_mcp_dir.write_text("bad: null\n")
        add_mcp_server("fs", "stdio", command="echo", args=[])
        calls = []

        def ensure_node(config):
            calls.append((config, yaml.safe_load(user_mcp_dir.read_text())))
            with user_mcp_dir.open("a") as f:
                f.write("api:\n  transport: http\n  url: http://x/mcp\n")

        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", ensure_node)
        edit_mcp_server("fs", command="npx")
        saved = yaml.safe_load(user_mcp_dir.read_text())
        [(config, on_disk)] = calls
        assert config == {"fs": saved["fs"]}
        assert on_disk["fs"]["command"] == "echo"
        assert "api" in saved

    def test_edit_keeps_a_removal_made_during_the_node_check(
        self, user_mcp_dir, monkeypatch
    ):
        from EvoScientist.mcp import client as mcp_client

        add_mcp_server("fs", "stdio", command="echo", args=[])
        monkeypatch.setattr(
            mcp_client,
            "_ensure_node_for_stdio",
            lambda _config: remove_mcp_server("fs"),
        )
        with pytest.raises(KeyError):
            edit_mcp_server("fs", command="npx")
        assert "fs" not in (yaml.safe_load(user_mcp_dir.read_text()) or {})


# ---- parse_mcp_edit_args ----


class TestParseMcpEditArgs:
    def test_basic_field(self):
        name, fields = parse_mcp_edit_args(["srv", "--url", "http://new"])
        assert name == "srv"
        assert fields["url"] == "http://new"

    def test_tools_none_clears(self):
        _, fields = parse_mcp_edit_args(["srv", "--tools", "none"])
        assert fields["tools"] is None

    def test_expose_to_csv(self):
        _, fields = parse_mcp_edit_args(["srv", "--expose-to", "main,code-agent"])
        assert fields["expose_to"] == ["main", "code-agent"]

    def test_multiple_fields(self):
        _, fields = parse_mcp_edit_args(["srv", "--url", "http://x", "--tools", "a,b"])
        assert fields["url"] == "http://x"
        assert fields["tools"] == ["a", "b"]

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="Usage"):
            parse_mcp_edit_args([])

    def test_no_fields_raises(self):
        with pytest.raises(ValueError, match="No fields"):
            parse_mcp_edit_args(["srv"])


# ---- _load_tools progress callback ----


@pytest.fixture
def mcp_client_imported():
    """Import the MCP client through the loader's guarded import.

    ``_load_tools`` imports ``langchain.mcp`` on its first call, which takes
    seconds on a cold disk, so a test with a short wall clock imports it first.
    A test that builds FastMCP clients directly imports it this way so FastMCP
    reads no ``.env`` from the working folder.
    """
    mcp_client._quiet_import_langchain_mcp()


class TestLoadToolsProgressCallback:
    """Verify per-server ``on_progress`` events fire in the expected order."""

    @staticmethod
    def _patch_discovery(monkeypatch, behavior):
        """Make each server's discovery follow *behavior* — a
        ``dict[server_name, list | Exception]``.  Each success value is
        returned; Exception values are raised.
        """

        async def discover(name, connection):
            outcome = behavior[name]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)

    async def test_success_emits_start_then_success_with_tool_count(self, monkeypatch):
        from EvoScientist.mcp.client import _load_tools

        events: list[tuple[str, str, str]] = []
        self._patch_discovery(
            monkeypatch,
            {"srv": ["tool1", "tool2", "tool3"]},
        )

        config = {"srv": {"transport": "stdio", "command": "demo"}}

        def record(event, name, detail):
            events.append((event, name, detail))

        await _load_tools(config, on_progress=record)

        assert events == [
            ("start", "srv", ""),
            ("success", "srv", "3"),
        ]

    async def test_failure_emits_start_then_error_with_detail(self, monkeypatch):
        """A failing server is reported on its own; a healthy one still loads."""
        from EvoScientist.mcp.client import _load_tools

        events: list[tuple[str, str, str]] = []
        self._patch_discovery(
            monkeypatch, {"srv": ConnectionError("refused"), "ok_srv": ["a"]}
        )

        config = {
            "srv": {"transport": "stdio", "command": "demo"},
            "ok_srv": {"transport": "stdio", "command": "demo"},
        }

        def record(event, name, detail):
            events.append((event, name, detail))

        result = await _load_tools(config, on_progress=record)

        assert result == {"srv": [], "ok_srv": ["a"]}
        by_server: dict[str, list[tuple[str, str]]] = {}
        for event, name, detail in events:
            by_server.setdefault(name, []).append((event, detail))
        assert by_server == {
            "srv": [("start", ""), ("error", "refused")],
            "ok_srv": [("start", ""), ("success", "1")],
        }

    async def test_unresolved_node_server_is_reported_and_not_started(
        self, monkeypatch, tmp_path
    ):
        """An ``npx`` not on PATH would be taken from the current directory."""
        from EvoScientist.mcp import client as mcp_client

        seen: list[str] = []

        async def discover(name, connection):
            seen.append(name)
            return ["tool1"]

        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", lambda _c: None)
        monkeypatch.setattr(
            mcp_client.sys, "executable", str(tmp_path / "nowhere" / "python")
        )
        cwd = _fake_npx(tmp_path / "project")
        monkeypatch.chdir(cwd)
        monkeypatch.setenv("PATH", os.pathsep.join([".", str(tmp_path / "empty")]))
        config = {
            "fs": {"transport": "stdio", "command": "npx", "args": []},
            "srv": {"transport": "stdio", "command": "demo"},
        }
        events: list[tuple[str, str, str]] = []

        result = await mcp_client._load_tools(
            config, on_progress=lambda *e: events.append(e)
        )

        assert seen == ["srv"]
        assert result == {"fs": [], "srv": ["tool1"]}
        assert events[:2] == [
            ("start", "fs", ""),
            (
                "error",
                "fs",
                "npx was not found on PATH. Run 'EvoSci setup' to install Node.js",
            ),
        ]

    async def test_unresolved_node_server_in_langgraph_dev_names_server_stop(
        self, monkeypatch, tmp_path
    ):
        """The server keeps a failed load until it restarts, so EvoSci setup
        alone does not bring the server's tools back."""
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setattr(paths, "SERVER_PROCESS", True)
        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", lambda _c: None)
        monkeypatch.setattr(
            mcp_client.sys, "executable", str(tmp_path / "nowhere" / "python")
        )
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        events: list[tuple[str, str, str]] = []

        await mcp_client._load_tools(
            {"fs": {"transport": "stdio", "command": "npx", "args": []}},
            on_progress=lambda *e: events.append(e),
        )

        (failure,) = [e for e in events if e[0] == "error"]
        assert "EvoSci server stop" in failure[2]

    async def test_unresolved_node_server_alone_returns_its_failure(
        self, monkeypatch, tmp_path
    ):
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", lambda _c: None)
        monkeypatch.setattr(
            mcp_client.sys, "executable", str(tmp_path / "nowhere" / "python")
        )
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        config = {"fs": {"transport": "stdio", "command": "npx"}}
        assert await mcp_client._load_tools(config) == {"fs": []}

    def test_node_server_with_its_own_path_is_resolved_there(
        self, monkeypatch, tmp_path
    ):
        """On POSIX the server's command is searched on the PATH its mcp.yaml
        env sets; it starts from there, never from the current directory."""
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setattr(
            mcp_client.sys, "executable", str(tmp_path / "nowhere" / "python")
        )
        own = _fake_npx(tmp_path / "opt" / "node22" / "bin")
        monkeypatch.chdir(_fake_npx(tmp_path / "project"))
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        server_path = os.pathsep.join([".", str(own)])
        config = {
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "env": {"PATH": server_path},
            },
            "cwd": {"transport": "stdio", "command": "npx", "env": {"PATH": "."}},
        }
        assert mcp_client._unresolved_node_servers(config) == ["cwd"]
        command = mcp_client._build_connections(config)["fs"]["command"]
        assert Path(command).parent == own

    async def test_callback_errors_do_not_break_the_load(self, monkeypatch):
        from EvoScientist.mcp.client import _load_tools

        self._patch_discovery(monkeypatch, {"srv": ["tool1"]})

        config = {"srv": {"transport": "stdio", "command": "demo"}}

        def bad_callback(event, name, detail):
            raise RuntimeError("callback bug")

        result = await _load_tools(config, on_progress=bad_callback)
        assert result == {"srv": ["tool1"]}

    async def test_each_server_is_discovered_with_its_own_connection(self, monkeypatch):
        """One discovery per server, so one server failing to start leaves
        the others' tools and names untouched."""
        calls: list[tuple[str, str]] = []

        async def discover(name, connection):
            calls.append((name, connection["url"]))
            return [f"tool-of-{name}"]

        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        config = {
            "a": {"transport": "http", "url": "http://a.test/mcp"},
            "b": {"transport": "sse", "url": "http://b.test/sse"},
        }

        result = await mcp_client._load_tools(config)

        assert sorted(calls) == [("a", "http://a.test/mcp"), ("b", "http://b.test/sse")]
        assert result == {"a": ["tool-of-a"], "b": ["tool-of-b"]}

    async def test_semaphore_caps_concurrent_connections(self, monkeypatch):
        """Many configured servers must not all spawn at once."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        inflight = {"count": 0, "peak": 0}

        async def discover(name, connection):
            inflight["count"] += 1
            inflight["peak"] = max(inflight["peak"], inflight["count"])
            # Yield so sibling tasks can try to enter concurrently.
            await asyncio.sleep(0)
            inflight["count"] -= 1
            return [f"tool-of-{name}"]

        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        # Force a small cap so the test doesn't depend on the default.
        monkeypatch.setattr(mcp_client, "_MAX_CONCURRENT_CONNECTIONS", 3)

        config = {
            f"srv{i}": {"transport": "stdio", "command": "demo"} for i in range(10)
        }
        await mcp_client._load_tools(config)

        assert inflight["peak"] <= 3
        assert inflight["peak"] > 1  # sanity: we *are* parallelizing

    @pytest.mark.usefixtures("mcp_client_imported")
    async def test_slow_server_is_skipped_after_timeout(self, monkeypatch):
        """A server that never answers is cancelled, reported as an error and
        left out, and the other servers still load."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        cancelled = asyncio.Event()

        async def discover(name, connection):
            if name == "slow_srv":
                # Cancellation is what makes the discovery shut a stdio
                # subprocess down, so check it happens, not just that the
                # load returns.
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
            return ["a"]

        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)

        events: list[tuple[str, str, str]] = []

        def record(event, name, detail):
            events.append((event, name, detail))

        config = {
            "ok_srv": {"transport": "stdio", "command": "demo"},
            "slow_srv": {"transport": "stdio", "command": "demo"},
        }
        result = await asyncio.wait_for(
            mcp_client._load_tools(config, on_progress=record, timeout=0.05),
            timeout=5,
        )

        assert result == {"ok_srv": ["a"], "slow_srv": []}
        assert cancelled.is_set()
        by_server = {}
        for ev, name, detail in events:
            by_server.setdefault(name, []).append((ev, detail))
        assert by_server["ok_srv"] == [("start", ""), ("success", "1")]
        assert by_server["slow_srv"] == [
            ("start", ""),
            ("error", "timed out after 0.05s"),
        ]

    async def test_timeout_raised_inside_discovery_keeps_its_message(self, monkeypatch):
        """A TimeoutError from the server itself (e.g. a handshake) is not
        reported as our own deadline."""
        from EvoScientist.mcp.client import _load_tools

        events: list[tuple[str, str, str]] = []
        self._patch_discovery(
            monkeypatch, {"srv": TimeoutError("opening handshake timed out")}
        )

        config = {"srv": {"transport": "http", "url": "http://localhost:1/mcp"}}

        def record(event, name, detail):
            events.append((event, name, detail))

        await _load_tools(config, on_progress=record, timeout=5)

        assert events == [
            ("start", "srv", ""),
            ("error", "srv", "opening handshake timed out"),
        ]

    @pytest.mark.parametrize(
        ("transport", "server_process"),
        [
            ("stdio", False),
            ("stdio", True),
            ("http", True),
            ("streamable_http", True),
            ("sse", True),
        ],
    )
    def test_default_timeout_by_transport_and_process(
        self, monkeypatch, server_process, transport
    ):
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        if server_process:
            monkeypatch.setattr(paths, "SERVER_PROCESS", True)
        if transport != "stdio":
            expected = mcp_client._NETWORK_GET_TOOLS_TIMEOUT_SECONDS
        elif server_process:
            expected = mcp_client._SERVER_GET_TOOLS_TIMEOUT_SECONDS
        else:
            expected = None
        assert mcp_client._get_tools_timeout(transport) == expected

    async def test_loaders_delegate_default_deadlines_per_connection(self, monkeypatch):
        """The per-server loader determines defaults for each connection."""
        from EvoScientist.mcp import client as mcp_client

        seen: list[float | None] = []

        async def fake_load_tools(config, *, on_progress=None, timeout=None):
            seen.append(timeout)
            return {}

        monkeypatch.setattr(mcp_client, "_load_tools", fake_load_tools)
        monkeypatch.setattr(paths, "SERVER_PROCESS", True)

        config = {"srv": {"transport": "stdio", "command": "demo"}}
        await mcp_client.aload_mcp_tools(config)

        assert seen == [None]

    @pytest.mark.parametrize(
        ("server_process", "expected_tools"),
        [("1", []), (None, ["ping"])],
    )
    def test_sync_loader_cuts_off_slow_stdio_only_in_langgraph_dev(
        self, monkeypatch, server_process, expected_tools
    ):
        """``langgraph dev`` reaches ``_load_tools`` through the sync loader
        (via ``_load_mcp_tools_cached``). A slow stdio server is cut off there
        and left to finish everywhere else."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        async def discover(name, connection):
            await asyncio.sleep(0.5)
            return [SimpleNamespace(name="ping")]

        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        monkeypatch.setattr(mcp_client, "_SERVER_GET_TOOLS_TIMEOUT_SECONDS", 0.05)
        if server_process is None:
            monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        else:
            monkeypatch.setattr(paths, "SERVER_PROCESS", server_process == "1")

        config = {"slow_srv": {"transport": "stdio", "command": "demo"}}
        result = mcp_client.load_mcp_tools(config)

        tools = [tool.name for agent_tools in result.values() for tool in agent_tools]
        assert tools == expected_tools

    def test_sync_loader_warns_with_the_timeout_reason(self, monkeypatch, caplog):
        """With no ``on_progress`` (the ``langgraph dev`` path), a server that
        runs out of time is logged with the timeout, not an empty reason."""
        import asyncio
        import logging

        from EvoScientist.mcp import client as mcp_client

        async def discover(name, connection):
            # Long enough to outlast the 0.05s limit, short enough that a
            # missing limit fails the test instead of hanging it.
            await asyncio.sleep(2)
            return ["late"]

        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        monkeypatch.setattr(mcp_client, "_SERVER_GET_TOOLS_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(paths, "SERVER_PROCESS", True)

        config = {"slow_srv": {"transport": "stdio", "command": "demo"}}
        with caplog.at_level(logging.WARNING, logger=mcp_client.logger.name):
            mcp_client.load_mcp_tools(config)

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any(
            "'slow_srv'" in message and "timed out after 0.05s" in message
            for message in warnings
        ), warnings


@pytest.mark.usefixtures("mcp_client_imported")
class TestNetworkDiscoveryDeadline:
    @pytest.mark.parametrize("transport", ["http", "streamable_http", "sse"])
    async def test_cli_skips_hung_network_server_and_loads_healthy_tools(
        self, monkeypatch, transport
    ):
        from EvoScientist.mcp import client as mcp_client

        cancelled = asyncio.Event()
        tool = SimpleNamespace(name="healthy_tool")

        async def discover(name, connection):
            if name == "hung":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return [tool]

        monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.02)
        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        events = []
        config = {
            "hung": {"transport": transport, "url": "http://localhost:1/mcp"},
            "healthy": {"transport": "http", "url": "http://localhost:2/mcp"},
        }

        result = await asyncio.wait_for(
            mcp_client.aload_mcp_tools(
                config, on_progress=lambda *event: events.append(event)
            ),
            timeout=1,
        )

        assert result == {"main": [tool]}
        assert cancelled.is_set()
        assert ("error", "hung", "timed out after 0.02s") in events
        assert ("success", "healthy", "1") in events

    async def test_server_that_hangs_while_closing_is_given_up_on(self, monkeypatch):
        from EvoScientist.mcp import client as mcp_client

        async def discover(name, connection):
            # Ignores the deadline's cancellation; only the cleanup backstop
            # gets it out.
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.Event().wait()

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.02)
        monkeypatch.setattr(mcp_client, "_GET_TOOLS_CLEANUP_GRACE_SECONDS", 0.05)
        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        events = []

        result = await asyncio.wait_for(
            mcp_client._load_tools(
                {"hung": {"transport": "streamable_http", "url": "http://x/mcp"}},
                on_progress=lambda *event: events.append(event),
            ),
            timeout=1,
        )

        assert result == {"hung": []}
        assert ("error", "hung", "timed out after 0.02s") in events

    @pytest.mark.parametrize("sleep", ["asyncio", "anyio"])
    async def test_server_that_closes_within_the_grace_finishes_closing(
        self, monkeypatch, sleep
    ):
        """A timed-out server's short cleanup (its session DELETE) completes."""
        import anyio

        closed = []
        pause = asyncio.sleep if sleep == "asyncio" else anyio.sleep

        async def discover(name, connection):
            try:
                await asyncio.Event().wait()
            finally:
                await pause(0.1)
                closed.append(name)

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(mcp_client, "_GET_TOOLS_CLEANUP_GRACE_SECONDS", 1.0)
        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)
        events = []

        result = await asyncio.wait_for(
            mcp_client.aload_mcp_tools(
                {"hung": {"transport": "streamable_http", "url": "http://x/mcp"}},
                on_progress=lambda *event: events.append(event),
            ),
            timeout=3,
        )

        assert result == {"main": []}
        assert ("error", "hung", "timed out after 0.05s") in events
        assert closed == ["hung"]

    async def test_cli_stdio_startup_is_not_cut_off_by_network_budget(
        self, monkeypatch
    ):
        from EvoScientist.mcp import client as mcp_client

        async def discover(name, connection):
            await asyncio.sleep(0.03)
            return ["stdio_tool"]

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.001)
        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)

        result = await mcp_client._load_tools(
            {"stdio": {"transport": "stdio", "command": "demo"}}
        )

        assert result == {"stdio": ["stdio_tool"]}

    async def test_explicit_deadline_takes_precedence_over_network_budget(
        self, monkeypatch
    ):
        from EvoScientist.mcp import client as mcp_client

        async def discover(name, connection):
            await asyncio.sleep(0.03)
            return ["network_tool"]

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.001)
        monkeypatch.setattr(mcp_client, "_list_server_tools", discover)

        result = await mcp_client._load_tools(
            {"remote": {"transport": "http", "url": "http://localhost:1/mcp"}},
            timeout=1,
        )

        assert result == {"remote": ["network_tool"]}


# ---- _ensure_node_for_stdio ----


def _fake_npx(directory: Path) -> Path:
    """A folder holding an ``npx`` the PATH lookup accepts on this OS."""
    directory.mkdir(parents=True)
    exe = directory / ("npx.cmd" if os.name == "nt" else "npx")
    exe.write_text("")
    exe.chmod(0o755)
    return directory


class TestEnsureNodeForStdio:
    @pytest.fixture
    def calls(self, monkeypatch):
        from EvoScientist.setup import node as setup_node

        calls = {"ensure": 0, "activate": 0}
        monkeypatch.setattr(paths, "SERVER_PROCESS", False)

        def ensure(*_a, **_k):
            calls["ensure"] += 1

        def activate():
            calls["activate"] += 1

        monkeypatch.setattr(setup_node, "ensure_node", ensure)
        monkeypatch.setattr(setup_node, "activate_runtime", activate)
        return calls

    def test_installs_when_npx_missing(self, monkeypatch, calls, tmp_path):
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setenv("PATH", str(tmp_path))
        mcp_client._ensure_node_for_stdio(
            {
                "api": {"transport": "http", "url": "http://x"},
                "fs": {"transport": "stdio", "command": "npx", "args": []},
            }
        )
        assert calls == {"ensure": 1, "activate": 1}

    def test_npx_on_the_servers_own_path_needs_no_install(
        self, monkeypatch, calls, tmp_path
    ):
        from EvoScientist.mcp import client as mcp_client

        own = _fake_npx(tmp_path / "opt" / "node22" / "bin")
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        mcp_client._ensure_node_for_stdio(
            {"fs": {"transport": "stdio", "command": "npx", "env": {"PATH": str(own)}}}
        )
        assert calls == {"ensure": 0, "activate": 0}

    def test_npx_in_the_current_directory_does_not_count(
        self, monkeypatch, calls, tmp_path
    ):
        """On Windows ``shutil.which`` looks in the current directory first; an
        ``npx.cmd`` there must not stand in for a Node on PATH."""
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.chdir(_fake_npx(tmp_path / "project"))
        # "." is how PATH reaches the current directory on POSIX.
        monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "empty"), "."]))
        mcp_client._ensure_node_for_stdio(
            {"fs": {"transport": "stdio", "command": "npx"}}
        )
        assert calls == {"ensure": 1, "activate": 1}

    def test_a_command_with_a_folder_part_is_not_looked_up(
        self, monkeypatch, calls, tmp_path
    ):
        """``node_modules/.bin/npx`` names a file, not a program on PATH."""
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.chdir(tmp_path)
        _fake_npx(tmp_path / "node_modules" / ".bin")
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        name = "npx.cmd" if os.name == "nt" else "npx"
        mcp_client._ensure_node_for_stdio(
            {"fs": {"transport": "stdio", "command": f"node_modules/.bin/{name}"}}
        )
        assert calls == {"ensure": 0, "activate": 0}

    def test_a_command_with_its_windows_extension_is_found(
        self, monkeypatch, calls, tmp_path
    ):
        """``command: npx.cmd`` names the ``npx.cmd`` on PATH."""
        from EvoScientist.mcp import client as mcp_client
        from EvoScientist.setup import _install

        monkeypatch.setattr(_install, "_WINDOWS", True)
        monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
        nodejs = tmp_path / "nodejs"
        nodejs.mkdir()
        (nodejs / "npx.cmd").write_text("")
        monkeypatch.setenv("PATH", str(nodejs))
        mcp_client._ensure_node_for_stdio(
            {"fs": {"transport": "stdio", "command": "npx.cmd"}}
        )
        assert calls == {"ensure": 0, "activate": 0}
        assert mcp_client._resolve_command("npx.cmd") == str(nodejs / "npx.cmd")

    @pytest.mark.parametrize(
        "server",
        [
            {"transport": "stdio", "command": "npx"},  # on PATH
            {"transport": "stdio", "command": "uvx"},  # not a Node command
            {"transport": "http", "url": "http://x"},
        ],
    )
    def test_skips_when_not_needed(self, monkeypatch, calls, server, tmp_path):
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setenv("PATH", str(_fake_npx(tmp_path / "bin")))
        mcp_client._ensure_node_for_stdio({"s": server})
        assert calls == {"ensure": 0, "activate": 0}

    def test_failure_is_logged_not_raised(self, monkeypatch, caplog, tmp_path):
        from EvoScientist.mcp import client as mcp_client
        from EvoScientist.setup import node as setup_node
        from EvoScientist.setup.protocol import StageError

        def offline(*_a, **_k):
            raise StageError("download_failed", "offline")

        monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(setup_node, "ensure_node", offline)
        with caplog.at_level("WARNING"):
            mcp_client._ensure_node_for_stdio(
                {"fs": {"transport": "stdio", "command": "npx"}}
            )
        assert "offline" in caplog.text
        assert "EvoSci setup" in caplog.text

    def test_unexpected_error_is_logged_not_raised(self, monkeypatch, caplog, tmp_path):
        """A non-StageError from the install must not abort the MCP load for
        every server."""
        from EvoScientist.mcp import client as mcp_client
        from EvoScientist.setup import node as setup_node

        def broken(*_a, **_k):
            raise NotImplementedError("compression type 99")

        monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(setup_node, "ensure_node", broken)
        with caplog.at_level("WARNING"):
            mcp_client._ensure_node_for_stdio(
                {"fs": {"transport": "stdio", "command": "npx"}}
            )
        assert "compression type 99" in caplog.text

    def test_langgraph_dev_uses_node_installed_since_start_without_installing(
        self, monkeypatch, calls, tmp_path
    ):
        """The server lasts across sessions: a session or EvoSci setup may
        have installed the private Node after it started."""
        from EvoScientist.mcp import client as mcp_client

        monkeypatch.setattr(paths, "SERVER_PROCESS", True)
        monkeypatch.setenv("PATH", str(tmp_path))
        mcp_client._ensure_node_for_stdio(
            {"fs": {"transport": "stdio", "command": "npx"}}
        )
        assert calls == {"ensure": 0, "activate": 1}

    async def test_load_tools_checks_node_before_building_connections(
        self, monkeypatch
    ):
        from EvoScientist.mcp import client as mcp_client

        order: list[str] = []
        monkeypatch.setattr(
            mcp_client, "_ensure_node_for_stdio", lambda _c: order.append("node")
        )
        monkeypatch.setattr(
            mcp_client,
            "_unresolved_node_servers",
            lambda _c: order.append("lookup") or [],
        )
        monkeypatch.setattr(
            mcp_client, "_build_connections", lambda _c: order.append("connect") or {}
        )
        await mcp_client._load_tools({"fs": {"transport": "stdio", "command": "npx"}})
        assert order == ["node", "lookup", "connect"]

    async def test_load_tools_builds_connections_off_the_event_loop(self, monkeypatch):
        """Under mirror: cn building them may run ``npm config get registry``;
        looking ``npx`` up on PATH calls ``os.access``, which blockbuster
        refuses on an event loop inside ``langgraph dev``."""
        import threading

        from EvoScientist.mcp import client as mcp_client

        threads: dict[str, threading.Thread] = {}
        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", lambda _c: None)
        monkeypatch.setattr(
            mcp_client,
            "_unresolved_node_servers",
            lambda _c: threads.setdefault("lookup", threading.current_thread()) and [],
        )
        monkeypatch.setattr(
            mcp_client,
            "_build_connections",
            lambda _c: threads.setdefault("connect", threading.current_thread()) and {},
        )
        await mcp_client._load_tools({"fs": {"transport": "stdio", "command": "npx"}})
        assert set(threads) == {"lookup", "connect"}
        assert threading.current_thread() not in threads.values()


_CAPABILITY_RECORDING_SERVER = textwrap.dedent(
    """
    import json, sys

    record = sys.argv[1]

    def send(msg):
        sys.stdout.write(json.dumps(msg) + "\\n")
        sys.stdout.flush()

    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if method == "initialize":
            with open(record, "w") as f:
                json.dump(msg["params"].get("capabilities", {}), f)
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "recorder", "version": "0"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": "echo", "inputSchema": {"type": "object"}}]}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {
                "code": -32601, "message": "not found"}})
    """
)


class TestFastMCPClient:
    async def test_client_does_not_offer_elicitation(self, tmp_path):
        """A server that would ask the user only when the client can show a
        form carries on without asking, as before."""
        import json

        from EvoScientist.mcp import client as mcp_client

        script = tmp_path / "recorder.py"
        script.write_text(_CAPABILITY_RECORDING_SERVER)
        record = tmp_path / "capabilities.json"
        connection = {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(script), str(record)],
        }

        tools = await mcp_client.aload_mcp_tools({"recorder": connection})

        assert [t.name for t in tools["main"]] == ["echo"]
        assert "elicitation" not in json.loads(record.read_text())

    async def test_discovery_cut_short_closes_the_client(self, monkeypatch):
        """FastMCP keeps the connection in its own task: without a close, a
        stdio server outlives the deadline and the process cannot exit."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        closed = asyncio.Event()

        class HangingClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def list_tools(self):
                await asyncio.Event().wait()

            async def close(self):
                closed.set()

        monkeypatch.setattr(mcp_client, "_fastmcp_client", lambda _c: HangingClient())

        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await mcp_client._list_server_tools("s", {"transport": "http"})

        assert closed.is_set()


# An SDK 1 era server: it exits unless ``initialize`` comes first, and ends its
# tool list, here of two pages, with an empty cursor.
_OLD_SERVER = textwrap.dedent(
    """
    import json, os, signal, sys, time

    def send(mid, **body):
        print(json.dumps({"jsonrpc": "2.0", "id": mid, **body}), flush=True)

    def mark(step):
        with open(os.path.join(sys.argv[1], step), "w") as f:
            f.write(str(os.getpid()))

    started = False
    for line in sys.stdin:
        msg = json.loads(line)
        method, mid, params = msg["method"], msg.get("id"), msg.get("params") or {}
        if method == "initialize":
            started = True
            send(mid, result={
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "old", "version": "0"}})
        elif not started:
            sys.exit(1)
        elif method == "tools/list":
            if not params.get("cursor"):
                send(mid, result={"nextCursor": "2", "tools": [
                    {"name": "pid", "inputSchema": {"type": "object"},
                     "outputSchema": {"type": "object"}},
                    {"name": "refuse", "inputSchema": {
                        "type": "object", "properties": None, "required": None,
                        "additionalProperties": {}}}]})
            else:
                send(mid, result={"nextCursor": "", "tools": [
                    {"name": "broken", "inputSchema": {
                        "type": "object", "$ref": "#/$defs/Gone"}},
                    {"name": "half", "inputSchema": {
                        "type": "object",
                        "properties": {"repo": {"$ref": "#/$defs/Gone"}}}},
                    {"name": "link", "inputSchema": {
                        "type": "object", "$ref": "#/$defs/Link",
                        "$defs": {"Link": {
                            "properties": {"$ref": {"type": "string"}}}}}},
                    {"name": "idle", "inputSchema": {
                        "type": "object", "$ref": "#/$defs/Idle",
                        "$defs": {"Idle": {"properties": None, "required": None}}}},
                    {"name": "work", "inputSchema": {
                        "type": "object", "properties": {}, "$ref": "#/$defs/Work",
                        "$defs": {"Work": {
                            "properties": {"hours": {"type": "integer"}},
                            "required": ["hours"]}}}}]})
        elif method == "tools/call" and params["name"] == "refuse":
            send(mid, error={"code": -32602, "message": "query is too short"})
        elif method == "tools/call" and params["name"] == "work":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            mark("called")
            sys.stdin.read()
            os.close(1)
            mark("stopping")
            time.sleep(30)
        elif method == "tools/call":
            send(mid, result={
                "content": [{"type": "text", "text": str(os.getpid())}],
                "structuredContent": {"pid": os.getpid()}})
    """
)


@pytest.fixture
def old_server(tmp_path):
    script = tmp_path / "old_server.py"
    script.write_text(_OLD_SERVER)
    return {
        "old": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(script), str(tmp_path)],
        }
    }


async def _call(tool):
    """*tool*'s ToolMessage, as the agent's tool node gets it."""
    return await tool.ainvoke(
        {"type": "tool_call", "id": "1", "name": tool.name, "args": {}}
    )


def _text(message) -> str:
    return "\n".join(block["text"] for block in message.content)


class TestLoadedTools:
    """The tools a server's discovery returns, called for real."""

    async def test_server_that_wants_initialize_first_loads(self, old_server):
        tools = (await mcp_client.aload_mcp_tools(old_server))["main"]
        assert [tool.name for tool in tools] == ["pid", "refuse", "idle", "work"]

    async def test_a_warning_names_each_tool_left_out(self, old_server, caplog):
        """No model could be sent them, and a search that finds one would fail."""
        await mcp_client.aload_mcp_tools(old_server)
        skipped = [m for m in caplog.messages if "skipping" in m]
        for message, tool in zip(skipped, ("broken", "half", "link"), strict=True):
            assert message.startswith(f"MCP server 'old': skipping tool '{tool}'")
        assert "Reference '#/$defs/Gone' not found." in skipped[0]

    async def test_tool_search_can_read_the_tools(self, old_server):
        """It shows the user's name for a server, whose own may be a default, and
        reads the parameters, which this server leaves out, sets to null or
        refers to."""
        config = {"my notes": old_server["old"]}
        tools = (await mcp_client.aload_mcp_tools(config))["main"]
        assert {t.metadata["mcp"]["server"]["name"] for t in tools} == {"my notes"}
        pid, refuse, idle, work = (t.args_schema for t in tools)
        assert pid == {"type": "object", "properties": {}}
        assert refuse == {**pid, "additionalProperties": {}}
        assert (idle["properties"], idle.get("required", [])) == ({}, [])
        assert work["properties"] == {"hours": {"type": "integer"}}
        assert work["required"] == ["hours"]

    async def test_overlapping_calls_do_not_share_a_server(self, old_server):
        pid_tool, *_ = (await mcp_client.aload_mcp_tools(old_server))["main"]
        one, two = await asyncio.gather(_call(pid_tool), _call(pid_tool))
        assert one.status == two.status == "success"
        assert _text(one) != _text(two)

    async def test_agent_reads_why_the_server_refused_a_call(self, old_server):
        _, refuse, *_ = (await mcp_client.aload_mcp_tools(old_server))["main"]
        message = await _call(refuse)
        assert message.status == "error"
        assert _text(message).endswith("-32602. query is too short")

    def test_exit_after_a_cancelled_call_stops_the_server(self, old_server, tmp_path):
        """``asyncio.run`` cancels the shutdown that the cancelled call began."""
        import psutil

        *_, work = mcp_client.load_mcp_tools(old_server)["main"]

        async def cancel_and_exit():
            call = asyncio.create_task(_call(work))

            async def server_is(step):
                file = tmp_path / step
                while not file.exists() or not file.read_text():
                    assert not call.done()
                    await asyncio.sleep(0.02)
                return int(file.read_text())

            await server_is("called")
            call.cancel()
            return await server_is("stopping")

        started = time.monotonic()
        pid = asyncio.run(cancel_and_exit())
        assert time.monotonic() - started < 15
        with contextlib.suppress(psutil.NoSuchProcess):
            psutil.Process(pid).wait(timeout=5)

    async def test_http_result_over_one_mib(self, monkeypatch):
        from http.server import BaseHTTPRequestHandler, HTTPServer

        # No system proxy (registry, macOS settings) for the local server: a
        # non-empty proxy environment keeps urllib from reading them.
        monkeypatch.setenv("no_proxy", "*")

        size = 1024 * 1024 + 1

        class Server(BaseHTTPRequestHandler):
            def do_POST(self):
                import json

                length = int(self.headers["Content-Length"])
                request = json.loads(self.rfile.read(length))
                result = {
                    "initialize": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "big", "version": "0"},
                    },
                    "tools/list": {
                        "tools": [{"name": "big", "inputSchema": {"type": "object"}}]
                    },
                    "tools/call": {"content": [{"type": "text", "text": "x" * size}]},
                }.get(request["method"])
                if result is None:
                    self.send_response(202)
                    self.end_headers()
                    return
                reply = {"jsonrpc": "2.0", "id": request["id"], "result": result}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(f"data: {json.dumps(reply)}\n\n".encode())

            def do_GET(self):
                self.send_error(405)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Server)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/mcp"
            config = {"big": {"transport": "http", "url": url}}
            (tool,) = (await mcp_client.aload_mcp_tools(config))["main"]
            message = await _call(tool)
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()
            thread.join()
        assert message.status == "success"
        assert len(_text(message)) == size

    def test_first_load_and_call_in_a_server_process(self, old_server, tmp_path):
        """A fresh process, as the SDK's and FastMCP's imports happen once: the
        background server refuses file reads on the event loop, and the
        folder's ``.env`` is the user's, not FastMCP's."""
        import json
        import subprocess

        (tmp_path / ".env").write_text("FASTMCP_LOG_LEVEL=verbose\n")
        script = textwrap.dedent(
            """
            import asyncio, json, os, sys
            from langgraph_runtime_inmem.queue import _enable_blockbuster
            from EvoScientist.mcp.client import load_mcp_tools

            _enable_blockbuster()
            pid_tool, *_ = load_mcp_tools(json.loads(sys.argv[1]))["main"]
            call = {"type": "tool_call", "id": "1", "name": "pid", "args": {}}
            print(asyncio.run(pid_tool.ainvoke(call)).status)
            print("FASTMCP_ENV_FILE" in os.environ)
            """
        )
        root = str(Path(mcp_client.__file__).parents[2])
        env = {
            k: v for k, v in os.environ.items() if not k.upper().startswith("FASTMCP_")
        }
        result = subprocess.run(
            [sys.executable, "-c", script, json.dumps(old_server)],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": root, "EVOSCIENTIST_SERVER_PROCESS": "1"},
            capture_output=True,
            text=True,
            timeout=50,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        assert result.stdout.split() == ["success", "False"]
