"""Tests for EvoScientist.mcp module."""

import asyncio
import os
import shutil
import sys
import textwrap
import threading
from contextlib import asynccontextmanager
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
    def test_substitutes_env_var(self, monkeypatch):
        monkeypatch.setenv("MY_KEY", "secret123")
        assert _interpolate_env("Bearer ${MY_KEY}") == "Bearer secret123"

    def test_multiple_vars(self, monkeypatch):
        monkeypatch.setenv("HOST", "localhost")
        monkeypatch.setenv("PORT", "8080")
        assert _interpolate_env("${HOST}:${PORT}") == "localhost:8080"

    def test_missing_var_returns_empty(self, monkeypatch):
        monkeypatch.delenv("NONEXISTENT_VAR_XYZ", raising=False)
        assert _interpolate_env("${NONEXISTENT_VAR_XYZ}") == ""

    def test_no_vars_unchanged(self):
        assert _interpolate_env("plain text") == "plain text"

    def test_empty_string(self):
        assert _interpolate_env("") == ""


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
        """)
        )
        result = load_mcp_config()
        assert "my-server" in result
        assert result["my-server"]["transport"] == "stdio"

    def test_empty_file_returns_empty(self, mcp_config_file):
        mcp_config_file.write_text("")
        assert load_mcp_config() == {}

    def test_comments_only_returns_empty(self, mcp_config_file):
        mcp_config_file.write_text("# just a comment\n# another comment\n")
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

    def test_build_connections_resolves_command(self, monkeypatch):
        """_build_connections uses _resolve_command so the full path appears in output."""
        monkeypatch.setattr(
            "EvoScientist.mcp.client._resolve_command",
            lambda cmd, _path=None: f"/resolved/{cmd}",
        )
        config = {"srv": {"transport": "stdio", "command": "mytool", "args": []}}
        conns = _build_connections(config)
        assert conns["srv"]["command"] == "/resolved/mytool"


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

    def test_other_servers_get_no_node_rules(self, monkeypatch, node_rules):
        node_rules.update(mirror="cn", private=True)
        monkeypatch.setenv("npm_config_cafile", "/ca.pem")
        config = {"py": {"transport": "stdio", "command": "uvx", "args": ["x"]}}
        env = _build_connections(config)["py"].get("env", {})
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

    def test_clean_path_reaches_node_server_unchanged(
        self, monkeypatch, node_rules, tmp_path
    ):
        """An already-clean PATH with absolute entries reaches the server unchanged."""
        clean = os.pathsep.join(
            [str(tmp_path / "opt" / "node24" / "bin"), str(tmp_path / "usr" / "bin")]
        )
        monkeypatch.setenv("PATH", clean)
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert env["PATH"] == clean

    @pytest.mark.parametrize("command", ["node", "npx", "npm"])
    def test_windows_node_server_gets_no_default_current_directory(
        self, monkeypatch, node_rules, command
    ):
        """On Windows Node servers do not resolve programs from the current directory."""
        monkeypatch.setattr(mcp_client, "_WINDOWS", True)
        config = {"fs": {"transport": "stdio", "command": command, "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert env["NoDefaultCurrentDirectoryInExePath"] == "1"

    def test_windows_non_node_server_gets_no_default_current_directory_unset(
        self, monkeypatch, node_rules
    ):
        monkeypatch.setattr(mcp_client, "_WINDOWS", True)
        config = {"py": {"transport": "stdio", "command": "uvx", "args": ["x"]}}
        env = _build_connections(config)["py"].get("env", {})
        assert "NoDefaultCurrentDirectoryInExePath" not in env

    @pytest.mark.parametrize("command", ["node", "npx", "npm"])
    def test_posix_node_server_gets_no_default_current_directory_unset(
        self, monkeypatch, node_rules, command
    ):
        monkeypatch.setattr(mcp_client, "_WINDOWS", False)
        config = {"fs": {"transport": "stdio", "command": command, "args": []}}
        env = _build_connections(config)["fs"]["env"]
        assert "NoDefaultCurrentDirectoryInExePath" not in env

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

    @pytest.mark.skipif(os.name == "nt", reason="POSIX empty PATH entry searches cwd")
    def test_node_server_path_skips_fake_node_in_cwd(
        self, monkeypatch, node_rules, tmp_path
    ):
        """Looking up node on the cleaned PATH does not resolve to a fake node in cwd."""
        cwd = tmp_path / "cwd"
        real_bin = tmp_path / "real_bin"
        for folder in (cwd, real_bin):
            folder.mkdir()
            node = folder / "node"
            node.write_text("#!/bin/sh\n")
            node.chmod(0o755)

        monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(real_bin)]))
        config = {"fs": {"transport": "stdio", "command": "npx", "args": []}}
        conn_env = _build_connections(config)["fs"]["env"]

        monkeypatch.chdir(cwd)
        assert shutil.which("node", path=conn_env["PATH"]) == str(real_bin / "node")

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

    def test_websocket_connection(self):
        config = {
            "ws": {
                "transport": "websocket",
                "url": "ws://localhost:8765",
            }
        }
        conns = _build_connections(config)
        assert conns["ws"]["transport"] == "websocket"

    def test_unknown_transport_skipped(self):
        config = {
            "bad": {
                "transport": "carrier_pigeon",
                "url": "coo://rooftop",
            }
        }
        conns = _build_connections(config)
        assert conns == {}

    def test_mixed_transports(self):
        config = {
            "a": {"transport": "stdio", "command": "cmd", "args": []},
            "b": {"transport": "http", "url": "http://x"},
            "c": {"transport": "unknown"},
        }
        conns = _build_connections(config)
        assert set(conns.keys()) == {"a", "b"}


# ---- stdio errlog safety patch (issue #418) ----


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


class TestStdioErrlogSafetyPatch:
    """The stdio errlog guard (issue #418) keeps stdio MCP subprocesses alive
    when the parent's ``sys.stderr`` is a redirected stream with no fileno."""

    def test_bad_fileno_rejected(self):
        from EvoScientist.mcp.client import _stdio_errlog_is_usable

        assert _stdio_errlog_is_usable(_FakeTextualStderr()) is False

    def test_negative_fileno_rejected(self):
        from EvoScientist.mcp.client import _stdio_errlog_is_usable

        class _Neg:
            def fileno(self):
                return -1

        assert _stdio_errlog_is_usable(_Neg()) is False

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

    def test_safe_errlog_returns_usable_stream(self):

        from EvoScientist.mcp.client import _safe_stdio_errlog, _stdio_errlog_is_usable

        stream, opened_by_us = _safe_stdio_errlog()
        try:
            assert _stdio_errlog_is_usable(stream) is True
            # sys.__stderr__ path is not owned; devnull path is.
            assert opened_by_us is (stream is not sys.__stderr__)
        finally:
            if opened_by_us:
                stream.close()

    def test_patch_wraps_stdio_client(self):
        """Importing the MCP client wraps ``mcp.client.stdio.stdio_client``."""
        import mcp.client.stdio as stdio_mod

        # Importing EvoScientist.mcp.client applies the patch at module load.
        import EvoScientist.mcp.client  # noqa: F401

        assert getattr(stdio_mod.stdio_client, "_evosci_errlog_safe", False) is True

    def test_wrapped_stdio_client_swaps_bad_errlog(self, monkeypatch):
        """The wrapped ``stdio_client`` substitutes a usable errlog when the
        caller's default has no fileno (the issue #418 condition), and closes
        the wrapper-created fallback after the session exits."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        captured = {}
        sentinel_server = object()

        @asynccontextmanager
        async def fake_original(server, errlog, *args, **kwargs):
            captured["server"] = server
            captured["errlog"] = errlog
            yield ("read", "write")

        import mcp.client.stdio as stdio_mod

        monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)
        # Re-run the patch logic against the fake.
        mcp_client._patch_mcp_stdio_errlog_safe()
        try:
            cm = stdio_mod.stdio_client(sentinel_server)

            async def _run():
                async with cm as streams:
                    assert streams == ("read", "write")
                    # Inside the context the fallback errlog is usable.
                    assert mcp_client._stdio_errlog_is_usable(captured["errlog"])
                    fallback = captured["errlog"]
                # After exit, a wrapper-owned devnull fallback is closed.
                return fallback

            fallback = asyncio.run(_run())
            assert captured["server"] is sentinel_server
            import sys

            if fallback is not sys.__stderr__:
                # closed stream is no longer usable
                assert mcp_client._stdio_errlog_is_usable(fallback) is False
        finally:
            monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)

    def test_wrapped_stdio_client_keeps_good_errlog(self, monkeypatch):
        """An explicitly-passed usable errlog is forwarded unchanged and is NOT
        closed by the wrapper (it's caller-owned)."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        if getattr(sys, "__stderr__", None) is None:
            pytest.skip("no console stderr in this host")

        captured = {}

        @asynccontextmanager
        async def fake_original(server, errlog, *args, **kwargs):
            captured["errlog"] = errlog
            yield ("read", "write")

        import mcp.client.stdio as stdio_mod

        monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)
        mcp_client._patch_mcp_stdio_errlog_safe()
        try:

            async def _run():
                async with stdio_mod.stdio_client(object(), errlog=sys.__stderr__):
                    pass

            asyncio.run(_run())
            assert captured["errlog"] is sys.__stderr__
            # Caller-owned errlog must remain usable (not closed by wrapper).
            assert mcp_client._stdio_errlog_is_usable(sys.__stderr__) is True
        finally:
            monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)

    def test_wrapped_stdio_client_swaps_explicit_bad_errlog(self, monkeypatch):
        """Cover the ``not _stdio_errlog_is_usable(errlog)`` branch: when the
        caller explicitly passes an errlog whose fileno is unusable (e.g. a
        redirected stream like Textual's _PrintCapture), the wrapper substitutes
        a usable fallback rather than forwarding the broken stream."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        captured = {}

        @asynccontextmanager
        async def fake_original(server, *args, **kwargs):
            captured["errlog"] = kwargs["errlog"]
            yield ("read", "write")

        import mcp.client.stdio as stdio_mod

        monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)
        mcp_client._patch_mcp_stdio_errlog_safe()
        try:
            # Explicitly pass the unusable redirected stream (NOT relying on
            # the `errlog is ...` default sentinel).
            bad_errlog = _FakeTextualStderr()

            async def _run():
                async with stdio_mod.stdio_client(object(), errlog=bad_errlog):
                    pass

            asyncio.run(_run())
            # The wrapper must have swapped in a usable fallback, not forwarded
            # the broken _FakeTextualStderr.
            assert captured["errlog"] is not bad_errlog
            assert mcp_client._stdio_errlog_is_usable(captured["errlog"]) is True
        finally:
            monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)

    def test_fallback_devnull_closed_after_session(self, monkeypatch):
        """Forcing the devnull fallback path closes the handle once the stdio
        session exits — no fd leak across MCP reloads."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        # Force the devnull fallback by making sys.__stderr__ unusable.
        monkeypatch.setattr("sys.__stderr__", None, raising=False)

        opened = {}

        real_open = open

        def tracking_open(path, *args, **kwargs):
            f = real_open(path, *args, **kwargs)
            if str(path) == os.devnull:
                opened["stream"] = f
            return f

        monkeypatch.setattr("builtins.open", tracking_open)

        @asynccontextmanager
        async def fake_original(server, errlog, *args, **kwargs):
            yield ("read", "write")

        import mcp.client.stdio as stdio_mod

        monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)
        mcp_client._patch_mcp_stdio_errlog_safe()
        try:
            cm = stdio_mod.stdio_client(object())

            async def _run():
                async with cm:
                    assert "stream" in opened, "fallback devnull was opened"
                    fd = opened["stream"].fileno()
                    assert fd >= 0

            asyncio.run(_run())
            # After the session exits the devnull stream must be closed.
            assert opened["stream"].closed is True
        finally:
            monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)

    def test_fallback_closed_when_construction_fails(self, monkeypatch):
        """If the SDK's ``stdio_client`` raises during construction, the
        wrapper-owned fallback stream is still closed — no fd leak on the
        construction-failure path."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        # Force the devnull fallback by making sys.__stderr__ unusable.
        monkeypatch.setattr("sys.__stderr__", None, raising=False)

        opened = {}
        real_open = open

        def tracking_open(path, *args, **kwargs):
            f = real_open(path, *args, **kwargs)
            if str(path) == os.devnull:
                opened["stream"] = f
            return f

        monkeypatch.setattr("builtins.open", tracking_open)

        @asynccontextmanager
        async def fake_original(server, *args, **kwargs):
            # Construction itself fails (e.g. bad command / SDK error).
            raise RuntimeError("construction failed")
            yield  # pragma: no cover - unreachable

        import mcp.client.stdio as stdio_mod

        monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)
        mcp_client._patch_mcp_stdio_errlog_safe()
        try:
            cm = stdio_mod.stdio_client(object())

            async def _run():
                with pytest.raises(RuntimeError, match="construction failed"):
                    async with cm:
                        pass

            asyncio.run(_run())
            # The fallback stream must be closed despite the construction error.
            assert "stream" in opened, "fallback devnull was opened"
            assert opened["stream"].closed is True
        finally:
            monkeypatch.setattr(stdio_mod, "stdio_client", fake_original)

    def test_adapter_binds_patched_stdio_client(self):
        """``langchain-mcp-adapters`` binds ``stdio_client`` via a ``from``
        import at its module load, so it could capture the unwrapped function
        if imported before the patch. The patch re-binds the adapter's
        reference too, so either import order reaches the wrapped function.

        Verifies the binding rather than spawning a real server, which keeps
        the test deterministic and free of handshake deadlocks.
        """
        import mcp.client.stdio as stdio_mod
        from langchain_mcp_adapters import sessions as adapter_sessions

        import EvoScientist.mcp.client  # noqa: F401 — applies the patch

        # Both the SDK module and the adapter must resolve to the same wrapped
        # object, regardless of which was imported first.
        assert adapter_sessions.stdio_client is stdio_mod.stdio_client
        assert getattr(adapter_sessions.stdio_client, "_evosci_errlog_safe", False)


# ---- stdio kill-on-cancel patch ----

# Answers tools/list after a delay, then keeps running after its stdin closes,
# so the SDK's 2s "wait for exit" never ends on its own.
_STUBBORN_STDIO_SERVER = textwrap.dedent(
    """
    import json, os, sys, time

    delay, pidfile = float(sys.argv[1]), sys.argv[2]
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
            time.sleep(delay)
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": "ping", "inputSchema": {"type": "object"}}]}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": {}})

    while True:
        time.sleep(1)
    """
)


class TestStdioKillOnCancelPatch:
    """A deadline that lands while the SDK waits for a stdio server to exit
    must still kill the server (#580)."""

    @staticmethod
    def _patch_with(monkeypatch, process, on_terminate=None):
        import mcp.client.stdio as stdio_mod

        from EvoScientist.mcp import client as mcp_client

        terminated: list = []

        async def fake_create(*args, **kwargs):
            return process

        async def fake_terminate(proc, *args, **kwargs):
            terminated.append(proc)
            if on_terminate is not None:
                await on_terminate(proc)

        monkeypatch.setattr(
            stdio_mod, "_create_platform_compatible_process", fake_create
        )
        monkeypatch.setattr(stdio_mod, "_terminate_process_tree", fake_terminate)
        mcp_client._patch_mcp_stdio_kill_on_cancel()
        return stdio_mod, terminated

    async def test_cancelled_wait_kills_the_process_tree(self, monkeypatch):
        import anyio

        class _NeverExits:
            async def wait(self):
                await anyio.sleep_forever()

        process = _NeverExits()
        stdio_mod, terminated = self._patch_with(monkeypatch, process)

        created = await stdio_mod._create_platform_compatible_process("demo", [])
        with anyio.move_on_after(0.05):
            await created.wait()

        assert terminated == [process]

    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell and signals")
    async def test_load_tools_deadline_during_kill_cleans_up_grandchild(self, tmp_path):
        """The discovery deadline must not interrupt SIGTERM-to-SIGKILL cleanup."""
        import shlex

        import psutil

        script = tmp_path / "stubborn_server.py"
        script.write_text(
            "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            + _STUBBORN_STDIO_SERVER,
            encoding="utf-8",
        )
        pidfile = tmp_path / "server.pid"
        command = shlex.join([sys.executable, str(script), "0", str(pidfile)])
        config = {
            "stubborn": {
                "transport": "stdio",
                "command": "sh",
                # Keep sh as the parent even on shells that exec a final command.
                "args": ["-c", command + "; wait"],
            }
        }

        try:
            result = await asyncio.wait_for(
                mcp_client._load_tools(config, timeout=3), timeout=9
            )

            assert result == {"stubborn": []}
            pid = int(pidfile.read_text(encoding="utf-8"))
            try:
                await asyncio.to_thread(psutil.Process(pid).wait, timeout=2)
            except psutil.NoSuchProcess:
                pass  # Already gone.
            except psutil.TimeoutExpired:
                pytest.fail(f"stdio grandchild {pid} is still running after the kill")
        finally:
            if pidfile.exists():
                try:
                    psutil.Process(int(pidfile.read_text(encoding="utf-8"))).kill()
                except psutil.NoSuchProcess:
                    pass  # Already gone.

    async def test_wait_that_finishes_does_not_kill(self, monkeypatch):
        class _Exits:
            async def wait(self):
                return 0

        stdio_mod, terminated = self._patch_with(monkeypatch, _Exits())

        created = await stdio_mod._create_platform_compatible_process("demo", [])

        assert await created.wait() == 0
        assert terminated == []

    async def test_sdk_kill_after_its_own_timeout_is_skipped(self, monkeypatch):
        """The SDK's 2s limit cancels ``wait`` and then kills the tree itself.
        The wrapper has already killed it by then, so the SDK's kill must do
        nothing rather than run a second time."""
        import anyio

        class _NeverExits:
            async def wait(self):
                await anyio.sleep_forever()

        process = _NeverExits()
        stdio_mod, terminated = self._patch_with(monkeypatch, process)

        created = await stdio_mod._create_platform_compatible_process("demo", [])
        # Same order as the SDK: a timed out wait, then its own kill.
        with anyio.move_on_after(0.05):
            await created.wait()
        await stdio_mod._terminate_process_tree(created)

        assert terminated == [process]

    async def test_kill_that_waits_again_does_not_kill_again(self, monkeypatch):
        """The SDK's POSIX kill fallback calls ``wait`` with its own time
        limit. That cancelled wait must not start another kill, or a server
        that ignores SIGTERM keeps the two re-entering each other."""
        import anyio

        class _NeverExits:
            async def wait(self):
                await anyio.sleep_forever()

        calls: list = []

        async def wait_like_the_fallback(proc):
            calls.append(proc)
            if len(calls) < 3:  # Bound the recursion if it comes back.
                with anyio.move_on_after(0.05):
                    await proc.wait()

        process = _NeverExits()
        stdio_mod, terminated = self._patch_with(
            monkeypatch, process, on_terminate=wait_like_the_fallback
        )

        created = await stdio_mod._create_platform_compatible_process("demo", [])
        with anyio.move_on_after(0.05):
            await created.wait()

        assert terminated == [process]

    def test_skipped_on_mcp_2(self, monkeypatch):
        """mcp 2.x shields its shutdown and never calls ``wait`` there."""
        import mcp.client.stdio as stdio_mod

        from EvoScientist.mcp import client as mcp_client

        async def fake_create(*args, **kwargs):
            return None

        async def fake_terminate(proc, *args, **kwargs):
            return None

        monkeypatch.setattr(
            stdio_mod, "_create_platform_compatible_process", fake_create
        )
        monkeypatch.setattr(stdio_mod, "_terminate_process_tree", fake_terminate)
        monkeypatch.setattr(mcp_client, "_mcp_major_version", lambda: 2)

        mcp_client._patch_mcp_stdio_kill_on_cancel()

        assert stdio_mod._create_platform_compatible_process is fake_create
        assert stdio_mod._terminate_process_tree is fake_terminate

    async def test_deadline_during_shutdown_does_not_hang(self, tmp_path):
        """End to end with a real subprocess: the server answers at 0.5s, so
        the 1s limit lands inside the SDK's 2s wait for it to exit."""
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
                "args": [str(script), "0.5", str(pidfile)],
            }
        }

        result = await asyncio.wait_for(
            mcp_client._load_tools(config, timeout=1.0), timeout=15
        )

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
                "args": [str(script), "0", str(pidfile)],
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

    def test_allowlist_with_nonexistent_name(self):
        tools = [_make_tool("a")]
        result = _filter_tools(tools, ["a", "nonexistent"])
        assert [t.name for t in result] == ["a"]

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

    def test_wildcard_star_prefix(self):
        """Test read_* pattern matching."""
        tools = [
            _make_tool("read_file"),
            _make_tool("read_directory"),
            _make_tool("read_link"),
            _make_tool("write_file"),
        ]
        result = _filter_tools(tools, ["read_*"])
        assert [t.name for t in result] == [
            "read_file",
            "read_directory",
            "read_link",
        ]

    def test_wildcard_star_middle(self):
        """Test pattern with * in the middle."""
        tools = [
            _make_tool("get_user_data"),
            _make_tool("get_admin_data"),
            _make_tool("get_file"),
        ]
        result = _filter_tools(tools, ["get_*_data"])
        assert [t.name for t in result] == ["get_user_data", "get_admin_data"]

    def test_wildcard_star_only(self):
        """Test * matches everything."""
        tools = [_make_tool("a"), _make_tool("b"), _make_tool("c")]
        result = _filter_tools(tools, ["*"])
        assert [t.name for t in result] == ["a", "b", "c"]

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

    def test_wildcard_character_class_range(self):
        """Test [0-9] matches digit range."""
        tools = [
            _make_tool("tool_0"),
            _make_tool("tool_5"),
            _make_tool("tool_9"),
            _make_tool("tool_a"),
        ]
        result = _filter_tools(tools, ["tool_[0-9]"])
        assert [t.name for t in result] == ["tool_0", "tool_5", "tool_9"]

    def test_wildcard_negated_character_class(self):
        """Test [!seq] matches characters not in sequence."""
        tools = [
            _make_tool("tool_a"),
            _make_tool("tool_b"),
            _make_tool("tool_1"),
            _make_tool("tool_2"),
        ]
        result = _filter_tools(tools, ["tool_[!0-9]"])
        assert [t.name for t in result] == ["tool_a", "tool_b"]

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

    def test_wildcard_multiple_patterns(self):
        """Test multiple wildcard patterns."""
        tools = [
            _make_tool("read_file"),
            _make_tool("write_file"),
            _make_tool("delete_file"),
            _make_tool("search_database"),
        ]
        result = _filter_tools(tools, ["read_*", "write_*"])
        assert [t.name for t in result] == ["read_file", "write_file"]

    def test_wildcard_no_match(self):
        """Test wildcard pattern that doesn't match anything."""
        tools = [_make_tool("foo"), _make_tool("bar")]
        result = _filter_tools(tools, ["baz_*"])
        assert result == []

    def test_wildcard_overlapping_patterns(self):
        """Test overlapping patterns don't duplicate results."""
        tools = [_make_tool("tool_abc"), _make_tool("tool_xyz")]
        result = _filter_tools(tools, ["tool_*", "*_abc"])
        # Should include each tool only once
        assert [t.name for t in result] == ["tool_abc", "tool_xyz"]

    def test_wildcard_complex_pattern(self):
        """Test complex wildcard pattern."""
        tools = [
            _make_tool("get_user_info_v1"),
            _make_tool("get_user_info_v2"),
            _make_tool("get_admin_info_v1"),
            _make_tool("set_user_info"),
        ]
        result = _filter_tools(tools, ["get_*_info_v?"])
        assert [t.name for t in result] == [
            "get_user_info_v1",
            "get_user_info_v2",
            "get_admin_info_v1",
        ]

    def test_exact_match_performance_path(self):
        """Test exact matching still works (fast path)."""
        # This test verifies backward compatibility with exact matching
        tools = [_make_tool("a"), _make_tool("b"), _make_tool("c")]
        result = _filter_tools(tools, ["a", "c"])
        assert [t.name for t in result] == ["a", "c"]


# ---- _route_tools ----


class TestRouteTools:
    def test_default_routes_to_main(self):
        config = {"srv": {"transport": "stdio"}}
        server_tools = {"srv": [_make_tool("x")]}
        result = _route_tools(config, server_tools)
        assert "main" in result
        assert [t.name for t in result["main"]] == ["x"]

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

    def test_empty_server_tools(self):
        config = {"srv": {"transport": "stdio"}}
        server_tools = {"srv": []}
        result = _route_tools(config, server_tools)
        assert result.get("main", []) == []


# ---- add_mcp_server / remove_mcp_server ----


@pytest.fixture
def user_mcp_dir(tmp_path, monkeypatch):
    """Redirect user MCP config to a temp directory."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "mcp.yaml"
    monkeypatch.setattr("EvoScientist.mcp.client.USER_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr("EvoScientist.mcp.client.USER_MCP_CONFIG", cfg_file)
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

    def test_add_websocket_server(self, user_mcp_dir):
        entry = add_mcp_server("ws", "websocket", url="ws://localhost:8765")
        assert entry["transport"] == "websocket"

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

    def test_add_multiple_servers(self, user_mcp_dir):
        add_mcp_server("a", "stdio", command="cmd1")
        add_mcp_server("b", "http", url="http://x")
        data = yaml.safe_load(user_mcp_dir.read_text())
        assert "a" in data
        assert "b" in data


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

    def test_ws_auto_detected(self):
        r = parse_mcp_add_args(["ws", "ws://localhost:9090"])
        assert r["transport"] == "websocket"

    def test_explicit_transport_override(self):
        r = parse_mcp_add_args(["srv", "https://example.com/sse", "--transport", "sse"])
        assert r["transport"] == "sse"
        assert r["url"] == "https://example.com/sse"

    def test_explicit_transport_short_flag(self):
        r = parse_mcp_add_args(["srv", "https://x", "-T", "websocket"])
        assert r["transport"] == "websocket"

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
    def test_edit_expose_to(self, user_mcp_dir):
        add_mcp_server("fs", "stdio", command="npx", args=[])
        entry = edit_mcp_server("fs", expose_to=["main", "code-agent"])
        assert entry["expose_to"] == ["main", "code-agent"]
        assert entry["command"] == "npx"  # unchanged

    def test_edit_tools(self, user_mcp_dir):
        add_mcp_server("fs", "stdio", command="npx", args=[])
        entry = edit_mcp_server("fs", tools=["read_file"])
        assert entry["tools"] == ["read_file"]

    def test_edit_clear_tools(self, user_mcp_dir):
        add_mcp_server("fs", "stdio", command="npx", tools=["read_file"])
        entry = edit_mcp_server("fs", tools=None)
        assert "tools" not in entry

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


# ---- uv tool compatibility ----


def _use_tool_env(monkeypatch, env):
    """Run as if from the uv tool environment *env* (its receipt in
    ``sys.prefix``, as under the ``EvoSci`` entry point) on uv's own Python,
    on Linux, with ``uv`` as the uv to run."""
    import EvoScientist.mcp.registry as reg

    monkeypatch.setattr(reg.sys, "prefix", str(env))
    monkeypatch.setattr(reg.sys, "platform", "linux")
    monkeypatch.setattr(reg.uv_tool, "find_uv", lambda: "uv")
    monkeypatch.setattr(reg.uv_tool, "runs_on_managed_python", lambda uv: True)


class TestUvToolCompat:
    """Tests for the install helpers in and outside the uv tool environment."""

    # -- pip_install_hint --

    def test_pip_install_hint_uv_tool(self, monkeypatch, tmp_path):
        import EvoScientist.mcp.registry as reg

        (tmp_path / "uv-receipt.toml").write_text("[tool]\n")
        _use_tool_env(monkeypatch, tmp_path)
        hint = reg.pip_install_hint()
        assert hint == f'"uv" pip install --python "{sys.executable}"'

    def test_pip_install_hint_uv_tool_windows(self, monkeypatch, tmp_path):
        """Pasted into PowerShell, a quoted path runs only after ``&``."""
        import EvoScientist.mcp.registry as reg

        (tmp_path / "uv-receipt.toml").write_text("[tool]\n")
        _use_tool_env(monkeypatch, tmp_path)
        monkeypatch.setattr(reg.sys, "platform", "win32")
        assert reg.pip_install_hint().startswith('& "uv" pip install --python ')

    def test_pip_install_hint_uv_no_tool(self, monkeypatch):
        import EvoScientist.mcp.registry as reg

        monkeypatch.setattr(reg.uv_tool, "tool_env", lambda: None)
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        assert reg.pip_install_hint() == "uv pip install"

    def test_pip_install_hint_plain_pip(self, monkeypatch):
        import EvoScientist.mcp.registry as reg

        monkeypatch.setattr(reg.uv_tool, "tool_env", lambda: None)
        monkeypatch.setattr(reg.shutil, "which", lambda x: None)
        assert reg.pip_install_hint() == "pip install"

    # -- install_library / install_cli_tool --

    def test_install_library_uv_tool_env_uses_uv_tool_install(
        self, monkeypatch, tmp_path
    ):
        """In a uv tool env, should use ``uv tool install --with`` for durability."""
        import EvoScientist.mcp.registry as reg

        # Set up a fake uv tool env with receipt
        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        receipt = venv / "uv-receipt.toml"
        receipt.write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist" },\n'
            '  { name = "existing-pkg" },\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, venv)

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(list(cmd))
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        result = reg.install_library("new-mcp-server")
        assert result is True
        assert len(captured) == 1
        cmd = captured[0]
        assert cmd[:3] == ["uv", "tool", "install"]
        # EvoScientist stays on the installed version, on uv's Python of the
        # running X.Y.
        from importlib.metadata import version

        assert cmd[-1] == f"EvoScientist=={version('EvoScientist')}"
        py = f"{sys.version_info.major}.{sys.version_info.minor}"
        assert cmd[cmd.index("--python") + 1] == py
        assert "--managed-python" in cmd
        assert "-c" not in cmd  # no constraints recorded
        # Must preserve existing --with requirement
        assert "--with" in cmd
        with_args = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--with"]
        assert "existing-pkg" in with_args
        assert "new-mcp-server" in with_args

    def test_install_library_uv_tool_keeps_receipt(self, monkeypatch, tmp_path):
        """The reinstall keeps the extras, the Python, the constraints, and a
        --with entry's marker and source."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        (venv / "uv-receipt.toml").write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist", extras = ["oauth"], specifier = "==0.3.6" },\n'
            '  { name = "idna", marker = "python_full_version >= \'3.8\'", specifier = ">=3" },\n'
            '  { name = "pyjokes", git = "https://github.com/pyjokes/pyjokes?rev=v0.6.0" },\n'
            "]\n"
            'constraints = [{ name = "six", specifier = "==1.17.0" }]\n'
            'python = "3.12"\n'
        )
        _use_tool_env(monkeypatch, venv)
        monkeypatch.setattr(reg.uv_tool, "runs_on_managed_python", lambda uv: False)
        captured: list[list[str]] = []
        constraint_files: list[Path] = []
        constraint_texts: list[str] = []

        def fake_run(cmd, **kwargs):
            captured.append(list(cmd))
            # By name, from its folder: uv splits a -c path at spaces.
            name = cmd[cmd.index("-c") + 1]
            assert Path(name).name == name
            constraint_files.append(Path(kwargs["cwd"]) / name)
            constraint_texts.append(constraint_files[-1].read_text())
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        assert reg.install_library("new-pkg") is True
        cmd = captured[0]
        from importlib.metadata import version

        assert cmd[-1] == f"EvoScientist[oauth]=={version('EvoScientist')}"
        assert cmd[cmd.index("--python") + 1] == "3.12"
        assert "--no-managed-python" in cmd
        assert constraint_texts == ["six==1.17.0\n"]
        assert not constraint_files[0].exists()  # temp file removed
        with_args = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--with"]
        assert with_args == [
            "idna>=3 ; python_full_version >= '3.8'",
            "pyjokes @ git+https://github.com/pyjokes/pyjokes@v0.6.0",
            "new-pkg",
        ]

    def test_install_library_uv_tool_command_error_cleans_up(
        self, monkeypatch, tmp_path
    ):
        """A failure while building the reinstall removes the constraints temp
        file and falls back to pip."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        (venv / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [{ name = "evoscientist" }]\n'
            'constraints = [{ name = "six", specifier = "==1.17.0" }]\n'
        )
        _use_tool_env(monkeypatch, venv)
        monkeypatch.setattr(reg.tempfile, "tempdir", str(tmp_path / "tmp"))
        (tmp_path / "tmp").mkdir()

        def broken(*args, **kwargs):
            from importlib.metadata import PackageNotFoundError

            raise PackageNotFoundError("EvoScientist")

        monkeypatch.setattr(reg, "_uv_tool_reinstall_cmd", broken)
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("new-pkg") is True
        assert [c[:3] for c in captured] == [["uv", "pip", "install"]]
        assert list((tmp_path / "tmp").iterdir()) == []

    def test_install_library_uv_tool_keeps_source_install(self, monkeypatch, tmp_path):
        """EvoScientist installed from a directory stays on that directory."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        src = tmp_path / "checkout"
        (venv / "uv-receipt.toml").write_text(
            "[tool]\nrequirements = [\n"
            f'  {{ name = "evoscientist", directory = "{src.as_posix()}" }},\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, venv)
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("new-pkg") is True
        assert captured[0][-1] == f"evoscientist @ {src.as_uri()}"

    def test_install_library_own_extra_joins_own_requirement(
        self, monkeypatch, tmp_path
    ):
        """``evoscientist[telegram]`` (a channel in EvoSci onboard) adds the
        extra to EvoScientist's requirement instead of a second evoscientist
        entry, which would leave a receipt EvoSci update refuses."""
        from importlib.metadata import version

        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        (venv / "uv-receipt.toml").write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist", extras = ["oauth"], specifier = "==0.3.6" },\n'
            '  { name = "six" },\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, venv)
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("evoscientist[telegram]") is True
        (cmd,) = captured
        assert cmd[-1] == f"EvoScientist[oauth,telegram]=={version('EvoScientist')}"
        with_args = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--with"]
        assert with_args == ["six"]

    def test_install_library_uv_tool_unknown_python_falls_back(
        self, monkeypatch, tmp_path
    ):
        """When uv cannot tell which Python the environment runs on, the
        environment is not rebuilt: uv pip install instead."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        (venv / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [{ name = "evoscientist", specifier = "==0.3.6" }]\n'
        )
        _use_tool_env(monkeypatch, venv)
        monkeypatch.setattr(reg.uv_tool, "runs_on_managed_python", lambda uv: None)
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("new-pkg") is True
        assert [c[:3] for c in captured] == [["uv", "pip", "install"]]

    def test_install_library_uv_tool_uses_uv_environment(self, monkeypatch, tmp_path):
        """The reinstall resolves through the configured mirror and the
        system certificates, as EvoSci update does."""
        import EvoScientist.mcp.registry as reg
        from EvoScientist.update_check import CN_SIMPLE

        class CnConfig:
            mirror = "cn"

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        (venv / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [{ name = "evoscientist" }]\n'
        )
        _use_tool_env(monkeypatch, venv)
        monkeypatch.setattr("EvoScientist.config.load_config", lambda: CnConfig())
        monkeypatch.delenv("UV_SYSTEM_CERTS", raising=False)
        envs: list[dict] = []
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                envs.append(kw["env"]) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("new-pkg") is True
        assert envs[0]["UV_DEFAULT_INDEX"] == CN_SIMPLE
        assert envs[0]["UV_SYSTEM_CERTS"] == "1"

    def test_install_library_windows_uses_recorded_uv(self, monkeypatch, tmp_path):
        """A Windows script install has no uv on PATH and no pip in its
        environment: uv pip install with the uv the scripts recorded."""
        import EvoScientist.mcp.registry as reg

        (tmp_path / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [{ name = "evoscientist" }]\n'
        )
        _use_tool_env(monkeypatch, tmp_path)
        monkeypatch.setattr(reg.sys, "platform", "win32")
        monkeypatch.setattr(reg.uv_tool, "find_uv", lambda: "C:/evo/tools/uv.exe")
        monkeypatch.setattr(reg.shutil, "which", lambda x: None)
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("new-pkg") is True
        assert captured[0][:3] == ["C:/evo/tools/uv.exe", "pip", "install"]

    def test_install_library_own_extra_on_editable_falls_back(
        self, monkeypatch, tmp_path
    ):
        """An editable install cannot take extras through ``--editable``: no
        reinstall, uv pip install instead."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        src = tmp_path / "checkout"
        (venv / "uv-receipt.toml").write_text(
            "[tool]\nrequirements = [\n"
            f'  {{ name = "evoscientist", editable = "{src.as_posix()}" }},\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, venv)
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("evoscientist[telegram]") is True
        assert [c[:3] for c in captured] == [["uv", "pip", "install"]]

    def test_install_library_uv_tool_env_skipped_on_windows(
        self, monkeypatch, tmp_path
    ):
        """On Windows the reinstall is not tried: uv pip install instead."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        (venv / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [\n  { name = "evoscientist" },\n]\n'
        )
        _use_tool_env(monkeypatch, venv)
        monkeypatch.setattr(reg.sys, "platform", "win32")
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("new-pkg") is True
        assert [c[:3] for c in captured] == [["uv", "pip", "install"]]

    def test_install_library_uv_tool_unreadable_receipt_falls_back(
        self, monkeypatch, tmp_path
    ):
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        (venv / "uv-receipt.toml").write_text("not [ toml")
        _use_tool_env(monkeypatch, venv)
        captured: list[list[str]] = []
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(
            reg.subprocess,
            "run",
            lambda cmd, **kw: (
                captured.append(list(cmd)) or type("R", (), {"returncode": 0})()
            ),
        )
        assert reg.install_library("new-pkg") is True
        assert [c[:3] for c in captured] == [["uv", "pip", "install"]]

    def test_install_library_uv_tool_env_no_duplicate_with(self, monkeypatch, tmp_path):
        """If the package is already in the receipt, don't add it twice."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        receipt = venv / "uv-receipt.toml"
        receipt.write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist" },\n'
            '  { name = "arxiv-mcp-server" },\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, venv)

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(list(cmd))
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        reg.install_library("arxiv-mcp-server")
        cmd = captured[0]
        with_args = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--with"]
        assert with_args.count("arxiv-mcp-server") == 1

    def test_install_library_uv_tool_preserves_specifiers(self, monkeypatch, tmp_path):
        """Existing --with specs with extras/versions must be preserved."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        receipt = venv / "uv-receipt.toml"
        receipt.write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist" },\n'
            '  { name = "rich", specifier = ">=13.0" },\n'
            '  { name = "requests", extras = ["socks"] },\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, venv)

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(list(cmd))
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        reg.install_library("new-pkg")
        cmd = captured[0]
        with_args = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--with"]
        assert "rich>=13.0" in with_args
        assert "requests[socks]" in with_args
        assert "new-pkg" in with_args

    def test_install_library_uv_tool_dedup_with_version_spec(
        self, monkeypatch, tmp_path
    ):
        """Dedup must match bare name even if package arg has version spec."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        receipt = venv / "uv-receipt.toml"
        receipt.write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist" },\n'
            '  { name = "rich", specifier = ">=13.0" },\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, venv)

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(list(cmd))
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        # package arg has version constraint — should still dedup against "rich"
        reg.install_library("rich>=14.0")
        cmd = captured[0]
        with_args = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--with"]
        # Should keep the existing spec, not add a duplicate
        assert with_args.count("rich>=13.0") == 1
        assert "rich>=14.0" not in with_args

    def test_install_library_uv_tool_falls_back_on_failure(self, monkeypatch, tmp_path):
        """install_library: if ``uv tool install --with`` fails, fall back
        to ``uv pip install`` — standalone uv tool install is NEVER tried."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        receipt = venv / "uv-receipt.toml"
        receipt.write_text(
            '[tool]\nrequirements = [\n  { name = "evoscientist" },\n]\n'
        )
        _use_tool_env(monkeypatch, venv)

        commands: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            if cmd[:3] == ["uv", "tool", "install"]:
                return type("R", (), {"returncode": 1, "stderr": "error"})()
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        result = reg.install_library("some-package")
        assert result is True
        # Order: uv tool install --with (fail), uv pip install (ok).
        assert len(commands) == 2
        assert commands[0][:3] == ["uv", "tool", "install"]
        assert "--with" in commands[0]
        assert commands[1][:3] == ["uv", "pip", "install"]

    def test_install_cli_tool_uv_tool_env_tries_standalone_on_failure(
        self, monkeypatch, tmp_path
    ):
        """install_cli_tool: uv-tool env, --with fails → standalone uv tool
        install is tried, then pip fallback."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "uv" / "tools" / "evoscientist"
        venv.mkdir(parents=True)
        receipt = venv / "uv-receipt.toml"
        receipt.write_text(
            '[tool]\nrequirements = [\n  { name = "evoscientist" },\n]\n'
        )
        _use_tool_env(monkeypatch, venv)

        commands: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            if cmd[:3] == ["uv", "tool", "install"]:
                return type("R", (), {"returncode": 1, "stderr": "error"})()
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        result = reg.install_cli_tool("some-cli", verify_command="some-cli")
        assert result is True
        assert len(commands) == 3
        assert commands[0][:3] == ["uv", "tool", "install"]
        assert "--with" in commands[0]
        assert commands[1][:3] == ["uv", "tool", "install"]
        assert "--with" not in commands[1]
        assert commands[2][:3] == ["uv", "pip", "install"]

    def test_install_library_goes_straight_to_pip_outside_uv_tool(self, monkeypatch):
        """install_library outside a uv-tool env must skip ``uv tool install
        <pkg>`` entirely — standalone uv tools aren't importable."""

        import EvoScientist.mcp.registry as reg

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(reg.uv_tool, "tool_env", lambda: None)
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        result = reg.install_library("some-library")
        assert result is True
        assert len(captured) == 1
        assert captured[0][:3] == ["/usr/bin/uv", "pip", "install"]
        assert sys.executable in captured[0]

    def test_install_cli_tool_prefers_standalone_uv_tool_install(
        self, monkeypatch, tmp_path
    ):
        """install_cli_tool outside a uv-tool env: standalone ``uv tool
        install <pkg>`` is preferred so the binary survives uv sync."""
        import EvoScientist.mcp.registry as reg

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            return type("R", (), {"returncode": 0})()

        fake_bin = tmp_path / "some-cli"
        fake_bin.write_text("#!/bin/sh\n")
        fake_bin.chmod(0o755)

        monkeypatch.setattr(reg.uv_tool, "tool_env", lambda: None)
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        monkeypatch.setattr(
            reg, "_uv_tool_bin", lambda cmd: fake_bin if cmd == "some-cli" else None
        )
        result = reg.install_cli_tool("some-cli", verify_command="some-cli")
        assert result is True
        assert len(captured) == 1
        assert captured[0][:3] == ["/usr/bin/uv", "tool", "install"]
        assert "some-cli" in captured[0]

    def test_install_cli_tool_missing_bin_triggers_pip_fallback(self, monkeypatch):
        """install_cli_tool: if the binary isn't in uv's tool bin dir after
        ``uv tool install`` (e.g. package has no console-script), fall
        through to ``uv pip install``."""

        import EvoScientist.mcp.registry as reg

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            return type("R", (), {"returncode": 0})()

        monkeypatch.setattr(reg.uv_tool, "tool_env", lambda: None)
        monkeypatch.setattr(
            reg.shutil, "which", lambda x: "/usr/bin/uv" if x == "uv" else None
        )
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        monkeypatch.setattr(reg, "_uv_tool_bin", lambda cmd: None)
        result = reg.install_cli_tool(
            "lib-without-entrypoint", verify_command="ghost-cli"
        )
        assert result is True
        assert len(captured) == 2
        assert captured[0][:3] == ["/usr/bin/uv", "tool", "install"]
        assert "--python" in captured[1]
        assert sys.executable in captured[1]

    def test_install_cli_tool_bin_present_short_circuits(self, monkeypatch, tmp_path):
        """install_cli_tool: ``uv tool install`` success + binary present in
        uv-tool bin dir ⇒ no pip fallback, even if a stale copy exists in
        the venv on PATH."""
        import EvoScientist.mcp.registry as reg

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            return type("R", (), {"returncode": 0})()

        fake_bin = tmp_path / "arxiv-mcp-server"
        fake_bin.write_text("#!/bin/sh\n")
        fake_bin.chmod(0o755)

        def fake_which(x):
            if x == "uv":
                return "/usr/bin/uv"
            if x == "arxiv-mcp-server":
                return "/venv/bin/arxiv-mcp-server"  # stale, should NOT be trusted
            return None

        monkeypatch.setattr(reg.uv_tool, "tool_env", lambda: None)
        monkeypatch.setattr(reg.shutil, "which", fake_which)
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        monkeypatch.setattr(
            reg,
            "_uv_tool_bin",
            lambda cmd: fake_bin if cmd == "arxiv-mcp-server" else None,
        )
        result = reg.install_cli_tool(
            "arxiv-mcp-server", verify_command="arxiv-mcp-server"
        )
        assert result is True
        assert len(captured) == 1
        assert captured[0][:3] == ["/usr/bin/uv", "tool", "install"]

    def test_install_library_falls_back_to_pip_when_no_uv(self, monkeypatch):

        import EvoScientist.mcp.registry as reg

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(cmd)
            ns = type("R", (), {"returncode": 0})()
            return ns

        monkeypatch.setattr(reg.uv_tool, "tool_env", lambda: None)
        monkeypatch.setattr(reg.shutil, "which", lambda x: None)
        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        reg.install_library("some-package")
        assert len(captured) == 1
        assert sys.executable in captured[0]
        assert "-m" in captured[0]
        assert "pip" in captured[0]

    # -- _resolve_command_path --

    def test_resolve_command_path_absolute_passthrough(self):
        from EvoScientist.mcp.registry import _resolve_command_path

        assert _resolve_command_path("/usr/bin/my-tool") == "/usr/bin/my-tool"

    def test_resolve_command_path_found_in_bin_dir(self, monkeypatch, tmp_path):

        import EvoScientist.mcp.registry as reg

        # Create a fake executable in a temp bin dir
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake_exe = bin_dir / "my-mcp-server"
        fake_exe.touch()
        fake_exe.chmod(0o755)

        # Point sys.executable to something in that bin dir
        fake_python = bin_dir / "python"
        fake_python.touch()
        monkeypatch.setattr(sys, "executable", str(fake_python))
        # Ensure shutil.which won't find it on PATH
        monkeypatch.setattr(reg.shutil, "which", lambda x: None)

        result = reg._resolve_command_path("my-mcp-server")
        assert result == str(fake_exe)

    def test_resolve_command_path_windows_exe_suffix(self, monkeypatch, tmp_path):
        import os

        import EvoScientist.mcp.registry as reg

        if os.name != "nt":
            pytest.skip("Windows-only behaviour")

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fake_exe = bin_dir / "my-mcp-server.exe"
        fake_exe.touch()
        monkeypatch.setattr(sys, "executable", str(bin_dir / "python.exe"))
        monkeypatch.setattr(reg.shutil, "which", lambda x: None)

        result = reg._resolve_command_path("my-mcp-server")
        assert result == str(fake_exe)

    def test_resolve_command_path_returns_bare_when_not_found(
        self, monkeypatch, tmp_path
    ):

        import EvoScientist.mcp.registry as reg

        monkeypatch.setattr(reg.shutil, "which", lambda x: None)
        monkeypatch.setattr(reg, "_uv_tool_bin", lambda cmd: None)
        monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
        result = reg._resolve_command_path("nonexistent-tool")
        assert result == "nonexistent-tool"

    def test_resolve_command_path_prefers_uv_tool_over_venv_shadow(
        self, monkeypatch, tmp_path
    ):
        """When both ``uv tool dir --bin`` and a venv's ``bin/`` contain the
        command, prefer the uv-tool location so the path written to mcp.yaml
        survives ``uv sync``."""
        import EvoScientist.mcp.registry as reg

        uv_bin_dir = tmp_path / "uv-bin"
        uv_bin_dir.mkdir()
        uv_copy = uv_bin_dir / "arxiv-mcp-server"
        uv_copy.write_text("#!/bin/sh\n")
        uv_copy.chmod(0o755)

        # Stale venv copy that `uv run` would surface first via PATH.
        venv_copy = tmp_path / "venv-bin" / "arxiv-mcp-server"
        venv_copy.parent.mkdir()
        venv_copy.write_text("#!/bin/sh\n")
        venv_copy.chmod(0o755)

        monkeypatch.setattr(reg, "_uv_tool_bin_dir", lambda: uv_bin_dir)
        monkeypatch.setattr(reg.shutil, "which", lambda x: str(venv_copy))
        result = reg._resolve_command_path("arxiv-mcp-server")
        assert result == str(uv_copy)


# ---- _load_tools progress callback ----


class TestLoadToolsProgressCallback:
    """Verify per-server ``on_progress`` events fire in the expected order."""

    @staticmethod
    def _patch_client(monkeypatch, behavior):
        """Install a fake MultiServerMCPClient whose ``get_tools`` delegates
        to *behavior* — a ``dict[server_name, list | Exception]``.  Each
        success value is returned; Exception values are raised.
        """

        class _FakeClient:
            def __init__(self, connections):
                self.connections = connections

            async def get_tools(self, server_name):
                outcome = behavior[server_name]
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        import langchain_mcp_adapters.client as lc_client

        monkeypatch.setattr(lc_client, "MultiServerMCPClient", _FakeClient)

    async def test_success_emits_start_then_success_with_tool_count(self, monkeypatch):
        from EvoScientist.mcp.client import _load_tools

        events: list[tuple[str, str, str]] = []
        self._patch_client(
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
        from EvoScientist.mcp.client import _load_tools

        events: list[tuple[str, str, str]] = []
        self._patch_client(monkeypatch, {"srv": RuntimeError("boom")})

        config = {"srv": {"transport": "stdio", "command": "demo"}}

        def record(event, name, detail):
            events.append((event, name, detail))

        await _load_tools(config, on_progress=record)

        assert events == [
            ("start", "srv", ""),
            ("error", "srv", "boom"),
        ]

    async def test_unresolved_node_server_is_reported_and_not_started(
        self, monkeypatch, tmp_path
    ):
        """An ``npx`` not on PATH would be taken from the current directory."""
        from EvoScientist.mcp import client as mcp_client

        seen: dict[str, dict] = {}
        self._patch_client(monkeypatch, {"srv": ["tool1"]})
        import langchain_mcp_adapters.client as lc_client

        fake = lc_client.MultiServerMCPClient

        def client(connections):
            seen.update(connections)
            return fake(connections)

        monkeypatch.setattr(lc_client, "MultiServerMCPClient", client)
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

        assert list(seen) == ["srv"]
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

    async def test_mixed_fleet_reports_each_server_independently(self, monkeypatch):
        from EvoScientist.mcp.client import _load_tools

        events: list[tuple[str, str, str]] = []
        self._patch_client(
            monkeypatch,
            {
                "ok_srv": ["a"],
                "bad_srv": ConnectionError("refused"),
            },
        )

        config = {
            "ok_srv": {"transport": "stdio", "command": "demo"},
            "bad_srv": {"transport": "stdio", "command": "demo"},
        }

        def record(event, name, detail):
            events.append((event, name, detail))

        await _load_tools(config, on_progress=record)

        by_server = {}
        for ev, name, detail in events:
            by_server.setdefault(name, []).append((ev, detail))
        assert by_server["ok_srv"] == [("start", ""), ("success", "1")]
        assert by_server["bad_srv"] == [("start", ""), ("error", "refused")]

    async def test_callback_errors_do_not_break_the_load(self, monkeypatch):
        from EvoScientist.mcp.client import _load_tools

        self._patch_client(monkeypatch, {"srv": ["tool1"]})

        config = {"srv": {"transport": "stdio", "command": "demo"}}

        def bad_callback(event, name, detail):
            raise RuntimeError("callback bug")

        result = await _load_tools(config, on_progress=bad_callback)
        assert result == {"srv": ["tool1"]}

    async def test_semaphore_caps_concurrent_connections(self, monkeypatch):
        """Many configured servers must not all spawn at once."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        inflight = {"count": 0, "peak": 0}

        class _TrackingClient:
            def __init__(self, connections):
                self.connections = connections

            async def get_tools(self, server_name):
                inflight["count"] += 1
                inflight["peak"] = max(inflight["peak"], inflight["count"])
                # Yield so sibling tasks can try to enter concurrently.
                await asyncio.sleep(0)
                inflight["count"] -= 1
                return [f"tool-of-{server_name}"]

        import langchain_mcp_adapters.client as lc_client

        monkeypatch.setattr(lc_client, "MultiServerMCPClient", _TrackingClient)
        # Force a small cap so the test doesn't depend on the default.
        monkeypatch.setattr(mcp_client, "_MAX_CONCURRENT_CONNECTIONS", 3)

        config = {
            f"srv{i}": {"transport": "stdio", "command": "demo"} for i in range(10)
        }
        await mcp_client._load_tools(config)

        assert inflight["peak"] <= 3
        assert inflight["peak"] > 1  # sanity: we *are* parallelizing

    async def test_slow_server_is_skipped_after_timeout(self, monkeypatch):
        """A server that never answers is cancelled, reported as an error and
        left out, and the other servers still load."""
        import asyncio

        from EvoScientist.mcp import client as mcp_client

        cancelled = asyncio.Event()

        class _HangingClient:
            def __init__(self, connections):
                self.connections = connections

            async def get_tools(self, server_name):
                if server_name == "slow_srv":
                    # Cancellation is what makes the MCP SDK shut a stdio
                    # subprocess down, so check it happens, not just that the
                    # load returns.
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        cancelled.set()
                        raise
                return ["a"]

        import langchain_mcp_adapters.client as lc_client

        monkeypatch.setattr(lc_client, "MultiServerMCPClient", _HangingClient)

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

    async def test_timeout_raised_inside_get_tools_keeps_its_message(self, monkeypatch):
        """A TimeoutError from the server itself (e.g. a websocket handshake)
        is not reported as our own deadline."""
        from EvoScientist.mcp.client import _load_tools

        events: list[tuple[str, str, str]] = []
        self._patch_client(
            monkeypatch, {"srv": TimeoutError("opening handshake timed out")}
        )

        config = {"srv": {"transport": "websocket", "url": "ws://localhost:1"}}

        def record(event, name, detail):
            events.append((event, name, detail))

        await _load_tools(config, on_progress=record, timeout=5)

        assert events == [
            ("start", "srv", ""),
            ("error", "srv", "opening handshake timed out"),
        ]

    @pytest.mark.parametrize("server_process", [False, True])
    @pytest.mark.parametrize(
        "transport", ["stdio", "http", "streamable_http", "sse", "websocket"]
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

        class _SlowClient:
            def __init__(self, connections):
                self.connections = connections

            async def get_tools(self, server_name):
                await asyncio.sleep(0.5)
                return [SimpleNamespace(name="ping")]

        import langchain_mcp_adapters.client as lc_client

        monkeypatch.setattr(lc_client, "MultiServerMCPClient", _SlowClient)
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

        class _HangingClient:
            def __init__(self, connections):
                self.connections = connections

            async def get_tools(self, server_name):
                # Long enough to outlast the 0.05s limit, short enough that a
                # missing limit fails the test instead of hanging it.
                await asyncio.sleep(2)
                return ["late"]

        import langchain_mcp_adapters.client as lc_client

        monkeypatch.setattr(lc_client, "MultiServerMCPClient", _HangingClient)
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


class TestNetworkDiscoveryDeadline:
    @pytest.mark.parametrize(
        "transport", ["http", "streamable_http", "sse", "websocket"]
    )
    async def test_cli_skips_hung_network_server_and_loads_healthy_tools(
        self, monkeypatch, transport
    ):
        from EvoScientist.mcp import client as mcp_client

        cancelled = asyncio.Event()
        tool = SimpleNamespace(name="healthy_tool")

        class Client:
            def __init__(self, connections):
                pass

            async def get_tools(self, server_name):
                if server_name == "hung":
                    try:
                        await asyncio.Event().wait()
                    finally:
                        cancelled.set()
                return [tool]

        monkeypatch.setattr(paths, "SERVER_PROCESS", False)
        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.02)
        monkeypatch.setattr(
            "langchain_mcp_adapters.client.MultiServerMCPClient", Client
        )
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

        class Client:
            def __init__(self, connections):
                pass

            async def get_tools(self, server_name):
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.Event().wait()

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.02)
        monkeypatch.setattr(mcp_client, "_GET_TOOLS_CLEANUP_GRACE_SECONDS", 0.05)
        monkeypatch.setattr(
            "langchain_mcp_adapters.client.MultiServerMCPClient", Client
        )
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

        from EvoScientist.mcp import client as mcp_client

        closed = []
        pause = asyncio.sleep if sleep == "asyncio" else anyio.sleep

        class Client:
            def __init__(self, connections):
                pass

            async def get_tools(self, server_name):
                try:
                    await asyncio.Event().wait()
                finally:
                    await pause(0.1)
                    closed.append(server_name)

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(mcp_client, "_GET_TOOLS_CLEANUP_GRACE_SECONDS", 1.0)
        monkeypatch.setattr(
            "langchain_mcp_adapters.client.MultiServerMCPClient", Client
        )
        events = []

        result = await asyncio.wait_for(
            mcp_client._load_tools(
                {"hung": {"transport": "streamable_http", "url": "http://x/mcp"}},
                on_progress=lambda *event: events.append(event),
            ),
            timeout=3,
        )

        assert result == {"hung": []}
        assert ("error", "hung", "timed out after 0.05s") in events
        assert closed == ["hung"]

    async def test_cli_stdio_startup_is_not_cut_off_by_network_budget(
        self, monkeypatch
    ):
        from EvoScientist.mcp import client as mcp_client

        class Client:
            def __init__(self, connections):
                pass

            async def get_tools(self, server_name):
                await asyncio.sleep(0.03)
                return ["stdio_tool"]

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.001)
        monkeypatch.setattr(
            "langchain_mcp_adapters.client.MultiServerMCPClient", Client
        )

        result = await mcp_client._load_tools(
            {"stdio": {"transport": "stdio", "command": "demo"}}
        )

        assert result == {"stdio": ["stdio_tool"]}

    async def test_explicit_deadline_takes_precedence_over_network_budget(
        self, monkeypatch
    ):
        from EvoScientist.mcp import client as mcp_client

        class Client:
            def __init__(self, connections):
                pass

            async def get_tools(self, server_name):
                await asyncio.sleep(0.03)
                return ["network_tool"]

        monkeypatch.setattr(mcp_client, "_NETWORK_GET_TOOLS_TIMEOUT_SECONDS", 0.001)
        monkeypatch.setattr(
            "langchain_mcp_adapters.client.MultiServerMCPClient", Client
        )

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
            {"fs": {"transport": "stdio", "command": "npx", "args": []}}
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
        """Under mirror: cn building them may run ``npm config get registry``."""
        import threading

        from EvoScientist.mcp import client as mcp_client

        threads: list[threading.Thread] = []
        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", lambda _c: None)
        monkeypatch.setattr(
            mcp_client,
            "_build_connections",
            lambda _c: threads.append(threading.current_thread()) or {},
        )
        await mcp_client._load_tools({"fs": {"transport": "stdio", "command": "npx"}})
        (thread,) = threads
        assert thread is not threading.current_thread()

    async def test_load_tools_looks_node_up_off_event_loop(self, monkeypatch):
        """Looking ``npx`` up on PATH calls ``os.access``, which blockbuster
        refuses on an event loop inside ``langgraph dev``."""
        import threading

        from EvoScientist.mcp import client as mcp_client

        threads: list[threading.Thread] = []
        monkeypatch.setattr(mcp_client, "_ensure_node_for_stdio", lambda _c: None)
        monkeypatch.setattr(
            mcp_client,
            "_unresolved_node_servers",
            lambda _c: threads.append(threading.current_thread()) or [],
        )
        monkeypatch.setattr(mcp_client, "_build_connections", lambda _c: {})
        await mcp_client._load_tools({"fs": {"transport": "stdio", "command": "npx"}})
        (thread,) = threads
        assert thread is not threading.current_thread()
