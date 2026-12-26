"""Tests for EvoScientist.mcp.registry."""

import subprocess
import sys
from pathlib import Path

import pytest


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

    # -- install_library --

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

    # -- install_cli_tool: an environment of its own, never EvoScientist's --

    def test_install_cli_tool_installs_standalone_in_tool_env(
        self, monkeypatch, tmp_path
    ):
        """Even from EvoScientist's uv tool environment the tool goes into an
        environment of its own (no ``--with``), with uv's mirror settings."""
        import EvoScientist.mcp.registry as reg

        venv = tmp_path / "evoscientist"
        venv.mkdir()
        (venv / "uv-receipt.toml").write_text(
            '[tool]\nrequirements = [{ name = "evoscientist" }]\n'
        )
        _use_tool_env(monkeypatch, venv)
        uv_env = {"UV_DEFAULT_INDEX": "https://mirror.example/simple"}
        monkeypatch.setattr(reg, "_uv_env", lambda uv: uv_env)
        calls: list[tuple[list[str], dict]] = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return type("R", (), {"returncode": 0, "stderr": ""})()

        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        monkeypatch.setattr(reg, "_uv_tool_bin", lambda cmd: tmp_path / cmd)

        reg.install_cli_tool("some-cli", verify_command="some-cli")

        assert [(cmd, kw["env"]) for cmd, kw in calls] == [
            (["uv", "tool", "install", "-q", "some-cli"], uv_env)
        ]

    def test_install_cli_tool_failure_raises_uv_error_without_pip(
        self, monkeypatch, tmp_path
    ):
        """A failed install reports uv's error and installs nothing into
        EvoScientist's environment."""
        import EvoScientist.mcp.registry as reg

        monkeypatch.setattr(reg.uv_tool, "find_uv", lambda: "uv")
        monkeypatch.setattr(reg, "_uv_env", lambda uv: {})
        commands: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            return type(
                "R", (), {"returncode": 2, "stderr": "error: No solution found\n"}
            )()

        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        with pytest.raises(reg.ToolInstallError) as info:
            reg.install_cli_tool("some-cli", verify_command="some-cli")
        assert "No solution found" in str(info.value)
        assert commands == [["uv", "tool", "install", "-q", "some-cli"]]

    def test_install_cli_tool_without_command_raises(self, monkeypatch, tmp_path):
        """An install that leaves no *verify_command* (no console script)
        fails instead of falling back to EvoScientist's environment."""
        import EvoScientist.mcp.registry as reg

        monkeypatch.setattr(reg.uv_tool, "find_uv", lambda: "uv")
        monkeypatch.setattr(reg, "_uv_env", lambda uv: {})
        commands: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            return type("R", (), {"returncode": 0, "stderr": ""})()

        monkeypatch.setattr(reg.subprocess, "run", fake_run)
        monkeypatch.setattr(reg, "_uv_tool_bin", lambda cmd: None)
        monkeypatch.setattr(reg, "_uv_tool_bin_dir", lambda: tmp_path)
        with pytest.raises(reg.ToolInstallError, match="ghost-cli"):
            reg.install_cli_tool("lib-without-entrypoint", verify_command="ghost-cli")
        assert len(commands) == 1

    @pytest.mark.parametrize("fails", [False, True])
    def test_install_cli_tool_reads_uv_output_as_utf8(
        self, monkeypatch, tmp_path, fails
    ):
        """uv writes UTF-8 whatever the locale's code page, as on Windows with
        a user folder named in Chinese: the bin dir it names, or its error."""
        import EvoScientist.mcp.registry as reg

        bin_dir = tmp_path / "张一鸣" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "some-cli").write_text("")
        (bin_dir / "some-cli").chmod(0o755)
        path = str(bin_dir).encode()

        def fake_uv(cmd, **kwargs):
            out, err, code = b"", b"", 0
            if cmd[1:] == ["tool", "dir", "--bin"]:
                out = path
            elif fails:
                err, code = path, 2
            # Decoded as the code asks; `text=True` alone means the locale's
            # code page (cp936 here).
            enc = kwargs.get("encoding") or "cp936"
            errors = kwargs.get("errors") or "strict"
            return subprocess.CompletedProcess(
                cmd, code, out.decode(enc, errors), err.decode(enc, errors)
            )

        monkeypatch.setattr(reg.uv_tool, "find_uv", lambda: "uv")
        monkeypatch.setattr(reg, "_uv_env", lambda uv: None)
        monkeypatch.setattr(reg.subprocess, "run", fake_uv)
        monkeypatch.setattr(reg._uv_tool_bin_dir, "_cached", reg._UNSET, raising=False)

        if fails:
            with pytest.raises(reg.ToolInstallError) as info:
                reg.install_cli_tool("some-cli", verify_command="some-cli")
            assert str(bin_dir) in str(info.value)
        else:
            reg.install_cli_tool("some-cli", verify_command="some-cli")

    def test_install_cli_tool_without_uv_raises(self, monkeypatch):
        import EvoScientist.mcp.registry as reg

        monkeypatch.setattr(reg.uv_tool, "find_uv", lambda: None)
        ran: list[list[str]] = []
        monkeypatch.setattr(reg.subprocess, "run", lambda cmd, **kw: ran.append(cmd))
        with pytest.raises(reg.ToolInstallError, match="uv"):
            reg.install_cli_tool("some-cli", verify_command="some-cli")
        assert ran == []

    def test_install_mcp_server_reports_install_error(self, monkeypatch):
        """The server is not configured, and the error reaches the user."""
        import EvoScientist.mcp.client as client
        import EvoScientist.mcp.registry as reg

        def failing(package, *, verify_command):
            raise reg.ToolInstallError("uv said no")

        monkeypatch.setattr(reg, "install_cli_tool", failing)
        added: list[str] = []
        monkeypatch.setattr(
            client, "add_mcp_server", lambda name, *a, **k: added.append(name)
        )
        printed: list[tuple[str, str]] = []
        entry = reg.MCPServerEntry(
            name="arxiv", command="arxiv-mcp-server", pip_package="arxiv-mcp-server"
        )
        ok = reg.install_mcp_server(
            entry, print_fn=lambda text, style: printed.append((text, style))
        )
        assert ok is False
        assert added == []
        (text,) = [t for t, style in printed if style == "red"]
        assert text.startswith("  Failed: uv said no\n")
        assert "change EvoScientist's dependencies" in text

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


class TestMoveServersOutOfToolEnv:
    """``EvoSci setup`` gives MCP servers an older release installed into
    EvoScientist's uv tool environment (``--with``) one of their own."""

    @pytest.fixture
    def tool_env(self, monkeypatch, tmp_path):
        """EvoScientist's uv tool environment with ``arxiv-mcp-server`` as a
        receipt ``--with`` entry, its console script and that of ``other-mcp``
        (not in the receipt) installed; an empty
        ``mcp.yaml``; the standalone install recorded instead of run, its
        command landing in a fake ``uv tool dir --bin``."""
        import EvoScientist.mcp.client as client
        import EvoScientist.mcp.registry as reg

        env = tmp_path / "evoscientist"
        (env / "bin").mkdir(parents=True)
        (env / "uv-receipt.toml").write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist" },\n'
            '  { name = "arxiv-mcp-server" },\n'
            "]\n"
        )
        _use_tool_env(monkeypatch, env)
        site = tmp_path / "site"
        for name in ("arxiv-mcp-server", "other-mcp"):
            dist = site / f"{name.replace('-', '_')}-1.0.dist-info"
            dist.mkdir(parents=True)
            (dist / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
            )
            (dist / "entry_points.txt").write_text(
                f"[console_scripts]\n{name} = pkg:main\n"
            )
        monkeypatch.syspath_prepend(str(site))
        monkeypatch.setattr(client, "USER_CONFIG_DIR", tmp_path / "config")
        monkeypatch.setattr(client, "USER_MCP_CONFIG", tmp_path / "config" / "mcp.yaml")
        tool_bin = tmp_path / "uv-bin"
        installs: list[tuple[str, str]] = []

        def install(package, *, verify_command):
            installs.append((package, verify_command))

        monkeypatch.setattr(reg, "install_cli_tool", install)
        monkeypatch.setattr(reg, "_uv_tool_bin", lambda cmd: tool_bin / cmd)
        return env, tool_bin, installs

    @staticmethod
    def _configure(servers: dict) -> None:
        from EvoScientist.mcp.client import _save_user_config

        _save_user_config(servers)

    def test_server_from_with_entry_is_reinstalled_and_repointed(self, tool_env):
        import EvoScientist.mcp.registry as reg
        from EvoScientist.mcp.client import _load_user_config

        env, tool_bin, installs = tool_env
        self._configure(
            {
                "arxiv": {
                    "transport": "stdio",
                    "command": str(env / "bin" / "arxiv-mcp-server"),
                    "args": ["--storage-path", "/papers"],
                }
            }
        )

        reported: list[str] = []
        lines = reg.move_servers_out_of_tool_env(reported.append)

        assert installs == [("arxiv-mcp-server", "arxiv-mcp-server")]
        assert reported == ["Moving MCP server 'arxiv' to an environment of its own"]
        assert _load_user_config()["arxiv"] == {
            "transport": "stdio",
            "command": str(tool_bin / "arxiv-mcp-server"),
            "args": ["--storage-path", "/papers"],
        }
        (line,) = lines
        assert "'arxiv'" in line

    @pytest.mark.parametrize(
        "server",
        [
            # A command outside EvoScientist's environment.
            {"transport": "stdio", "command": "/usr/local/bin/arxiv-mcp-server"},
            # A command in the environment that no --with entry provides.
            {"transport": "stdio", "command": "{env}/bin/other-mcp"},
            # A command in the environment that no package provides.
            {"transport": "stdio", "command": "{env}/bin/python"},
            {"transport": "stdio", "command": "npx", "args": ["-y", "x"]},
            {"transport": "streamable_http", "url": "https://example.com/mcp"},
        ],
    )
    def test_other_servers_are_left_alone(self, tool_env, server):
        import EvoScientist.mcp.registry as reg
        from EvoScientist.mcp.client import _load_user_config

        env, _, installs = tool_env
        if "command" in server:
            server["command"] = server["command"].format(env=env)
        self._configure({"other": server})

        assert reg.move_servers_out_of_tool_env() == []
        assert installs == []
        assert _load_user_config() == {"other": server}

    def test_failed_install_warns_with_retry_command(self, tool_env, monkeypatch):
        import EvoScientist.mcp.registry as reg
        from EvoScientist.mcp.client import _load_user_config

        env, _, _ = tool_env
        server = {
            "transport": "stdio",
            "command": str(env / "bin" / "arxiv-mcp-server"),
            "args": [],
        }
        self._configure({"arxiv": server})

        def failing(package, *, verify_command):
            raise reg.ToolInstallError("uv said no")

        monkeypatch.setattr(reg, "install_cli_tool", failing)

        (line,) = reg.move_servers_out_of_tool_env()

        assert "uv said no" in line
        assert "EvoSci setup --stage server" in line
        assert _load_user_config() == {"arxiv": server}

    def test_receipt_requirement_is_installed(self, tool_env):
        """The receipt entry's source and extras are installed, not the bare
        name."""
        import EvoScientist.mcp.registry as reg

        env, _, installs = tool_env
        (env / "uv-receipt.toml").write_text(
            "[tool]\nrequirements = [\n"
            '  { name = "evoscientist" },\n'
            '  { name = "arxiv-mcp-server", extras = ["pdf"], '
            'git = "https://github.com/example/arxiv-mcp?rev=v1" },\n'
            "]\n"
        )
        self._configure(
            {
                "arxiv": {
                    "transport": "stdio",
                    "command": str(env / "bin" / "arxiv-mcp-server"),
                    "args": [],
                }
            }
        )

        reg.move_servers_out_of_tool_env()

        assert installs == [
            (
                "arxiv-mcp-server[pdf] @ git+https://github.com/example/arxiv-mcp@v1",
                "arxiv-mcp-server",
            )
        ]

    def test_windows_exe_command_is_moved(self, tool_env, monkeypatch):
        import EvoScientist.mcp.registry as reg
        from EvoScientist.mcp.client import _load_user_config

        env, tool_bin, installs = tool_env
        monkeypatch.setattr(reg.sys, "platform", "win32")
        self._configure(
            {
                "arxiv": {
                    "transport": "stdio",
                    "command": str(env / "Scripts" / "arxiv-mcp-server.exe"),
                    "args": [],
                }
            }
        )

        reg.move_servers_out_of_tool_env()

        assert installs == [("arxiv-mcp-server", "arxiv-mcp-server")]
        assert _load_user_config()["arxiv"]["command"] == str(
            tool_bin / "arxiv-mcp-server"
        )
