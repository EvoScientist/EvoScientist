"""The start-up words for a sandbox state: the line, its links into the
guide, and the v0.5.0 notice."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from EvoScientist import sandbox
from EvoScientist.sandbox import landlock as ll
from EvoScientist.sandbox import launcher as launcher_mod
from EvoScientist.sandbox import message
from EvoScientist.sandbox.consent import Consent
from EvoScientist.sandbox.scope import SessionFolders, resolved
from EvoScientist.sandbox.state import Code, Note, NoteKind, Reason, SandboxState
from tests.fakes.sandbox import POSIX, evo_folders, fresh_sandbox, scope_of

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "sandbox.md"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    yield from fresh_sandbox(monkeypatch, tmp_path)


def _off(code: Code, text: str = "Why.", skipped=()) -> SandboxState:
    return SandboxState(None, Reason(code, text), None, None, "", skipped=skipped)


def _on(notes=(), work: Path | None = None, **kwargs) -> SandboxState:
    scope = None
    if work is not None:
        scope = scope_of(evo_folders(work.parent), SessionFolders(work, None, None))
    fields = {"agent_python": Path("/env"), "agent_python_note": "", **kwargs}
    return SandboxState("landlock", None, scope, notes=tuple(notes), **fields)


def test_every_link_opens_a_section_of_the_guide():
    ids = set(re.findall(r'<a id="([^"]+)"></a>', GUIDE.read_text(encoding="utf-8")))
    anchors = [
        message.reason_anchor(code, platform)
        for code in Code
        for platform in ("linux", "darwin", "win32", "freebsd14")
    ]
    anchors += [message.note_anchor(kind) for kind in NoteKind]
    anchors += [message.UPGRADE_ANCHOR, message.CONSENT_ANCHOR]

    # A new reason or caveat needs its section, and every section is there.
    assert None not in anchors
    assert set(anchors) <= ids
    # Windows and the platforms without a launcher have sections of their own.
    assert message.reason_anchor(Code.NO_LAUNCHER, "win32") != message.reason_anchor(
        Code.NO_LAUNCHER, "freebsd14"
    )


@pytest.mark.parametrize("code", list(Code))
def test_an_off_line_gives_the_reason_once_with_its_section(code):
    line = message.describe(_off(code, "Commands run without it."), platform="linux")

    anchor = message.reason_anchor(code, "linux")
    tail = "" if anchor is None else f" See {message.docs_link(anchor)}"
    assert line == f"Sandbox: off. Commands run without it.{tail}"


@pytest.mark.parametrize(
    ("state", "notice"),
    [
        (_on(), False),
        (_off(Code.DANGEROUS_MODE), False),
        (_off(Code.OFFICIAL_IMAGE), True),
        (_off(Code.NO_LAUNCHER), True),
        (_off(Code.WORKSPACE_HOLDS_HOME), True),
    ],
)
def test_the_upgrade_notice_is_for_runs_without_a_sandbox(state, notice):
    text = message.upgrade_notice(state)

    if not notice:
        assert text is None
        return
    assert "v0.5.0" in text
    assert message.docs_link(message.UPGRADE_ANCHOR) in text
    # Consent has a sentence of its own.
    assert "consent" not in text


@pytest.mark.parametrize(
    ("state", "answer", "consent", "sentence"),
    [
        (_on(), Consent.NOT_ANSWERED, None, False),
        (_off(Code.DANGEROUS_MODE), Consent.NOT_ANSWERED, None, False),
        (_off(Code.OFFICIAL_IMAGE), Consent.NOT_ANSWERED, Consent.YES, False),
        (_off(Code.OFFICIAL_IMAGE), Consent.NO, Consent.NO, False),
        (_off(Code.NO_LAUNCHER), Consent.NOT_ANSWERED, Consent.NOT_ANSWERED, True),
        (_off(Code.NO_LAUNCHER), Consent.YES, Consent.YES, False),
        # A stored answer is the record: nothing more at start.
        (_off(Code.NO_LAUNCHER), Consent.NO, Consent.NO, False),
        (_off(Code.NO_LAUNCHER), Consent.UNREADABLE, Consent.UNREADABLE, False),
    ],
)
def test_an_off_message_says_how_to_allow_unattended_runs_until_answered(
    unattended_consent, state, answer, consent, sentence
):
    unattended_consent(answer)

    shown = message.view(state)

    assert shown.consent == consent
    assert shown.asks is sentence
    lines = shown.message.split("\n")
    assert (message.ALLOW_SENTENCE in lines) is sentence
    if sentence:
        # Between the line, which can end in a link, and the notice.
        assert lines == [shown.line, message.ALLOW_SENTENCE, shown.notice]
    # The server's answer carries it to the client.
    assert message.answered(message.answer(state)) == shown


def test_the_consent_sentence_makes_the_message_new(unattended_consent):
    """An app that shows a message once per key shows it again with it."""
    state = _off(Code.NO_LAUNCHER)
    unattended_consent(Consent.YES)
    without = message.view(state)
    unattended_consent(Consent.NOT_ANSWERED)

    assert message.view(state).key != without.key


@pytest.mark.parametrize("value", ["absent", "later", ["yes"], {"yes": True}])
def test_an_older_newer_or_garbled_answer_has_no_consent_to_act_on(value):
    line = {"launcher": None, "code": "no_launcher", "line": "Sandbox: off."}
    if value != "absent":
        line["consent"] = value

    assert message.answered(line).consent is None


@pytest.mark.parametrize(
    ("kind", "subject", "folder", "word"),
    [
        (
            NoteKind.UNPROTECTED,
            "ws/skills",
            True,
            "Not protected on this run: skills/.",
        ),
        (NoteKind.LINKED_STARTUP, "home/.bashrc", False, "~/.bashrc."),
        (NoteKind.OWN_PYTHON, "ws/.venv", True, "EvoScientist's Python."),
        (NoteKind.TRUNCATION, None, False, "truncation by path."),
        (NoteKind.ROOT, None, False, "root's privileges."),
        (NoteKind.LEFT_OUT, "/mnt/big", True, "Not writable on this run: /mnt/big/."),
        (NoteKind.NINE_P, "home/drive", True, "On a 9p drive: ~/drive/."),
    ],
)
def test_each_caveat_is_named_in_a_word(
    monkeypatch, tmp_path, kind, subject, folder, word
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # ~ on Windows
    work = tmp_path / "ws"
    if subject is not None:
        subject = Path(subject) if subject.startswith("/") else tmp_path / subject
    note = Note(kind, "The whole sentence.", subject, folder)

    line = message.describe(_on([note], work))

    assert word in line
    assert "The whole sentence." not in line
    assert line.endswith(f"Details: {message.docs_link(message.note_anchor(kind))}")


@pytest.mark.parametrize("left_out", [True, False])
def test_the_agents_python_is_named_only_when_left_out(left_out):
    note = "/venv is the environment EvoScientist runs from"
    state = _on(
        agent_python=None if left_out else Path("/venv"), agent_python_note=note
    )

    line = message.describe(state)

    assert (note in line) is left_out
    assert not line.endswith(" ")
    # Without a caveat the line says no more than the status bar's badge.
    assert message.view(state).plain is not left_out


@pytest.mark.skipif(
    sys.platform == "win32", reason="no cache folders on native Windows"
)
@pytest.mark.parametrize("agent", ["the research environment", "a venv", None])
def test_the_prompt_names_each_folder_commands_may_write_once(
    monkeypatch, tmp_path, agent
):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    evo = evo_folders(tmp_path)
    work = tmp_path / "repo" / "sub"
    added, missing, big = tmp_path / "scratch", tmp_path / "gone", tmp_path / "big"
    for folder in (work, added, big, evo["research_env"]):
        folder.mkdir(parents=True)
    agent_env = {
        "the research environment": evo["research_env"],
        "a venv": work / ".venv",
        None: None,
    }[agent]
    scope = scope_of(
        evo,
        SessionFolders(work, None, None),
        # EvoScientist's config folder stays read-only all the same.
        f"{added}, {missing}, {big}, {evo['config_dir']}",
        git_dir=tmp_path / "repo" / ".git",
        agent_env=agent_env,
    )
    # Landlock left one added folder out of this run.
    left_out = Note(NoteKind.LEFT_OUT, "Not writable.", resolved(big), True)
    state = SandboxState("landlock", None, scope, agent_env, "", notes=(left_out,))

    named = message.write_folders(state)

    research = f"the research environment `{resolved(evo['research_env'])}`"
    expected = [
        research
        + (" (the agent's Python)" if agent == "the research environment" else ""),
        f"the repository's git folder `{resolved(tmp_path / 'repo' / '.git')}`",
        # The missing one too (made before the first command), but not the one
        # Landlock left out.
        "the folders added in `sandbox_writable_paths` "
        f"(`{resolved(added)}`, `{resolved(missing)}`)",
    ]
    if agent == "a venv":
        # Inside the work folder: covered by it already, so not named.
        assert all(".venv" not in n for n in named)
    assert named[: len(expected)] == expected
    # The package caches, as one item.
    (caches,) = [n for n in named if n.startswith("the package caches")]
    assert f"`{resolved(home / '.cache')}`" in caches
    # Jupyter's, matplotlib's and uv's Python folders, as one item; not
    # known_hosts, which can only be appended to.
    (tools,) = [n for n in named if n.startswith("Jupyter's")]
    assert "uv" in tools
    assert "known_hosts" not in " ".join(named)


@pytest.mark.parametrize(
    ("added", "read_only"),
    [("nothing", True), ("the repository", False), ("it, left out", True)],
)
def test_the_repository_is_read_only_unless_added_whole(tmp_path, added, read_only):
    repo = resolved(tmp_path) / "repo"
    work = repo / "sub"
    work.mkdir(parents=True)
    setting = "" if added == "nothing" else str(repo)
    scope = scope_of(evo_folders(tmp_path), SessionFolders(work, None, None), setting)
    # Landlock leaves out an added folder that holds a read-only path.
    notes = (Note(NoteKind.LEFT_OUT, "x", repo, True),) if "left out" in added else ()
    state = SandboxState("landlock", None, scope, None, "", notes, repository=repo)

    assert message.read_only_repository(state) == (repo if read_only else None)


@POSIX
@pytest.mark.parametrize("workspace", ["a project folder", "the home folder"])
def test_a_landlock_run_after_apparmor_fits_one_line(monkeypatch, tmp_path, workspace):
    """The measured Ubuntu 24.04 case: AppArmor blocks bubblewrap, Landlock
    runs, and the workspace's skills/ and media/ stay writable."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # Landlock runs on Linux: on macOS the built-ins would add the per-user
    # temp folder, which holds tmp_path.
    monkeypatch.setattr("EvoScientist.sandbox.scope._darwin_user_dirs", list)
    monkeypatch.setattr(ll, "landlock_abi", lambda: 4)
    monkeypatch.setattr(ll, "filesystem_type", lambda path: None)
    monkeypatch.setattr(
        "EvoScientist.setup.research_env.agent_python", lambda: sys.executable
    )
    blocked = Reason(Code.APPARMOR_USERNS, "Ubuntu's AppArmor restriction ...")

    class Blocked:
        name = "bubblewrap"

        def probe(self):
            return blocked

    monkeypatch.setattr(
        launcher_mod, "LAUNCHERS", {sys.platform: [Blocked, ll.Landlock]}
    )
    work = home if workspace == "the home folder" else tmp_path / "project"
    work.mkdir(exist_ok=True)

    state = sandbox.for_session(work, work / "skills", None, dangerous=False).state
    line = message.describe(state)

    apparmor = (
        "Bubblewrap is blocked by Ubuntu's AppArmor restriction (an administrator "
        f"can allow it): {message.docs_link('ubuntu-apparmor')}."
    )
    if workspace == "the home folder":
        assert line.startswith(f"Sandbox: off. {apparmor} The workspace {work}")
        assert line.endswith(f"See {message.docs_link('landlock-workspace')}")
        return
    assert line == (
        f"Sandbox: commands run under Landlock. {apparmor} The agent's Python "
        f"environment stays read-only: {resolved(sys.prefix)} is the environment "
        "EvoScientist runs from. Not protected on this run: skills/, media/. "
        f"Details: {message.docs_link('landlock-limits')}"
    )
