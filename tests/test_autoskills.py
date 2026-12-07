from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from EvoScientist import paths
from EvoScientist.config import (
    EvoScientistConfig,
    MemorySkillSynthesisMode,
    save_config,
    set_config_value,
)
from EvoScientist.langgraph_dev.assistants import workspace_assistant_id
from EvoScientist.memory.autoskills.candidates import autoskill_candidates
from EvoScientist.memory.autoskills.proposals import (
    approve_skill_proposal,
    autoskill_proposals_dir,
    find_skill_proposal,
    list_skill_proposals,
    pending_skill_proposal_count,
    processed_cluster_hashes,
    proposal_install_target,
    reject_skill_proposal,
    revert_skill_proposal,
    submit_autoskill_proposal,
)
from EvoScientist.memory.autoskills.schedule import (
    AUTOSKILL_GRAPH_ID,
    AUTOSKILL_RUN_KIND,
    alist_autoskill_schedules,
    autoskill_cron,
)
from EvoScientist.memory.autoskills.tools import create_submit_autoskill_proposal_tool
from EvoScientist.memory.observations import (
    MemoryScope,
    MemorySourceType,
    MemoryType,
    ObservationRelation,
    link_observation_files,
    record_observation_file,
)
from EvoScientist.paths import Workspace


def _record(
    memory_dir,
    *,
    summary: str,
    observation: str,
    memory_type: MemoryType = MemoryType.PROCEDURAL,
):
    return record_observation_file(
        memory_dir=memory_dir,
        project_id="P-project",
        memory_type=memory_type,
        summary=summary,
        observation=observation,
        why_it_matters=f"Future agents can reuse this pattern: {summary}",
        scope=MemoryScope.PROJECT,
        source_type=MemorySourceType.TURN,
        source_session_id="thread-1",
        source_agent="EvoScientist",
    )


def _write_skill_folder(memory_dir, skill_name: str, description: str, body: str):
    proposal_dir = autoskill_proposals_dir(memory_dir) / skill_name
    proposal_dir.mkdir(parents=True, exist_ok=True)
    (proposal_dir / "SKILL.md").write_text(
        f"---\nname: {skill_name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return proposal_dir


def _write_installed_skill(root, skill_name: str, description: str, body: str):
    skill_dir = root / skill_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {skill_name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return skill_dir


def _write_installed_skill_in_dir(
    root,
    directory_name: str,
    *,
    skill_name: str,
    description: str,
    body: str,
):
    skill_dir = root / directory_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {skill_name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return skill_dir


def test_autoskill_cron_uses_presets():
    assert autoskill_cron("nightly", "03:00") == "0 3 * * *"
    assert autoskill_cron("weekly", "04:30") == "30 4 * * 0"
    assert autoskill_cron("monthly", "22:05") == "5 22 1 * *"


def test_autoskill_candidates_use_linked_procedural_clusters(tmp_path):
    memory_dir = tmp_path / "memories"
    first = _record(
        memory_dir,
        summary="Use focused pytest before full suite.",
        observation="Run the focused pytest file before the full test suite.",
    )
    second = _record(
        memory_dir,
        summary="Use ruff on changed Python modules.",
        observation="Run ruff on changed modules before broad validation.",
    )
    third = _record(
        memory_dir,
        summary="Validation workflow benefits from narrow checks.",
        observation="Narrow validation catches regressions before expensive checks.",
        memory_type=MemoryType.SEMANTIC,
    )
    for source, target in ((first, second), (second, third)):
        link_observation_files(
            memory_dir=memory_dir,
            project_id="P-project",
            source_observation_id=source["observation_id"],
            target_observation_id=target["observation_id"],
            reason="These observations describe the same validation workflow.",
        )

    candidates = autoskill_candidates(
        memory_dir=memory_dir,
        project_id="P-project",
    )

    assert len(candidates) == 1
    assert set(candidates[0]["observation_ids"]) == {
        first["observation_id"],
        second["observation_id"],
        third["observation_id"],
    }
    assert candidates[0]["procedural_count"] == 2
    assert candidates[0]["semantic_count"] == 1
    assert candidates[0]["episodic_count"] == 0
    assert candidates[0]["existing_pending_proposal"] is False
    assert candidates[0]["already_processed"] is False


def test_autoskill_candidates_surface_contradiction_clusters(tmp_path):
    memory_dir = tmp_path / "memories"
    first = _record(
        memory_dir,
        summary="Use cached package metadata for offline installs.",
        observation="Cached package metadata works when the network is unavailable.",
    )
    second = _record(
        memory_dir,
        summary="Avoid cached metadata for editable dependency changes.",
        observation="Cached package metadata can hide editable dependency changes.",
    )
    third = _record(
        memory_dir,
        summary="Package validation should check cache freshness.",
        observation="Validation should distinguish offline cache use from stale cache risks.",
        memory_type=MemoryType.SEMANTIC,
    )
    link_observation_files(
        memory_dir=memory_dir,
        project_id="P-project",
        source_observation_id=first["observation_id"],
        target_observation_id=second["observation_id"],
        relation=ObservationRelation.CONTRADICTS,
        reason="Cached metadata helps offline installs but can hide editable changes.",
    )
    link_observation_files(
        memory_dir=memory_dir,
        project_id="P-project",
        source_observation_id=second["observation_id"],
        target_observation_id=third["observation_id"],
        reason="Both observations describe cache-aware package validation.",
    )

    candidates = autoskill_candidates(
        memory_dir=memory_dir,
        project_id="P-project",
    )

    assert len(candidates) == 1
    assert set(candidates[0]["observation_ids"]) == {
        first["observation_id"],
        second["observation_id"],
        third["observation_id"],
    }
    assert any(
        relation["relation"] == ObservationRelation.CONTRADICTS
        for relation in candidates[0]["relations"]
    )


def test_autoskill_candidate_hash_ignores_mutable_relations(tmp_path):
    memory_dir = tmp_path / "memories"
    first = _record(
        memory_dir,
        summary="Use focused pytest before full suite.",
        observation="Run the focused pytest file before the full test suite.",
    )
    second = _record(
        memory_dir,
        summary="Use ruff on changed Python modules.",
        observation="Run ruff on changed modules before broad validation.",
    )
    third = _record(
        memory_dir,
        summary="Validation workflow benefits from narrow checks.",
        observation="Narrow validation catches regressions before expensive checks.",
        memory_type=MemoryType.SEMANTIC,
    )
    for source, target in ((first, second), (second, third)):
        link_observation_files(
            memory_dir=memory_dir,
            project_id="P-project",
            source_observation_id=source["observation_id"],
            target_observation_id=target["observation_id"],
            reason="These observations describe the same validation workflow.",
        )

    before = autoskill_candidates(memory_dir=memory_dir, project_id="P-project")[0]
    link_observation_files(
        memory_dir=memory_dir,
        project_id="P-project",
        source_observation_id=first["observation_id"],
        target_observation_id=third["observation_id"],
        reason="A later linker pass found another relation in the same cluster.",
    )
    after = autoskill_candidates(memory_dir=memory_dir, project_id="P-project")[0]

    assert after["cluster_hash"] == before["cluster_hash"]
    assert after["observation_ids"] == before["observation_ids"]
    assert len(after["relations"]) > len(before["relations"])


def test_skill_proposal_lifecycle_promotes_to_workspace_skill(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"

    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nRun narrow checks before broad ones.",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Three observations describe the same staged validation practice.",
        skills_dir=skills_dir,
    )

    assert proposal["submitted"] is True
    assert pending_skill_proposal_count(memory_dir) == 1
    pending = list_skill_proposals(memory_dir, status="pending")
    assert pending[0].skill_name == "focused-validation"
    assert pending[0].proposal_id == "focused-validation"

    with patch(
        "EvoScientist.memory.autoskills.proposals._notify_approved_skill"
    ) as notify:
        approved = approve_skill_proposal(
            memory_dir,
            pending[0].proposal_id,
            skills_dir=skills_dir,
        )

    assert approved["approved"] is True
    notify.assert_called_once_with()
    skill_md = skills_dir / "focused-validation" / "SKILL.md"
    assert skill_md.exists()
    assert "name: focused-validation" in skill_md.read_text(encoding="utf-8")
    assert pending_skill_proposal_count(memory_dir) == 0
    assert list_skill_proposals(memory_dir)[0].status == "approved"


def _submit_focused_validation(memory_dir, skills_dir):
    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nRun narrow checks before broad ones.",
    )
    result = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Three observations describe the same staged validation practice.",
        skills_dir=skills_dir,
        workspace_dir=Path(skills_dir).parent,
    )
    assert result["submitted"] is True
    return result


def _manifest(memory_dir, proposal_id):
    path = autoskill_proposals_dir(memory_dir) / proposal_id / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _resubmit_focused_validation(memory_dir, skills_dir):
    result = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1"],
        rationale="Complete draft",
        skills_dir=skills_dir,
        workspace_dir=Path(skills_dir).parent,
    )
    assert result["submitted"] is True, result


def test_content_digest_uses_the_exact_file_bytes(tmp_path):
    from EvoScientist.memory.autoskills.proposals import (
        _content_digest,
        _digest_of_files,
        _file_digests,
    )

    folder = autoskill_proposals_dir(tmp_path) / "focused-validation"
    folder.mkdir(parents=True)
    raw = b"line one\r\nline two\r\n\x00\xff binary tail"
    (folder / "SKILL.md").write_bytes(raw)
    name = b"SKILL.md"
    expected = hashlib.sha256()
    expected.update(len(name).to_bytes(8, "big"))
    expected.update(name)
    expected.update(hashlib.sha256(raw).digest())

    assert _digest_of_files(_file_digests(folder)) == expected.hexdigest()
    assert _content_digest({"SKILL.md": raw}) == expected.hexdigest()


def test_approval_refuses_content_changed_since_the_client_digest(tmp_path):
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    submitted = _submit_focused_validation(memory_dir, skills_dir)
    skill = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    skill.write_text(
        skill.read_text(encoding="utf-8") + "Changed after it was shown.\n",
        encoding="utf-8",
    )

    result = approve_skill_proposal(
        memory_dir,
        "focused-validation",
        skills_dir=skills_dir,
        expected_content_digest=submitted["content_digest"],
    )

    assert result["approved"] is False
    assert result["error"] == "Proposal changed since it was shown"
    assert not (skills_dir / "focused-validation").exists()


def test_approval_without_a_client_digest_refuses_a_draft_rewritten_since_submit(
    tmp_path,
):
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    # The agent's file writes take no lock and leave the version as it was.
    skill = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    skill.write_text(
        skill.read_text(encoding="utf-8") + "Changed after it was submitted.\n",
        encoding="utf-8",
    )

    result = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert result["approved"] is False
    assert result["error"] == "Proposal changed since it was submitted; resubmit it"
    assert not (skills_dir / "focused-validation").exists()
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"

    _resubmit_focused_validation(memory_dir, skills_dir)

    assert _approve_quietly(memory_dir, "focused-validation", skills_dir)["approved"]
    installed = skills_dir / "focused-validation" / "SKILL.md"
    assert "Changed after it was submitted." in installed.read_text(encoding="utf-8")


def test_auto_approval_refuses_a_draft_rewritten_since_submit(tmp_path):
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    skill = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    skill.write_text(
        skill.read_text(encoding="utf-8") + "Changed after it was submitted.\n",
        encoding="utf-8",
    )

    result = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir, approved_by="auto"
    )

    assert result["approved"] is False
    assert result["error"] == "Proposal changed since it was submitted; resubmit it"
    assert not (skills_dir / "focused-validation").exists()


def test_a_draft_submitted_before_the_digest_was_recorded_is_approved(tmp_path):
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _edit_manifest(memory_dir, "focused-validation", content_digest=None)
    skill = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    skill.write_text(
        skill.read_text(encoding="utf-8") + "Edited since it was submitted.\n",
        encoding="utf-8",
    )

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert result["approved"] is True, result
    installed = skills_dir / "focused-validation" / "SKILL.md"
    assert "Edited since it was submitted." in installed.read_text(encoding="utf-8")


def test_the_digest_of_what_the_client_was_shown_is_the_comparison_point(tmp_path):
    from EvoScientist.memory.autoskills.proposals import (
        _digest_of_files,
        _file_digests,
    )

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (folder / "SKILL.md").write_text(
        (folder / "SKILL.md").read_text(encoding="utf-8") + "Edited after submit.\n",
        encoding="utf-8",
    )
    # The client renders the draft as it is now, and vouches for that text.
    shown = _digest_of_files(_file_digests(folder))

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = approve_skill_proposal(
            memory_dir,
            "focused-validation",
            skills_dir=skills_dir,
            expected_content_digest=shown,
        )

    assert result["approved"] is True, result
    installed = skills_dir / "focused-validation" / "SKILL.md"
    assert "Edited after submit." in installed.read_text(encoding="utf-8")


def test_approval_installs_the_snapshot_it_hashed(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    submitted = _submit_focused_validation(memory_dir, skills_dir)
    draft = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    original = draft.read_text(encoding="utf-8")
    snapshot_root = Path(memory_dir).resolve() / module.AUTOSKILL_SNAPSHOTS_DIR
    real_copy = module._copy_proposed_skill
    install_copies = []

    def change_live_draft_before_install(source, destination):
        if Path(source).resolve().is_relative_to(snapshot_root):
            install_copies.append(1)
            draft.write_text(
                original + "Changed after the snapshot.\n", encoding="utf-8"
            )
        return real_copy(source, destination)

    monkeypatch.setattr(
        module, "_copy_proposed_skill", change_live_draft_before_install
    )
    monkeypatch.setattr(module, "_notify_approved_skill", lambda: None)

    result = approve_skill_proposal(
        memory_dir,
        "focused-validation",
        skills_dir=skills_dir,
        expected_content_digest=submitted["content_digest"],
    )

    assert result["approved"] is True, result
    assert install_copies == [1]
    assert (skills_dir / "focused-validation" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == original
    assert "Changed after the snapshot" in draft.read_text(encoding="utf-8")


def test_an_exact_decision_reads_only_its_own_draft(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    monkeypatch.setattr(
        module, "list_skill_proposals", lambda *_a, **_k: pytest.fail("listed")
    )

    wrong = reject_skill_proposal(
        memory_dir, "focused-validation", workspace_dir=tmp_path / "other", exact=True
    )
    prefix = reject_skill_proposal(memory_dir, "focused", exact=True)
    rejected = reject_skill_proposal(
        memory_dir, "focused-validation", workspace_dir=tmp_path, exact=True
    )

    assert wrong["rejected"] is False
    assert prefix["rejected"] is False
    assert rejected["rejected"] is True


def test_approval_records_user_and_time(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        approved = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert approved["approved"] is True
    manifest = _manifest(memory_dir, "focused-validation")
    assert manifest["approved_by"] == "user"
    assert manifest["approved_at"].endswith("Z")
    proposal = list_skill_proposals(memory_dir)[0]
    assert proposal.approved_by == "user"
    assert proposal.approved_at == manifest["approved_at"]


def test_auto_mode_approval_records_auto(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    workspace = Workspace(tmp_path)
    _write_skill_folder(
        memory_dir,
        "auto-new",
        "Use when testing the auto mode.",
        "# Auto skill\n",
    )
    tool = create_submit_autoskill_proposal_tool(
        memory_dir=memory_dir,
        workspace=workspace,
        project_id="P-1",
    )
    with patch("EvoScientist.memory.autoskills.tools.get_effective_config") as config:
        config.return_value = SimpleNamespace(
            memory_skill_synthesis_mode=MemorySkillSynthesisMode.AUTO
        )
        result = json.loads(
            tool.invoke(
                {
                    "skill_name": "auto-new",
                    "cluster_hash": "cluster-auto-new",
                    "source_observation_ids": ["O-1", "O-2", "O-3"],
                    "rationale": "Auto mode installs without review.",
                }
            )
        )

    assert result["auto_approval"]["approved"] is True
    assert _manifest(memory_dir, "auto-new")["approved_by"] == "auto"
    assert list_skill_proposals(memory_dir)[0].approved_by == "auto"


def test_auto_approval_requires_a_submission_digest(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    name = "focused-validation"
    _submit_focused_validation(memory_dir, skills_dir)
    _edit_manifest(memory_dir, name, content_digest=None)
    monkeypatch.setattr(proposals, "_notify_approved_skill", lambda: None)

    result = approve_skill_proposal(
        memory_dir, name, skills_dir=skills_dir, approved_by="auto"
    )

    assert result["approved"] is False, result
    assert "submission digest" in result["error"]
    assert "resubmit" in result["error"].lower()
    assert _manifest(memory_dir, name)["status"] == "pending"
    assert not (skills_dir / name).exists()


def test_a_resubmit_in_the_same_millisecond_gets_a_new_updated_at(
    tmp_path, monkeypatch
):
    from datetime import UTC, datetime, timedelta

    from EvoScientist.memory.autoskills import proposals as module

    start = datetime(2026, 11, 6, 9, 0, 0, tzinfo=UTC)
    ticks = iter([start, start, start + timedelta(milliseconds=1)])

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(ticks)

    monkeypatch.setattr(module, "_now", lambda: "2026-11-06T09:00:00Z")
    monkeypatch.setattr(module, "datetime", FrozenClock)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    first = _manifest(memory_dir, "focused-validation")["updated_at"]
    _submit_focused_validation(memory_dir, skills_dir)
    second = _manifest(memory_dir, "focused-validation")["updated_at"]

    assert first == "2026-11-06T09:00:00.000Z"
    assert second == "2026-11-06T09:00:00.001Z"


def test_reject_records_time(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)

    rejected = reject_skill_proposal(memory_dir, "focused-validation")

    assert rejected["rejected"] is True
    manifest = _manifest(memory_dir, "focused-validation")
    assert manifest["rejected_at"].endswith("Z")
    assert "approved_by" not in manifest
    assert list_skill_proposals(memory_dir)[0].rejected_at == manifest["rejected_at"]


def test_reject_refuses_a_draft_changed_since_it_was_read(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    current = _manifest(memory_dir, "focused-validation")["updated_at"]

    stale = reject_skill_proposal(
        memory_dir, "focused-validation", expected_updated_at="2000-01-01T00:00:00Z"
    )

    assert stale == {
        "rejected": False,
        "proposal_id": "focused-validation",
        "updated_at": current,
        "error": "Proposal changed since it was read",
    }
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)

    fresh = reject_skill_proposal(
        memory_dir, "focused-validation", expected_updated_at=current
    )

    assert fresh["rejected"] is True


def test_manifest_without_decision_fields_reads_as_none(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["status"] = "approved"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    proposal = list_skill_proposals(memory_dir)[0]

    assert proposal.status == "approved"
    assert proposal.approved_by is None
    assert proposal.approved_at is None
    assert proposal.rejected_at is None


def _submit_create(
    memory_dir, skills_dir, skill_name, *, cluster_hash=None, workspace_dir=None
):
    _write_skill_folder(
        memory_dir,
        skill_name,
        f"Use when testing the {skill_name} draft.",
        f"# {skill_name}\n\nSteps.",
    )
    result = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name=skill_name,
        cluster_hash=cluster_hash or f"cluster-{skill_name}",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale=f"Observations describe {skill_name}.",
        skills_dir=skills_dir,
        workspace_dir=workspace_dir or Path(skills_dir).parent,
    )
    assert result["submitted"] is True
    return result


def _submit_update(memory_dir, skills_dir, skill_name):
    _write_skill_folder(
        memory_dir,
        skill_name,
        f"Use when testing the updated {skill_name}.",
        f"# {skill_name}\n\nUpdated steps.",
    )
    result = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name=skill_name,
        cluster_hash=f"cluster-update-{skill_name}",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale=f"New observations refine {skill_name}.",
        operation="update",
        target_skill_name=skill_name,
        skills_dir=skills_dir,
    )
    assert result["submitted"] is True
    return result


def _fail_the_commit(monkeypatch):
    """Make an approval fail at its last step, after the skill is installed:
    the manifest that records the approval cannot be written."""
    from EvoScientist.memory.autoskills import proposals as module

    real_write = module._write_manifest

    def write(path, payload):
        if payload.get("status") == "approved":
            raise OSError("disk full")
        return real_write(path, payload)

    monkeypatch.setattr(module, "_write_manifest", write)


def test_update_refusal_restores_the_installed_skill(tmp_path, monkeypatch):
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "refusal-update", "Installed version", "Original installed body."
    )
    (installed / "keep.txt").write_text("keep this file", encoding="utf-8")
    original_files = {
        path.relative_to(installed).as_posix(): path.read_bytes()
        for path in installed.rglob("*")
        if path.is_file()
    }
    _submit_update(memory_dir, skills_dir, "refusal-update")
    _fail_the_commit(monkeypatch)

    result = approve_skill_proposal(
        memory_dir, "refusal-update", skills_dir=skills_dir, exact=True
    )

    assert result["approved"] is False
    assert result["error"] == "Could not install the skill: disk full"
    assert _manifest(memory_dir, "refusal-update")["status"] == "pending"
    assert {
        path.relative_to(installed).as_posix(): path.read_bytes()
        for path in installed.rglob("*")
        if path.is_file()
    } == original_files


def test_update_refusal_removes_the_folders_the_install_added(tmp_path, monkeypatch):
    """A refusal leaves the folder as it was, empty folders included.

    An install that added a file under a new folder leaves that folder
    behind when the approval is refused, so the refusal has to take it with
    the file.
    """
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "folder-update", "Installed version", "Original installed body."
    )
    original = sorted(
        path.relative_to(installed).as_posix() for path in installed.rglob("*")
    )
    _submit_update(memory_dir, skills_dir, "folder-update")
    draft = autoskill_proposals_dir(memory_dir) / "folder-update"
    (draft / "nested" / "new").mkdir(parents=True)
    (draft / "nested" / "new" / "extra.txt").write_text("added\n", encoding="utf-8")
    # The digest is recorded at submit, so the added file is submitted with the rest.
    _submit_update(memory_dir, skills_dir, "folder-update")
    _fail_the_commit(monkeypatch)

    result = approve_skill_proposal(
        memory_dir, "folder-update", skills_dir=skills_dir, exact=True
    )

    assert result["approved"] is False
    assert result["error"] == "Could not install the skill: disk full"
    assert (
        sorted(path.relative_to(installed).as_posix() for path in installed.rglob("*"))
        == original
    )


def test_update_refusal_keeps_an_edit_the_user_made_during_the_approval(
    tmp_path, monkeypatch
):
    """A refusal puts back what the install wrote, not what the user wrote.

    The user can edit the installed skill while the approval runs. A
    refusal that restores the whole folder would discard that edit.
    """
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "edited-update", "Installed version", "Original installed body."
    )
    _submit_update(memory_dir, skills_dir, "edited-update")
    real_copy = module._copy_proposed_skill

    def copy_then_user_edits(snapshot, destination):
        outcome = real_copy(snapshot, destination)
        (installed / "SKILL.md").write_text(
            "---\nname: edited-update\ndescription: The user's own edit.\n---\n\n"
            "Edited by the user.\n",
            encoding="utf-8",
        )
        return outcome

    monkeypatch.setattr(module, "_copy_proposed_skill", copy_then_user_edits)
    _fail_the_commit(monkeypatch)
    result = approve_skill_proposal(
        memory_dir, "edited-update", skills_dir=skills_dir, exact=True
    )

    assert result["approved"] is False
    assert "Edited by the user." in (installed / "SKILL.md").read_text(encoding="utf-8")


def test_update_refusal_keeps_a_new_file_the_user_edited_during_the_approval(
    tmp_path, monkeypatch
):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "added-update", "Installed version", "Original installed body."
    )
    _submit_update(memory_dir, skills_dir, "added-update")
    draft = autoskill_proposals_dir(memory_dir) / "added-update"
    (draft / "notes.txt").write_text("from the draft\n", encoding="utf-8")
    _submit_update(memory_dir, skills_dir, "added-update")
    real_copy = module._copy_proposed_skill

    def copy_then_user_edits(snapshot, destination):
        outcome = real_copy(snapshot, destination)
        (installed / "notes.txt").write_text("the user's notes\n", encoding="utf-8")
        return outcome

    monkeypatch.setattr(module, "_copy_proposed_skill", copy_then_user_edits)
    _fail_the_commit(monkeypatch)
    result = approve_skill_proposal(
        memory_dir, "added-update", skills_dir=skills_dir, exact=True
    )

    assert result["approved"] is False
    assert (installed / "notes.txt").read_text(encoding="utf-8") == (
        "the user's notes\n"
    )
    assert "Original installed body." in (installed / "SKILL.md").read_text(
        encoding="utf-8"
    )


def test_an_update_backs_up_only_the_files_it_overwrites(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "backup-update", "Installed version", "Original installed body."
    )
    (installed / "data").mkdir()
    (installed / "data" / "table.bin").write_bytes(b"not in the draft")
    _submit_update(memory_dir, skills_dir, "backup-update")
    real_restore = module._restore_destination
    backed_up = []

    def restore(destination, backup, installed_digests):
        backed_up.extend(
            path.relative_to(backup).as_posix()
            for path in sorted(backup.rglob("*"))
            if path.is_file()
        )
        return real_restore(destination, backup, installed_digests)

    monkeypatch.setattr(module, "_restore_destination", restore)
    _fail_the_commit(monkeypatch)
    result = approve_skill_proposal(
        memory_dir, "backup-update", skills_dir=skills_dir, exact=True
    )

    assert result["approved"] is False
    assert backed_up == ["SKILL.md"]
    assert "Original installed body." in (installed / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert (installed / "data" / "table.bin").read_bytes() == b"not in the draft"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_blocked_update_reports_no_change_and_keeps_no_backup(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "blocked-update", "Installed version", "Original installed body."
    )
    shared = tmp_path / "shared-refs"
    shared.mkdir()
    (shared / "guide.md").write_text("outside the skill\n", encoding="utf-8")
    (installed / "refs").symlink_to(shared, target_is_directory=True)
    _submit_update(memory_dir, skills_dir, "blocked-update")
    draft = autoskill_proposals_dir(memory_dir) / "blocked-update"
    (draft / "refs").mkdir()
    (draft / "refs" / "guide.md").write_text("from the draft\n", encoding="utf-8")
    _submit_update(memory_dir, skills_dir, "blocked-update")
    real_backup = module._backup_destination
    backed_up = []

    def backup(*args):
        folder = real_backup(*args)
        backed_up.extend(
            path.relative_to(folder).as_posix()
            for path in sorted(folder.rglob("*"))
            if path.is_file()
        )
        return folder

    monkeypatch.setattr(module, "_backup_destination", backup)
    result = approve_skill_proposal(
        memory_dir, "blocked-update", skills_dir=skills_dir, exact=True
    )

    assert result["approved"] is False
    assert result["error"] == (
        f"Skill install path escapes its destination: {installed / 'refs' / 'guide.md'}"
    )
    # The file behind the link is neither written nor copied into the backup.
    assert (shared / "guide.md").read_text(encoding="utf-8") == "outside the skill\n"
    assert backed_up == ["SKILL.md"]
    assert _snapshots_left(memory_dir) == []


def _snapshots_left(memory_dir):
    from EvoScientist.memory.autoskills.proposals import AUTOSKILL_SNAPSHOTS_DIR

    root = Path(memory_dir) / AUTOSKILL_SNAPSHOTS_DIR
    return sorted(path.name for path in root.iterdir()) if root.exists() else []


@pytest.mark.parametrize("outcome", ["created", "updated", "digest", "commit"])
def test_an_approval_leaves_no_snapshot_or_backup_behind(
    tmp_path, monkeypatch, outcome
):
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    name = "snapshot-cleanup"
    if outcome == "created":
        _submit_create(memory_dir, skills_dir, name)
    else:
        _write_installed_skill(skills_dir, name, "Installed version", "Old body.")
        _submit_update(memory_dir, skills_dir, name)
    if outcome == "digest":
        draft = autoskill_proposals_dir(memory_dir) / name / "SKILL.md"
        draft.write_text(
            draft.read_text(encoding="utf-8") + "Edited after submit.\n",
            encoding="utf-8",
        )
    if outcome == "commit":
        _fail_the_commit(monkeypatch)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = approve_skill_proposal(
            memory_dir, name, skills_dir=skills_dir, exact=True
        )

    assert result["approved"] is (outcome in ("created", "updated")), result
    assert _snapshots_left(memory_dir) == []


@pytest.mark.parametrize(
    "cache", [".DS_Store", "scripts/__pycache__/check.cpython-311.pyc"]
)
def test_a_cache_file_in_the_draft_is_neither_compared_nor_installed(tmp_path, cache):
    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    draft = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (draft / cache).parent.mkdir(parents=True, exist_ok=True)
    (draft / cache).write_bytes(b"\x00left by a file browser or an interpreter")

    result = _approve_quietly(memory_dir, "focused-validation", skills_dir)

    assert result["approved"] is True, result
    installed = skills_dir / "focused-validation"
    assert (installed / "SKILL.md").is_file()
    assert not (installed / cache).exists()


def test_find_skill_proposal_matches_exact_id_only(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "paper-review")
    _submit_create(memory_dir, skills_dir, "paper-review-v2")

    assert find_skill_proposal(memory_dir, "paper-review").proposal_id == "paper-review"
    assert (
        find_skill_proposal(memory_dir, "paper-review-v2").proposal_id
        == "paper-review-v2"
    )
    assert find_skill_proposal(memory_dir, "paper-rev") is None


def test_find_skill_proposal_refuses_bad_ids_without_reading(tmp_path):
    memory_dir = tmp_path / "memories"
    bad_ids = ["", "../paper-review", "a/b", "Paper-Review", "paper-review\n", "-x"]
    with patch(
        "EvoScientist.memory.autoskills.proposals._proposal_root",
        side_effect=AssertionError("read the filesystem"),
    ):
        for bad in bad_ids:
            assert find_skill_proposal(memory_dir, bad) is None


def test_find_skill_proposal_needs_the_folder_to_match_the_id(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "paper-review")
    root = autoskill_proposals_dir(memory_dir)
    shutil.copytree(root / "paper-review", root / "paper-copy")

    assert find_skill_proposal(memory_dir, "paper-copy") is None


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_find_skill_proposal_refuses_folders_outside_the_root(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "paper-review")
    root = autoskill_proposals_dir(memory_dir)
    manifest = json.loads((root / "paper-review" / "manifest.json").read_text())
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text(
        json.dumps({**manifest, "proposal_id": "paper-link"}), encoding="utf-8"
    )
    (root / "paper-link").symlink_to(outside, target_is_directory=True)
    linked_manifest = tmp_path / "linked-manifest.json"
    linked_manifest.write_text(
        json.dumps({**manifest, "proposal_id": "paper-manifest"}), encoding="utf-8"
    )
    (root / "paper-manifest").mkdir()
    (root / "paper-manifest" / "manifest.json").symlink_to(linked_manifest)

    assert find_skill_proposal(memory_dir, "paper-link") is None
    assert find_skill_proposal(memory_dir, "paper-manifest") is None
    assert find_skill_proposal(memory_dir, "paper-review") is not None


def test_approve_and_reject_prefer_exact_id_over_prefix(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "paper-review")
    _submit_create(memory_dir, skills_dir, "paper-review-v2")
    _submit_create(memory_dir, skills_dir, "data-check")
    _submit_create(memory_dir, skills_dir, "data-check-v2")

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        approved = approve_skill_proposal(
            memory_dir, "paper-review", skills_dir=skills_dir
        )
    rejected = reject_skill_proposal(memory_dir, "data-check")

    assert approved["approved"] is True
    assert approved["proposal_id"] == "paper-review"
    assert rejected["rejected"] is True
    assert rejected["proposal_id"] == "data-check"
    statuses = {p.proposal_id: p.status for p in list_skill_proposals(memory_dir)}
    assert statuses == {
        "data-check": "rejected",
        "data-check-v2": "pending",
        "paper-review": "approved",
        "paper-review-v2": "pending",
    }


def test_approve_ignores_a_copied_folder_that_claims_the_id(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "paper-review")
    root = autoskill_proposals_dir(memory_dir)
    shutil.copytree(root / "paper-review", root / "a-copy")
    copy_md = root / "a-copy" / "SKILL.md"
    copy_md.write_text(copy_md.read_text(encoding="utf-8") + "\nTODO\n", "utf-8")

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        approved = approve_skill_proposal(
            memory_dir, "paper-review", skills_dir=skills_dir
        )

    assert approved["approved"] is True
    installed = (skills_dir / "paper-review" / "SKILL.md").read_text(encoding="utf-8")
    assert "TODO" not in installed
    copy_manifest = json.loads((root / "a-copy" / "manifest.json").read_text())
    assert copy_manifest["status"] == "pending"
    assert _manifest(memory_dir, "paper-review")["status"] == "approved"


def test_unique_prefix_still_resolves(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "paper-review-v2")

    rejected = reject_skill_proposal(memory_dir, "paper-rev")

    assert rejected["rejected"] is True
    assert rejected["proposal_id"] == "paper-review-v2"


def test_install_target_for_create_is_new_folder_in_recorded_tier(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "focused-validation")

    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert target.error is None
    assert target.scope == "workspace"
    assert target.path == skills_dir / "focused-validation"
    assert target.base_path is None
    assert target.workspace_shadow is None
    assert not target.path.exists()
    assert list_skill_proposals(memory_dir)[0].status == "pending"


def test_install_target_follows_scope_override(tmp_path, monkeypatch):
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "focused-validation")

    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir, scope="global"
    )
    bad = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir, scope="gloabl"
    )

    assert target.scope == "global"
    assert target.path == global_skills / "focused-validation"
    assert bad.path is None
    assert bad.error == "scope must be 'workspace' or 'global'"


def test_install_target_for_update_is_the_installed_skill(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nOld workflow.",
    )
    _submit_update(memory_dir, skills_dir, "focused-validation")

    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert target.error is None
    assert target.scope == "workspace"
    assert target.path == installed.resolve()
    assert target.base_path == installed.resolve()
    assert "Old workflow." in (installed / "SKILL.md").read_text(encoding="utf-8")


def test_install_target_for_project_fork_starts_from_global_skill(
    tmp_path, monkeypatch
):
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    global_skill = _write_installed_skill(
        global_skills,
        "paper-review",
        "Use when reviewing papers.",
        "# Paper review\n\nGlobal workflow.",
    )
    proposal = _submit_update(memory_dir, skills_dir, "paper-review")
    assert proposal["scope"] == "global"

    target = proposal_install_target(
        memory_dir, "paper-review", skills_dir=skills_dir, scope="workspace"
    )

    assert target.error is None
    assert target.scope == "workspace"
    assert target.path == skills_dir / "paper-review"
    assert target.base_path == global_skill.resolve()
    assert not target.path.exists()


def test_install_target_for_legacy_update_forks_global_skill(tmp_path, monkeypatch):
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    global_skill = _write_installed_skill(
        global_skills,
        "paper-review",
        "Use when reviewing papers.",
        "# Paper review\n\nGlobal workflow.",
    )
    _submit_update(memory_dir, skills_dir, "paper-review")
    manifest_path = (
        autoskill_proposals_dir(memory_dir) / "paper-review" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["scope"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    target = proposal_install_target(memory_dir, "paper-review", skills_dir=skills_dir)

    assert target.error is None
    assert target.scope == "workspace"
    assert target.path == skills_dir / "paper-review"
    assert target.base_path == global_skill.resolve()


def test_install_target_reports_collision_without_writing(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "focused-validation")
    installed = _write_installed_skill(
        skills_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nHand-written.",
    )

    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert target.path is None
    assert target.base_path is None
    assert "already exists" in target.error
    assert "Hand-written." in (installed / "SKILL.md").read_text(encoding="utf-8")
    assert list_skill_proposals(memory_dir)[0].status == "pending"


def test_install_target_reports_invalid_draft_folder(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "focused-validation")
    skill_md = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + "\nTODO\n", "utf-8")

    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert target.path is None
    assert target.error.startswith("Proposal skill folder is invalid")
    assert "TODO" in target.error


def test_install_target_for_unknown_or_decided_draft(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "focused-validation")
    reject_skill_proposal(memory_dir, "focused-validation")

    missing = proposal_install_target(memory_dir, "no-such", skills_dir=skills_dir)
    decided = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert missing.path is None
    assert missing.error
    assert decided.path is None
    assert decided.error == "Only pending proposals can be approved"


def _approve_quietly(memory_dir, proposal_id, skills_dir, **kwargs):
    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = approve_skill_proposal(
            memory_dir, proposal_id, skills_dir=skills_dir, **kwargs
        )
    assert result["approved"] is True
    return result


def _approved_create_with_script(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    script = autoskill_proposals_dir(memory_dir) / "focused-validation" / "scripts"
    script.mkdir()
    (script / "check.py").write_text("print('check')\n", encoding="utf-8")
    _resubmit_focused_validation(memory_dir, skills_dir)
    _approve_quietly(memory_dir, "focused-validation", skills_dir)
    installed = skills_dir / "focused-validation"
    assert (installed / "scripts" / "check.py").is_file()
    return memory_dir, skills_dir, installed


def test_revert_rejected_returns_to_pending_and_unmarks_cluster(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    reject_skill_proposal(memory_dir, "focused-validation")
    assert "cluster-1" in processed_cluster_hashes(memory_dir)
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["updated_at"] = "2000-01-01T00:00:00Z"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = revert_skill_proposal(memory_dir, "focused-validation")

    proposal = list_skill_proposals(memory_dir)[0]
    assert result == {
        "reverted": True,
        "proposal_id": "focused-validation",
        "status": "pending",
        "updated_at": proposal.updated_at,
    }
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)
    assert proposal.status == "pending"
    assert proposal.rejected_at is None
    assert proposal.updated_at != "2000-01-01T00:00:00Z"


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_a_decision_in_the_same_millisecond_gets_a_new_updated_at(
    tmp_path, monkeypatch, decision
):
    from datetime import UTC, datetime, timedelta

    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["updated_at"] = "2026-11-06T09:00:00.000Z"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    start = datetime(2026, 11, 6, 9, 0, 0, tzinfo=UTC)
    ticks = iter([start, start + timedelta(milliseconds=1)])

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(ticks)

    monkeypatch.setattr(module, "datetime", FrozenClock)
    monkeypatch.setattr(module, "_now", lambda: "2026-11-06T09:00:00Z")

    if decision == "approve":
        result = _approve_quietly(memory_dir, "focused-validation", skills_dir)
    else:
        result = reject_skill_proposal(memory_dir, "focused-validation")

    manifest = _manifest(memory_dir, "focused-validation")
    assert result["updated_at"] == "2026-11-06T09:00:00.001Z"
    assert manifest["updated_at"] == "2026-11-06T09:00:00.001Z"
    assert manifest["approved_at" if decision == "approve" else "rejected_at"] == (
        "2026-11-06T09:00:00.001Z"
    )


def test_a_revert_gets_a_new_millisecond_updated_at(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    reject_skill_proposal(memory_dir, "focused-validation")
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["updated_at"] = "2026-11-06T09:00:00.000Z"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    start = datetime(2026, 11, 6, 9, 0, 0, tzinfo=UTC)
    ticks = iter([start, start + timedelta(milliseconds=1)])

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(ticks)

    monkeypatch.setattr(module, "datetime", FrozenClock)

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["status"] == "pending"
    assert _manifest(memory_dir, "focused-validation")["updated_at"] == (
        "2026-11-06T09:00:00.001Z"
    )


def test_revert_without_a_processed_mark(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    reject_skill_proposal(memory_dir, "focused-validation")
    for mark in (memory_dir / "autoskills" / "processed").glob("*.json"):
        mark.unlink()

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True


def test_revert_approved_create_removes_installed_skill(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    approved = _manifest(memory_dir, "focused-validation")
    assert approved["approved_content_digests"]
    # The draft stays the agent's to rewrite; the approval's digests do not.
    draft_script = (
        autoskill_proposals_dir(memory_dir)
        / "focused-validation"
        / "scripts"
        / "check.py"
    )
    draft_script.write_text("the live draft is not the approval\n", encoding="utf-8")

    with patch(
        "EvoScientist.memory.autoskills.proposals._notify_approved_skill"
    ) as notify:
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True
    assert not installed.exists()
    notify.assert_called_once_with()
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)
    manifest = _manifest(memory_dir, "focused-validation")
    assert manifest["status"] == "pending"
    for key in (
        "approved_by",
        "approved_at",
        "approved_skill_path",
        "approved_content_digests",
    ):
        assert key not in manifest
    assert manifest["scope"] == "workspace"


def test_undo_of_an_approval_that_recorded_no_digests_says_so(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    # An approval made before the digests were recorded keeps none.
    _edit_manifest(memory_dir, "focused-validation", approved_content_digests=None)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is False
    assert result["error"] == "revert_unavailable"
    assert "delete it by hand" in result["detail"]
    assert str(installed) in result["detail"]
    assert (installed / "SKILL.md").is_file()
    assert _manifest(memory_dir, "focused-validation")["status"] == "approved"


def test_undo_of_an_old_approval_whose_skill_is_already_gone_still_reverts(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    # An approval made before the digests were recorded keeps none.
    _edit_manifest(memory_dir, "focused-validation", approved_content_digests=None)
    # The user removed the installed skill by hand before undoing the approval.
    shutil.rmtree(installed)

    with patch(
        "EvoScientist.memory.autoskills.proposals._notify_approved_skill"
    ) as notify:
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True, result
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"
    notify.assert_called_once_with()


def test_revert_of_an_auto_approval_rejects_the_draft(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _approve_quietly(memory_dir, "focused-validation", skills_dir, approved_by="auto")

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    manifest = _manifest(memory_dir, "focused-validation")
    assert result == {
        "reverted": True,
        "proposal_id": "focused-validation",
        "status": "rejected",
        "updated_at": manifest["updated_at"],
    }
    assert not (skills_dir / "focused-validation").exists()
    assert "cluster-1" in processed_cluster_hashes(memory_dir)
    assert manifest["status"] == "rejected"
    assert manifest["rejected_at"] == manifest["updated_at"]
    for key in ("approved_by", "approved_at", "approved_skill_path"):
        assert key not in manifest
    resubmitted = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-2",
        source_observation_ids=["O-1", "O-2", "O-3", "O-4"],
        rationale="The cluster grew by one observation.",
        skills_dir=skills_dir,
        workspace_dir=Path(skills_dir).parent,
    )
    assert resubmitted["submitted"] is False
    assert resubmitted["status"] == "rejected"

    reopened = revert_skill_proposal(memory_dir, "focused-validation")

    assert reopened["status"] == "pending"
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)


def test_a_repeated_revert_of_an_auto_approval_is_refused(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _approve_quietly(memory_dir, "focused-validation", skills_dir, approved_by="auto")
    shown = _manifest(memory_dir, "focused-validation")["updated_at"]

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        first = revert_skill_proposal(
            memory_dir, "focused-validation", expected_updated_at=shown
        )
        second = revert_skill_proposal(
            memory_dir, "focused-validation", expected_updated_at=shown
        )

    assert first["status"] == "rejected"
    assert second["error"] == "draft_changed"
    assert _manifest(memory_dir, "focused-validation")["status"] == "rejected"
    assert "cluster-1" in processed_cluster_hashes(memory_dir)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_draft_under_a_symlinked_folder_is_approved_and_reverted(tmp_path):
    (tmp_path / "real" / "project").mkdir(parents=True)
    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path / "real", target_is_directory=True)
    memory_dir = linked / "memories"
    project = linked / "project"
    skills_dir = project / "skills"
    folder = _write_skill_folder(
        memory_dir, "linked-skill", "Use when testing links.", "# Linked\n"
    )
    (folder / "scripts").mkdir()
    (folder / "scripts" / "run.py").write_text("print(1)\n", encoding="utf-8")
    submitted = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="linked-skill",
        cluster_hash="cluster-linked",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Linked.",
        skills_dir=skills_dir,
        workspace_dir=project,
    )

    assert submitted["submitted"] is True, submitted
    assert find_skill_proposal(memory_dir, "linked-skill") is not None
    target = proposal_install_target(memory_dir, "linked-skill", skills_dir=skills_dir)
    assert target.error is None, target.error
    _approve_quietly(memory_dir, "linked-skill", skills_dir, workspace_dir=project)
    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        reverted = revert_skill_proposal(memory_dir, "linked-skill")
    assert reverted["reverted"] is True, reverted
    assert not (skills_dir / "linked-skill").exists()


def test_undo_refuses_an_installed_edit_that_matches_the_changed_draft(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    changed = (
        "---\nname: focused-validation\ndescription: changed\n---\n\nChanged body.\n"
    )
    draft = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    draft.write_text(changed, encoding="utf-8")
    (installed / "SKILL.md").write_text(changed, encoding="utf-8")

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is False
    assert result["error"] == "skill_changed"
    assert (installed / "SKILL.md").read_text(encoding="utf-8") == changed


@pytest.mark.parametrize("change", ["edit", "same_size_edit", "add", "add_folder"])
def test_revert_refuses_changed_skill(tmp_path, change):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    if change == "edit":
        skill_md = installed / "SKILL.md"
        skill_md.write_text(skill_md.read_text(encoding="utf-8") + "\nMore.\n")
    elif change == "same_size_edit":
        (installed / "scripts" / "check.py").write_text(
            "print('chock')\n", encoding="utf-8"
        )
    elif change == "add":
        (installed / "notes.md").write_text("Mine.\n", encoding="utf-8")
    else:
        (installed / "data").mkdir()
        (installed / "data" / "run.csv").write_text("a,b\n", encoding="utf-8")

    with patch(
        "EvoScientist.memory.autoskills.proposals._notify_approved_skill"
    ) as notify:
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result == {
        "reverted": False,
        "proposal_id": "focused-validation",
        "error": "skill_changed",
    }
    assert (installed / "SKILL.md").is_file()
    notify.assert_not_called()
    assert _manifest(memory_dir, "focused-validation")["status"] == "approved"
    assert "cluster-1" in processed_cluster_hashes(memory_dir)


@pytest.mark.parametrize(
    "cache",
    [
        "scripts/__pycache__/check.cpython-313.pyc",
        "__pycache__/helper.cpython-311.pyc",
        ".DS_Store",
        "scripts/Thumbs.db",
        "desktop.ini",
        "scripts/thumbs.db",
        "Desktop.ini",
        "._SKILL.md",
        "scripts/._check.py",
    ],
)
def test_revert_removes_caches_a_used_skill_leaves_behind(tmp_path, cache):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    (installed / cache).parent.mkdir(parents=True, exist_ok=True)
    (installed / cache).write_bytes(b"\x00cache")

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True, result
    assert not installed.exists()


class _WindowsOs:
    """The module's ``os``, reading as Windows, with a replace that is denied
    ``denials`` times, as while another handle holds the target open."""

    name = "nt"

    def __init__(self, denials: int = 0):
        self.denials = denials
        self.attempts = 0

    def __getattr__(self, attr):
        return getattr(os, attr)

    def replace(self, source, target):
        self.attempts += 1
        if self.attempts <= self.denials:
            raise PermissionError(13, "Access is denied", str(target))
        return os.replace(source, target)


def test_a_manifest_write_outlasts_a_reader_on_windows(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    windows = _WindowsOs(denials=2)
    pauses = []
    monkeypatch.setattr(module, "os", windows)
    monkeypatch.setattr(module.time, "sleep", pauses.append)

    rejected = reject_skill_proposal(memory_dir, "focused-validation")

    assert rejected["rejected"] is True
    assert _manifest(memory_dir, "focused-validation")["status"] == "rejected"
    assert len(pauses) == 2
    assert sum(pauses) < 1


def test_a_manifest_write_denied_for_good_still_fails(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    pauses = []
    monkeypatch.setattr(module, "os", _WindowsOs(denials=1000))
    monkeypatch.setattr(module.time, "sleep", pauses.append)

    rejected = reject_skill_proposal(memory_dir, "focused-validation")

    assert rejected["rejected"] is False
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"
    assert 0 < sum(pauses) < 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX replaces an open file")
def test_a_denied_replace_is_not_retried_off_windows(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    target = tmp_path / "manifest.json"
    target.write_text("{}", encoding="utf-8")
    denied = _WindowsOs(denials=1)
    denied.name = "posix"
    pauses = []
    monkeypatch.setattr(module, "os", denied)
    monkeypatch.setattr(module.time, "sleep", pauses.append)

    with pytest.raises(PermissionError):
        module._write_text_atomic(target, "{}")

    assert pauses == []
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_an_approval_copy_outlasts_a_reader_on_windows(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    windows = _WindowsOs(denials=2)
    monkeypatch.setattr(module, "os", windows)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    _approve_quietly(memory_dir, "focused-validation", skills_dir)

    assert (skills_dir / "focused-validation" / "SKILL.md").is_file()
    assert windows.attempts > windows.denials


@pytest.mark.skipif(sys.platform != "win32", reason="Windows share modes")
def test_a_decision_waits_for_a_reader_of_its_manifest(tmp_path):
    import threading

    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    manifest = autoskill_proposals_dir(memory_dir) / "focused-validation"
    manifest = manifest / "manifest.json"
    copy = tmp_path / "copy.json"
    shutil.copy2(manifest, copy)
    # Held as the list holds it while it reads the manifest.
    fd = os.open(manifest, module._OPEN_FLAGS)
    release = threading.Timer(0.1, os.close, [fd])
    try:
        with pytest.raises(PermissionError):
            os.replace(copy, manifest)
        release.start()
        rejected = reject_skill_proposal(memory_dir, "focused-validation")
    finally:
        release.join()

    assert rejected["rejected"] is True, rejected


def _open_descriptor_count() -> int:
    for folder in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(folder):
            return len(os.listdir(folder))
    raise AssertionError("no descriptor listing on this platform")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptor listing")
def test_reading_a_folder_named_like_a_file_leaves_no_descriptor_open(tmp_path):
    from EvoScientist.memory.autoskills import proposals as module

    folder = tmp_path / "manifest.json"
    folder.mkdir()
    before = _open_descriptor_count()
    for _ in range(20):
        assert module._read_manifest(folder) is None
        assert module._read_regular(folder, 10) is None

    assert _open_descriptor_count() == before


@pytest.mark.skipif(sys.platform == "win32", reason="FIFOs are POSIX")
def test_a_manifest_that_is_a_fifo_never_blocks_the_listing(tmp_path):
    import threading

    memory_dir = tmp_path / "memories"
    _submit_focused_validation(memory_dir, tmp_path / "skills")
    fifo = autoskill_proposals_dir(memory_dir) / "fifo-draft" / "manifest.json"
    fifo.parent.mkdir()
    os.mkfifo(fifo)
    listed = []
    reader = threading.Thread(
        target=lambda: listed.extend(list_skill_proposals(memory_dir)), daemon=True
    )
    reader.start()
    reader.join(5)
    finished = not reader.is_alive()
    # Lets a reader that blocked on the FIFO go, whatever the result.
    with contextlib.suppress(OSError):
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
    reader.join(5)

    assert finished
    assert [p.proposal_id for p in listed] == ["focused-validation"]


def test_revert_compares_installed_files_in_bounded_reads(tmp_path, monkeypatch):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    draft = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (draft / "SKILL.md").write_text("the live draft changed\n", encoding="utf-8")
    sizes = []
    real_open = Path.open

    class Recorded:
        def __init__(self, handle):
            self._handle = handle

        def readable(self):
            return True

        def readinto(self, buffer):
            sizes.append(len(buffer))
            return self._handle.readinto(buffer)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self._handle.close()

    def recording_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "r")
        if "b" in mode and Path(self).is_relative_to(installed):
            return Recorded(handle)
        return handle

    monkeypatch.setattr(Path, "open", recording_open)
    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True, result
    assert sizes
    assert all(0 < size <= 1 << 20 for size in sizes), sizes
    assert (draft / "SKILL.md").read_text(encoding="utf-8") == (
        "the live draft changed\n"
    )


@pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0, reason="root ignores modes"
)
def test_revert_removes_a_read_only_copy_on_windows(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    draft = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    draft.chmod(0o444)
    try:
        _approve_quietly(memory_dir, "focused-validation", skills_dir)
    finally:
        draft.chmod(0o644)
    installed = skills_dir / "focused-validation"
    assert not os.access(installed / "SKILL.md", os.W_OK)

    class WindowsOs:
        """The module's ``os``, reading as Windows."""

        name = "nt"

        def __getattr__(self, attr):
            return getattr(os, attr)

    real_unlink = Path.unlink

    def windows_unlink(self, *args, **kwargs):
        # Windows refuses to delete a read-only file.
        if not os.stat(self).st_mode & stat.S_IWRITE:
            raise PermissionError(13, "Access is denied", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(module, "os", WindowsOs())
    monkeypatch.setattr(Path, "unlink", windows_unlink)
    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True, result
    assert not installed.exists()


def test_revert_removes_a_copied_cache_the_browser_rewrote(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (folder / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    _resubmit_focused_validation(memory_dir, skills_dir)
    _approve_quietly(memory_dir, "focused-validation", skills_dir)
    installed = skills_dir / "focused-validation"
    (installed / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1, rewritten")

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True, result
    assert not installed.exists()


@pytest.mark.parametrize(
    "added",
    [
        "scripts/check.pyc",
        "__pycache__/notes.md",
        "docs/.DS_Store.txt",
        "._docs/notes.md",
        "docs/.notes.md",
    ],
)
def test_revert_refuses_a_file_that_only_looks_like_a_cache(tmp_path, added):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    (installed / added).parent.mkdir(parents=True, exist_ok=True)
    (installed / added).write_text("Mine.\n", encoding="utf-8")

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert (installed / added).is_file()


def test_revert_deletes_nothing_when_a_later_file_changed(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    (installed / "scripts" / "check.py").write_text("print(1)\n", encoding="utf-8")

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert (installed / "SKILL.md").is_file()


def test_revert_finishes_a_partly_removed_skill(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    (installed / "SKILL.md").unlink()

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True
    assert not installed.exists()


def test_revert_reports_a_failed_removal_and_a_retry_finishes(tmp_path, monkeypatch):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    real_unlink = Path.unlink

    def held_open(self, *args, **kwargs):
        if self.name == "check.py":
            raise PermissionError("held open")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", held_open)
    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        failed = revert_skill_proposal(memory_dir, "focused-validation")
    monkeypatch.setattr(Path, "unlink", real_unlink)

    assert failed["reverted"] is False
    assert failed["error"] == "revert_failed"
    assert "held open" in failed["detail"]
    assert _manifest(memory_dir, "focused-validation")["status"] == "approved"
    assert "cluster-1" in processed_cluster_hashes(memory_dir)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        retried = revert_skill_proposal(memory_dir, "focused-validation")

    assert retried["reverted"] is True
    assert not installed.exists()
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)


def test_revert_reports_a_failed_unmark_and_keeps_the_decision(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    reject_skill_proposal(memory_dir, "focused-validation")

    with patch(
        "EvoScientist.memory.autoskills.proposals.unmark_cluster_processed",
        side_effect=PermissionError("read-only"),
    ):
        failed = revert_skill_proposal(memory_dir, "focused-validation")

    assert failed["error"] == "revert_failed"
    assert _manifest(memory_dir, "focused-validation")["status"] == "rejected"
    assert "cluster-1" in processed_cluster_hashes(memory_dir)

    retried = revert_skill_proposal(memory_dir, "focused-validation")

    assert retried["reverted"] is True
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)


@pytest.mark.parametrize("step", ["rmdir", "manifest"])
def test_revert_reports_a_failed_late_step_and_a_retry_finishes(
    tmp_path, monkeypatch, step
):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    if step == "rmdir":
        real_rmdir = Path.rmdir

        def failing(self):
            if self.name == "scripts":
                raise PermissionError("busy")
            return real_rmdir(self)

        monkeypatch.setattr(Path, "rmdir", failing)
        target = None
    else:
        target = patch(
            "EvoScientist.memory.autoskills.proposals._write_manifest",
            side_effect=PermissionError("busy"),
        )

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        if target is None:
            failed = revert_skill_proposal(memory_dir, "focused-validation")
        else:
            with target:
                failed = revert_skill_proposal(memory_dir, "focused-validation")
    monkeypatch.undo()

    assert failed["error"] == "revert_failed"
    assert _manifest(memory_dir, "focused-validation")["status"] == "approved"

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        retried = revert_skill_proposal(memory_dir, "focused-validation")

    assert retried["reverted"] is True
    assert not installed.exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions, not root",
)
@pytest.mark.parametrize("unreadable", ["skill", "subfolder"])
def test_revert_reports_a_folder_it_cannot_list(tmp_path, unreadable):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    (installed / "scripts" / "mine.py").write_text("print('mine')\n", "utf-8")
    locked = installed if unreadable == "skill" else installed / "scripts"
    locked.chmod(0o300)
    try:
        result = revert_skill_proposal(memory_dir, "focused-validation")
    finally:
        locked.chmod(0o755)

    assert result["error"] == "revert_failed"
    assert (installed / "SKILL.md").is_file()
    assert (installed / "scripts" / "mine.py").is_file()
    assert _manifest(memory_dir, "focused-validation")["status"] == "approved"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_revert_refuses_a_folder_symlink_inside_the_skill(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    outside = tmp_path / "outside-scripts"
    shutil.move(installed / "scripts", outside)
    (installed / "scripts").symlink_to(outside, target_is_directory=True)

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert (outside / "check.py").is_file()


def test_plain_entries_exclude_windows_reparse_points():
    from EvoScientist.memory.autoskills.proposals import _plain

    folder = SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_reparse_tag=0)
    junction = SimpleNamespace(
        st_mode=stat.S_IFDIR | 0o755,
        st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
        st_reparse_tag=0xA0000003,
    )
    # A WSL symlink reads as a regular file but is a name surrogate too.
    wsl_link = SimpleNamespace(
        st_mode=stat.S_IFREG | 0o644,
        st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
        st_reparse_tag=0xA000001D,
    )
    # A OneDrive placeholder is a reparse point but no link.
    cloud_file = SimpleNamespace(
        st_mode=stat.S_IFREG | 0o644,
        st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
        st_reparse_tag=0x9000001A,
    )
    regular = SimpleNamespace(st_mode=stat.S_IFREG | 0o644)

    assert _plain(folder, directory=True) is True
    assert _plain(junction, directory=True) is False
    assert _plain(wsl_link, directory=False) is False
    assert _plain(cloud_file, directory=False) is True
    assert _plain(regular, directory=False) is True
    assert _plain(regular, directory=True) is False


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_revert_refuses_a_symlink_inside_the_skill(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    target = tmp_path / "check.py"
    shutil.move(installed / "scripts" / "check.py", target)
    (installed / "scripts" / "check.py").symlink_to(target)

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert target.is_file()
    assert (installed / "SKILL.md").is_file()


def test_revert_refuses_a_recorded_path_outside_the_tier(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    backup = tmp_path / "backup" / "focused-validation"
    shutil.copytree(installed, backup)
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["approved_skill_path"] = str(backup)
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert (backup / "SKILL.md").is_file()
    assert (installed / "SKILL.md").is_file()


def _edit_manifest(memory_dir, proposal_id, **changes):
    path = autoskill_proposals_dir(memory_dir) / proposal_id / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            manifest.pop(key, None)
        else:
            manifest[key] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_revert_refuses_a_twin_folder_in_the_same_tier(tmp_path):
    memory_dir, skills_dir, installed = _approved_create_with_script(tmp_path)
    twin = skills_dir / "focused-validation-copy"
    shutil.copytree(installed, twin)
    _edit_manifest(memory_dir, "focused-validation", approved_skill_path=str(twin))

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert (twin / "SKILL.md").is_file()


@pytest.mark.parametrize(
    "changes",
    [
        {"workspace_dir": None},
        {"approved_skill_path": ["not", "a", "path"]},
    ],
)
def test_revert_refuses_a_manifest_it_cannot_check(tmp_path, changes):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    _edit_manifest(memory_dir, "focused-validation", **changes)

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert (installed / "SKILL.md").is_file()


def test_revert_of_an_approval_that_recorded_no_scope(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    _edit_manifest(memory_dir, "focused-validation", scope=None, submitted_scope=None)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True
    assert not installed.exists()


def test_revert_refuses_an_installed_path_that_is_a_file(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    shutil.rmtree(installed)
    installed.write_text("not a folder\n", encoding="utf-8")

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert installed.is_file()


@pytest.mark.parametrize("approved_skill_path", [None, ""])
def test_revert_refuses_an_approval_with_no_recorded_path(
    tmp_path, approved_skill_path
):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    _edit_manifest(
        memory_dir,
        "focused-validation",
        approved_skill_path=approved_skill_path,
    )

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is False
    assert result["error"] == "skill_changed"
    assert (installed / "SKILL.md").is_file()
    assert _manifest(memory_dir, "focused-validation")["status"] == "approved"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_revert_refuses_installed_path_replaced_by_symlink(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    moved = tmp_path / "moved"
    shutil.move(installed, moved)
    installed.symlink_to(moved, target_is_directory=True)

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["error"] == "skill_changed"
    assert installed.is_symlink()
    assert (moved / "SKILL.md").is_file()


def test_revert_approved_create_whose_folder_is_gone(tmp_path):
    memory_dir, _skills_dir, installed = _approved_create_with_script(tmp_path)
    shutil.rmtree(installed)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True
    assert list_skill_proposals(memory_dir)[0].status == "pending"


def test_revert_restores_the_submitted_scope(tmp_path, monkeypatch):
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _approve_quietly(memory_dir, "focused-validation", skills_dir, scope="global")
    assert _manifest(memory_dir, "focused-validation")["scope"] == "global"

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True
    assert not (global_skills / "focused-validation").exists()
    proposal = list_skill_proposals(memory_dir)[0]
    assert proposal.scope == "workspace"
    assert proposal.submitted_scope == "workspace"


def test_revert_drops_scope_a_legacy_draft_never_had(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["scope"]
    del manifest["submitted_scope"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    _approve_quietly(memory_dir, "focused-validation", skills_dir)
    assert _manifest(memory_dir, "focused-validation")["scope"] == "workspace"

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        revert_skill_proposal(memory_dir, "focused-validation")

    assert "scope" not in _manifest(memory_dir, "focused-validation")


def test_reverted_draft_can_be_decided_again(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    reject_skill_proposal(memory_dir, "focused-validation")
    revert_skill_proposal(memory_dir, "focused-validation")

    _approve_quietly(memory_dir, "focused-validation", skills_dir)

    manifest = _manifest(memory_dir, "focused-validation")
    assert manifest["status"] == "approved"
    assert manifest["approved_by"] == "user"
    assert "rejected_at" not in manifest
    assert (skills_dir / "focused-validation" / "SKILL.md").is_file()


def test_revert_refuses_update_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nOld workflow.",
    )
    _submit_update(memory_dir, skills_dir, "focused-validation")
    _approve_quietly(memory_dir, "focused-validation", skills_dir)

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is False
    assert result["error"] == "revert_unavailable"
    assert (installed / "SKILL.md").is_file()
    assert _manifest(memory_dir, "focused-validation")["status"] == "approved"


def test_revert_refuses_pending_and_unknown(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)

    pending = revert_skill_proposal(memory_dir, "focused-validation")
    unknown = revert_skill_proposal(memory_dir, "focused")

    assert pending == {
        "reverted": False,
        "proposal_id": "focused-validation",
        "error": "not_decided",
    }
    assert unknown == {
        "reverted": False,
        "proposal_id": "focused",
        "error": "not_found",
    }


@pytest.mark.parametrize("other", ["approved", "rejected", "rejected_elsewhere"])
def test_revert_keeps_mark_shared_by_another_decided_draft(tmp_path, other):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    elsewhere = tmp_path / "other-project"
    _submit_create(
        memory_dir,
        skills_dir,
        "other-validation",
        cluster_hash="cluster-1",
        workspace_dir=elsewhere if other == "rejected_elsewhere" else None,
    )
    reject_skill_proposal(memory_dir, "focused-validation")
    if other == "approved":
        _approve_quietly(memory_dir, "other-validation", skills_dir)
    else:
        reject_skill_proposal(memory_dir, "other-validation")

    result = revert_skill_proposal(memory_dir, "focused-validation")

    assert result["reverted"] is True
    assert "cluster-1" in processed_cluster_hashes(memory_dir)


@pytest.mark.parametrize(
    "skill_md",
    [
        b"---\nname: focused-validation\ndescription: caf\xe9\n---\n",
        b"---\nname: focused-validation\ndescription: d\n"
        b"metadata: {created: 2026-13-45}\n---\n",
        b"---\nname: focused-validation\ndescription: d\nmetadata: "
        + b"[" * 5000
        + b"]" * 5000
        + b"\n---\n",
    ],
    ids=["not-utf-8", "bad-date", "too-deep"],
)
def test_unreadable_skill_md_is_refused_not_raised(tmp_path, skill_md):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "SKILL.md"
    path.write_bytes(skill_md)

    approved = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )
    resubmitted = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Again.",
        skills_dir=skills_dir,
    )

    assert approved["approved"] is False
    assert approved["error"] == "Proposal skill folder is invalid"
    assert resubmitted["submitted"] is False
    assert not (skills_dir / "focused-validation").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
@pytest.mark.parametrize("link_to", ["outside", "sibling_draft"])
def test_draft_linking_outside_its_folder_is_refused(tmp_path, link_to):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    if link_to == "outside":
        linked = tmp_path / "outside" / "secret.txt"
    else:
        linked = autoskill_proposals_dir(memory_dir) / "other-draft" / "SKILL.md"
    linked.parent.mkdir(parents=True)
    linked.write_text("not for the skill\n", encoding="utf-8")
    (folder / "scripts").mkdir()
    (folder / "scripts" / "notes.txt").symlink_to(linked)

    approved = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )
    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )
    resubmitted = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Again.",
        skills_dir=skills_dir,
    )

    reason = "Proposal file links outside its folder: scripts/notes.txt"
    assert approved["approved"] is False
    assert reason in approved["errors"]
    assert reason in target.error
    assert resubmitted["submitted"] is False
    assert reason in resubmitted["errors"]
    assert not (skills_dir / "focused-validation").exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions, not root",
)
@pytest.mark.parametrize(
    "mode", [0o600, 0o300, 0o000], ids=["no-search", "no-list", "no-access"]
)
def test_draft_folder_it_cannot_read_is_refused_not_raised(tmp_path, mode):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    locked = autoskill_proposals_dir(memory_dir) / "focused-validation" / "scripts"
    locked.mkdir()
    (locked / "check.py").write_text("print(1)\n", encoding="utf-8")
    locked.chmod(mode)
    try:
        resubmitted = submit_autoskill_proposal(
            memory_dir=memory_dir,
            skill_name="focused-validation",
            cluster_hash="cluster-1",
            source_observation_ids=["O-1", "O-2", "O-3"],
            rationale="Again.",
            skills_dir=skills_dir,
        )
        approved = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )
        target = proposal_install_target(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )
    finally:
        locked.chmod(0o755)

    assert resubmitted["submitted"] is False
    assert any("Cannot read proposal files" in e for e in resubmitted["errors"])
    assert approved["approved"] is False
    assert "Cannot read proposal files" in target.error
    assert not (skills_dir / "focused-validation").exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions, not root",
)
def test_draft_file_it_cannot_read_is_refused_before_anything_is_copied(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (folder / "scripts").mkdir()
    secret = folder / "scripts" / "secret.txt"
    secret.write_text("x\n", encoding="utf-8")
    secret.chmod(0o000)
    try:
        resubmitted = submit_autoskill_proposal(
            memory_dir=memory_dir,
            skill_name="focused-validation",
            cluster_hash="cluster-1",
            source_observation_ids=["O-1", "O-2", "O-3"],
            rationale="Again.",
            skills_dir=skills_dir,
        )
        approved = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )
    finally:
        secret.chmod(0o644)

    assert resubmitted["submitted"] is False
    assert any("Cannot read proposal files" in e for e in resubmitted["errors"])
    assert approved["approved"] is False
    assert not (skills_dir / "focused-validation").exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions, not root",
)
def test_draft_folder_itself_unsearchable_is_refused_not_raised(tmp_path, monkeypatch):
    # Python 3.14's Path.is_file answers False on a permission error.
    monkeypatch.setattr(Path, "is_file", lambda self: os.path.isfile(self))
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    folder.chmod(0o600)
    try:
        resubmitted = submit_autoskill_proposal(
            memory_dir=memory_dir,
            skill_name="focused-validation",
            cluster_hash="cluster-1",
            source_observation_ids=["O-1", "O-2", "O-3"],
            rationale="Again.",
            skills_dir=skills_dir,
        )
    finally:
        folder.chmod(0o755)

    assert resubmitted["submitted"] is False
    assert any("Cannot read proposal files" in e for e in resubmitted["errors"])


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions, not root",
)
def test_unsearchable_folder_is_refused_where_is_file_hides_errors(
    tmp_path, monkeypatch
):
    # Python 3.14's Path.is_file answers False on a permission error.
    monkeypatch.setattr(Path, "is_file", lambda self: os.path.isfile(self))
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    locked = autoskill_proposals_dir(memory_dir) / "focused-validation" / "scripts"
    locked.mkdir()
    (locked / "check.py").write_text("print(1)\n", encoding="utf-8")
    locked.chmod(0o600)
    try:
        target = proposal_install_target(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )
    finally:
        locked.chmod(0o755)

    assert target.path is None
    assert "Cannot read proposal files" in target.error


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks and FIFOs")
def test_entries_that_are_no_files_are_skipped_not_refused(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (folder / "broken").symlink_to(folder / "missing")
    (folder / "loop").symlink_to("loop")
    (folder / "through-a-file").symlink_to("SKILL.md/x")
    os.mkfifo(folder / "fifo")

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        approved = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert approved["approved"] is True
    installed = skills_dir / "focused-validation"
    assert sorted(p.name for p in installed.iterdir()) == ["SKILL.md"]


@pytest.mark.skipif(sys.platform == "win32", reason="FIFOs")
@pytest.mark.timeout(10)
def test_validation_never_blocks_on_a_fifo(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    os.mkfifo(folder / "fifo")
    real = module._is_regular_file
    # Stands in for a FIFO swapped in after the walk looked at the entry.
    monkeypatch.setattr(
        module, "_is_regular_file", lambda path: path.name == "fifo" or real(path)
    )

    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert target.path is not None


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_draft_folder_link_is_not_followed(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("not for the skill\n", encoding="utf-8")
    (folder / "data").symlink_to(outside, target_is_directory=True)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        approved = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert approved["approved"] is True
    assert not (skills_dir / "focused-validation" / "data").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_draft_linking_inside_its_folder_is_approved(tmp_path):
    # Memories reached through a link, as when the data folder is a symlink.
    (tmp_path / "real").mkdir()
    (tmp_path / "data").symlink_to(tmp_path / "real", target_is_directory=True)
    memory_dir = tmp_path / "data" / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (folder / "scripts").mkdir()
    (folder / "scripts" / "check.py").write_text("print(1)\n", encoding="utf-8")
    (folder / "check-link.py").symlink_to(folder / "scripts" / "check.py")
    # The digest is recorded at submit, so the link has to be part of a submission.
    _submit_focused_validation(memory_dir, skills_dir)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        approved = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert approved["approved"] is True
    installed = skills_dir / "focused-validation" / "check-link.py"
    assert installed.read_text(encoding="utf-8") == "print(1)\n"


def test_approve_refuses_a_manifest_whose_names_disagree(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _submit_create(memory_dir, skills_dir, "decoy")
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    skill_md = folder / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + "TODO\n", "utf-8")
    _edit_manifest(memory_dir, "focused-validation", skill_name="decoy")

    approved = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )
    target = proposal_install_target(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    reason = "Proposal folder, id and skill name must match"
    assert approved["approved"] is False
    assert approved["error"] == reason
    assert target.error == reason
    assert not (skills_dir / "decoy").exists()
    assert not (skills_dir / "focused-validation").exists()


def test_a_manifest_that_cannot_be_written_back_is_unreadable(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _edit_manifest(memory_dir, "focused-validation", description="bad \ud800")

    approved = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )
    rejected = reject_skill_proposal(memory_dir, "focused-validation")

    assert list_skill_proposals(memory_dir) == []
    assert approved["approved"] is False
    assert rejected["rejected"] is False
    assert not (skills_dir / "focused-validation").exists()


def _fail_on_call(real, number, error):
    calls = []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == number:
            raise error
        return real(*args, **kwargs)

    return failing


def _fail_during_install(module, monkeypatch, memory_dir, error, *, number=1):
    """Fail a copy from the verified snapshot, not the snapshot's own creation."""
    snapshot_root = Path(memory_dir).resolve() / module.AUTOSKILL_SNAPSHOTS_DIR
    real_copy = module._copy_file_atomic
    calls = []

    def failing(source, target):
        if Path(source).resolve().is_relative_to(snapshot_root):
            calls.append(1)
            if len(calls) == number:
                raise error
        return real_copy(source, target)

    monkeypatch.setattr(module, "_copy_file_atomic", failing)


@pytest.mark.parametrize("step", ["second_file", "processed_mark", "manifest"])
def test_a_failed_approval_of_a_new_skill_leaves_nothing_behind(
    tmp_path, monkeypatch, step
):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    folder = autoskill_proposals_dir(memory_dir) / "focused-validation"
    (folder / "scripts").mkdir()
    (folder / "scripts" / "check.py").write_text("print(1)\n", encoding="utf-8")
    _resubmit_focused_validation(memory_dir, skills_dir)
    full = OSError(28, "No space left on device")
    if step == "second_file":
        _fail_during_install(module, monkeypatch, memory_dir, full, number=2)
    elif step == "processed_mark":
        monkeypatch.setattr(
            module,
            "mark_cluster_processed",
            _fail_on_call(module.mark_cluster_processed, 1, full),
        )
    else:
        real_write = module._write_manifest

        def failing_write(path, payload):
            if payload.get("status") == "approved":
                raise full
            return real_write(path, payload)

        monkeypatch.setattr(module, "_write_manifest", failing_write)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        failed = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert failed["approved"] is False
    assert failed["error"].startswith("Could not install the skill: ")
    assert "No space left" in failed["error"]
    assert not (skills_dir / "focused-validation").exists()
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)

    monkeypatch.undo()
    _approve_quietly(memory_dir, "focused-validation", skills_dir)
    assert (skills_dir / "focused-validation" / "scripts" / "check.py").is_file()


def test_a_failed_fork_leaves_no_partial_fork(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _write_installed_skill(
        global_skills, "paper-review", "Use when reviewing papers.", "# Global\n"
    )
    _submit_update(memory_dir, skills_dir, "paper-review")

    def partial_copytree(source, destination, *args, **kwargs):
        Path(destination).mkdir(parents=True, exist_ok=True)
        (Path(destination) / "SKILL.md").write_text("partial\n", encoding="utf-8")
        assert (Path(destination) / "SKILL.md").is_file()
        raise shutil.Error([("a", "b", "No space left on device")])

    monkeypatch.setattr(module.shutil, "copytree", partial_copytree)

    failed = approve_skill_proposal(
        memory_dir, "paper-review", skills_dir=skills_dir, scope="workspace"
    )

    assert failed["approved"] is False
    assert failed["error"].startswith("Could not install the skill: ")
    assert not (skills_dir / "paper-review").exists()
    monkeypatch.undo()
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _approve_quietly(memory_dir, "paper-review", skills_dir, scope="workspace")
    assert (skills_dir / "paper-review" / "SKILL.md").is_file()


def test_a_failed_first_copy_of_an_update_leaves_the_skill_untouched(
    tmp_path, monkeypatch
):
    from EvoScientist.memory.autoskills import proposals as module

    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "paper-review", "Use when reviewing papers.", "# Old\n"
    )
    _submit_update(memory_dir, skills_dir, "paper-review")
    _fail_during_install(module, monkeypatch, memory_dir, OSError(5, "I/O error"))

    failed = approve_skill_proposal(memory_dir, "paper-review", skills_dir=skills_dir)

    assert failed["approved"] is False
    assert "may already be changed" not in failed["error"]
    assert (installed / "SKILL.md").read_text(encoding="utf-8") == (
        "---\nname: paper-review\ndescription: Use when reviewing papers.\n---\n\n# Old\n\n"
    )
    assert _manifest(memory_dir, "paper-review")["status"] == "pending"


def test_an_unreadable_provenance_refuses_before_any_write(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "paper-review", "Use when reviewing papers.", "# Old\n"
    )
    _submit_update(memory_dir, skills_dir, "paper-review")

    def bad_provenance(_path):
        raise ValueError("month must be in 1..12")

    monkeypatch.setattr(module, "_installed_provenance", bad_provenance)

    failed = approve_skill_proposal(memory_dir, "paper-review", skills_dir=skills_dir)

    assert failed["approved"] is False
    assert "month must be in 1..12" in failed["error"]
    assert "may already be changed" not in failed["error"]
    assert "# Old" in (installed / "SKILL.md").read_text(encoding="utf-8")


def test_a_folder_another_writer_created_is_never_removed(tmp_path, monkeypatch):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    destination = skills_dir / "focused-validation"
    real_mkdir = Path.mkdir

    def racing_mkdir(self, *args, **kwargs):
        if self == destination:
            real_mkdir(self, parents=True)
            (self / "theirs.txt").write_text("not ours\n", encoding="utf-8")
            raise FileExistsError(17, "File exists", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", racing_mkdir)

    failed = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert failed["approved"] is False
    assert (destination / "theirs.txt").is_file()


def test_a_blocked_copy_removes_the_folder_it_created(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    destination = skills_dir / "focused-validation"

    def blocked(proposal_dir, target, *args, **kwargs):
        return target / "outside"

    monkeypatch.setattr(module, "_copy_proposed_skill", blocked)

    failed = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert "escapes its destination" in failed["error"]
    assert not destination.exists()


def test_an_exact_lookup_never_falls_back_to_a_prefix(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "paper-review-v2")

    approved = approve_skill_proposal(
        memory_dir, "paper-review", skills_dir=skills_dir, exact=True
    )
    rejected = reject_skill_proposal(memory_dir, "paper-review", exact=True)

    assert approved["approved"] is False
    assert rejected["rejected"] is False
    assert list_skill_proposals(memory_dir)[0].status == "pending"


def test_a_failed_approval_keeps_a_processed_mark_it_did_not_write(
    tmp_path, monkeypatch
):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _submit_create(memory_dir, skills_dir, "other-validation", cluster_hash="cluster-1")
    reject_skill_proposal(memory_dir, "other-validation")
    real_write = module._write_manifest

    def failing_write(path, payload):
        if payload.get("status") == "approved":
            raise OSError(5, "I/O error")
        return real_write(path, payload)

    monkeypatch.setattr(module, "_write_manifest", failing_write)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        failed = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert failed["approved"] is False
    assert "cluster-1" in processed_cluster_hashes(memory_dir)


@pytest.mark.parametrize("appears", ["folder", "link"])
def test_a_new_install_never_writes_into_a_path_that_appeared(
    tmp_path, monkeypatch, appears
):
    from EvoScientist.memory.autoskills import proposals as module

    if appears == "link" and sys.platform == "win32":
        pytest.skip("symlinks need privileges")
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    destination = skills_dir / "focused-validation"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    real_resolve = module._resolve_install

    def resolve_then_another_writer(*args, **kwargs):
        resolved = real_resolve(*args, **kwargs)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if appears == "folder":
            destination.mkdir()
            (destination / "theirs.txt").write_text("not ours\n", encoding="utf-8")
        else:
            destination.symlink_to(elsewhere, target_is_directory=True)
        return resolved

    monkeypatch.setattr(module, "_resolve_install", resolve_then_another_writer)

    failed = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert failed["approved"] is False
    assert list(elsewhere.iterdir()) == []
    if appears == "folder":
        assert sorted(p.name for p in destination.iterdir()) == ["theirs.txt"]
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"


def test_an_update_whose_skill_vanished_is_refused_not_recreated(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "paper-review", "Use when reviewing papers.", "# Old\n"
    )
    _submit_update(memory_dir, skills_dir, "paper-review")
    real_resolve = module._resolve_install

    def resolve_then_uninstall(*args, **kwargs):
        resolved = real_resolve(*args, **kwargs)
        shutil.rmtree(installed)
        return resolved

    monkeypatch.setattr(module, "_resolve_install", resolve_then_uninstall)

    failed = approve_skill_proposal(memory_dir, "paper-review", skills_dir=skills_dir)

    assert failed["approved"] is False
    assert not installed.exists()


def test_a_fork_into_a_folder_another_writer_created_leaves_it(tmp_path, monkeypatch):
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _write_installed_skill(
        global_skills, "paper-review", "Use when reviewing papers.", "# Global\n"
    )
    _submit_update(memory_dir, skills_dir, "paper-review")
    destination = skills_dir / "paper-review"
    real_mkdir = Path.mkdir

    def racing_mkdir(self, *args, **kwargs):
        if self == destination:
            real_mkdir(self, parents=True)
            (self / "theirs.txt").write_text("not ours\n", encoding="utf-8")
            raise FileExistsError(17, "File exists", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", racing_mkdir)

    failed = approve_skill_proposal(
        memory_dir, "paper-review", skills_dir=skills_dir, scope="workspace"
    )

    assert failed["approved"] is False
    assert sorted(p.name for p in destination.iterdir()) == ["theirs.txt"]


def test_approve_refuses_a_folder_named_unlike_its_draft(tmp_path):
    """The CLI's prefix lookup can pick a folder whose manifest names another draft."""
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    other = tmp_path / "other"
    other.mkdir()
    _submit_create(memory_dir, other / "skills", "paper-review")
    root = autoskill_proposals_dir(memory_dir)
    shutil.copytree(root / "paper-review", root / "paper-review-copy")
    copy_md = root / "paper-review-copy" / "SKILL.md"
    copy_md.write_text(copy_md.read_text(encoding="utf-8") + "TODO\n", "utf-8")
    manifest_path = root / "paper-review-copy" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["workspace_dir"] = str(tmp_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    approved = approve_skill_proposal(
        memory_dir, "paper-review", skills_dir=skills_dir, workspace_dir=tmp_path
    )

    assert approved["approved"] is False
    assert approved["error"] == "Proposal folder, id and skill name must match"
    assert not (skills_dir / "paper-review").exists()


def test_a_value_error_after_the_copy_leaves_nothing_behind(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_create(memory_dir, skills_dir, "focused-validation")
    real_write = module._write_manifest

    def unencodable(path, payload):
        if payload.get("status") == "approved":
            "\ud800".encode("utf-8")
        return real_write(path, payload)

    monkeypatch.setattr(module, "_write_manifest", unencodable)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        failed = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert failed["approved"] is False
    assert failed["error"].startswith("Could not install the skill: ")
    assert not (skills_dir / "focused-validation").exists()
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions, not root",
)
@pytest.mark.parametrize("read_only", ["scripts", "."])
def test_a_failed_fork_removes_a_read_only_copy_too(tmp_path, monkeypatch, read_only):
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    base = _write_installed_skill(
        global_skills, "fork-me", "Use when forking.", "# Global\n"
    )
    (base / "scripts").mkdir()
    (base / "scripts" / "a.py").write_text("print(1)\n", encoding="utf-8")
    (base / read_only).chmod(0o555)
    _write_skill_folder(memory_dir, "fork-me", "Use when forking.", "# Fork\n")
    folder = autoskill_proposals_dir(memory_dir) / "fork-me"
    (folder / "scripts").mkdir()
    (folder / "scripts" / "new.py").write_text("print(2)\n", encoding="utf-8")
    result = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="fork-me",
        cluster_hash="cluster-fork",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Fork it.",
        operation="update",
        target_skill_name="fork-me",
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    assert result["submitted"] is True
    try:
        failed = approve_skill_proposal(
            memory_dir, "fork-me", skills_dir=skills_dir, scope="workspace"
        )
    finally:
        (base / read_only).chmod(0o755)

    assert failed["approved"] is False
    assert not (skills_dir / "fork-me").exists()


def test_a_folder_that_cannot_be_removed_is_named_in_the_error(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _fail_during_install(module, monkeypatch, memory_dir, OSError(28, "No space left"))
    monkeypatch.setattr(module.shutil, "rmtree", lambda *args, **kwargs: None)

    failed = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    destination = skills_dir / "focused-validation"
    assert failed["approved"] is False
    assert (
        f"the partly installed folder {destination} could not be removed"
        in (failed["error"])
    )


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions, not root",
)
def test_approve_refuses_when_the_skill_folders_cannot_be_read(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    skills_dir.mkdir()
    skills_dir.chmod(0o600)
    try:
        approved = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )
        target = proposal_install_target(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )
    finally:
        skills_dir.chmod(0o755)

    assert approved["approved"] is False
    if sys.version_info >= (3, 14):
        # Path.exists answers False on a permission error; the mkdir then refuses.
        assert approved["error"].startswith("Could not install the skill: ")
    else:
        assert approved["error"].startswith("Could not read the skill folders: ")
        assert target.error.startswith("Could not read the skill folders: ")


def test_a_corrupt_install_record_does_not_block_an_update(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    installed = _write_installed_skill(
        skills_dir, "paper-review", "Use when reviewing papers.", "# Old\n"
    )
    (skills_dir / ".installed.yaml").write_text(
        "paper-review: " + "[" * 5000 + "]" * 5000 + "\n", encoding="utf-8"
    )
    _submit_update(memory_dir, skills_dir, "paper-review")

    _approve_quietly(memory_dir, "paper-review", skills_dir)

    assert "Updated steps." in (installed / "SKILL.md").read_text(encoding="utf-8")


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, not root"
)
def test_a_cleanup_never_changes_files_behind_a_link(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep\n", encoding="utf-8")
    outside.chmod(0o644)

    def link_then_fail(proposal_dir, destination):
        # Inside a read-only folder the link outlives the first removal.
        (destination / "ro").mkdir()
        (destination / "ro" / "link.txt").symlink_to(outside)
        (destination / "ro").chmod(0o555)
        raise OSError(5, "I/O error")

    monkeypatch.setattr(module, "_copy_proposed_skill", link_then_fail)

    failed = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert failed["approved"] is False
    assert _mode(outside) == 0o644
    assert not (skills_dir / "focused-validation").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_cleanup_never_walks_a_folder_swapped_for_a_link(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep\n", encoding="utf-8")
    (outside / "keep.txt").chmod(0o644)

    def swap_then_fail(proposal_dir, destination):
        destination.rmdir()
        destination.symlink_to(outside, target_is_directory=True)
        raise OSError(5, "I/O error")

    monkeypatch.setattr(module, "_copy_proposed_skill", swap_then_fail)

    failed = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert "could not be removed" in failed["error"]
    assert _mode(outside / "keep.txt") == 0o644


def test_a_manifest_holding_nan_is_unreadable(tmp_path):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    path = autoskill_proposals_dir(memory_dir) / "focused-validation" / "manifest.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace('"skill_name": "focused-validation"', '"skill_name": NaN'),
        encoding="utf-8",
    )

    rejected = reject_skill_proposal(memory_dir, "focused-validation")

    assert list_skill_proposals(memory_dir) == []
    assert rejected["rejected"] is False
    assert "NaN" in path.read_text(encoding="utf-8")
    assert '"status": "pending"' in path.read_text(encoding="utf-8")


def test_gone_counts_only_a_missing_path_as_removed(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills.proposals import _gone

    there = tmp_path / "there"
    there.mkdir()
    real_lstat = os.lstat

    def failing_lstat(path, *args, **kwargs):
        if Path(path) == there:
            raise OSError(5, "I/O error")
        return real_lstat(path, *args, **kwargs)

    assert _gone(tmp_path / "missing") is True
    assert _gone(there) is False
    monkeypatch.setattr(os, "lstat", failing_lstat)
    assert _gone(there) is False


def test_a_cleanup_that_cannot_check_reports_the_leftover(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    destination = skills_dir / "focused-validation"
    _fail_during_install(module, monkeypatch, memory_dir, OSError(28, "No space left"))
    real_lstat, real_stat = os.lstat, os.stat

    def unreadable(real):
        def call(path, *args, **kwargs):
            if Path(path) == destination and not destination_check_ok:
                raise OSError(5, "I/O error")
            return real(path, *args, **kwargs)

        return call

    destination_check_ok = True

    def rmtree_then_break_stat(path, *args, **kwargs):
        nonlocal destination_check_ok
        destination_check_ok = False
        return None

    monkeypatch.setattr(os, "lstat", unreadable(real_lstat))
    monkeypatch.setattr(os, "stat", unreadable(real_stat))
    monkeypatch.setattr(module.shutil, "rmtree", rmtree_then_break_stat)

    failed = approve_skill_proposal(
        memory_dir, "focused-validation", skills_dir=skills_dir
    )

    assert failed["approved"] is False
    assert (
        f"the partly installed folder {destination} could not be removed"
        in (failed["error"])
    )


def test_a_failed_mark_rollback_is_reported(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    real_write = module._write_manifest

    def failing_write(path, payload):
        if payload.get("status") == "approved":
            raise OSError(5, "I/O error")
        return real_write(path, payload)

    def failing_unmark(*_args, **_kwargs):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(module, "_write_manifest", failing_write)
    monkeypatch.setattr(module, "unmark_cluster_processed", failing_unmark)

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        failed = approve_skill_proposal(
            memory_dir, "focused-validation", skills_dir=skills_dir
        )

    assert failed["approved"] is False
    assert "the processed mark could not be removed" in failed["error"]


def _fail_rejected_manifest_write(module, monkeypatch, error):
    real_write = module._write_manifest

    def failing_write(path, payload):
        if payload.get("status") == "rejected":
            raise error
        return real_write(path, payload)

    monkeypatch.setattr(module, "_write_manifest", failing_write)


@pytest.mark.parametrize("step", ["processed_mark", "manifest"])
def test_a_failed_reject_leaves_the_draft_pending(tmp_path, monkeypatch, step):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    full = OSError(28, "No space left on device")
    if step == "processed_mark":
        monkeypatch.setattr(
            module,
            "mark_cluster_processed",
            _fail_on_call(module.mark_cluster_processed, 1, full),
        )
    else:
        _fail_rejected_manifest_write(module, monkeypatch, full)

    failed = reject_skill_proposal(memory_dir, "focused-validation")

    assert failed["rejected"] is False
    assert failed["error"].startswith("Could not reject the proposal: ")
    assert "No space left" in failed["error"]
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"
    assert "cluster-1" not in processed_cluster_hashes(memory_dir)

    monkeypatch.undo()
    assert reject_skill_proposal(memory_dir, "focused-validation")["rejected"]


def test_a_failed_reject_keeps_a_mark_it_did_not_write(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    module.mark_cluster_processed(memory_dir, "cluster-1")
    _fail_rejected_manifest_write(module, monkeypatch, OSError(5, "I/O error"))

    failed = reject_skill_proposal(memory_dir, "focused-validation")

    assert failed["rejected"] is False
    assert "cluster-1" in processed_cluster_hashes(memory_dir)


def test_a_failed_reject_reports_a_mark_it_could_not_remove(tmp_path, monkeypatch):
    from EvoScientist.memory.autoskills import proposals as module

    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _submit_focused_validation(memory_dir, skills_dir)
    _fail_rejected_manifest_write(module, monkeypatch, OSError(5, "I/O error"))

    def failing_unmark(*_args, **_kwargs):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(module, "unmark_cluster_processed", failing_unmark)

    failed = reject_skill_proposal(memory_dir, "focused-validation")

    assert failed["rejected"] is False
    assert "the processed mark could not be removed" in failed["error"]
    assert _manifest(memory_dir, "focused-validation")["status"] == "pending"


def _fake_scoped_client(monkeypatch, *, pages, runs):
    """A stand-in SDK client: busy-thread pages, and each thread's runs."""
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock, MagicMock

    import EvoScientist.memory.autoskills.schedule as schedule

    client = MagicMock()

    async def search(*, offset=0, **_kwargs):
        index = offset // schedule._PAGE_SIZE
        return pages[index] if index < len(pages) else []

    async def list_runs(thread_id, *, status=None, limit=10, offset=0, **_kwargs):
        listed = runs.get(thread_id, [])
        if isinstance(listed, Exception):
            raise listed
        matching = [run for run in listed if status is None or run["status"] == status]
        return matching[offset : offset + limit]

    client.threads.search = AsyncMock(side_effect=search)
    client.runs.list = AsyncMock(side_effect=list_runs)

    @asynccontextmanager
    async def scoped(_url, **_kwargs):
        yield client

    monkeypatch.setattr(schedule, "langgraph_async_client_scoped", scoped)
    monkeypatch.setattr(schedule, "configured_langgraph_dev_url", lambda _c: "http://x")
    return client


def _thread_gone():
    import httpx
    from langgraph_sdk.errors import NotFoundError

    response = httpx.Response(404, request=httpx.Request("GET", "http://x"))
    return NotFoundError("Thread not found", response=response, body=None)


def _manual(run_id, status):
    return {"run_id": run_id, "status": status, "metadata": {"schedule": "manual"}}


@pytest.mark.parametrize(
    ("pages", "runs", "expected"),
    [
        (
            [[{"thread_id": "t-done"}, {"thread_id": "t-busy"}]],
            {
                "t-done": [_manual("r-old", "success")],
                "t-busy": [_manual("r-busy", "running")],
            },
            {"thread_id": "t-busy", "run_id": "r-busy"},
        ),
        (
            [[{"thread_id": "t-queued"}]],
            {"t-queued": [_manual("r-queued", "pending")]},
            {"thread_id": "t-queued", "run_id": "r-queued"},
        ),
        (
            [[{"thread_id": "t-cron"}]],
            {
                "t-cron": [
                    {"run_id": "r-cron", "status": "running", "metadata": {}},
                    {
                        "run_id": "r-cron2",
                        "status": "pending",
                        "metadata": {"schedule": "0 3 * * 0"},
                    },
                ]
            },
            None,
        ),
        (
            [[{"thread_id": "t-gone"}, {"thread_id": "t-busy"}]],
            {"t-gone": _thread_gone(), "t-busy": [_manual("r-busy", "running")]},
            {"thread_id": "t-busy", "run_id": "r-busy"},
        ),
        ([[]], {}, None),
    ],
    ids=["running", "pending", "cron-run-ignored", "thread-gone", "none"],
)
async def test_find_running_autoskill(workspace, monkeypatch, pages, runs, expected):
    import EvoScientist.memory.autoskills.schedule as schedule

    client = _fake_scoped_client(monkeypatch, pages=pages, runs=runs)

    found = await schedule.afind_running_autoskill(
        SimpleNamespace(), workspace_dir=workspace.key
    )

    assert found == expected
    search = client.threads.search.await_args_list[0].kwargs
    assert search["metadata"] == {
        "run_kind": schedule.AUTOSKILL_RUN_KIND,
        "workspace_dir": workspace.key,
    }
    assert search["status"] == "busy"


async def test_find_running_autoskill_reads_every_page_of_runs(workspace, monkeypatch):
    import EvoScientist.memory.autoskills.schedule as schedule

    queued = [
        {"run_id": f"r-{i}", "status": "pending", "metadata": {"schedule": "0 3 * * 0"}}
        for i in range(schedule._PAGE_SIZE)
    ]
    _fake_scoped_client(
        monkeypatch,
        pages=[[{"thread_id": "t-queue"}]],
        runs={"t-queue": [*queued, _manual("r-manual", "pending")]},
    )

    found = await schedule.afind_running_autoskill(
        SimpleNamespace(), workspace_dir=workspace.key
    )

    assert found == {"thread_id": "t-queue", "run_id": "r-manual"}


async def test_find_running_autoskill_sees_a_run_that_starts_while_it_looks(
    workspace, monkeypatch
):
    import EvoScientist.memory.autoskills.schedule as schedule

    run = _manual("r-moving", "pending")
    client = _fake_scoped_client(
        monkeypatch, pages=[[{"thread_id": "t-new"}]], runs={"t-new": [run]}
    )
    real_list = client.runs.list.side_effect

    async def list_then_start(*args, **kwargs):
        listed = await real_list(*args, **kwargs)
        # The queue claims the run right after this read.
        run["status"] = "running"
        return listed

    client.runs.list.side_effect = list_then_start

    found = await schedule.afind_running_autoskill(
        SimpleNamespace(), workspace_dir=workspace.key
    )

    assert found == {"thread_id": "t-new", "run_id": "r-moving"}


async def test_find_running_autoskill_reads_every_page(workspace, monkeypatch):
    import EvoScientist.memory.autoskills.schedule as schedule

    full = [{"thread_id": f"t-{i}"} for i in range(schedule._PAGE_SIZE)]
    client = _fake_scoped_client(
        monkeypatch,
        pages=[full, [{"thread_id": "t-late"}]],
        runs={"t-late": [_manual("r-late", "running")]},
    )

    found = await schedule.afind_running_autoskill(
        SimpleNamespace(), workspace_dir=workspace.key
    )

    assert found == {"thread_id": "t-late", "run_id": "r-late"}
    offsets = [call.kwargs["offset"] for call in client.threads.search.await_args_list]
    assert offsets == [0, schedule._PAGE_SIZE]


async def test_run_helpers_resolve_the_project_off_the_event_loop(
    workspace, monkeypatch
):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    import EvoScientist.memory.autoskills.schedule as schedule

    _fake_scoped_client(monkeypatch, pages=[[]], runs={})
    start_client = MagicMock()
    start_client.threads.create = AsyncMock(return_value={"thread_id": "t"})
    start_client.runs.create = AsyncMock(return_value={"run_id": "r"})
    monkeypatch.setattr(
        schedule, "get_langgraph_async_client", lambda **_k: start_client
    )
    on_loop = []
    real = schedule.Workspace

    def recording(*args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(schedule, "Workspace", recording)
    config = SimpleNamespace(
        memory_skill_synthesis_mode=SimpleNamespace(value="propose"),
        memory_skill_synthesis_cadence=SimpleNamespace(value="daily"),
        memory_skill_synthesis_time="03:00",
    )

    await schedule.afind_running_autoskill(config, workspace_dir=workspace.key)
    await schedule.arun_autoskill_now(config, workspace_dir=workspace.key)

    assert on_loop
    assert not any(on_loop)
    start_client.__aexit__.assert_awaited_once()


def test_update_skill_proposal_replaces_workspace_skill(tmp_path, monkeypatch):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    _write_installed_skill(
        skills_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nOld workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks and caveats.",
        "# Focused validation\n\nUpdated workflow with caveats.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-update",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="New observations refine the existing validation skill.",
        operation="update",
        target_skill_name="focused-validation",
        skills_dir=skills_dir,
    )
    pending = list_skill_proposals(memory_dir, status="pending")
    approved = approve_skill_proposal(
        memory_dir, proposal["proposal_id"], skills_dir=skills_dir
    )

    skill_md = skills_dir / "focused-validation" / "SKILL.md"
    saved = skill_md.read_text(encoding="utf-8")
    assert proposal["submitted"] is True
    assert proposal["operation"] == "update"
    assert pending[0].operation == "update"
    assert pending[0].target_skill_name == "focused-validation"
    assert approved["approved"] is True
    assert approved["operation"] == "update"
    assert "Updated workflow with caveats." in saved
    assert "Old workflow." not in saved
    assert list_skill_proposals(memory_dir)[0].status == "approved"


def test_update_skill_proposal_preserves_existing_workspace_files(
    tmp_path,
    monkeypatch,
):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    skill_dir = _write_installed_skill(
        skills_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nOld workflow.",
    )
    script_path = skill_dir / "scripts" / "run.sh"
    script_path.parent.mkdir(parents=True)
    script_path.write_text("#!/bin/sh\necho validate\n", encoding="utf-8")
    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks and caveats.",
        "# Focused validation\n\nUpdated workflow with caveats.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-update",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="New observations refine the existing validation skill.",
        operation="update",
        target_skill_name="focused-validation",
        skills_dir=skills_dir,
    )
    approved = approve_skill_proposal(
        memory_dir, proposal["proposal_id"], skills_dir=skills_dir
    )

    assert approved["approved"] is True
    assert "Updated workflow with caveats." in (skill_dir / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert script_path.read_text(encoding="utf-8") == "#!/bin/sh\necho validate\n"


def test_update_can_reopen_completed_autoskill_proposal(tmp_path, monkeypatch):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    _write_skill_folder(
        memory_dir,
        "reopen-update",
        "Use when testing completed autoskill proposals.",
        "# Reopen update\n\nInitial workflow.",
    )
    first = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="reopen-update",
        cluster_hash="cluster-initial",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Initial proposal.",
        skills_dir=skills_dir,
    )
    approved = approve_skill_proposal(
        memory_dir, first["proposal_id"], skills_dir=skills_dir
    )
    _write_skill_folder(
        memory_dir,
        "reopen-update",
        "Use when testing completed autoskill proposal updates.",
        "# Reopen update\n\nUpdated workflow.",
    )

    reopened = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="reopen-update",
        cluster_hash="cluster-update",
        source_observation_ids=["O-4", "O-5", "O-6"],
        rationale="Later observations refine the existing skill.",
        operation="update",
        target_skill_name="reopen-update",
        skills_dir=skills_dir,
    )
    proposal = list_skill_proposals(memory_dir, status="pending")[0]

    assert approved["approved"] is True
    assert reopened["submitted"] is True
    assert reopened["created"] is False
    assert proposal.operation == "update"
    assert proposal.cluster_hash == "cluster-update"


def test_update_cannot_reopen_rejected_autoskill_proposal(tmp_path, monkeypatch):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    _write_skill_folder(
        memory_dir,
        "reject-update",
        "Use when testing rejected autoskill proposal updates.",
        "# Reject update\n\nInitial workflow.",
    )
    first = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="reject-update",
        cluster_hash="cluster-initial",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Initial proposal.",
        skills_dir=skills_dir,
    )
    rejected = reject_skill_proposal(memory_dir, first["proposal_id"])
    _write_installed_skill(
        skills_dir,
        "reject-update",
        "Use when testing rejected autoskill proposal updates.",
        "# Reject update\n\nInstalled workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "reject-update",
        "Use when testing rejected autoskill proposal updates.",
        "# Reject update\n\nUpdated workflow.",
    )

    reopened = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="reject-update",
        cluster_hash="cluster-update",
        source_observation_ids=["O-4", "O-5", "O-6"],
        rationale="Later observations refine the existing skill.",
        operation="update",
        target_skill_name="reject-update",
        skills_dir=skills_dir,
    )

    assert rejected["rejected"] is True
    assert reopened["submitted"] is False
    assert reopened["status"] == "rejected"
    assert list_skill_proposals(memory_dir)[0].status == "rejected"


def test_update_replaces_workspace_skill_matched_by_frontmatter(
    tmp_path,
    monkeypatch,
):
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    installed_dir = _write_installed_skill_in_dir(
        skills_dir,
        "legacy-directory",
        skill_name="frontmatter-match",
        description="Use when testing frontmatter skill matching.",
        body="# Frontmatter match\n\nOld workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "frontmatter-match",
        "Use when testing frontmatter skill update matching.",
        "# Frontmatter match\n\nUpdated workflow.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="frontmatter-match",
        cluster_hash="cluster-frontmatter",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Later observations refine the existing skill.",
        operation="update",
        target_skill_name="frontmatter-match",
        skills_dir=skills_dir,
    )
    approved = approve_skill_proposal(
        memory_dir, proposal["proposal_id"], skills_dir=skills_dir
    )

    assert approved["approved"] is True
    assert approved["path"] == str(installed_dir)
    assert "Updated workflow." in (installed_dir / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert not (skills_dir / "frontmatter-match").exists()


def test_update_skill_proposal_requires_existing_skill(tmp_path, monkeypatch):
    memory_dir = tmp_path / "memories"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    _write_skill_folder(
        memory_dir,
        "missing-target",
        "Use when testing missing autoskill update targets.",
        "# Missing target\n",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="missing-target",
        cluster_hash="cluster-missing",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="This should not submit without an installed target.",
        operation="update",
        target_skill_name="missing-target",
        skills_dir=tmp_path / "skills",
    )

    assert proposal["submitted"] is False
    assert "No installed workspace/global skill" in proposal["error"]
    assert pending_skill_proposal_count(memory_dir) == 0


def test_update_global_skill_writes_back_to_global_scope(tmp_path, monkeypatch):
    """An update to a globally installed skill updates the global skill.

    The old behaviour installed a workspace copy that shadowed the global
    skill without being visible from other workspaces (#330).
    """
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill(
        global_skills,
        "global-validation",
        "Use when validating code changes from a global skill.",
        "# Global validation\n\nGlobal workflow.",
    )
    (global_skills / ".installed.yaml").write_text(
        "global-validation:\n  source: owner/repo@global-validation\n  commit: abc123\n",
        encoding="utf-8",
    )
    global_script = global_skills / "global-validation" / "scripts" / "run.sh"
    global_script.parent.mkdir(parents=True)
    global_script.write_text("#!/bin/sh\necho global\n", encoding="utf-8")
    _write_skill_folder(
        memory_dir,
        "global-validation",
        "Use when validating code changes from an updated global skill.",
        "# Global validation\n\nGlobal skill update.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="global-validation",
        cluster_hash="cluster-global-update",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Observations refine a global skill for this workspace.",
        operation="update",
        target_skill_name="global-validation",
        skills_dir=workspace_skills,
    )
    assert proposal["submitted"] is True
    # The tier is decided once, when the proposal is submitted.
    assert proposal["scope"] == "global"
    pending = list_skill_proposals(memory_dir, status="pending")
    assert pending[0].upstream_source == "owner/repo@global-validation"
    assert pending[0].upstream_commit == "abc123"
    approved = approve_skill_proposal(
        memory_dir, proposal["proposal_id"], skills_dir=workspace_skills
    )

    assert approved["approved"] is True
    assert approved["operation"] == "update"
    assert approved["scope"] == "global"
    assert approved["upstream_source"] == "owner/repo@global-validation"
    stored = next(
        p
        for p in list_skill_proposals(memory_dir)
        if p.skill_name == "global-validation"
    )
    assert stored.effective_scope == "global"
    # The global skill is updated in place, not shadowed by a copy.
    assert "Global skill update." in (
        global_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")
    # Files the proposal does not mention stay put.
    assert (global_skills / "global-validation" / "scripts" / "run.sh").read_text(
        encoding="utf-8"
    ) == "#!/bin/sh\necho global\n"
    # No workspace copy is left behind.
    assert not (workspace_skills / "global-validation").exists()


def test_update_global_skill_does_not_overwrite_nonmatching_local_dir(
    tmp_path,
    monkeypatch,
):
    """A global update must not clobber a local skill of the same folder name."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill_in_dir(
        workspace_skills,
        "global-validation",
        skill_name="different-local-skill",
        description="Use when testing nonmatching local skill collisions.",
        body="# Different local skill\n\nKeep this local content.",
    )
    _write_installed_skill(
        global_skills,
        "global-validation",
        "Use when validating code changes from a global skill.",
        "# Global validation\n\nGlobal workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "global-validation",
        "Use when validating code changes from an updated global skill.",
        "# Global validation\n\nWorkspace shadow update.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="global-validation",
        cluster_hash="cluster-global-update",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Observations refine a global skill for this workspace.",
        operation="update",
        target_skill_name="global-validation",
        skills_dir=workspace_skills,
    )
    assert proposal["submitted"] is False
    assert "No installed workspace/global skill" in proposal["error"]
    # The workspace directory hides the same virtual path, so the runtime does
    # not load the global target in this workspace.
    assert "Keep this local content." in (
        workspace_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "Global workflow." in (
        global_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")


def test_global_approval_reports_workspace_shadow(tmp_path, monkeypatch):
    """Global approval proceeds but reports a workspace copy still in use."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill(
        global_skills,
        "global-validation",
        "Use when validating code changes from a global skill.",
        "# Global validation\n\nGlobal workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "global-validation",
        "Use when validating code changes from an updated global skill.",
        "# Global validation\n\nUpdated global workflow.",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="global-validation",
        cluster_hash="cluster-shadow-after-submit",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The global update should be audited when a shadow appears.",
        operation="update",
        target_skill_name="global-validation",
        skills_dir=workspace_skills,
    )
    _write_installed_skill_in_dir(
        workspace_skills,
        "global-validation",
        skill_name="workspace-only",
        description="A workspace shadow with a different knowledge name.",
        body="# Workspace shadow\n\nStill active here.",
    )

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        scope="global",
    )

    assert result["approved"] is True
    assert result["scope"] == "global"
    assert result["workspace_shadow"] == str(workspace_skills / "global-validation")
    assert "Updated global workflow." in (
        global_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")


def test_workspace_approval_forks_global_skill(tmp_path, monkeypatch):
    """A workspace approval creates a local shadow of a global skill."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    global_skill = _write_installed_skill(
        global_skills,
        "global-validation",
        "Use when validating code changes from a global skill.",
        "# Global validation\n\nGlobal workflow.",
    )
    bundled = global_skill / "scripts" / "check.py"
    bundled.parent.mkdir()
    bundled.write_text("print('check')\n", encoding="utf-8")
    (global_skills / ".installed.yaml").write_text(
        "global-validation:\n  source: owner/repo@global-validation\n",
        encoding="utf-8",
    )
    _write_skill_folder(
        memory_dir,
        "global-validation",
        "Use when validating code changes from a workspace update.",
        "# Global validation\n\nWorkspace workflow.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="global-validation",
        cluster_hash="cluster-workspace-fork",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="This update is intentionally workspace-specific.",
        operation="update",
        target_skill_name="global-validation",
        skills_dir=workspace_skills,
    )
    approved = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        scope="workspace",
    )

    assert proposal["submitted"] is True
    assert proposal["scope"] == "global"
    assert approved["approved"] is True
    assert approved["scope"] == "workspace"
    assert approved["upstream_source"] is None
    assert "Workspace workflow." in (
        workspace_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "Global workflow." in (global_skill / "SKILL.md").read_text(encoding="utf-8")
    assert (workspace_skills / "global-validation" / "scripts" / "check.py").is_file()


def test_create_approval_can_target_global_scope(tmp_path, monkeypatch):
    """A global approval may install a new skill into the global tier."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_skill_folder(
        memory_dir,
        "global-validation",
        "Use when validating code changes with staged checks.",
        "# Global validation\n\nShared workflow.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="global-validation",
        cluster_hash="cluster-global-create",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="This skill belongs in every workspace.",
        skills_dir=workspace_skills,
    )
    approved = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        scope="global",
    )

    assert proposal["submitted"] is True
    assert proposal["scope"] == "workspace"
    assert approved["approved"] is True
    assert approved["scope"] == "global"
    assert (global_skills / "global-validation" / "SKILL.md").exists()
    assert not (workspace_skills / "global-validation").exists()


def test_create_proposal_defaults_to_workspace_scope(tmp_path, monkeypatch):
    """A create proposal without a scope stays in the workspace."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nRun narrow checks before broad ones.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-default-scope",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="This skill belongs to one workspace.",
        skills_dir=workspace_skills,
    )

    assert proposal["submitted"] is True
    assert proposal["scope"] == "workspace"


def test_create_approval_rejects_frontmatter_name_collision(tmp_path, monkeypatch):
    """A differently named directory must not hide a newly created skill."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill_in_dir(
        workspace_skills,
        "z-existing",
        skill_name="frontmatter-collision",
        description="Already installed under another directory name.",
        body="# Existing skill\n",
    )
    _write_installed_skill_in_dir(
        global_skills,
        "a-global-existing",
        skill_name="another-collision",
        description="A skill in the other tier.",
        body="# Other tier\n",
    )
    _write_skill_folder(
        memory_dir,
        "frontmatter-collision",
        "Use when testing create collisions.",
        "# Proposed skill\n",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="frontmatter-collision",
        cluster_hash="cluster-create-collision",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The create path must reject duplicate runtime names.",
        skills_dir=workspace_skills,
    )
    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert proposal["submitted"] is True
    assert result["approved"] is False
    assert "already exists" in result["error"]
    assert not (workspace_skills / "frontmatter-collision").exists()

    _write_skill_folder(
        memory_dir,
        "another-collision",
        "Use when testing cross-tier create collisions.",
        "# Proposed other-tier skill\n",
    )
    second = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="another-collision",
        cluster_hash="cluster-create-cross-tier-collision",
        source_observation_ids=["O-4", "O-5", "O-6"],
        rationale="A create must reject a collision in the other tier.",
        skills_dir=workspace_skills,
    )
    second_result = approve_skill_proposal(
        memory_dir,
        second["proposal_id"],
        skills_dir=workspace_skills,
    )
    assert second_result["approved"] is False
    assert "already exists" in second_result["error"]


def test_global_create_rejects_workspace_collision_masked_by_folder_name(
    tmp_path,
    monkeypatch,
):
    """Create checks each tier independently of runtime masking order."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill_in_dir(
        workspace_skills,
        "foo",
        skill_name="bar",
        description="A workspace skill hidden by combined-tier lookup.",
        body="# Workspace bar\n\nKeep workspace.",
    )
    _write_installed_skill(
        global_skills,
        "foo",
        "A different global skill in the same virtual folder.",
        "# Global foo\n\nKeep global.",
    )
    _write_skill_folder(
        memory_dir,
        "bar",
        "Use when testing cross-tier create collisions.",
        "# Proposed bar\n",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="bar",
        cluster_hash="cluster-global-create-masked-collision",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="A collision in either tier must reject a create.",
        skills_dir=workspace_skills,
    )
    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        scope="global",
    )

    assert result["approved"] is False
    assert "already exists" in result["error"]
    assert not (global_skills / "bar").exists()
    assert "Keep workspace." in (workspace_skills / "foo" / "SKILL.md").read_text(
        encoding="utf-8"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_create_approval_rejects_broken_destination_symlink(tmp_path, monkeypatch):
    """A broken link is a collision, not a path to create through."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    workspace_skills.mkdir()
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    destination = workspace_skills / "broken-create"
    destination.symlink_to(tmp_path / "missing", target_is_directory=True)
    _write_skill_folder(
        memory_dir,
        "broken-create",
        "Use when testing broken install destinations.",
        "# Broken create\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="broken-create",
        cluster_hash="cluster-broken-create",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="A broken link must not cause an install failure.",
        skills_dir=workspace_skills,
    )

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert result["approved"] is False
    assert "already exists" in result["error"]
    assert destination.is_symlink()


def test_approval_rejects_unknown_scope(tmp_path):
    """An unknown approval scope is rejected and leaves the proposal pending."""
    memory_dir = tmp_path / "memories"
    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nRun narrow checks before broad ones.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-bad-scope",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="This approval names a scope that does not exist.",
        skills_dir=tmp_path / "skills",
    )
    approved = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=tmp_path / "skills",
        scope="everywhere",
    )

    assert proposal["submitted"] is True
    assert approved["approved"] is False
    assert "scope must be" in approved["error"]
    assert pending_skill_proposal_count(memory_dir) == 1


def test_update_approval_rejects_scope_without_a_target(tmp_path, monkeypatch):
    """A global approval of a workspace-only skill is an error."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill(
        workspace_skills,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nOld workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks and caveats.",
        "# Focused validation\n\nUpdated workflow with caveats.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-wrong-tier",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="This proposal names a tier that does not hold the target.",
        operation="update",
        target_skill_name="focused-validation",
        skills_dir=workspace_skills,
    )
    approved = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        scope="global",
    )

    assert proposal["submitted"] is True
    assert approved["approved"] is False
    assert "No installed global skill" in approved["error"]


def test_update_shadowed_by_local_skill_leaves_global_untouched(tmp_path, monkeypatch):
    """A local skill that shadows a global one must not modify the global copy.

    The workspace tier shadows the global tier, so the update targets the
    local skill. The global copy stays exactly as it was.
    """
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    global_skill = _write_installed_skill(
        global_skills,
        "shared-validation",
        "Use when validating code changes from a global skill.",
        "# Shared validation\n\nGlobal workflow.",
    )
    original_global = (global_skill / "SKILL.md").read_bytes()
    _write_installed_skill(
        workspace_skills,
        "shared-validation",
        "Use when validating code changes from a local skill.",
        "# Shared validation\n\nLocal workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "shared-validation",
        "Use when validating code changes from an updated skill.",
        "# Shared validation\n\nUpdated workflow.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-validation",
        cluster_hash="cluster-shadowed-update",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Observations refine the skill this workspace uses.",
        operation="update",
        target_skill_name="shared-validation",
        skills_dir=workspace_skills,
    )
    approved = approve_skill_proposal(
        memory_dir, proposal["proposal_id"], skills_dir=workspace_skills
    )

    assert proposal["submitted"] is True
    # The local copy shadows the global one, so it is the target.
    assert proposal["scope"] == "workspace"
    assert approved["approved"] is True
    assert "Updated workflow." in (
        workspace_skills / "shared-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")
    # The global copy is untouched, byte for byte.
    assert (global_skill / "SKILL.md").read_bytes() == original_global


@pytest.mark.parametrize("scope", [None, "workspace"])
def test_legacy_proposal_without_scope_keeps_workspace_behaviour(
    tmp_path,
    monkeypatch,
    scope,
):
    """A proposal recorded before scopes existed must not write to global.

    It keeps the old workspace behaviour, and only an explicit scope
    confirms installing into the global tier.
    """
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill(
        global_skills,
        "global-validation",
        "Use when validating code changes from a global skill.",
        "# Global validation\n\nGlobal workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "global-validation",
        "Use when validating code changes from an updated global skill.",
        "# Global validation\n\nUpdated workflow.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="global-validation",
        cluster_hash="cluster-legacy",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Observations refine a global skill.",
        operation="update",
        target_skill_name="global-validation",
        skills_dir=workspace_skills,
    )
    # Drop the recorded scope to stand in for a proposal written before
    # scopes existed.
    manifest_path = (
        autoskill_proposals_dir(memory_dir) / "global-validation" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["scope"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    approved = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        scope=scope,
    )

    assert approved["approved"] is True
    assert "Updated workflow." in (
        workspace_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")
    # The global skill is left alone.
    assert "Global workflow." in (
        global_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")


def test_legacy_proposal_needs_explicit_scope_for_global(tmp_path, monkeypatch):
    """Confirming the global scope is what lets a legacy proposal write there."""
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    _write_installed_skill(
        global_skills,
        "global-validation",
        "Use when validating code changes from a global skill.",
        "# Global validation\n\nGlobal workflow.",
    )
    _write_skill_folder(
        memory_dir,
        "global-validation",
        "Use when validating code changes from an updated global skill.",
        "# Global validation\n\nUpdated workflow.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="global-validation",
        cluster_hash="cluster-legacy-global",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Observations refine a global skill.",
        operation="update",
        target_skill_name="global-validation",
        skills_dir=workspace_skills,
    )
    manifest_path = (
        autoskill_proposals_dir(memory_dir) / "global-validation" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["scope"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    approved = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        scope="global",
    )

    assert approved["approved"] is True
    assert "Updated workflow." in (
        global_skills / "global-validation" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert not (workspace_skills / "global-validation").exists()


def _command_context(root, skills_dir):
    messages = []
    rendered = []
    ctx = SimpleNamespace(
        workspace=SimpleNamespace(root=root, skills_dir=skills_dir),
        ui=SimpleNamespace(
            append_system=lambda *args, **kwargs: messages.append(str(args[0])),
            mount_renderable=lambda item, **kwargs: rendered.append(item),
        ),
    )
    return ctx, messages, rendered


def _command_output(rendered):
    from io import StringIO

    from rich.console import Console

    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=240, color_system=None)
    for item in rendered:
        console.print(item)
    return buffer.getvalue()


def test_autoskills_list_renders_metadata_without_draft_bodies(tmp_path, monkeypatch):
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    _submit_create(memory_dir, skills_dir, "metadata-only")
    folder = autoskill_proposals_dir(memory_dir) / "metadata-only"
    (folder / "notes.txt").write_text(
        "body that list must not render\n", encoding="utf-8"
    )
    ctx, _messages, rendered = _command_context(tmp_path, skills_dir)

    asyncio.run(AutoSkillsCommand().execute(ctx, ["list"]))

    output = _command_output(rendered)
    assert "metadata-only" in output
    assert "Use when testing the metadata-only draft." in output
    assert "Steps." not in output
    assert "body that list must not render" not in output


def test_autoskills_review_renders_only_the_named_draft(tmp_path, monkeypatch):
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    for name in ("chosen-draft", "other-draft"):
        _submit_create(memory_dir, skills_dir, name)
        folder = autoskill_proposals_dir(memory_dir) / name
        (folder / "notes.txt").write_text(f"notes for {name}\n", encoding="utf-8")
    ctx, _messages, rendered = _command_context(tmp_path, skills_dir)
    command = AutoSkillsCommand()

    asyncio.run(command.execute(ctx, ["review", "chosen-draft"]))

    output = _command_output(rendered)
    assert "Draft chosen-draft" in output
    assert "notes for chosen-draft" in output
    assert "# chosen-draft" in output
    assert "other-draft" not in output
    assert "notes for other-draft" not in output

    with patch("EvoScientist.memory.autoskills.proposals._notify_approved_skill"):
        asyncio.run(command.execute(ctx, ["approve", "chosen-draft"]))
    assert (skills_dir / "chosen-draft" / "SKILL.md").is_file()
    assert not (skills_dir / "other-draft").exists()


def test_autoskills_review_without_an_id_lists_the_pending_drafts(
    tmp_path, monkeypatch
):
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    _submit_create(memory_dir, skills_dir, "pending-draft")
    _submit_create(memory_dir, skills_dir, "decided-draft")
    _approve_quietly(memory_dir, "decided-draft", skills_dir)
    ctx, _messages, rendered = _command_context(tmp_path, skills_dir)

    asyncio.run(AutoSkillsCommand().execute(ctx, ["review"]))

    output = _command_output(rendered)
    assert "pending-draft" in output
    assert "decided-draft" not in output
    assert "Steps." not in output


def test_autoskills_approve_refuses_a_draft_edited_since_its_review(
    tmp_path, monkeypatch
):
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    _submit_create(memory_dir, skills_dir, "edited-draft")
    ctx, messages, _rendered = _command_context(tmp_path, skills_dir)
    command = AutoSkillsCommand()
    asyncio.run(command.execute(ctx, ["review", "edited-draft"]))
    skill = autoskill_proposals_dir(memory_dir) / "edited-draft" / "SKILL.md"
    skill.write_text(
        skill.read_text(encoding="utf-8") + "Edited after the review.\n",
        encoding="utf-8",
    )

    asyncio.run(command.execute(ctx, ["approve", "edited-draft"]))

    assert not (skills_dir / "edited-draft").exists()
    assert "Approval failed: Proposal changed since it was shown" in messages
    assert any("/autoskills review edited-draft" in m for m in messages)


def test_autoskills_reject_refuses_a_draft_resubmitted_since_the_list(
    tmp_path, monkeypatch
):
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    _submit_create(memory_dir, skills_dir, "resubmitted-draft")
    ctx, messages, _rendered = _command_context(tmp_path, skills_dir)
    command = AutoSkillsCommand()
    asyncio.run(command.execute(ctx, ["list"]))
    _submit_create(memory_dir, skills_dir, "resubmitted-draft")

    asyncio.run(command.execute(ctx, ["reject", "resubmitted-draft"]))

    assert _manifest(memory_dir, "resubmitted-draft")["status"] == "pending"
    assert "Reject failed: Proposal changed since it was read" in messages
    assert any("/autoskills review resubmitted-draft" in m for m in messages)


def test_autoskills_review_prefers_a_decided_exact_id_to_a_pending_prefix(
    tmp_path, monkeypatch
):
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    _submit_create(memory_dir, skills_dir, "paper-review")
    _approve_quietly(memory_dir, "paper-review", skills_dir)
    _submit_create(memory_dir, skills_dir, "paper-review-v2")
    ctx, messages, rendered = _command_context(tmp_path, skills_dir)
    command = AutoSkillsCommand()

    asyncio.run(command.execute(ctx, ["review", "paper-review"]))
    asyncio.run(command.execute(ctx, ["approve", "paper-review"]))

    assert not rendered, _command_output(rendered)
    assert any("Draft paper-review is not pending (approved)" in m for m in messages)
    assert any("Only pending proposals can be approved" in m for m in messages)
    assert _manifest(memory_dir, "paper-review-v2")["status"] == "pending"

    asyncio.run(command.execute(ctx, ["review", "paper-review-v"]))
    assert "Draft paper-review-v2" in _command_output(rendered)


def test_autoskills_refuses_a_copied_file_that_resolves_outside_the_draft(
    tmp_path, monkeypatch
):
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand
    from EvoScientist.memory.autoskills import proposals

    memory_dir, skills_dir = tmp_path / "memories", tmp_path / "skills"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    monkeypatch.setattr(proposals, "_notify_approved_skill", lambda: None)
    name = "paper-review"
    _submit_create(memory_dir, skills_dir, name)
    draft = autoskill_proposals_dir(memory_dir) / name
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "note.txt"
    target.write_text("outside-only fixture text", encoding="utf-8")

    is_windows = sys.platform == "win32"
    link = draft / ("docs" if is_windows else "note.txt")
    relative = "docs/note.txt" if is_windows else "note.txt"

    def attach():
        if sys.platform == "win32":
            import _winapi

            # A junction exercises containment without Windows symlink privileges.
            _winapi.CreateJunction(str(outside), str(link))
        else:
            link.symlink_to(target)

    attach()
    ctx, messages, rendered = _command_context(tmp_path, skills_dir)

    asyncio.run(AutoSkillsCommand().execute(ctx, ["review", name]))
    if is_windows:
        link.rmdir()
    else:
        link.unlink()

    # Validation sees a clean draft; the copy must still enforce containment.
    snapshot = proposals._snapshot_proposal

    def snapshot_with_link(memory_dir, proposal_dir):
        attach()
        return snapshot(memory_dir, proposal_dir)

    monkeypatch.setattr(proposals, "_snapshot_proposal", snapshot_with_link)
    result = approve_skill_proposal(memory_dir, name, skills_dir=skills_dir)

    assert (bool(rendered), result["approved"]) == (False, False), (
        _command_output(rendered),
        result,
    )
    assert any("Could not read proposal" in m and relative in m for m in messages)
    assert f"links outside its folder: {relative}" in result["error"]
    assert not (skills_dir / name).exists()
    assert _manifest(memory_dir, name)["status"] == "pending"


def test_approve_command_rejects_an_unknown_scope(tmp_path, monkeypatch):
    """A scope word that is not a tier is an error, not a missing word.

    Falling back to the scope the proposal recorded would install the skill
    somewhere the user did not ask for.
    """
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    skills_dir = tmp_path / "skills"
    _write_skill_folder(
        memory_dir,
        "typo-scope",
        "Use when testing the scope argument.",
        "# Revised skill\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="typo-scope",
        cluster_hash="cluster-typo-scope",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The scope argument must be checked.",
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    assert proposal["submitted"] is True

    messages: list[str] = []
    ctx = SimpleNamespace(
        workspace=SimpleNamespace(root=tmp_path, skills_dir=skills_dir),
        ui=SimpleNamespace(
            append_system=lambda *args, **kwargs: messages.append(str(args[0])),
            mount_renderable=lambda *args, **kwargs: None,
        ),
    )
    asyncio.run(
        AutoSkillsCommand().execute(
            ctx,
            ["approve", proposal["proposal_id"], "workspce"],
        )
    )
    assert any("scope" in message for message in messages), messages
    # Nothing was installed, and the proposal is still pending.
    assert not (global_skills / "typo-scope").exists()
    assert not (skills_dir / "typo-scope").exists()
    stored = next(
        p for p in list_skill_proposals(memory_dir) if p.skill_name == "typo-scope"
    )
    assert stored.status == "pending"


def test_approval_records_the_scope_it_installed_into(tmp_path, monkeypatch):
    """An approval that overrides the scope records where the skill went."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _write_skill_folder(
        memory_dir,
        "override-scope",
        "Use when testing the scope override.",
        "# Revised skill\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="override-scope",
        cluster_hash="cluster-override-scope",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The scope override must be recorded.",
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    assert proposal["submitted"] is True

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
        scope="global",
    )
    assert result["approved"] is True
    assert result["scope"] == "global"
    stored = next(
        p for p in list_skill_proposals(memory_dir) if p.skill_name == "override-scope"
    )
    assert stored.submitted_scope == "workspace"
    assert stored.effective_scope == "global"
    assert Path(stored.approved_skill_path).parent == global_skills


def test_approve_command_tier_argument_overrides_recorded_tier(tmp_path, monkeypatch):
    """The slash command installs into its explicit tier, not the recorded one."""
    from EvoScientist.commands.implementation.autoskills import AutoSkillsCommand

    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    monkeypatch.setattr(paths, "MEMORIES_DIR", memory_dir)
    skills_dir = tmp_path / "skills"
    _write_skill_folder(
        memory_dir,
        "command-global",
        "Use when testing global approval from the command.",
        "# Command global\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="command-global",
        cluster_hash="cluster-command-global",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The command should accept a valid scope.",
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    messages: list[str] = []
    ctx = SimpleNamespace(
        workspace=SimpleNamespace(root=tmp_path, skills_dir=skills_dir),
        ui=SimpleNamespace(
            append_system=lambda *args, **kwargs: messages.append(str(args[0])),
            mount_renderable=lambda *args, **kwargs: None,
        ),
    )

    asyncio.run(
        AutoSkillsCommand().execute(
            ctx,
            ["approve", proposal["proposal_id"], "global"],
        )
    )

    assert any("Approved autoskill" in message for message in messages), messages
    assert (global_skills / "command-global" / "SKILL.md").exists()


def test_update_targets_the_tier_the_loader_resolves(tmp_path, monkeypatch):
    """A skill the loader accepts is updated in the tier the loader uses.

    The loader accepts a ``---`` fence with trailing whitespace. A proposal
    lookup that does not would pick the global copy and overwrite it while
    the workspace copy stays in charge.
    """
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    local = _write_installed_skill(
        skills_dir,
        "loader-mismatch",
        "Use when testing the workspace skill.",
        "# Workspace skill\n",
    )
    skill_file = local / "SKILL.md"
    skill_file.write_text(
        skill_file.read_text(encoding="utf-8").replace("---\n", "--- \n", 1),
        encoding="utf-8",
    )
    global_file = (
        _write_installed_skill(
            global_skills,
            "loader-mismatch",
            "Use when testing the global skill.",
            "# Global skill\n",
        )
        / "SKILL.md"
    )
    original_global = global_file.read_bytes()
    _write_skill_folder(
        memory_dir,
        "loader-mismatch",
        "Use when testing the workspace skill.",
        "# Revised skill\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="loader-mismatch",
        cluster_hash="cluster-loader-mismatch",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The update must target the loaded copy.",
        operation="update",
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    assert proposal["submitted"] is True
    assert proposal["scope"] == "workspace"

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    assert result["approved"] is True
    assert global_file.read_bytes() == original_global
    assert "Revised skill" in skill_file.read_text(encoding="utf-8")


def test_update_targets_the_knowledge_skill_behind_an_expert_alias(
    tmp_path,
    monkeypatch,
):
    """A skill that also ships an EXPERT.md is still a knowledge skill.

    The runtime pins a knowledge skill by the name in its SKILL.md
    frontmatter; an expert that ships an EXPERT.md is registered as an actor
    under its directory name. The two identities are not interchangeable: the
    update has to touch the copy the middleware loads, and leave the global
    copy of the same name alone.
    """
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "skills"
    aliased = _write_installed_skill(
        workspace_skills,
        "z-expert-audit",
        "Use when auditing changes.",
        "# Audit\n",
    )
    skill_file = aliased / "SKILL.md"
    skill_file.write_text(
        skill_file.read_text(encoding="utf-8").replace(
            "name: z-expert-audit",
            "name: shared-audit",
        ),
        encoding="utf-8",
    )
    # The expert declaration makes the runtime register this directory as an
    # actor under its directory name.
    (aliased / "EXPERT.md").write_text("# Auditor\n", encoding="utf-8")
    global_file = (
        _write_installed_skill(
            global_skills,
            "shared-audit",
            "Use when auditing changes.",
            "# Global audit\n",
        )
        / "SKILL.md"
    )
    original_global = global_file.read_bytes()
    _write_skill_folder(
        memory_dir,
        "shared-audit",
        "Use when auditing changes.",
        "# Revised audit\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-audit",
        cluster_hash="cluster-expert-alias",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The update must reach the copy the runtime loads.",
        operation="update",
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )
    assert proposal["submitted"] is True
    # The workspace copy is the one the runtime loads, so it is the target.
    assert proposal["scope"] == "workspace"

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )
    assert result["approved"] is True
    assert global_file.read_bytes() == original_global
    assert "Revised audit" in skill_file.read_text(encoding="utf-8")


def test_update_uses_the_runtime_winner_for_duplicate_skill_names(
    tmp_path,
    monkeypatch,
):
    """Approval follows the later duplicate name selected by the loader."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "skills"
    first = _write_installed_skill_in_dir(
        workspace_skills,
        "a-audit",
        skill_name="shared-audit",
        description="Use when auditing changes.",
        body="# First audit\n\nKeep first.",
    )
    winner = _write_installed_skill_in_dir(
        workspace_skills,
        "z-audit",
        skill_name="shared-audit",
        description="Use when auditing changes.",
        body="# Later audit\n\nKeep later.",
    )
    _write_skill_folder(
        memory_dir,
        "shared-audit",
        "Use when auditing changes.",
        "# Revised audit\n",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-audit",
        cluster_hash="cluster-duplicate-name",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The update must target the copy the runtime loads.",
        operation="update",
        target_skill_name="shared-audit",
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )
    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )

    assert result["approved"] is True
    assert Path(result["path"]) == winner
    assert "Revised audit" in (winner / "SKILL.md").read_text(encoding="utf-8")
    assert "Keep first." in (first / "SKILL.md").read_text(encoding="utf-8")


def test_update_uses_virtual_path_order_for_duplicate_skill_names(
    tmp_path,
    monkeypatch,
):
    """The resolver follows slash-delimited virtual path ordering."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "skills"
    folders = {
        "a": "First.",
        "a-b": "Middle.",
        "a.x": "Last by bare-name order.",
    }
    created = {
        name: _write_installed_skill_in_dir(
            workspace_skills,
            name,
            skill_name="virtual-duplicate",
            description="Use when testing virtual path ordering.",
            body=f"# {name}\n\n{body}",
        )
        for name, body in folders.items()
    }
    _write_skill_folder(
        memory_dir,
        "virtual-duplicate",
        "Use when testing virtual path ordering.",
        "# Revised virtual duplicate\n",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="virtual-duplicate",
        cluster_hash="cluster-virtual-order",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The update must follow the runtime's virtual path winner.",
        operation="update",
        target_skill_name="virtual-duplicate",
        skills_dir=workspace_skills,
    )
    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert result["approved"] is True
    assert Path(result["path"]) == created["a"]
    assert "Revised virtual duplicate" in (created["a"] / "SKILL.md").read_text(
        encoding="utf-8"
    )


def test_update_uses_runtime_winner_across_workspace_and_global_tiers(
    tmp_path,
    monkeypatch,
):
    """Duplicate frontmatter names resolve in the same order as the loader."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "skills"
    workspace = _write_installed_skill_in_dir(
        workspace_skills,
        "a-audit",
        skill_name="shared-audit",
        description="Workspace copy.",
        body="# Workspace audit\n\nKeep workspace.",
    )
    global_copy = _write_installed_skill_in_dir(
        global_skills,
        "z-audit",
        skill_name="shared-audit",
        description="Global copy.",
        body="# Global audit\n\nKeep global.",
    )
    _write_skill_folder(
        memory_dir,
        "shared-audit",
        "Use when auditing changes.",
        "# Revised audit\n",
    )
    from EvoScientist.tools.skills_manager import installed_skill_index

    assert installed_skill_index(Workspace(tmp_path))["shared-audit"] == "Global copy."

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-audit",
        cluster_hash="cluster-cross-tier-duplicate",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The update must reach the runtime-selected copy.",
        operation="update",
        target_skill_name="shared-audit",
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )
    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )

    assert proposal["submitted"] is True
    assert proposal["scope"] == "global"
    assert result["approved"] is True
    assert Path(result["path"]) == global_copy
    assert "Revised audit" in (global_copy / "SKILL.md").read_text(encoding="utf-8")
    assert "Keep workspace." in (workspace / "SKILL.md").read_text(encoding="utf-8")


def test_update_ignores_a_skill_the_runtime_cannot_load(tmp_path, monkeypatch):
    """A file the runtime rejects is not an installed skill.

    The runtime only accepts a frontmatter block whose closing fence is
    followed by a newline. Such a file is never loaded, so it must not be
    picked as the update target - the copy the runtime does load is.
    """
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "skills"
    unloadable = workspace_skills / "shared-audit"
    unloadable.mkdir(parents=True)
    # The closing fence ends the file: the runtime's frontmatter contract
    # wants a newline after it, so this skill is never loaded.
    (unloadable / "SKILL.md").write_text(
        "---\nname: shared-audit\ndescription: Use when auditing changes.\n---",
        encoding="utf-8",
    )
    global_file = (
        _write_installed_skill(
            global_skills,
            "shared-audit",
            "Use when auditing changes.",
            "# Global audit\n",
        )
        / "SKILL.md"
    )
    original_global = global_file.read_bytes()
    _write_skill_folder(
        memory_dir,
        "shared-audit",
        "Use when auditing changes.",
        "# Revised audit\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-audit",
        cluster_hash="cluster-unloadable",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Only a loadable skill is an update target.",
        operation="update",
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )
    assert proposal["submitted"] is False
    assert "No installed workspace/global skill" in proposal["error"]
    assert global_file.read_bytes() == original_global


def test_update_is_refused_without_any_loadable_skill(tmp_path, monkeypatch):
    """A skill the runtime cannot load is not an update target at all."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "skills"
    unloadable = workspace_skills / "shared-audit"
    unloadable.mkdir(parents=True)
    (unloadable / "SKILL.md").write_text(
        "---\nname: shared-audit\ndescription: Use when auditing changes.\n---",
        encoding="utf-8",
    )
    _write_skill_folder(
        memory_dir,
        "shared-audit",
        "Use when auditing changes.",
        "# Revised audit\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-audit",
        cluster_hash="cluster-unloadable-only",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="There is no installed skill to update.",
        operation="update",
        skills_dir=workspace_skills,
        workspace_dir=tmp_path,
    )
    assert proposal["submitted"] is False


def test_approval_refuses_an_unknown_recorded_scope(tmp_path, monkeypatch):
    """A manifest recording an unknown scope is broken, not legacy."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    skills_dir = tmp_path / "skills"
    _write_skill_folder(
        memory_dir,
        "unknown-scope",
        "Use when testing a broken manifest.",
        "# Revised skill\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="unknown-scope",
        cluster_hash="cluster-unknown-scope",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="A broken scope must not be ignored.",
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    assert proposal["submitted"] is True
    manifest_path = (
        autoskill_proposals_dir(memory_dir) / proposal["proposal_id"] / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["scope"] = "gloabl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=skills_dir,
        workspace_dir=tmp_path,
    )
    assert result["approved"] is False
    assert not (global_skills / "unknown-scope").exists()
    assert not (skills_dir / "unknown-scope").exists()


def test_auto_approval_keeps_new_skill_in_workspace(
    tmp_path,
    monkeypatch,
):
    """AUTO mode cannot choose a tier, so new skills stay in workspace."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace = Workspace(tmp_path)
    _write_skill_folder(
        memory_dir,
        "auto-new",
        "Use when testing the auto mode.",
        "# Auto skill\n",
    )
    tool = create_submit_autoskill_proposal_tool(
        memory_dir=memory_dir,
        workspace=workspace,
        project_id="P-1",
    )
    with patch("EvoScientist.memory.autoskills.tools.get_effective_config") as config:
        config.return_value = SimpleNamespace(
            memory_skill_synthesis_mode=MemorySkillSynthesisMode.AUTO
        )
        result = json.loads(
            tool.invoke(
                {
                    "skill_name": "auto-new",
                    "cluster_hash": "cluster-auto-new",
                    "source_observation_ids": ["O-1", "O-2", "O-3"],
                    "rationale": "Auto mode installs without review.",
                }
            )
        )
    assert "scope" not in tool.args
    assert result["auto_approval"]["approved"] is True
    assert result["auto_approval"]["scope"] == "workspace"
    assert (workspace.skills_dir / "auto-new" / "SKILL.md").is_file()
    assert not (global_skills / "auto-new").exists()


def test_auto_mode_keeps_global_update_pending_for_human_approval(
    tmp_path,
    monkeypatch,
):
    """AUTO mode never writes an update to the shared global tier."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace = Workspace(tmp_path)
    installed = _write_installed_skill(
        global_skills,
        "auto-global-update",
        "Use when testing guarded global updates.",
        "# Global skill\n\nOriginal workflow.\n",
    )
    _write_skill_folder(
        memory_dir,
        "auto-global-update",
        "Use when testing guarded global updates.",
        "# Global skill\n\nUpdated workflow.\n",
    )
    tool = create_submit_autoskill_proposal_tool(
        memory_dir=memory_dir,
        workspace=workspace,
        project_id="P-1",
    )
    with patch("EvoScientist.memory.autoskills.tools.get_effective_config") as config:
        config.return_value = SimpleNamespace(
            memory_skill_synthesis_mode=MemorySkillSynthesisMode.AUTO
        )
        result = json.loads(
            tool.invoke(
                {
                    "skill_name": "auto-global-update",
                    "cluster_hash": "cluster-auto-global-update",
                    "source_observation_ids": ["O-1", "O-2", "O-3"],
                    "rationale": "Auto mode must not silently change every workspace.",
                    "operation": "update",
                    "target_skill_name": "auto-global-update",
                }
            )
        )

    assert result["scope"] == "global"
    assert result["auto_approval"]["approved"] is False
    assert "human approval" in result["auto_approval"]["error"]
    assert pending_skill_proposal_count(memory_dir) == 1
    assert "Original workflow." in (installed / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
@pytest.mark.parametrize("link_kind", ["directory", "skill-md"])
def test_auto_mode_holds_global_update_with_external_workspace_symlinks(
    tmp_path,
    monkeypatch,
    link_kind,
):
    """Links the runtime cannot read must not relabel a global update."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace = Workspace(tmp_path)
    installed = _write_installed_skill(
        global_skills,
        "auto-global-link",
        "Use when testing guarded global updates.",
        "# Global skill\n\nOriginal workflow.\n",
    )
    workspace.skills_dir.mkdir(parents=True)
    local = workspace.skills_dir / "auto-global-link"
    if link_kind == "directory":
        local.symlink_to(installed, target_is_directory=True)
    else:
        local.mkdir()
        (local / "SKILL.md").symlink_to(installed / "SKILL.md")
    _write_skill_folder(
        memory_dir,
        "auto-global-link",
        "Use when testing guarded global updates.",
        "# Global skill\n\nUpdated workflow.\n",
    )
    tool = create_submit_autoskill_proposal_tool(
        memory_dir=memory_dir,
        workspace=workspace,
        project_id="P-1",
    )
    with patch("EvoScientist.memory.autoskills.tools.get_effective_config") as config:
        config.return_value = SimpleNamespace(
            memory_skill_synthesis_mode=MemorySkillSynthesisMode.AUTO
        )
        result = json.loads(
            tool.invoke(
                {
                    "skill_name": "auto-global-link",
                    "cluster_hash": f"cluster-auto-global-{link_kind}",
                    "source_observation_ids": ["O-1", "O-2", "O-3"],
                    "rationale": "An unreadable workspace alias must not bypass review.",
                    "operation": "update",
                    "target_skill_name": "auto-global-link",
                }
            )
        )

    assert result["scope"] == "global"
    assert result["auto_approval"]["approved"] is False
    assert "human approval" in result["auto_approval"]["error"]
    assert pending_skill_proposal_count(memory_dir) == 1
    assert "Original workflow." in (installed / "SKILL.md").read_text(encoding="utf-8")

    approved = approve_skill_proposal(
        memory_dir,
        result["proposal_id"],
        skills_dir=workspace.skills_dir,
    )
    assert approved["approved"] is True
    assert approved["workspace_shadow"] is None
    assert "Updated workflow." in (installed / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_update_rejects_file_symlink_escaping_install_destination(
    tmp_path,
    monkeypatch,
):
    """A nested link must not redirect part of an update outside its skill."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    installed = _write_installed_skill(
        workspace_skills,
        "nested-link",
        "Use when testing nested update links.",
        "# Nested link\n\nOriginal workspace workflow.\n",
    )
    protected = global_skills / "protected" / "check.py"
    protected.parent.mkdir(parents=True)
    protected.write_text("original global file\n", encoding="utf-8")
    (installed / "scripts").mkdir()
    (installed / "scripts" / "check.py").symlink_to(protected)
    proposal_dir = _write_skill_folder(
        memory_dir,
        "nested-link",
        "Use when testing nested update links.",
        "# Nested link\n\nUpdated workspace workflow.\n",
    )
    (proposal_dir / "scripts").mkdir()
    (proposal_dir / "scripts" / "check.py").write_text(
        "updated global file\n", encoding="utf-8"
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="nested-link",
        cluster_hash="cluster-nested-link",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="No proposal file may write through an external link.",
        operation="update",
        target_skill_name="nested-link",
        skills_dir=workspace_skills,
    )

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert proposal["scope"] == "workspace"
    assert result["approved"] is False
    assert "escapes its destination" in result["error"]
    assert protected.read_text(encoding="utf-8") == "original global file\n"
    assert "Original workspace workflow." in (installed / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert pending_skill_proposal_count(memory_dir) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_update_allows_symlink_inside_workspace_tier(tmp_path, monkeypatch):
    """A link that stays inside its tier remains a valid update target."""
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    installed = _write_installed_skill_in_dir(
        workspace_skills,
        "a-actual",
        skill_name="internal-link",
        description="Use when testing internal update links.",
        body="# Internal link\n\nOriginal workflow.\n",
    )
    (workspace_skills / "z-alias").symlink_to(installed, target_is_directory=True)
    _write_skill_folder(
        memory_dir,
        "internal-link",
        "Use when testing internal update links.",
        "# Internal link\n\nUpdated workflow.\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="internal-link",
        cluster_hash="cluster-internal-link",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Internal links follow the runtime's normal visibility rules.",
        operation="update",
        target_skill_name="internal-link",
        skills_dir=workspace_skills,
    )

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert proposal["submitted"] is True
    assert proposal["scope"] == "workspace"
    assert result["approved"] is True
    assert "Updated workflow." in (installed / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
@pytest.mark.parametrize("target_kind", ["global", "other-workspace"])
def test_auto_mode_holds_when_workspace_tier_root_is_external(
    tmp_path,
    monkeypatch,
    target_kind,
):
    """AUTO must not write through a skills root owned by another tier."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace = Workspace(tmp_path / "workspace")
    workspace.root.mkdir()
    other_workspace = tmp_path / "other-workspace-skills"
    target_root = global_skills if target_kind == "global" else other_workspace
    installed = _write_installed_skill(
        target_root,
        "root-link",
        "Use when testing external tier roots.",
        "# Root link\n\nOriginal workflow.\n",
    )
    workspace.skills_dir.symlink_to(target_root, target_is_directory=True)
    _write_skill_folder(
        memory_dir,
        "root-link",
        "Use when testing external tier roots.",
        "# Root link\n\nUpdated workflow.\n",
    )
    tool = create_submit_autoskill_proposal_tool(
        memory_dir=memory_dir,
        workspace=workspace,
        project_id="P-1",
    )
    with patch("EvoScientist.memory.autoskills.tools.get_effective_config") as config:
        config.return_value = SimpleNamespace(
            memory_skill_synthesis_mode=MemorySkillSynthesisMode.AUTO
        )
        result = json.loads(
            tool.invoke(
                {
                    "skill_name": "root-link",
                    "cluster_hash": f"cluster-root-{target_kind}",
                    "source_observation_ids": ["O-1", "O-2", "O-3"],
                    "rationale": "A root alias must not bypass human review.",
                    "operation": "update",
                    "target_skill_name": "root-link",
                }
            )
        )

    expected_scope = "global" if target_kind == "global" else "workspace"
    assert result["scope"] == expected_scope
    assert result["auto_approval"]["approved"] is False
    assert "human approval" in result["auto_approval"]["error"]
    assert "Original workflow." in (installed / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_update_follows_a_link_inside_the_skills_folder(
    tmp_path,
    monkeypatch,
):
    """The runtime lists a linked folder under its own name, so it can win."""
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "skills"
    linked = _write_installed_skill_in_dir(
        workspace_skills,
        "a",
        skill_name="alias-order",
        description="Reached through the link.",
        body="# Alias order\n\nKeep linked.\n",
    )
    other = _write_installed_skill_in_dir(
        workspace_skills,
        "m",
        skill_name="alias-order",
        description="Listed before the link.",
        body="# Alias order\n\nKeep other.\n",
    )
    (workspace_skills / "z").symlink_to(linked, target_is_directory=True)
    from EvoScientist.tools.skills_manager import installed_skill_index

    assert (
        installed_skill_index(Workspace(tmp_path))["alias-order"]
        == "Reached through the link."
    )
    _write_skill_folder(
        memory_dir,
        "alias-order",
        "Use when testing the order of linked folders.",
        "# Alias order\n\nUpdated winner.\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="alias-order",
        cluster_hash="cluster-alias-order",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="The update must target the skill the runtime loads.",
        operation="update",
        target_skill_name="alias-order",
        skills_dir=workspace_skills,
    )

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert result["approved"] is True
    assert Path(result["path"]) == linked
    assert "Updated winner." in (linked / "SKILL.md").read_text(encoding="utf-8")
    assert "Keep other." in (other / "SKILL.md").read_text(encoding="utf-8")


def test_update_replaces_hardlinked_target_without_touching_global(
    tmp_path,
    monkeypatch,
):
    """Replacing a hardlinked workspace file must leave the global inode alone."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    global_skill = _write_installed_skill(
        global_skills,
        "hardlink-update",
        "Use when testing hardlinked updates.",
        "# Hardlink\n\nOriginal global.\n",
    )
    workspace_skill = _write_installed_skill(
        workspace_skills,
        "hardlink-update",
        "Use when testing hardlinked updates.",
        "# Hardlink\n\nWorkspace copy.\n",
    )
    global_file = global_skill / "SKILL.md"
    workspace_file = workspace_skill / "SKILL.md"
    workspace_file.unlink()
    os.link(global_file, workspace_file)
    _write_skill_folder(
        memory_dir,
        "hardlink-update",
        "Use when testing hardlinked updates.",
        "# Hardlink\n\nUpdated workspace.\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="hardlink-update",
        cluster_hash="cluster-hardlink-update",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="A workspace update must not modify a hardlinked global file.",
        operation="update",
        target_skill_name="hardlink-update",
        skills_dir=workspace_skills,
    )

    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert result["approved"] is True
    assert "Updated workspace." in workspace_file.read_text(encoding="utf-8")
    assert "Original global." in global_file.read_text(encoding="utf-8")
    assert not os.path.samefile(global_file, workspace_file)


def test_proposal_metadata_writes_do_not_follow_hardlinks(tmp_path, monkeypatch):
    """Manifest and rationale replacement must not overwrite linked files."""
    global_skills = tmp_path / "global-skills"
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", global_skills)
    global_skills.mkdir()
    memory_dir = tmp_path / "memories"
    workspace_skills = tmp_path / "workspace-skills"
    proposal_dir = _write_skill_folder(
        memory_dir,
        "metadata-links",
        "Use when testing metadata link safety.",
        "# Metadata links\n",
    )
    protected_manifest = global_skills / "protected-manifest"
    protected_rationale = global_skills / "protected-rationale"
    protected_manifest.write_text("original manifest\n", encoding="utf-8")
    protected_rationale.write_text("original rationale\n", encoding="utf-8")
    os.link(protected_manifest, proposal_dir / "manifest.json")
    os.link(protected_rationale, proposal_dir / "RATIONALE.md")

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="metadata-links",
        cluster_hash="cluster-metadata-links",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Metadata writes must not follow hardlinks.",
        skills_dir=workspace_skills,
    )
    result = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_skills,
    )

    assert proposal["submitted"] is True
    assert result["approved"] is True
    assert protected_manifest.read_text(encoding="utf-8") == "original manifest\n"
    assert protected_rationale.read_text(encoding="utf-8") == "original rationale\n"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_submit_rejects_proposal_directory_outside_root(tmp_path, monkeypatch):
    """A proposal directory link must not redirect metadata writes."""
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    skill_name = "external-proposal"
    outside = tmp_path / "outside" / skill_name
    outside.mkdir(parents=True)
    (outside / "SKILL.md").write_text(
        f"---\nname: {skill_name}\ndescription: Test external proposals\n---\n\n# External\n",
        encoding="utf-8",
    )
    proposal_dir = autoskill_proposals_dir(memory_dir) / skill_name
    proposal_dir.parent.mkdir(parents=True)
    proposal_dir.symlink_to(outside, target_is_directory=True)

    result = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name=skill_name,
        cluster_hash="cluster-external-proposal",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Proposal metadata must stay inside the proposal root.",
        skills_dir=tmp_path / "workspace-skills",
    )

    assert result["submitted"] is False
    assert "inside /autoskill-proposals" in result["errors"][0]
    assert not (outside / "manifest.json").exists()
    assert not (outside / "RATIONALE.md").exists()


@pytest.mark.parametrize(
    "cluster_hash",
    ["../escape", "/tmp/escape", "folder/name", "folder\\name", "C:\\escape"],
)
def test_submit_rejects_cluster_hash_path_traversal(
    tmp_path,
    monkeypatch,
    cluster_hash,
):
    """A cluster hash is a filename component, never a path."""
    monkeypatch.setattr(paths, "GLOBAL_SKILLS_DIR", tmp_path / "global-skills")
    memory_dir = tmp_path / "memories"
    _write_skill_folder(
        memory_dir,
        "safe-cluster",
        "Use when testing safe cluster identifiers.",
        "# Safe cluster\n",
    )

    result = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="safe-cluster",
        cluster_hash=cluster_hash,
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Cluster identifiers must not escape the processed directory.",
        skills_dir=tmp_path / "workspace-skills",
    )

    assert result["submitted"] is False
    assert "cluster_hash" in result["error"]
    assert pending_skill_proposal_count(memory_dir) == 0
    assert not (tmp_path / "escape.json").exists()


def test_create_proposal_rejects_target_skill_name(tmp_path):
    memory_dir = tmp_path / "memories"
    _write_skill_folder(
        memory_dir,
        "target-on-create",
        "Use when testing create proposal target validation.",
        "# Target on create\n",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="target-on-create",
        cluster_hash="cluster-target",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Create proposals should not name an update target.",
        target_skill_name="target-on-create",
        skills_dir=tmp_path / "skills",
    )

    assert proposal["submitted"] is False
    assert "only valid for update" in proposal["error"]
    assert pending_skill_proposal_count(memory_dir) == 0


def test_submit_autoskill_proposal_defaults_missing_created_at(tmp_path):
    memory_dir = tmp_path / "memories"
    _write_skill_folder(
        memory_dir,
        "timestamp-default",
        "Use when testing autoskill proposal timestamp defaults.",
        "# Timestamp default\n",
    )
    first = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="timestamp-default",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Initial proposal.",
        skills_dir=tmp_path / "skills",
    )
    manifest_path = (
        autoskill_proposals_dir(memory_dir) / "timestamp-default" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("created_at")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    second = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="timestamp-default",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Resubmitted proposal.",
        skills_dir=tmp_path / "skills",
    )
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    proposal = list_skill_proposals(memory_dir)[0]

    assert first["submitted"] is True
    assert second["submitted"] is True
    assert saved["created_at"] != "None"
    assert saved["created_at"].endswith("Z")
    assert proposal.created_at == saved["created_at"]


def test_approve_skill_proposal_is_scoped_to_recorded_workspace(tmp_path):
    memory_dir = tmp_path / "memories"
    workspace_a = tmp_path / "workspace-a"
    workspace_b = tmp_path / "workspace-b"
    workspace_a.mkdir()
    workspace_b.mkdir()

    _write_skill_folder(
        memory_dir,
        "workspace-owned",
        "Use when validating workspace ownership for autoskills.",
        "# Workspace owned\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="workspace-owned",
        cluster_hash="cluster-workspace-a",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="This proposal belongs to workspace A.",
        skills_dir=workspace_a / "skills",
        workspace_dir=workspace_a,
        project_id="P-a",
    )

    assert proposal["submitted"] is True
    assert list_skill_proposals(memory_dir, workspace_dir=workspace_b) == []
    wrong_workspace = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_b / "skills",
        workspace_dir=workspace_b,
    )
    right_workspace = approve_skill_proposal(
        memory_dir,
        proposal["proposal_id"],
        skills_dir=workspace_a / "skills",
        workspace_dir=workspace_a,
    )

    assert wrong_workspace["approved"] is False
    assert not (workspace_b / "skills" / "workspace-owned").exists()
    assert right_workspace["approved"] is True
    assert (workspace_a / "skills" / "workspace-owned" / "SKILL.md").exists()


def test_submit_autoskill_proposal_does_not_overwrite_other_workspace(tmp_path):
    memory_dir = tmp_path / "memories"
    workspace_a = tmp_path / "workspace-a"
    workspace_b = tmp_path / "workspace-b"
    workspace_a.mkdir()
    workspace_b.mkdir()
    _write_skill_folder(
        memory_dir,
        "shared-name",
        "Use when testing cross-workspace proposal name collisions.",
        "# Shared name\n",
    )

    first = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-name",
        cluster_hash="cluster-a",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Workspace A owns this pending proposal.",
        skills_dir=workspace_a / "skills",
        workspace_dir=workspace_a,
        project_id="P-a",
    )
    second = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="shared-name",
        cluster_hash="cluster-b",
        source_observation_ids=["O-4", "O-5", "O-6"],
        rationale="Workspace B must not take over the same proposal id.",
        skills_dir=workspace_b / "skills",
        workspace_dir=workspace_b,
        project_id="P-b",
    )

    assert first["submitted"] is True
    assert second["submitted"] is False
    assert "another workspace" in second["error"]
    assert list_skill_proposals(memory_dir, workspace_dir=workspace_b) == []


def test_submit_tool_reads_live_autoskill_mode_without_rebuild(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "EvoScientist.config.settings.find_dotenv",
        lambda *a, **k: str(tmp_path / ".env"),
    )
    monkeypatch.delenv("EVOSCIENTIST_MEMORY_SKILL_SYNTHESIS_MODE", raising=False)
    save_config(
        EvoScientistConfig(
            memory_skill_synthesis_mode=MemorySkillSynthesisMode.REVIEW,
        )
    )
    memory_dir = tmp_path / "memories"
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    workspace = Workspace(workspace_dir)
    tool = create_submit_autoskill_proposal_tool(
        memory_dir=memory_dir,
        workspace=workspace,
        project_id="P-project",
    )

    _write_skill_folder(
        memory_dir,
        "review-mode-skill",
        "Use when testing review mode autoskill submissions.",
        "# Review mode skill\n",
    )
    review_payload = json.loads(
        tool.run(
            {
                "skill_name": "review-mode-skill",
                "cluster_hash": "cluster-review",
                "source_observation_ids": ["O-1", "O-2", "O-3"],
                "rationale": "Review mode should only stage this proposal.",
            }
        )
    )
    set_config_value("memory_skill_synthesis_mode", "auto")
    _write_skill_folder(
        memory_dir,
        "auto-mode-skill",
        "Use when testing auto mode autoskill submissions.",
        "# Auto mode skill\n",
    )
    auto_payload = json.loads(
        tool.run(
            {
                "skill_name": "auto-mode-skill",
                "cluster_hash": "cluster-auto",
                "source_observation_ids": ["O-4", "O-5", "O-6"],
                "rationale": "Auto mode should promote this proposal.",
            }
        )
    )

    assert review_payload["status"] == "pending"
    assert "auto_approval" not in review_payload
    assert auto_payload["auto_approval"]["approved"] is True
    assert (workspace.skills_dir / "auto-mode-skill" / "SKILL.md").exists()


def test_submit_autoskill_proposal_rejects_invalid_generated_folder(tmp_path):
    memory_dir = tmp_path / "memories"
    _write_skill_folder(
        memory_dir,
        "focused-validation",
        "Use when validating code changes with staged checks.",
        "# Focused validation\n\nTODO: fill this in.",
    )

    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="focused-validation",
        cluster_hash="cluster-1",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Three observations describe the same staged validation practice.",
        skills_dir=tmp_path / "skills",
    )

    assert proposal["submitted"] is False
    assert proposal["path"] == "/autoskill-proposals/focused-validation"
    assert "TODO placeholders" in proposal["errors"][0]
    assert pending_skill_proposal_count(memory_dir) == 0


def test_reject_skill_proposal_marks_processed(tmp_path):
    memory_dir = tmp_path / "memories"
    _write_skill_folder(
        memory_dir,
        "reject-me",
        "Use when testing rejected proposals.",
        "# Reject me\n",
    )
    proposal = submit_autoskill_proposal(
        memory_dir=memory_dir,
        skill_name="reject-me",
        cluster_hash="cluster-rejected",
        source_observation_ids=["O-1", "O-2", "O-3"],
        rationale="Test rejection.",
        skills_dir=tmp_path / "skills",
    )

    with patch(
        "EvoScientist.memory.autoskills.proposals._notify_approved_skill"
    ) as notify:
        rejected = reject_skill_proposal(memory_dir, proposal["proposal_id"])

    assert rejected["rejected"] is True
    notify.assert_not_called()
    assert list_skill_proposals(memory_dir)[0].status == "rejected"
    assert (memory_dir / "autoskills" / "processed" / "cluster-rejected.json").exists()


class _FakeCrons:
    def __init__(self):
        self.rows: list[dict] = []
        self.created: list[dict] = []
        self.deleted: list[str] = []

    def search(self, **_kwargs):
        return list(self.rows)

    def create(self, **kwargs):
        row = {
            "cron_id": f"cron-{len(self.rows) + 1}",
            "assistant_id": kwargs["assistant_id"],
            "schedule": kwargs["schedule"],
            "input": kwargs["input"],
            "metadata": kwargs["metadata"],
            "timezone": kwargs["timezone"],
            "enabled": True,
            # The server keeps the run config in the cron's payload.
            "payload": {"config": kwargs["config"]},
        }
        self.rows.append(row)
        self.created.append(row)
        return row

    def delete(self, cron_id: str):
        self.deleted.append(cron_id)
        self.rows = [row for row in self.rows if row["cron_id"] != cron_id]


class _AsyncFakeCrons:
    """Two pages: a full page of another workspace's crons, then ours."""

    def __init__(self, workspace: Workspace, other: str) -> None:
        theirs = workspace_assistant_id(AUTOSKILL_GRAPH_ID, other)
        ours = workspace_assistant_id(AUTOSKILL_GRAPH_ID, workspace)
        self.rows = [
            {
                "cron_id": f"theirs-{i}",
                "assistant_id": theirs,
                "metadata": {"workspace_dir": other},
            }
            for i in range(1000)
        ] + [
            {
                "cron_id": "cron-async",
                "assistant_id": ours,
                "metadata": {"workspace_dir": workspace.key},
            }
        ]
        self.calls: list[dict] = []

    async def search(self, *, metadata, limit, offset):
        self.calls.append({"metadata": metadata, "limit": limit, "offset": offset})
        return self.rows[offset : offset + limit]


async def test_alist_autoskill_schedules_uses_async_client(
    monkeypatch, workspace, tmp_path
):
    other = Workspace(tmp_path / "other")
    other.root.mkdir(parents=True)
    crons = _AsyncFakeCrons(workspace, other.key)
    client = SimpleNamespace(crons=crons)
    monkeypatch.setattr(
        "EvoScientist.memory.autoskills.schedule.get_langgraph_async_client",
        lambda **_kwargs: client,
    )

    rows = await alist_autoskill_schedules(
        EvoScientistConfig(),
        workspace_dir=workspace.root,
    )

    assert [row["cron_id"] for row in rows] == ["cron-async"]
    assert [c["offset"] for c in crons.calls] == [0, 1000]
    assert all(c["metadata"] == {"run_kind": AUTOSKILL_RUN_KIND} for c in crons.calls)
