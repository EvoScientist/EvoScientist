"""Tests the shared interaction grammar for ``channels.interaction``."""

from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest

from EvoScientist.channels import interaction as I

# ═══════════════════════════════════════════════════════════════════════
# Stop / cancel grammar
# ═══════════════════════════════════════════════════════════════════════


class TestStopCommand:
    @pytest.mark.parametrize(
        "text",
        ["/stop", "/cancel", " /stop ", "/STOP"],
    )
    def test_stop_recognized(self, text):
        assert I.is_stop_command(text) is True

    @pytest.mark.parametrize(
        "text",
        ["stop", "/stopp", "", None, "please /stop"],
    )
    def test_stop_not_recognized(self, text):
        assert I.is_stop_command(text) is False

    @pytest.mark.parametrize("text", ["cancel", " Cancel "])
    def test_cancel_recognized(self, text):
        assert I.is_cancel_reply(text) is True

    @pytest.mark.parametrize("text", ["/cancel", "cancelled", "", None])
    def test_cancel_not_recognized(self, text):
        assert I.is_cancel_reply(text) is False


# ═══════════════════════════════════════════════════════════════════════
# Approval reply grammar
# ═══════════════════════════════════════════════════════════════════════


class TestParseApprovalReply:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            # approve
            ("1", "approve"),
            ("y", "approve"),
            ("yes", "approve"),
            ("approve", "approve"),
            ("ok", "approve"),
            ("  Y  ", "approve"),
            # reject
            ("2", "reject"),
            ("n", "reject"),
            ("no", "reject"),
            ("reject", "reject"),
            # auto / approve-all
            ("3", "auto"),
            ("a", "auto"),
            ("auto", "auto"),
            ("approve all", "auto"),
            # unrecognized
            ("hello world", None),
            ("", None),
            ("4", None),
        ],
    )
    def test_parse(self, text, expected):
        assert I.parse_approval_reply(text) == expected

    def test_button_values_normalize_to_decisions(self):
        # Feishu/QQ buttons deliver their `value` ("1"/"2"/"3") through
        # the same reply path, so the shared parser must map them
        # identically to a typed reply.
        buttons = I.approval_prompt_metadata(None, with_buttons=True)["buttons"]
        values = [b["value"] for b in buttons]
        assert values == ["1", "2", "3"]
        assert [I.parse_approval_reply(v) for v in values] == [
            "approve",
            "reject",
            "auto",
        ]

    def test_approve_decisions_length(self):
        assert I.approve_decisions([{"name": "a"}, {"name": "b"}]) == [
            {"type": "approve"},
            {"type": "approve"},
        ]
        # empty request list still yields a single approve (Command shape)
        assert I.approve_decisions([]) == [{"type": "approve"}]


# ═══════════════════════════════════════════════════════════════════════
# ask_user choice grammar (letters + "Other")
# ═══════════════════════════════════════════════════════════════════════


class TestParseChoiceAnswer:
    CHOICES: ClassVar = [{"value": "CIFAR-10"}, {"value": "ImageNet"}]

    def test_letter_selects_choice(self):
        assert I.parse_choice_answer("A", self.CHOICES) == ("answer", "CIFAR-10")
        assert I.parse_choice_answer("b", self.CHOICES) == ("answer", "ImageNet")

    def test_other_letter(self):
        # Two choices -> "Other" is C.
        assert I.parse_choice_answer("C", self.CHOICES) == ("other", None)
        assert I.parse_choice_answer("c", self.CHOICES) == ("other", None)

    def test_out_of_range_letter_is_literal(self):
        # Z is a single alpha char but past the choice range -> literal answer.
        assert I.parse_choice_answer("Z", self.CHOICES) == ("answer", "Z")

    def test_multichar_reply_is_literal(self):
        assert I.parse_choice_answer("CIFAR-10", self.CHOICES) == (
            "answer",
            "CIFAR-10",
        )

    def test_no_choices_other_is_a(self):
        assert I.parse_choice_answer("A", []) == ("other", None)


# ═══════════════════════════════════════════════════════════════════════
# ApprovalPolicy (config rule + session registry + session key)
# ═══════════════════════════════════════════════════════════════════════


class TestApprovalPolicy:
    def test_grant_and_is_granted(self):
        p = I.ApprovalPolicy()
        assert p.is_session_granted("tg:c1") is False
        p.grant_session("tg:c1")
        assert p.is_session_granted("tg:c1") is True
        p.clear_sessions()
        assert p.is_session_granted("tg:c1") is False

    def test_auto_decision_session_granted(self):
        p = I.ApprovalPolicy()
        p.grant_session("tg:c1")
        reqs = [{"name": "execute", "args": {"command": "rm -rf /"}}]
        # Session grant short-circuits config entirely.
        assert p.auto_decision("tg:c1", reqs) == [{"type": "approve"}]

    def test_auto_decision_config_true(self):
        p = I.ApprovalPolicy()
        cfg = MagicMock()
        cfg.auto_approve = True
        cfg.dangerous_mode = False
        with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
            reqs = [{"name": "execute", "args": {"command": "rm -rf /"}}]
            assert p.auto_decision("tg:c1", reqs) == [{"type": "approve"}]


class TestAutoDecisionConfigPolicy:
    """``auto_decision`` through the config policy: approve / reject / prompt."""

    def _p(self):
        return I.ApprovalPolicy()

    def test_empty(self):
        assert self._p().auto_decision("tg:c1", []) == []

    def test_non_execute(self):
        assert self._p().auto_decision(
            "tg:c1", [{"name": "write_file", "args": {}}]
        ) == [{"type": "approve"}]

    def test_execute_no_allowlist(self):
        cfg = MagicMock()
        cfg.auto_approve = False
        cfg.shell_allow_list = ""
        cfg.dangerous_mode = False
        with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
            assert (
                self._p().auto_decision(
                    "tg:c1", [{"name": "execute", "args": {"command": "rm -rf /"}}]
                )
                is None
            )

    def test_execute_allowlist_match(self):
        cfg = MagicMock()
        cfg.auto_approve = False
        cfg.shell_allow_list = "ls,python"
        cfg.dangerous_mode = False
        with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
            assert self._p().auto_decision(
                "tg:c1", [{"name": "execute", "args": {"command": "ls -la"}}]
            ) == [{"type": "approve"}]

    def test_run_in_background_not_allowlisted(self):
        cfg = MagicMock()
        cfg.auto_approve = False
        cfg.shell_allow_list = "ls,cat"
        cfg.dangerous_mode = False
        with patch("EvoScientist.EvoScientist._ensure_config", return_value=cfg):
            assert (
                self._p().auto_decision(
                    "tg:c1",
                    [{"name": "run_in_background", "args": {"command": "rm -rf /"}}],
                )
                is None
            )

    def test_fail_closed_on_config_error(self):
        with patch(
            "EvoScientist.EvoScientist._ensure_config", side_effect=RuntimeError("boom")
        ):
            assert (
                self._p().auto_decision(
                    "tg:c1", [{"name": "execute", "args": {"command": "ls"}}]
                )
                is None
            )


# ═══════════════════════════════════════════════════════════════════════
# Prompt-format checks.
# ═══════════════════════════════════════════════════════════════════════


class TestApprovalPromptFormat:
    def test_lists_each_action_with_reply_options(self):
        got = I.format_approval_prompt(
            [
                {"name": "execute", "args": {"command": "ls"}},
                {"name": "write_file", "args": {"path": "/out.txt"}},
            ]
        )
        assert "execute:\n```\nls\n```" in got
        assert "write_file:\n```\n/out.txt\n```" in got
        # The offered options must match what parse_approval_reply accepts.
        for option in ("1=Approve", "2=Reject", "3=Approve all"):
            assert option in got

    def test_no_command_falls_back_to_name(self):
        got = I.format_approval_prompt([{"name": "ask_user", "args": {}}])
        assert "ask_user" in got

    def test_delete_shows_file_path(self):
        # deepagents 0.7.0's `delete` tool uses `file_path`, not `command`/
        # `path` — the prompt must still show the target, not just the name.
        got = I.format_approval_prompt(
            [{"name": "delete", "args": {"file_path": "/results/run-3"}}]
        )
        assert "delete" in got
        assert "/results/run-3" in got

    @pytest.mark.parametrize("format_type", ["html", "plain"])
    def test_command_shows_as_written_after_channel_formatting(self, format_type):
        # Channels convert Markdown before sending, and a plain line loses
        # the characters it reads as markup: on Telegram and in plain text
        # `rm -rf results/_old_/` read `rm -rf results/old/` (#1060).
        from EvoScientist.channels.formatter import UnifiedFormatter

        got = I.format_approval_prompt(
            [{"name": "execute", "args": {"command": "rm -rf results/_old_/"}}]
        )
        formatted = UnifiedFormatter(format_type).format(got)
        assert "rm -rf results/_old_/" in formatted

    @pytest.mark.parametrize(
        "format_type", ["html", "plain", "slack_mrkdwn", "discord", "markdown"]
    )
    def test_command_writing_a_fence_literal_shows_as_written(self, format_type):
        # A command can write a fence literal itself. The prompt picks a
        # longer fence for it so channel formatting keeps the whole command
        # in the code block instead of ending the block at the literal.
        from EvoScientist.channels.formatter import UnifiedFormatter

        command = "printf '```'"
        got = I.format_approval_prompt(
            [{"name": "execute", "args": {"command": command}}]
        )
        assert "execute:\n````\nprintf '```'\n````" in got
        formatted = UnifiedFormatter(format_type).format(got)
        assert command in formatted
        assert "Reply: 1=Approve" in formatted

    def test_metadata_no_buttons(self):
        assert I.approval_prompt_metadata({"k": "v"}, with_buttons=False) == {"k": "v"}


class TestQuestionPromptFormat:
    def test_single_question_offers_cancel(self):
        got = I.format_question_prompt(
            {"question": "What dataset?", "type": "text"}, 0, 1
        )
        assert "What dataset?" in got
        assert "cancel" in got

    def test_choices_get_letters_plus_other(self):
        got = I.format_question_prompt(
            {
                "question": "Pick one",
                "type": "multiple_choice",
                "choices": [{"value": "CIFAR-10"}, {"value": "ImageNet"}],
            },
            0,
            1,
        )
        # Displayed letters must match what the choice parser accepts, with
        # the "Other" free-form option appended after the real choices.
        assert "A. CIFAR-10" in got
        assert "B. ImageNet" in got
        assert "C. Other" in got


class TestChoiceNormalization:
    """Choices arrive from model tool args — plain strings must not crash."""

    def test_prompt_renders_plain_string_choices(self):
        got = I.format_question_prompt(
            {
                "question": "Pick one",
                "type": "multiple_choice",
                "choices": ["CIFAR-10", "ImageNet"],
            },
            0,
            1,
        )
        assert "A. CIFAR-10" in got
        assert "B. ImageNet" in got
        assert "C. Other" in got

    def test_parse_returns_plain_string_choice(self):
        kind, value = I.parse_choice_answer("b", ["CIFAR-10", "ImageNet"])
        assert (kind, value) == ("answer", "ImageNet")

    def test_mixed_dict_and_string_choices(self):
        choices = [{"value": "CIFAR-10"}, "ImageNet"]
        got = I.format_question_prompt(
            {"question": "Pick", "type": "multiple_choice", "choices": choices},
            0,
            1,
        )
        assert "A. CIFAR-10" in got
        assert "B. ImageNet" in got
        kind, value = I.parse_choice_answer("a", choices)
        assert (kind, value) == ("answer", "CIFAR-10")
