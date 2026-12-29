"""Unit tests for TUI widgets: construction, state transitions, and public APIs."""

from __future__ import annotations

import importlib
import unittest

import pytest

# ---------------------------------------------------------------------------
# Textual might not be installed — skip entire module if missing
# ---------------------------------------------------------------------------
_has_textual = importlib.util.find_spec("textual") is not None


@pytest.mark.skipif(not _has_textual, reason="textual not installed")
class TestLoadingWidget:
    """LoadingWidget construction and attributes."""

    def test_tick_advances_spinner_and_elapsed(self):
        from EvoScientist.cli.widgets.loading_widget import LoadingWidget

        w = LoadingWidget()
        w._tick()
        assert w._frame == 1
        assert w._elapsed == 0.1


@unittest.skipUnless(_has_textual, "textual not installed")
class TestCompactingWidget(unittest.TestCase):
    """CompactingWidget construction and cleanup."""

    def test_construction(self):
        from EvoScientist.cli.widgets.compacting_widget import CompactingWidget

        w = CompactingWidget()
        assert w._elapsed == 0.0
        assert w._timer_handle is None


@unittest.skipUnless(_has_textual, "textual not installed")
class TestThinkingWidget(unittest.TestCase):
    """ThinkingWidget construction, append, finalize."""

    def test_construction_follows_show_thinking(self):
        from EvoScientist.cli.widgets.thinking_widget import ThinkingWidget

        for show in (True, False):
            with self.subTest(show_thinking=show):
                w = ThinkingWidget(show_thinking=show)
                assert w.display is show
                # A new widget is streaming: its spinner runs.
                assert w._is_active is True


class TestSummarizationStateMachine(unittest.TestCase):
    """Summary panel lifecycle decisions in the TUI event loop."""

    def test_summary_continuation_events_do_not_finalize(self):
        from EvoScientist.cli.tui_interactive import (
            _should_finalize_active_summarization,
        )

        for event_type in ("summarization_start", "summarization", "usage_stats"):
            assert _should_finalize_active_summarization(event_type) is False
        assert _should_finalize_active_summarization("text") is True


class TestStoppedResponseText(unittest.TestCase):
    """Stopped-response text normalization."""

    def test_trims_before_appending_marker(self):
        from EvoScientist.stream.display import build_stopped_response_text

        current, final_text = build_stopped_response_text("partial answer  \n")

        assert current == "partial answer"
        assert final_text == "partial answer\n[Stopped.]"

    def test_does_not_duplicate_marker(self):
        from EvoScientist.stream.display import build_stopped_response_text

        current, final_text = build_stopped_response_text("partial\n[Stopped.]")

        assert current == "partial\n[Stopped.]"
        assert final_text == "partial\n[Stopped.]"

    def test_strips_trailing_placeholder_ellipsis(self):
        from EvoScientist.cli.tui_interactive import (
            _strip_trailing_placeholder_ellipsis,
        )

        assert (
            _strip_trailing_placeholder_ellipsis("final answer\n...") == "final answer"
        )
        assert _strip_trailing_placeholder_ellipsis("...") == ""
        assert (
            _strip_trailing_placeholder_ellipsis("final answer\n...\n...")
            == "final answer"
        )


@unittest.skipUnless(_has_textual, "textual not installed")
class TestToolCallWidget(unittest.TestCase):
    """ToolCallWidget construction and state transitions."""

    def test_tool_id_property(self):
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        w = ToolCallWidget("grep", {"pattern": "foo"}, "xyz")
        assert w.tool_id == "xyz"
        assert w.tool_name == "grep"

    def test_memory_tool_header_uses_result_inference(self):
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        w = ToolCallWidget("edit_file", {}, "mem-1")
        w._result_content = "Successfully replaced 1 instance(s) of the string in '/memories/profile/USER_PROFILE.md'"

        class _Header:
            def __init__(self) -> None:
                self.updated = None

            def update(self, value) -> None:
                self.updated = value

        header = _Header()
        w.query_one = lambda selector, cls=None: header  # type: ignore[assignment]
        w._status = "success"
        w._render_header()

        assert "Updating memory" in header.updated.plain

    def _edit_widget(self, old: str, new: str):
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        class _Output:
            def __init__(self) -> None:
                self.updated = None

            def update(self, value) -> None:
                self.updated = value

            def add_class(self, name: str) -> None:
                pass

        w = ToolCallWidget(
            "edit_file", {"path": "/t.py", "old_string": old, "new_string": new}
        )
        output = _Output()
        w.query_one = lambda selector, cls=None: output  # type: ignore[assignment]
        w._status = "success"
        w._result_content = "Successfully replaced 1 instance(s)"
        return w, output

    def test_inline_diff_keeps_source_text(self):
        from unittest import mock

        w, output = self._edit_widget("x = 0", 'y = a[1:x:2]  # ":smile:"')
        with mock.patch(
            "EvoScientist.cli.widgets.tool_call_widget._COLLAPSE_LINES", 100
        ):
            w._render_output()

        assert w._collapsed is False
        assert 'y = a[1:x:2]  # ":smile:"' in output.updated.plain

    def test_expanded_diff_keeps_source_text(self):
        old = "\n".join(f"v{i} = {i}" for i in range(8))
        new = old.replace("v3 = 3", 'v3 = a[1:x:2]  # ":smile:"')
        w, output = self._edit_widget(old, new)
        w._render_output()
        assert w._collapsed is True

        w.on_click(None)  # type: ignore[arg-type]

        assert w._collapsed is False
        assert 'v3 = a[1:x:2]  # ":smile:"' in output.updated.plain

    def test_result_summary_truncation(self):
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        w = ToolCallWidget("execute", {})
        w._result_content = "a" * 100
        summary = w._result_summary()
        assert len(summary) <= 61  # 57 + "…"

    def _fake_output(self, w):
        class _Output:
            def __init__(self) -> None:
                self.updated = None

            def update(self, value) -> None:
                self.updated = value

            def add_class(self, _name) -> None:
                pass

        output = _Output()
        w.query_one = lambda selector, cls=None: output  # type: ignore[assignment]
        return output

    def test_a_long_result_collapses_and_expands_keeping_its_end(self):
        """A long result collapses, failed or not, and expands cut in the
        middle, so a command's exit status stays in view; the widget keeps
        only what it shows."""
        from unittest.mock import PropertyMock, patch

        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        raw = (
            "\n".join(f"collected line {i}" for i in range(300))
            + "\n[Command failed with exit code 1]"
        )
        for finish in ("set_error", "set_success"):
            w = ToolCallWidget("execute", {})
            output = self._fake_output(w)
            with patch.object(ToolCallWidget, "app", new_callable=PropertyMock):
                getattr(w, finish)(raw)
            assert output.updated.plain == "  [click to expand output]"
            w.on_click(None)
            shown = output.updated.plain
            assert shown.startswith("collected line 0")
            assert shown.endswith("[Command failed with exit code 1]")
            assert len(shown) < len(raw)
            assert w._result_content.strip() == shown

    def test_many_short_lines_collapse(self):
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        content = "\n".join(f"line {i}" for i in range(20))
        assert len(content) < 400
        w = ToolCallWidget("execute", {})
        w._result_content = content
        w._status = "success"
        output = self._fake_output(w)
        w._render_output()
        assert output.updated.plain == "  [click to expand output]"

    def test_a_short_failure_is_shown_in_full(self):
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        w = ToolCallWidget("execute", {})
        w._result_content = "Command blocked: contains '..' path traversal."
        w._status = "error"
        output = self._fake_output(w)
        w._render_output()
        assert output.updated.plain == "Command blocked: contains '..' path traversal."

    def test_a_failure_summary_says_why_without_guessing(self):
        """The reason is read from the whole result, before the widget cuts it."""
        from unittest.mock import PropertyMock, patch

        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        cases = {
            "command": (
                "execute",
                "Collecting foo\n[stderr] ERROR: No matching distribution found"
                "\n\nExit code: 1\n[Command failed with exit code 1]",
                "[Command failed with exit code 1]",
            ),
            "long interpreter error": (
                "code_interpreter",
                "printed\n" * 300
                + '<error type="TypeError">Cannot read x\n'
                + "    at frame\n" * 100
                + "</error>",
                "TypeError: Cannot read x",
            ),
        }
        for case, (tool, result, summary) in cases.items():
            with self.subTest(case):
                w = ToolCallWidget(tool, {})
                self._fake_output(w)
                with patch.object(ToolCallWidget, "app", new_callable=PropertyMock):
                    w.set_error(result)
                assert w._result_summary() == summary

    def test_result_summary_empty(self):
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        w = ToolCallWidget("execute", {})
        w._result_content = ""
        assert w._result_summary() == "done"


@pytest.mark.skipif(not _has_textual, reason="textual not installed")
@pytest.mark.parametrize(
    ("requests", "shown"),
    [
        ([("execute", {"command": "ls [a-z]*"})], ["ls [a-z]*"]),
        ([("execute", {"command": "make x " * 40})], ["make x " * 40]),
        (
            [
                (
                    "start_async_task",
                    {
                        "subagent_type": "a",
                        "description": "# Task\nCite [/p]\n" + "x " * 99,
                    },
                )
            ],
            ["a: # Task Cite [/p] " + "x " * 99],
        ),
        (
            [
                ("execute", {"command": "ls"}),
                ("delete", {"file_path": "/results/run-3"}),
            ],
            ["1. execute: ls", "2. delete: /results/run-3"],
        ),
    ],
)
async def test_approval_widget_shows_what_is_approved(requests, shown):
    from textual.app import App
    from textual.widgets import Static

    from EvoScientist.cli.widgets.approval_widget import ApprovalWidget

    class Host(App):
        def compose(self):
            yield ApprovalWidget([{"name": n, "args": a} for n, a in requests])

    app = Host()
    async with app.run_test():
        for line, text in zip(
            app.query(".approval-command").results(Static), shown, strict=True
        ):
            # What is on screen: a clipped or cut-off line would miss some of it.
            rows = [line.render_line(y).text for y in range(line.region.height)]
            assert " ".join(rows).split() == text.split()


@pytest.mark.skipif(not _has_textual, reason="textual not installed")
async def test_approval_keeps_its_options_on_screen_when_the_terminal_loses_focus():
    from textual import events
    from textual.app import App
    from textual.containers import VerticalScroll

    from EvoScientist.cli.widgets.approval_widget import ApprovalWidget

    class Host(App):
        def compose(self):
            with VerticalScroll():
                yield ApprovalWidget(
                    [{"name": "execute", "args": {"command": "make\n" * 60}}]
                )

    app = Host()
    async with app.run_test() as pilot:
        chat = app.query_one(VerticalScroll)
        chat.scroll_end(animate=False)
        await pilot.pause()
        app.post_message(events.AppBlur())
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        assert app.query_one(ApprovalWidget).has_focus
        assert chat.is_vertical_scroll_end


@pytest.mark.skipif(not _has_textual, reason="textual not installed")
@pytest.mark.parametrize("text", ["ls [a-z][A-Z]*", "dir [/s]"])
async def test_a_dialog_shows_the_text_as_it_is(text):
    """An approval's command, a question and its choices."""
    from textual.app import App

    from EvoScientist.cli.widgets.approval_widget import ApprovalWidget
    from EvoScientist.cli.widgets.ask_user_widget import AskUserWidget

    question = {
        "type": "multiple_choice",
        "question": text,
        "choices": [{"value": text}],
    }

    class Host(App):
        def compose(self):
            yield ApprovalWidget([{"name": "execute", "args": {"command": text}}])
            yield AskUserWidget([question])

    app = Host()
    async with app.run_test() as pilot:
        for _ in range(2):
            for part in (".approval-command", ".ask-question-text", ".ask-choice"):
                assert text in app.query(part).first().render_line(0).text
            app.query_one(AskUserWidget).action_move_down()  # writes them again
            await pilot.pause()


@unittest.skipUnless(_has_textual, "textual not installed")
class TestSubAgentWidget(unittest.TestCase):
    """SubAgentWidget construction and name display."""

    def test_display_name_truncation(self):
        from EvoScientist.cli.widgets.subagent_widget import SubAgentWidget

        long_desc = "A" * 100
        w = SubAgentWidget("agent", long_desc)
        name = w._display_name()
        assert len(name) < 100  # Should be truncated

    def test_update_name(self):
        from EvoScientist.cli.widgets.subagent_widget import SubAgentWidget

        w = SubAgentWidget("sub-agent")
        assert w._sa_name == "sub-agent"
        assert w._description == ""
        # Simulate name resolution
        w.update_name("planner-agent", "Plan the experiment")
        assert w.sa_name == "planner-agent"
        assert w._description == "Plan the experiment"
        assert "planner-agent" in w._display_name()
        assert "Plan the experiment" in w._display_name()

    def test_update_name_preserves_description(self):
        from EvoScientist.cli.widgets.subagent_widget import SubAgentWidget

        w = SubAgentWidget("sub-agent", "existing desc")
        w.update_name("research-agent")
        assert w._sa_name == "research-agent"
        # Empty description should not overwrite existing
        assert w._description == "existing desc"

    def test_complete_tool_routes_by_id_and_dedups(self):
        """Result delivery must use tool_call_id so concurrent same-name tools
        don't leave orphans that get marked ``interrupted`` at finalize time.
        Also, repeat deliveries must not inflate ``_completed_ids``.
        """
        from EvoScientist.cli.widgets.subagent_widget import SubAgentWidget
        from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget

        class _FakeToolWidget(ToolCallWidget):
            def set_success(self, content):
                self._status = "success"
                self._result_content = content

            def set_error(self, content):
                self._status = "error"
                self._result_content = content

        sa = SubAgentWidget("code-agent")
        sa._update_visibility = lambda: None  # skip mount-dependent render

        tw_a = _FakeToolWidget("execute", {"cmd": "a"}, "id_A")
        tw_b = _FakeToolWidget("execute", {"cmd": "b"}, "id_B")
        sa._tool_widgets["id_A"] = tw_a
        sa._tool_widgets["id_B"] = tw_b
        sa._running_ids = ["id_A", "id_B"]

        # Out-of-order delivery: result for B arrives first.
        sa.complete_tool("execute", "out B", True, tool_id="id_B")
        assert tw_b._status == "success"
        assert tw_a._status == "running"
        assert sa._completed_ids == ["id_B"]
        assert sa._running_ids == ["id_A"]

        # Duplicate delivery for id_B must not inflate counts.
        sa.complete_tool("execute", "out B dup", True, tool_id="id_B")
        assert sa._completed_ids == ["id_B"]

        # Now id_A finishes normally.
        sa.complete_tool("execute", "out A", True, tool_id="id_A")
        assert tw_a._status == "success"
        assert sa._completed_ids == ["id_B", "id_A"]
        assert sa._running_ids == []


class TestClipboardPaste(unittest.TestCase):
    """Test clipboard paste functionality."""

    def test_get_clipboard_text_with_pyperclip_mock(self):
        """get_clipboard_text should use pyperclip when available."""
        from unittest.mock import MagicMock, patch

        from EvoScientist.cli import clipboard

        mock_pyperclip = MagicMock()
        mock_pyperclip.paste.return_value = "mocked text"

        # get_clipboard_text imports pyperclip on each call.
        with patch.dict("sys.modules", {"pyperclip": mock_pyperclip}):
            result = clipboard.get_clipboard_text()
            # pyperclip.paste was called
            mock_pyperclip.paste.assert_called_once()
            assert result == "mocked text"

    def test_get_clipboard_text_fallback_to_native(self):
        """get_clipboard_text should fall back to native when pyperclip unavailable."""
        from unittest.mock import patch

        from EvoScientist.cli import clipboard

        with patch.dict("sys.modules", {"pyperclip": None}):
            # Should not raise, returns None or string
            result = clipboard.get_clipboard_text()
            assert result is None or isinstance(result, str)


@unittest.skipUnless(_has_textual, "textual not installed")
class TestCompletionLogic(unittest.TestCase):
    """Unit tests for slash-command completion and TAB-key handling.

    The completion methods live on EvoTextualInteractiveApp but require a
    running Textual pilot to instantiate normally.  We use a lightweight
    stub that reimplements only the state fields and wires query_one() to
    return fake widget objects, letting us exercise the pure logic without
    starting the full TUI.
    """

    # ------------------------------------------------------------------
    # Stub infrastructure
    # ------------------------------------------------------------------

    def _make_app(self, comp_items=None, comp_index=-1):
        """Return a stub app-like object with completion state."""

        # Fake Input widget -------------------------------------------------
        class _FakeInput:
            def __init__(self):
                self.value = ""
                self.cursor_position = 0

            def focus(self):
                self._focused = True

        # Fake Static widget ------------------------------------------------
        class _FakeStatic:
            def __init__(self):
                self.display = False
                self._content = None

            def update(self, content):
                self._content = content

        fake_input = _FakeInput()
        fake_completions = _FakeStatic()

        # Widget registry -----------------------------------------------
        _widgets = {
            ("#prompt", None): fake_input,
            ("#completions", None): fake_completions,
        }

        # Build stub --------------------------------------------------------
        class _StubApp:
            """Minimal stub that shares the real completion method bodies."""

            def __init__(self):
                from EvoScientist.commands._completion_engine import CompletionCandidate

                self._comp_items = []
                for item in comp_items or []:
                    if hasattr(item, "replace_start"):
                        self._comp_items.append(item)
                    else:
                        text, desc = item[0], item[1]
                        self._comp_items.append(
                            CompletionCandidate(
                                text=text,
                                description=desc,
                                replace_start=0,
                                replace_end=0,
                            )
                        )
                self._comp_index: int = comp_index
                self._comp_base: str = ""
                self._fake_input = fake_input
                self._fake_completions = fake_completions

            def query_one(self, selector, widget_type=None):
                if "prompt" in selector:
                    return fake_input
                if "completions" in selector:
                    return fake_completions
                raise KeyError(f"Unknown selector: {selector!r}")

            # ---- copy real method bodies verbatim ----

            def action_tab_complete(self):
                comp_widget = self.query_one("#completions")
                if not (comp_widget.display and self._comp_items):
                    self.query_one("#prompt").focus()
                    return
                if self._comp_index < 0:
                    self._comp_index = 0
                self._render_completions()
                self._apply_selected_completion()
                selected = self._comp_items[self._comp_index]
                is_file_dir = selected.text.startswith("@") and selected.text.rstrip(
                    '"'
                ).endswith("/")
                if is_file_dir:
                    return
                if selected.text.startswith("@"):
                    self._hide_completions()

            def _apply_selected_completion(self):
                candidate = self._comp_items[self._comp_index]
                prompt = self.query_one("#prompt")
                if candidate.text.startswith("@"):
                    is_dir = candidate.text.rstrip('"').endswith("/")
                    suffix = "" if is_dir else " "
                    prompt.value = candidate.text + suffix
                else:
                    prompt.value = self._comp_base + candidate.text + " "
                prompt.cursor_position = len(prompt.value)
                self._render_completions()

            def _hide_completions(self):
                self._comp_items = []
                self._comp_index = -1
                self.query_one("#completions").display = False

            def _render_completions(self):
                from EvoScientist.cli.tui_interactive import _render_completion_text

                comp_widget = self.query_one("#completions")
                comp_widget.update(
                    _render_completion_text(self._comp_items, self._comp_index, 15)
                )

            def on_key(self, key: str):
                comp_widget = self.query_one("#completions")
                if not (comp_widget.display and self._comp_items):
                    return False
                if key == "enter" and self._comp_index >= 0:
                    self._hide_completions()
                    return True
                return False

        return _StubApp()

    # ------------------------------------------------------------------
    # action_tab_complete
    # ------------------------------------------------------------------

    def test_tab_complete_cycles_forward(self):
        """TAB with completions visible should advance the selection index."""
        items = [("/resume", "desc1"), ("/run", "desc2"), ("/reset", "desc3")]
        app = self._make_app(comp_items=items, comp_index=-1)
        app._fake_completions.display = True

        app.action_tab_complete()
        assert app._comp_index == 0
        assert app._fake_input.value == "/resume "

    # ------------------------------------------------------------------
    # compute_completions (shared engine)
    # ------------------------------------------------------------------

    def test_engine_non_slash_returns_empty(self):
        from EvoScientist.commands._completion_engine import compute_completions

        result = compute_completions("hello", 5)
        assert result.kind == "empty"

    def test_engine_exact_subcommand_with_trailing_space_hides(self):
        """When the user has typed the full subcommand plus a trailing
        space (``/mcp list ``), the engine must also hide.  Without this
        guard Tab oscillates between adding and removing the trailing
        whitespace.
        """
        from EvoScientist.commands._completion_engine import compute_completions

        result = compute_completions("/mcp list ", 10)
        assert result.kind == "empty"
        assert result.candidates == []

    def test_engine_three_parts_hides(self):
        from EvoScientist.commands._completion_engine import compute_completions

        result = compute_completions("/mcp list a", 11)
        assert result.kind == "empty"

    def test_engine_non_subcommand_cmd_hides(self):
        from EvoScientist.commands._completion_engine import compute_completions

        result = compute_completions("/help ", 6)
        assert result.kind == "empty"

    def test_engine_subcommand_replace_range(self):
        from EvoScientist.commands._completion_engine import compute_completions

        result = compute_completions("/mcp lis", 8)
        assert result.candidates[0].replace_start == 5
        assert result.candidates[0].replace_end == 8

        result = compute_completions("/mcp ", 5)
        assert result.candidates[0].replace_start == 5
        assert result.candidates[0].replace_end == 5

    def test_engine_subcommand_trailing_space_excludes_space_from_range(self):
        """When the user has typed a partial subcommand prefix + a
        trailing space (e.g. ``/mcp a ``), the engine's replace range
        must exclude the trailing space — otherwise the apply step
        would produce a double space (``/mcp add  ``).
        """
        from EvoScientist.commands._completion_engine import compute_completions

        text = "/mcp a "
        result = compute_completions(text, len(text))  # cursor at end
        assert result.candidates
        for c in result.candidates:
            # ``replace_start`` must point to the start of the partial
            # ``a`` (position 5) so that ``_comp_base`` = ``/mcp ``.
            assert c.replace_start == 5

    # ------------------------------------------------------------------
    # on_key  (enter only — up/down handled by priority bindings)
    # ------------------------------------------------------------------

    def test_on_key_enter_hides_completions_when_selected(self):
        items = [("/resume", "d1")]
        app = self._make_app(comp_items=items, comp_index=0)
        app._fake_completions.display = True

        handled = app.on_key("enter")
        assert handled is True
        assert app._fake_completions.display is False
        assert app._comp_items == []


@unittest.skipUnless(_has_textual, "textual not installed")
class TestModelPickerWidgetOllama(unittest.TestCase):
    """ModelPickerWidget Ollama fallback: sentinel row renders under the
    ollama group, selecting it enters free-text input mode, Enter confirms
    with ``Picked(typed, "ollama")``, Esc returns to list, and filtering
    never hides the sentinel."""

    def _make_widget(self, entries=None, *, current_model=None):
        """Build a widget with a mix of providers + the sentinel row.

        When ``entries`` is ``None``, a default mix (anthropic + one ollama
        model + sentinel) is used. When provided, it fully replaces the
        default — callers that need extra rows should pass the complete list.
        """
        from unittest.mock import MagicMock

        from EvoScientist.cli.widgets.model_picker import (
            _CUSTOM_OLLAMA_ID,
            ModelPickerWidget,
        )

        if entries is None:
            entries = [
                ("claude-sonnet-4-6", "claude-sonnet-4-6", "anthropic"),
                ("llama3.3", "llama3.3", "ollama"),
                ("Custom Ollama model...", _CUSTOM_OLLAMA_ID, "ollama"),
            ]
        w = ModelPickerWidget(entries, current_model=current_model)
        # Stub out Textual-dependent side effects so we can drive actions
        # directly (follows the module's "no pilot" test pattern).
        w.post_message = MagicMock()
        w.focus = MagicMock()
        # Fake the Input child — real one requires a mounted app.
        custom_input = MagicMock()
        custom_input.value = ""
        custom_input.display = False
        w._custom_input = custom_input
        return w

    def _sentinel_index(self, widget):
        from EvoScientist.cli.widgets.model_picker import _CUSTOM_OLLAMA_ID

        for i, item in enumerate(widget._items):
            if item["type"] == "model" and item.get("model_id") == _CUSTOM_OLLAMA_ID:
                return i
        raise AssertionError(f"sentinel not found in items: {widget._items}")

    def test_sentinel_rendered_under_ollama_group(self):
        w = self._make_widget()
        # The sentinel must be grouped under an "ollama" header.
        headers = [i["label"] for i in w._items if i["type"] == "header"]
        assert "ollama" in headers

    def test_selecting_regular_row_posts_picked(self):
        """Baseline: non-sentinel selection still works."""
        from EvoScientist.cli.widgets.model_picker import ModelPickerWidget

        w = self._make_widget()
        # Find the claude row
        claude_idx = next(
            i
            for i, item in enumerate(w._items)
            if item["type"] == "model" and item["name"] == "claude-sonnet-4-6"
        )
        w._selected = claude_idx
        w.action_select()
        assert w._mode == "list"
        msgs = [c.args[0] for c in w.post_message.call_args_list]
        assert any(
            isinstance(m, ModelPickerWidget.Picked)
            and m.name == "claude-sonnet-4-6"
            and m.provider == "anthropic"
            for m in msgs
        )

    def test_selecting_sentinel_enters_input_mode(self):
        w = self._make_widget()
        w._selected = self._sentinel_index(w)
        w.action_select()

        assert w._mode == "input"
        assert w._custom_input.display is True
        w._custom_input.focus.assert_called_once()
        # Entering input mode must NOT post any message — the user hasn't
        # submitted anything yet.
        w.post_message.assert_not_called()

    def test_enter_with_typed_name_posts_picked(self):
        from EvoScientist.cli.widgets.model_picker import ModelPickerWidget

        w = self._make_widget()
        w._mode = "input"
        w._custom_input.value = "qwen3-coder-next"
        w._custom_input.display = True

        w.action_select()

        msgs = [c.args[0] for c in w.post_message.call_args_list]
        picked = [m for m in msgs if isinstance(m, ModelPickerWidget.Picked)]
        assert len(picked) == 1
        assert picked[0].name == "qwen3-coder-next"
        assert picked[0].provider == "ollama"

    def test_enter_with_empty_input_is_noop(self):
        for value in ("", "   \t "):
            w = self._make_widget()
            w._mode = "input"
            w._custom_input.value = value

            w.action_select()

            w.post_message.assert_not_called()
            # Still in input mode — user can keep typing or Esc out.
            assert w._mode == "input"

    def test_esc_in_input_mode_returns_to_list(self):
        from EvoScientist.cli.widgets.model_picker import ModelPickerWidget

        w = self._make_widget()
        w._mode = "input"
        w._custom_input.value = "partial"
        w._custom_input.display = True

        w.action_cancel()

        assert w._mode == "list"
        assert w._custom_input.display is False
        assert w._custom_input.value == ""
        # No Cancelled message — Esc from input returns to list, not closes.
        cancelled = [
            c.args[0]
            for c in w.post_message.call_args_list
            if isinstance(c.args[0], ModelPickerWidget.Cancelled)
        ]
        assert cancelled == []

    def test_esc_in_list_mode_cancels(self):
        from EvoScientist.cli.widgets.model_picker import ModelPickerWidget

        w = self._make_widget()
        w._mode = "list"
        w.action_cancel()
        msgs = [c.args[0] for c in w.post_message.call_args_list]
        assert any(isinstance(m, ModelPickerWidget.Cancelled) for m in msgs)

    def test_up_in_input_mode_exits_to_list(self):
        w = self._make_widget()
        w._mode = "input"
        w._custom_input.display = True

        w.action_move_up()

        assert w._mode == "list"
        assert w._custom_input.display is False

    def test_down_in_input_mode_absorbed(self):
        w = self._make_widget()
        w._mode = "input"
        before_selected = w._selected
        w._custom_input.display = True

        w.action_move_down()

        # State unchanged — key was absorbed.
        assert w._mode == "input"
        assert w._custom_input.display is True
        assert w._selected == before_selected

    def test_backspace_in_input_mode_no_filter_change(self):
        w = self._make_widget()
        w._mode = "input"
        w._filter_text = "foo"

        w.action_backspace()

        # Input widget handles its own backspace — filter unchanged.
        assert w._filter_text == "foo"

    def test_printable_key_in_input_mode_does_not_filter(self):
        from unittest.mock import MagicMock

        w = self._make_widget()
        w._mode = "input"
        w._filter_text = ""

        event = MagicMock()
        event.key = "a"
        event.character = "a"

        w.on_key(event)

        assert w._filter_text == ""

    def test_duplicate_sentinels_collapsed(self):
        """Defense-in-depth: even if callers pass two sentinel rows (state
        reuse, stale merges), only one "Custom Ollama model..." renders."""
        from EvoScientist.cli.widgets.model_picker import (
            _CUSTOM_OLLAMA_ID,
            _build_items,
        )

        entries = [
            ("claude-sonnet-4-6", "claude-sonnet-4-6", "anthropic"),
            ("Custom Ollama model...", _CUSTOM_OLLAMA_ID, "ollama"),
            ("Custom Ollama model...", _CUSTOM_OLLAMA_ID, "ollama"),
            ("Custom Ollama model...", _CUSTOM_OLLAMA_ID, "ollama"),
        ]
        items = _build_items(entries)
        sentinel_rows = [
            i
            for i in items
            if i["type"] == "model" and i.get("model_id") == _CUSTOM_OLLAMA_ID
        ]
        assert len(sentinel_rows) == 1, f"duplicate sentinels rendered: {items}"

    def test_sentinel_survives_filter(self):
        """The Custom Ollama row is the user's escape hatch — filtering
        must never hide it."""
        from EvoScientist.cli.widgets.model_picker import (
            _CUSTOM_OLLAMA_ID,
            _build_items,
        )

        entries = [
            ("claude-sonnet-4-6", "claude-sonnet-4-6", "anthropic"),
            ("llama3.3", "llama3.3", "ollama"),
            ("Custom Ollama model...", _CUSTOM_OLLAMA_ID, "ollama"),
        ]
        # A filter that matches NOTHING in the normal entries.
        items = _build_items(entries, filter_text="zzzzzz")
        sentinel_rows = [
            i
            for i in items
            if i["type"] == "model" and i.get("model_id") == _CUSTOM_OLLAMA_ID
        ]
        assert len(sentinel_rows) == 1, f"sentinel hidden by filter: {items}"

    def test_on_input_submitted_routes_to_submit(self):
        """Belt-and-suspenders: Enter fired inside the Input widget should
        be handled the same way as action_select in input mode."""
        from unittest.mock import MagicMock

        from EvoScientist.cli.widgets.model_picker import ModelPickerWidget

        w = self._make_widget()
        w._mode = "input"
        w._custom_input.value = "mymodel"

        event = MagicMock()
        event.input = w._custom_input  # the Input child we stubbed

        w.on_input_submitted(event)

        event.stop.assert_called_once()
        msgs = [c.args[0] for c in w.post_message.call_args_list]
        picked = [m for m in msgs if isinstance(m, ModelPickerWidget.Picked)]
        assert len(picked) == 1
        assert picked[0].name == "mymodel"
        assert picked[0].provider == "ollama"


if __name__ == "__main__":
    unittest.main()
