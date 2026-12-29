"""Where the chat stands: at its newest line, unless the user scrolled away."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("textual")

from langchain_core.messages import AIMessage, HumanMessage
from textual.events import (
    MouseDown,
    MouseMove,
    MouseScrollDown,
    MouseScrollUp,
    MouseUp,
)
from textual.widget import Widget
from textual.widgets import Static

from EvoScientist.cli.channel import ChannelMessage, _register_channel_request
from EvoScientist.cli.widgets.ask_user_widget import AskUserWidget
from EvoScientist.cli.widgets.compact_summary_widget import CompactSummaryWidget
from EvoScientist.cli.widgets.summarization_widget import SummarizationWidget
from EvoScientist.cli.widgets.thinking_widget import ThinkingWidget
from EvoScientist.cli.widgets.tool_call_widget import ToolCallWidget
from EvoScientist.mcp.registry import MCPServerEntry
from tests.fakes.common import FakeGraphGateway, FakeThreadStore
from tests.fakes.tui import (
    DONE,
    GatedStream,
    capture_app,
    finish_turns,
    prepare_app,
    run_gated,
    submit,
)

# The banner and a short turn fit, but not with a picker or the completions open.
SIZE = (80, 36)
SHORT = {"type": "text", "content": "line\n\n"}
LONG = {"type": "text", "content": "line\n\n" * 40}
LINES = "line\n" * 40
# These fit until a scrollbar takes its two columns.
WIDE = ("w" * 72 + "\n") * 20
EDIT = {"path": "f", "old_string": LINES, "new_string": "row\n" * 40}
HINT = "New content below"


def _tool(name: str, args: dict, result: str) -> list[dict]:
    call = {"name": name, "id": "call-1"}
    return [
        {"type": "tool_call", "args": args, **call},
        {"type": "tool_result", "content": result, "success": True, **call},
    ]


def _in_subagent(events: list[dict]) -> list[dict]:
    agent = {"instance_id": "a-1", "subagent": "code-agent", "tool_call_id": "task-1"}
    return [
        {"type": "subagent_start", "name": "code-agent", **agent},
        *({**event, "type": f"subagent_{event['type']}", **agent} for event in events),
        {"type": "subagent_end", "name": "code-agent", **agent},
    ]


def _status(app) -> str:
    return str(app.query_one("#status").render())


async def _wait(condition, step=0.01) -> None:
    """Wait for *condition*. Unlike the pilot, don't wait for the widgets' queues."""
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(step)


async def _until(pilot, condition) -> None:
    """Wait for *condition*, then for the layout to settle."""
    await _wait(condition)
    await pilot.pause()


async def _mouse(pilot, widget, *events, offset=(2, 1)) -> None:
    # A busy machine may not have laid it out yet.
    await _wait(lambda: widget.region)
    x, y = widget.region.offset + offset
    for event in events:
        await pilot.pause(0.05)
        pilot.app.post_message(event(None, x, y, 0, 0, 1, False, False, False, x, y))


async def _click(pilot, widget, offset=(2, 1)) -> None:
    """A person's click: the app has been idle, so it repaints before the new layout."""
    await _mouse(pilot, widget, MouseMove, MouseDown, MouseUp, offset=offset)


def _hold(widgets) -> asyncio.Event:
    """Keep *widgets* from their queues until the event, or 20 s if the test fails."""
    turn = asyncio.Event()
    asyncio.get_running_loop().call_later(20, turn.set)
    for widget in widgets:
        widget.call_later(turn.wait)
    return turn


async def _toggle(pilot, box) -> asyncio.Event:
    """Click *box*, and return before its new layout. Its output waits for the event."""
    collapsed = box._collapsed
    await _click(pilot, box, (2, 0))
    turn = _hold(box.query(".tool-output"))
    await _wait(lambda: box._collapsed != collapsed, step=0)
    return turn


def _each_layout(app, look) -> list:
    """What *look* sees after every layout from now on."""
    seen = []
    app.screen.screen_layout_refresh_signal.subscribe(
        app.query_one("#chat"), lambda _: seen.append(look()), immediate=True
    )
    return seen


@pytest.mark.parametrize(
    "answer",
    [(SHORT, "fits", LONG, "grew", SHORT), (LONG,)],
    ids=["in-parts", "at-once"],
)
async def test_an_answer_that_outgrows_the_window_is_followed(
    monkeypatch, workspace, answer
):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = app.query_one("#chat")
        gated = GatedStream(*answer, DONE)
        await run_gated(app, workspace, gated)
        if "fits" in answer:
            await gated.chat_at(app, pilot, "fits")
            assert chat.scroll_y == chat.scroll_target_y == chat.max_scroll_y == 0
            gated.go_on("fits")
            await _until(pilot, lambda: chat.max_scroll_y)
            assert chat.is_vertical_scroll_end
            gated.go_on("grew")
        await finish_turns(app, pilot)
        await _until(pilot, lambda: chat.max_scroll_y)
        assert chat.is_vertical_scroll_end


@pytest.mark.parametrize("key", ["pagedown", "end"])
async def test_scrolling_up_holds_the_view_until_the_user_returns(
    monkeypatch, workspace, key
):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = app.query_one("#chat")
        gated = GatedStream(LONG, "long", SHORT, "scrolled up", SHORT, "back", DONE)
        await run_gated(app, workspace, gated)
        await gated.chat_at(app, pilot, "long")
        await _until(pilot, lambda: chat.scroll_y)
        assert HINT not in _status(app)
        # New lines arrive before the view has started to move.
        starting = {"duration": 60, "easing": "round", "immediate": True}
        end = chat.max_scroll_y
        chat.scroll_to(y=end - 10, **starting)
        gated.go_on("long")
        await _until(pilot, lambda: chat.max_scroll_y > end)
        await chat.stop_animation("scroll_y")
        await _until(pilot, lambda: HINT in _status(app))
        assert chat.vertical_scrollbar.position == chat.scroll_y == end - 10

        chat.focus()
        await pilot.pause()
        start, end = chat.scroll_y, chat.max_scroll_y
        pressing = asyncio.create_task(pilot.press(key))
        await _until(pilot, lambda: chat.scroll_y > start)
        gated.go_on("scrolled up")
        await pressing
        await _until(pilot, lambda: chat.max_scroll_y > end)
        assert chat.is_vertical_scroll_end
        await _until(pilot, lambda: HINT not in _status(app))
        gated.go_on("back")
        await finish_turns(app, pilot)


@pytest.mark.parametrize(
    "event",
    [{"type": "model_retry"}, _tool("execute", {}, "")[0]],
    ids=["retry", "tool"],
)
async def test_the_hint_needs_something_new(monkeypatch, workspace, event):
    """Not while the model only thinks, or once the turn is over."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = app.query_one("#chat")
        await chat.mount(Static(LINES))
        gated = GatedStream("thinking", event, "waited", DONE)
        await run_gated(app, workspace, gated)
        await gated.chat_at(app, pilot, "thinking")
        chat.scroll_home(animate=False, immediate=True)
        before = _status(app)
        await _until(pilot, lambda: _status(app) != before)
        assert HINT not in _status(app)
        gated.go_on("thinking")
        await _until(pilot, lambda: HINT in _status(app))
        gated.go_on("waited")
        await finish_turns(app, pilot)
        assert HINT not in _status(app)


async def test_selecting_text_past_the_top_edge_scrolls_up(monkeypatch, workspace):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = app.query_one("#chat")
        await run_gated(app, workspace, GatedStream(LONG, DONE))
        await finish_turns(app, pilot)
        await _until(pilot, lambda: chat.scroll_y)
        end = chat.max_scroll_y
        x, top = chat.content_region.offset
        await pilot.mouse_down(offset=(x, top + 10))
        # The pilot's own moves have no direction, which the scrolling needs.
        app.post_message(MouseMove(None, x, top, 0, -10, 1, False, False, False))
        await _until(pilot, lambda: chat.scroll_y < end - 10)


@pytest.mark.parametrize(
    ("kind", "events"),
    [
        (ToolCallWidget, _in_subagent(_tool("read_file", {}, LINES))),
        (ToolCallWidget, _tool("read_file", {}, WIDE)),
        (ToolCallWidget, _tool("edit_file", EDIT, "ok")),
        (ThinkingWidget, [{"type": "thinking", "content": LINES}]),
        (SummarizationWidget, [{"type": "summarization", "content": LINES}]),
        (CompactSummaryWidget, []),
    ],
    ids=["nested", "wide", "diff", "thinking", "summary", "compacted"],
)
async def test_a_box_opens_and_closes_at_its_start(
    monkeypatch, workspace, kind, events
):
    app = await capture_app(monkeypatch, workspace, show_thinking=True)
    async with app.run_test(size=SIZE) as pilot:
        chat = app.query_one("#chat")
        await run_gated(app, workspace, GatedStream(*events, SHORT, DONE))
        await finish_turns(app, pilot)
        if kind is CompactSummaryWidget:
            await chat.mount(CompactSummaryWidget(LINES))
            await pilot.pause()
        box, top = app.query_one(kind), chat.content_region.y
        thumb = chat.vertical_scrollbar

        def at_its_start() -> bool:
            return box.region.y >= top and thumb.position == chat.scroll_y

        turn = await _toggle(pilot, box)
        drawn = _each_layout(app, lambda: (box.size.height > 40, at_its_start()))
        # A new line can get its layout before the box does.
        await chat.mount(Static("line"))
        await _wait(lambda: drawn)
        turn.set()
        await _until(pilot, lambda: box.size.height > 40 and box.region.y == top)
        assert (True, False) not in drawn, "it was drawn elsewhere first"

        await chat.mount(Static(LINES))
        chat.scroll_up(animate=False, immediate=True)
        await _until(pilot, lambda: box.region.y == top + 1)
        # The click ends the user's way down.
        down = {"duration": 60, "easing": "round", "immediate": True}
        chat.scroll_to(y=chat.max_scroll_y - 1, **down)
        await _click(pilot, box, (2, 10))
        await _until(pilot, lambda: box.size.height < 40)
        assert box.region.y == top
        assert not app.animator.is_being_animated(chat, "scroll_y")


async def test_the_last_box_of_a_long_chat(monkeypatch, workspace):
    """The user opens it on the way down, and closes it on the way up."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, box = app.query_one("#chat"), ToolCallWidget("read_file", {}, "call-1")
        chat.anchor()
        await chat.mount(Static(LINES), box)
        box.set_success(LINES)
        await _until(pilot, lambda: chat.scroll_y)
        end = chat.max_scroll_y
        chat.scroll_up(animate=False, immediate=True)
        await pilot.pause()
        turn = await _toggle(pilot, box)
        drawn = _each_layout(app, lambda: (box.size.height > 40, box.region.y))
        # The box gets its new size right after a step on the way.
        almost = {"duration": 60, "easing": lambda t: 0.9, "immediate": True}
        chat.scroll_to(y=chat.max_scroll_y, **almost)
        await _wait(lambda: drawn)
        turn.set()
        await _until(pilot, lambda: box.size.height > 40)
        assert box.region.y == chat.content_region.y
        assert chat.vertical_scrollbar.position == chat.scroll_y

        # The view is on its way up, but still past the end of a chat with a closed box.
        above = {"duration": 60, "easing": "round", "immediate": True}
        chat.scroll_to(y=end - 1, **above)
        drawn.clear()
        await _click(pilot, box, (2, 10))
        await _until(pilot, lambda: box.size.height < 40)
        assert chat.is_vertical_scroll_end
        closed = {y for is_open, y in drawn if not is_open}
        assert len(closed) == 1, "an empty window was shown first"


async def test_closing_a_box_in_a_short_chat_shows_its_top(monkeypatch, workspace):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, box = app.query_one("#chat"), CompactSummaryWidget(LINES)
        chat.anchor()
        await chat.mount(box)
        await pilot.pause()
        await _click(pilot, box)
        await _until(pilot, lambda: box.size.height > 40)
        banner = chat.children[0]
        drawn = _each_layout(app, lambda: (box.size.height > 40, banner.region.y))
        await _click(pilot, box)
        await _until(pilot, lambda: box.size.height < 40)
        closed = {y for is_open, y in drawn if not is_open}
        assert closed == {chat.content_region.y}


@pytest.mark.parametrize(
    ("cut", "asked"), [(-5, False), (1, True)], ids=["start-in-view", "question-open"]
)
async def test_a_box_opens_in_place_when_the_user_scrolled_up(
    monkeypatch, workspace, cut, asked
):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, box = app.query_one("#chat"), CompactSummaryWidget(LINES)
        dialog = AskUserWidget([{"question": "Continue?"}])
        chat.anchor()
        await chat.mount(box, Static(LINES), *[dialog][:asked])
        await _until(pilot, lambda: chat.scroll_y)
        if asked:
            dialog.open(draft=False)
        place = box.virtual_region.y + cut
        chat.scroll_to(y=place, animate=False, immediate=True)
        await _until(pilot, lambda: chat.scroll_y == place)
        await _click(pilot, box)
        await _until(pilot, lambda: box.size.height > 40)
        await pilot.pause()
        assert chat.scroll_y == place


async def test_a_box_that_keeps_its_size_leaves_the_view_alone(monkeypatch, workspace):
    """New lines are followed at once, and a user who scrolls away stays there."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, box = app.query_one("#chat"), CompactSummaryWidget("one line")
        chat.anchor()
        await chat.mount(Static(LINES), box)
        await _until(pilot, lambda: chat.scroll_y)
        end = chat.max_scroll_y
        at_end = _each_layout(app, lambda: chat.is_vertical_scroll_end)
        await _toggle(pilot, box)
        await chat.mount(Static(LINES))
        await _until(pilot, lambda: chat.max_scroll_y > end)
        assert all(at_end)
        chat.scroll_to(y=end, animate=False, immediate=True)
        await pilot.pause()
        await _toggle(pilot, box)
        below = box.virtual_region.bottom
        chat.scroll_to(y=below, animate=False, immediate=True)
        await pilot.pause()
        box.styles.height = 5
        await _until(pilot, lambda: box.size.height == 5)
        assert chat.scroll_y == below


@pytest.mark.parametrize("before", [True, False], ids=["before", "meanwhile"])
async def test_a_dialog_stays_in_view_when_a_box_opens(monkeypatch, workspace, before):
    """It waits for an answer."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, box = app.query_one("#chat"), CompactSummaryWidget(LINES)
        dialog = AskUserWidget([{"question": "Continue?"}])
        chat.anchor()
        await chat.mount(box, *[dialog][:before])
        if before:
            dialog.open(draft=False)
        await pilot.pause()
        in_view = _each_layout(app, lambda: chat.can_view_entire(dialog))
        await _toggle(pilot, box)
        if not before:
            await chat.mount(dialog)
            dialog.open(draft=False)
        await _until(pilot, lambda: box.size.height > 40)
        await pilot.pause()
        assert all(in_view if before else in_view[-1:])


async def _long_chat(pilot) -> Widget:
    """Rows to scroll through. The view is at the end, and followed."""
    chat = pilot.app.query_one("#chat")
    chat.anchor()
    await chat.mount(Static("line\n" * 80))
    await _until(pilot, lambda: chat.scroll_y)
    return chat


@pytest.mark.parametrize(
    ("start", "goal", "notch"),
    [(-20, -30, MouseScrollUp), (-30, -20, MouseScrollDown), (-10, 0, MouseScrollUp)],
    ids=["up", "down", "to-the-end"],
)
async def test_a_wheel_notch_goes_on_from_where_a_glide_was_heading(
    monkeypatch, workspace, start, goal, notch
):
    """*start* and *goal* are counted from the end of the chat."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = await _long_chat(pilot)
        end, step = chat.max_scroll_y, app.scroll_sensitivity_y
        halfway = {"duration": 60, "easing": lambda t: 0.5}
        place = end + goal + (-step if notch is MouseScrollUp else step)
        chat.scroll_to(y=end + start, animate=False, immediate=True)
        with app.batch_update():  # holds the layout, which ends a glide to the end
            chat.scroll_to(y=end + goal, **halfway, immediate=True)
            await _wait(lambda: chat.scroll_y == end + (start + goal) / 2)
            await _mouse(pilot, chat, notch)
            await _wait(lambda: chat.scroll_y == place)
        await chat.mount(Static("line"))
        await _until(pilot, lambda: chat.max_scroll_y > end)
        assert chat.scroll_y == place


async def test_page_down_moves_by_a_page(monkeypatch, workspace):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = await _long_chat(pilot)
        chat.scroll_home(animate=False, immediate=True)
        chat.action_page_down()
        await chat.wait_for_refresh()
        await pilot.wait_for_scheduled_animations()
        assert chat.scroll_y == chat.container_size.height


@pytest.mark.parametrize(("key", "above"), [("scroll_end", 1), ("page_down", 0)])
async def test_a_key_right_after_page_up_gets_back_to_the_end(
    monkeypatch, workspace, key, above
):
    """The view starts *above* rows from the end. Only at the end does Page Down do
    what End does."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = await _long_chat(pilot)
        chat.scroll_to(y=chat.max_scroll_y - above, animate=False, immediate=True)
        chat.action_page_up()
        getattr(chat, f"action_{key}")()
        await chat.wait_for_refresh()
        await pilot.wait_for_scheduled_animations()
        assert chat.is_vertical_scroll_end


async def test_page_down_right_after_end_stays_at_the_end(monkeypatch, workspace):
    """A layout is due for more than a page, and comes ahead of the keys' turn."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = await _long_chat(pilot)
        end = chat.max_scroll_y
        chat.scroll_home(animate=False, immediate=True)
        with app.batch_update():
            await chat.mount(Static("line\n" * 80))
            await pilot.pause()
            chat.action_scroll_end()
            chat.action_page_down()
        await _until(pilot, lambda: chat.max_scroll_y > end)
        await pilot.wait_for_scheduled_animations()
        assert chat.is_vertical_scroll_end


async def test_the_end_is_drawn_when_a_layout_gets_there_first(monkeypatch, workspace):
    """The status line can need one as the End key, or an approval, scrolls there."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, text, crops, places = app.query_one("#chat"), Static(LINES), [], []
        thumb, lines = chat.vertical_scrollbar, text.render_lines
        render = thumb.render
        text.render_lines = lambda crop: crops.append(crop) or lines(crop)
        thumb.render = lambda: places.append(thumb.position) or render()
        await chat.mount(text)
        chat.anchor()
        await _until(pilot, lambda: chat.scroll_y)
        await chat.wait_for_refresh()

        chat.scroll_home(animate=False, immediate=True)
        await pilot.pause()
        app.query_one("#status").refresh(repaint=False, layout=True)
        chat.action_scroll_end()
        await _wait(lambda: crops[-1].bottom == text.size.height)

        chat.scroll_home(animate=False, immediate=True)
        await pilot.pause()
        app.query_one("#status").refresh(repaint=False, layout=True)
        chat.scroll_end(animate=False)
        await _wait(lambda: places[-1] == chat.max_scroll_y)


@pytest.mark.parametrize(
    ("answer", "above", "followed"),
    [(SHORT, 0, True), (LONG, 0, True), (LONG, -1, True), (LONG, 5, False)],
    ids=["fits-again", "at-the-end-again", "past-the-end", "still-above"],
)
async def test_closing_the_completions_can_bring_the_end_back(
    monkeypatch, workspace, answer, above, followed
):
    """They take up a part of the window. The user scrolls up before, and is on the
    way back when they close."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, prompt = app.query_one("#chat"), app.query_one("#prompt")
        gated = GatedStream(answer, "answered", LONG, DONE)
        await run_gated(app, workspace, gated)
        await gated.chat_at(app, pilot, "answered")
        await _until(pilot, lambda: answer is SHORT or chat.max_scroll_y)
        end = chat.max_scroll_y
        chat.scroll_to(y=end - above, animate=False, immediate=True)
        prompt.value = "/"
        await _until(pilot, lambda: chat.max_scroll_y > end)
        assert chat.scroll_y == (chat.max_scroll_y if followed else end - above)
        chat.scroll_to(y=end - 10, animate=False, immediate=True)
        chat.scroll_to(y=end - above, duration=60, easing="round", immediate=True)
        prompt.value = ""
        await _until(pilot, lambda: chat.max_scroll_y == end)
        gated.go_on("answered")
        await finish_turns(app, pilot)
        await _until(pilot, lambda: chat.max_scroll_y > end)
        await chat.stop_animation("scroll_y")
        assert chat.scroll_y == (chat.max_scroll_y if followed else end - above)


async def test_a_window_of_another_height_shows_the_end(monkeypatch, workspace):
    """From its first layout on, and the scrollbar is drawn there, but only then."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, prompt = app.query_one("#chat"), app.query_one("#prompt")
        thumb, drawn = chat.vertical_scrollbar, []
        render = thumb.render
        thumb.render = lambda: drawn.append(thumb.position) or render()
        chat.anchor()
        await pilot.pause()
        places = _each_layout(
            app, lambda: (chat.size.height, chat.children[0].region.y)
        )
        prompt.value = "/"
        await _until(pilot, lambda: chat.max_scroll_y)
        prompt.value = ""
        await _until(pilot, lambda: not chat.max_scroll_y)
        assert len(set(places)) == len(dict(places)) == 2

        await chat.mount(Static(WIDE * 2))
        ends = {}
        for width, height in (80, 24), (70, 48), (80, 48):
            await pilot.resize_terminal(width, height)
            await _until(pilot, lambda: chat.scroll_y)
            assert drawn[-1] == chat.scroll_y == chat.max_scroll_y
            ends[width] = chat.scroll_y
        # The lines take more rows in a narrower window, and it has as many more.
        drawn.clear()
        await pilot.resize_terminal(70, 48 + ends[70] - ends[80])
        await _until(pilot, lambda: drawn[-1:] == [chat.scroll_y])
        assert chat.scroll_y == ends[80]
        drawn.clear()
        for _ in range(3):
            chat.children[-1].refresh(layout=True)
            await chat.wait_for_refresh()
        assert not drawn


async def test_a_cleared_chat_opens_at_its_top_again(monkeypatch, workspace):
    """The completions make the window shorter than the banner. The scrollbar comes
    back where the chat is."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat, prompt = app.query_one("#chat"), app.query_one("#prompt")
        chat.anchor()
        # A box can go before it gets its new size.
        box = CompactSummaryWidget(LINES)
        await chat.mount(box)
        await pilot.pause()
        await _toggle(pilot, box)
        app.clear_chat()
        prompt.value = "/"
        await _until(pilot, lambda: chat.max_scroll_y)
        chat.action_scroll_end()
        await _until(pilot, lambda: chat.scroll_y)
        prompt.value = ""
        await _until(pilot, lambda: not chat.max_scroll_y)
        prompt.value = "/"
        await _until(pilot, lambda: chat.max_scroll_y)
        assert chat.vertical_scrollbar.position == chat.scroll_y == 0


_THREADS = [{"thread_id": f"thread-{i}"} for i in range(12)]
_SKILLS = [{"name": f"skill-{i}", "description": ""} for i in range(12)]
_SERVERS = [MCPServerEntry(f"server-{i}") for i in range(12)]
_MODELS = [(f"model-{i}", f"id-{i}", "provider") for i in range(12)]


@pytest.mark.parametrize(
    ("wait_for", "args"),
    [
        pytest.param("wait_for_thread_pick", (_THREADS, "", ""), id="threads"),
        pytest.param("wait_for_skill_browse", (_SKILLS, set(), "all"), id="skills"),
        pytest.param("wait_for_mcp_browse", (_SERVERS, set(), "all"), id="servers"),
        pytest.param("wait_for_model_pick", (_MODELS, None, None), id="models"),
    ],
)
async def test_a_picker_is_in_view_and_gives_the_banner_back(
    monkeypatch, workspace, wait_for, args
):
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=SIZE) as pilot:
        chat = app.query_one("#chat")
        picking = asyncio.create_task(getattr(app, wait_for)(*args))
        await _until(pilot, lambda: chat.max_scroll_y)
        await _until(pilot, lambda: chat.can_view_entire(chat.children[-1]))
        rows = chat.size.height
        await pilot.resize_terminal(80, 34)
        await _until(pilot, lambda: chat.size.height < rows)
        assert chat.can_view_entire(chat.children[-1])
        await pilot.press("escape")
        assert await picking is None
        await _until(pilot, lambda: not chat.max_scroll_y)
        assert chat.scroll_y == 0


@pytest.mark.parametrize(
    ("skills", "tags", "keys"),
    [
        (30, 1, ["enter"]),
        (30, 1, []),
        (1, 30, ["enter", "escape"]),
        # The list keeps its size, and stands at its end before.
        (30, 30, ["enter", "up", "escape"]),
        (30, 30, ["up", "enter"]),
    ],
    ids=["skills", "skills-at-once", "tags", "tags-again", "skills-again"],
)
async def test_a_growing_list_keeps_its_selected_row_in_view(
    monkeypatch, workspace, skills, tags, keys
):
    """In a window lower than the list."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        chat = app.query_one("#chat")
        await chat.mount(Static(LINES))
        await pilot.pause()
        skill = {"description": "", "tags": [f"tag-{i}" for i in range(tags)]}
        index = [{"name": f"skill-{i}", **skill} for i in range(skills)]
        picking = asyncio.create_task(app.wait_for_skill_browse(index, set(), ""))
        await _until(pilot, lambda: app.query(".browser-row-selected"))
        browser = chat.children[-1]
        for key in keys:
            # A person waits until the view stands still.
            await chat.wait_for_refresh()
            await pilot.wait_for_scheduled_animations()
            await pilot.press(key)
        if not keys:
            # A layout is due for the key before, and comes ahead of the rows' turn.
            with app.batch_update():
                await pilot.press("down")
                turn = _hold(browser.walk_children())
                await app.run_action("confirm", browser)
            await _wait(lambda: browser.size.height > 20)
            turn.set()
        await _until(pilot, lambda: browser.size.height > 20)
        await pilot.wait_for_scheduled_animations()
        in_view = chat.can_view_entire(app.query_one(".browser-row-selected"))
        while not picking.done():
            await pilot.press("escape")
        assert in_view


async def _from_a_channel(app, content: str) -> None:
    msg = ChannelMessage(
        msg_id="m-1", content=content, sender="u1", channel_type="imessage"
    )
    _register_channel_request(msg)
    await app._process_channel_message(msg)


async def _stopped(app, turn) -> None:
    """The user stops *turn* while it still reads the thread."""
    gateway, reading = app._runtime_gateways.graph_gateway, asyncio.Event()

    async def read(_thread_id: str) -> None:
        gateway.get_thread_messages = AsyncMock(return_value=[])
        reading.set()
        await asyncio.Event().wait()

    gateway.get_thread_messages = read
    running = asyncio.create_task(turn)
    await asyncio.wait_for(reading.wait(), 10)
    app.action_request_quit()
    await running


@pytest.mark.parametrize(
    "show",
    [
        pytest.param(lambda app: submit(app, "/help"), id="command"),
        pytest.param(lambda app: app.handle_session_resume("tid"), id="history"),
        pytest.param(lambda app: _from_a_channel(app, "/current"), id="channel"),
        pytest.param(lambda app: _stopped(app, submit(app, "task")), id="stop"),
        pytest.param(
            lambda app: _stopped(app, _from_a_channel(app, "task")), id="channel-stop"
        ),
    ],
)
async def test_what_the_user_asks_for_is_shown_to_its_end(monkeypatch, workspace, show):
    """In a window that the banner fills."""
    app = await capture_app(monkeypatch, workspace)
    async with app.run_test(size=(80, 24)) as pilot:
        chat = app.query_one("#chat")
        messages = [HumanMessage("question"), AIMessage(LONG["content"])]
        store = FakeThreadStore(messages=messages)
        prepare_app(app, workspace, FakeGraphGateway(thread_store=store))
        banner = chat.max_scroll_y
        await show(app)
        await _until(pilot, lambda: chat.scroll_y == chat.max_scroll_y > banner)
