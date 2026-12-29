"""The scrolling chat area of the TUI."""

from __future__ import annotations

from typing import Any

from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.layout import DockArrangeResult, WidgetPlacement
from textual.reactive import Reactive
from textual.scrollbar import ScrollBar
from textual.widget import Widget


class ChatScroll(VerticalScroll):
    """Follows new content while anchored; a chat that fits stays at the top."""

    # The window's height in the layout being made; container_size is the last one's.
    _height = 0
    # A box that gets a new size, the chat's child it is in, and its row in there.
    _resized: tuple[Widget, Widget, int] | None = None

    def arrange(self, size: Size, optimal: bool = False) -> DockArrangeResult:
        self._height = size.height
        self.call_later(self._draw_thumb, self.scroll_y, self.container_size.height)
        return super().arrange(size, optimal)

    def _draw_thumb(self, scroll_y: float, height: int) -> None:
        # A layout moves it without drawing it
        # (https://github.com/Textualize/textual/issues/6797), or draws it where the
        # window's last height put the end. Scrolling doesn't move a hidden one.
        self.vertical_scrollbar.position = self.scroll_y
        if self.scroll_y != scroll_y or self.container_size.height != height:
            self.vertical_scrollbar.refresh()

    def set_reactive(self, reactive: Reactive, value: Any) -> None:
        # The layout puts an anchored chat at its end, but counts with the window's last
        # height, and a chat that fits would get a negative offset and hang below the top
        # (https://github.com/Textualize/textual/issues/6652).
        if reactive in (VerticalScroll.scroll_y, VerticalScroll.scroll_target_y):
            value = max(value + self.container_size.height - self._height, 0)
        super().set_reactive(reactive, value)

    def process_layout(
        self, placements: list[WidgetPlacement]
    ) -> list[WidgetPlacement]:
        # Taken before the anchor stops an animation, which can start a layout in here.
        note, self._resized = self._resized, None
        # Scrolling to the end resumes the following. So does a closed dialog or a
        # taller window that leaves the user there.
        followed = self.is_anchored and self.scroll_target_y >= self.max_scroll_y
        if followed:
            self.anchor()
        if note is not None:
            box, child, row = note
            place = next((p.region for p in placements if p.widget is child), None)
            # An approval, a question or a picker that waits for an answer stays in view.
            waiting = any(widget is not box for widget in self.query("*:can-focus"))
            if place and place.size != child.outer_size and not waiting:
                bottom = WidgetPlacement.get_bounds(placements).bottom
                end = max(bottom - self._height, 0)
                start = min(place.y + row, end)
                # Where the view is, or is on the way to.
                view = end if followed else max(self.scroll_y, self.scroll_target_y)
                if start < view:
                    # Stops following, and ends a running animation.
                    self.scroll_to(animate=False, immediate=True)
                    # Not self: it counts with the window's new height already.
                    super().set_reactive(VerticalScroll.scroll_y, start)
                    super().set_reactive(VerticalScroll.scroll_target_y, start)
                    self.vertical_scrollbar.set_reactive(ScrollBar.position, start)
        return placements

    def action_page_down(self) -> None:
        # At the end it does what End does: Textual works out its goal now, but scrolls
        # after the next layout, which can bring more than a page of new content.
        if self.scroll_target_y < self.max_scroll_y:
            super().action_page_down()
        else:
            self.action_scroll_end()

    def action_scroll_end(self) -> None:
        # Textual takes a second to get there, and new content moves the end meanwhile.
        # The first call is for a key right after this one, the second for one before.
        # A layout that gets there first may leave the old picture, so paint once more.
        self.scroll_end(animate=False, immediate=True)
        self.scroll_end(animate=False, on_complete=self.refresh)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        # Selecting text past the top edge doesn't release the anchor, and a wheel
        # notch that cuts short an animation to the end takes it up again.
        if new_value < old_value and new_value <= self.scroll_target_y:
            self.release_anchor()
        super().watch_scroll_y(old_value, new_value)


def keep_start_in_view(box: Widget) -> None:
    """Call when a click or a key resizes *box*: a followed chat would show its end."""
    child = box
    for node in box.ancestors:
        if isinstance(node, ChatScroll):
            node._resized = note = box, child, box.region.y - child.region.y
            # A layout without the change can come first and use the note up. A part that
            # changed asks for one with it once its queue is empty: note it there again.
            for part in box.walk_children():
                part.call_later(setattr, node, "_resized", note)
        child = node
