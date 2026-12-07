"""Tests for Rich markup escape safety in formatter."""

import io

from rich.console import Console

from EvoScientist.stream.formatter import ToolResultFormatter


def _render(result) -> str:
    out = io.StringIO()
    console = Console(file=out, width=100, color_system=None)
    for element in result.elements:
        console.print(element)
    return out.getvalue()


class TestRichMarkupEscape:
    def test_panel_title_with_brackets(self):
        """A tool name that looks like markup is shown as written."""
        formatter = ToolResultFormatter()
        result = formatter.format("arr[bold]", "[OK]\nDone", max_length=800)
        rendered = _render(result)
        assert "arr[bold] OK" in rendered
        assert "Done" in rendered

    def test_error_format_with_brackets(self):
        """Markup-like text in an error's name and content renders literally."""
        formatter = ToolResultFormatter()
        result = formatter.format(
            "load[/x]", "Error: expected [int] got [str]", max_length=800
        )
        rendered = _render(result)
        assert "load[/x] FAILED" in rendered
        assert "Error: expected [int] got [str]" in rendered
