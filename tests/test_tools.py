"""Tests for EvoScientist/tools.py — only non-API tools."""

import pytest

from EvoScientist.tools import think_tool


class TestThinkTool:
    @pytest.mark.parametrize("reflection", ["I need more data on topic X", ""])
    def test_the_result_does_not_repeat_the_reflection(self, reflection):
        result = think_tool.invoke({"reflection": reflection})
        assert result == "Reflection recorded."
