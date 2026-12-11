"""Tests for EvoScientist/tools.py — only non-API tools."""

from EvoScientist.tools import think_tool


class TestThinkTool:
    def test_think_tool_records_reflection_including_empty(self):
        result = think_tool.invoke({"reflection": "I need more data on topic X"})
        assert isinstance(result, str)
        assert "I need more data on topic X" in result
        assert "Reflection recorded" in result
        assert "Reflection recorded" in think_tool.invoke({"reflection": ""})
