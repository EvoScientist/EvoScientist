"""Tests for MCP tool caching in EvoScientist.EvoScientist."""

from __future__ import annotations

import asyncio
import threading

import pytest

import EvoScientist.EvoScientist as agent_module
from EvoScientist.runtime import AsyncRuntime


class TestMcpToolCaching:
    @pytest.fixture(autouse=True)
    def _servers(self, monkeypatch):
        """``self.contacted`` lists the URLs contacted, each offering one tool."""
        self.config = {"srv": {"transport": "http", "url": "v1"}}
        self.config_loads = 0
        self.contacted = []
        self.threads = set()
        self.meanwhile = None
        self.down = set()

        def load_config():
            self.config_loads += 1
            return self.config

        async def list_tools(_name, connection):
            self.contacted.append(connection["url"])
            self.threads.add(threading.current_thread().name)
            if (meanwhile := self.meanwhile) is not None:
                self.meanwhile = None
                await asyncio.to_thread(meanwhile)
            if connection["url"] in self.down:
                raise ConnectionError("refused")
            return [f"tool-{connection['url']}"]

        monkeypatch.setattr("EvoScientist.mcp.client.load_mcp_config", load_config)
        monkeypatch.setattr("EvoScientist.mcp.client._list_server_tools", list_tools)
        monkeypatch.setattr(agent_module, "_mcp_tools", None)

    def test_reuses_cached_tools_when_config_unchanged(self):
        events = []
        first = agent_module._load_mcp_tools_cached(lambda *e: events.append(e))
        assert events == [("start", "srv", ""), ("success", "srv", "1")]
        second = agent_module._load_mcp_tools_cached(lambda *e: events.append(e))

        assert len(events) == 2
        assert self.contacted == ["v1"]
        assert first == second == {"main": ["tool-v1"]}
        assert first is not second
        assert first["main"] is not second["main"]

    def test_reload_when_config_changes(self):
        agent_module._load_mcp_tools_cached()
        self.config = {"srv": {"transport": "http", "url": "v2"}}

        assert agent_module._load_mcp_tools_cached() == {"main": ["tool-v2"]}

    @pytest.mark.parametrize("older_url", ["v0", "v1"])
    def test_an_older_load_that_ends_first_is_replaced(self, older_url):
        """``/new`` does not wait for the load that is running, be it from before
        an edit or before the server came up."""
        newer = self.config

        def end_older_load():
            self.config = {"srv": {"transport": "http", "url": older_url}}
            self.down = {older_url}
            agent_module._load_mcp_tools_cached()
            self.config, self.down = newer, set()

        self.meanwhile = end_older_load
        for _ in range(2):
            assert agent_module._load_mcp_tools_cached() == {"main": ["tool-v1"]}
        assert self.contacted == ["v1", older_url]

    def test_a_new_order_needs_no_reload(self):
        """Of two tools with one name, the last one is used."""
        a, b = ({"transport": "http", "url": url} for url in "ab")
        self.config = {"a": a, "b": b}
        agent_module._load_mcp_tools_cached()
        self.config = {"b": b, "a": a}

        assert agent_module._load_mcp_tools_cached() == {"main": ["tool-b", "tool-a"]}
        assert len(self.contacted) == 2

    def test_a_failed_server_keeps_its_place(self):
        """Of two agents' tools with one name, the last agent's is used."""
        self.config = {
            url: {"transport": "http", "url": url, "expose_to": agent}
            for url, agent in [("down", "main"), ("a", "research-agent"), ("b", "main")]
        }
        self.down = {"down"}

        by_agent = agent_module._load_mcp_tools_cached()
        assert list(by_agent.items()) == [
            ("main", ["tool-b"]),
            ("research-agent", ["tool-a"]),
        ]

    def test_loads_on_the_runtime_of_the_caller(self):
        with AsyncRuntime(thread_name="session") as runtime:
            agent_module._load_mcp_tools_cached(runtime=runtime)

        assert self.threads == {"session"}

    def test_load_mcp_config_called_once_per_cache_miss(self):
        """Each load warns about every environment variable that is not set."""
        agent_module._load_mcp_tools_cached()

        assert self.config_loads == 1
