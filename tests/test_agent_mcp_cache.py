"""Tests for MCP tool caching in EvoScientist.EvoScientist."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import EvoScientist.EvoScientist as agent_module
from EvoScientist.config import EvoScientistConfig
from EvoScientist.runtime import AsyncRuntime


class TestMcpToolCaching:
    @pytest.fixture(autouse=True)
    def _servers(self, monkeypatch, workspace, no_git):
        """``self.contacted`` lists the URLs contacted, each offering one tool."""
        self.workspace = workspace
        self.config = {"srv": {"transport": "http", "url": "v1"}}
        self.config_loads = 0
        self.contacted = []
        self.threads = set()
        self.meanwhile = None
        self.down = set()
        self.tool_name = "lookup"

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
            return [SimpleNamespace(name=self.tool_name, url=connection["url"])]

        monkeypatch.setattr("EvoScientist.mcp.client.load_mcp_config", load_config)
        monkeypatch.setattr("EvoScientist.mcp.client._list_server_tools", list_tools)
        monkeypatch.setattr(agent_module, "_mcp_tools", None)

    def load(self, **options) -> dict[str, list[str]]:
        """Build the agent. Returns the URLs behind each agent's MCP tools."""
        with patch("deepagents.create_deep_agent") as create:
            agent_module.create_cli_agent(
                workspace=self.workspace,
                config=EvoScientistConfig(enable_async_subagents=False),
                chat_model=FakeListChatModel(responses=[]),
                **options,
            )
        kwargs = create.call_args.kwargs
        agents = [{"name": "main", "tools": kwargs["tools"]}, *kwargs["subagents"]]
        return {
            agent["name"]: urls
            for agent in agents
            if (urls := [t.url for t in agent.get("tools", []) if hasattr(t, "url")])
        }

    def test_reuses_cached_tools_when_config_unchanged(self):
        """A build takes ``main`` out of what it gets; the next build still has it."""
        self.config["srv"]["expose_to"] = ["main", "code-agent"]
        events = []
        for _ in range(2):
            tools = self.load(on_mcp_progress=lambda *e: events.append(e))
            assert tools == {"main": ["v1"], "code-agent": ["v1"]}
            assert events == [("start", "srv", ""), ("success", "srv", "1")]

        assert self.contacted == ["v1"]

    def test_reload_when_config_changes(self):
        self.load()
        self.config = {"srv": {"transport": "http", "url": "v2"}}

        assert self.load() == {"main": ["v2"]}

    @pytest.mark.parametrize("older_url", ["v0", "v1"])
    def test_an_older_load_that_ends_first_is_replaced(self, older_url):
        """``/new`` does not wait for the load that is running, be it from before
        an edit or before the server came up."""
        newer = self.config

        def end_older_load():
            self.config = {"srv": {"transport": "http", "url": older_url}}
            self.down = {older_url}
            self.load()
            self.config, self.down = newer, set()

        self.meanwhile = end_older_load
        for _ in range(2):
            assert self.load() == {"main": ["v1"]}
        assert self.contacted == ["v1", older_url]

    def test_a_new_order_needs_no_reload(self):
        """Of two tools with one name, the last one is used."""
        self.tool_name = "skill_manager"  # the scheduler agent asks for it by name
        a, b = ({"transport": "http", "url": url} for url in "ab")
        self.config = {"a": a, "b": b}
        assert self.load() == {"main": ["a", "b"], "scheduler": ["b"]}
        self.config = {"b": b, "a": a}

        assert self.load() == {"main": ["b", "a"], "scheduler": ["a"]}
        assert len(self.contacted) == 2

    def test_a_failed_server_keeps_its_place(self):
        """Of two agents' tools with one name, the last agent's is used."""
        self.tool_name = "skill_manager"  # the scheduler agent asks for it by name
        self.config = {
            url: {"transport": "http", "url": url, "expose_to": agent}
            for url, agent in [("down", "main"), ("a", "code-agent"), ("b", "main")]
        }
        self.down = {"down"}

        assert self.load() == {"main": ["b"], "code-agent": ["a"], "scheduler": ["a"]}

    def test_loads_on_the_runtime_of_the_caller(self):
        with AsyncRuntime(thread_name="session") as runtime:
            self.load(runtime=runtime)

        assert self.threads == {"session"}

    def test_load_mcp_config_called_once_per_cache_miss(self):
        """Each load warns about every environment variable that is not set."""
        self.load()

        assert self.config_loads == 1
