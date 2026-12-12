"""A stdio MCP server for tests: counts its calls and reports its folder.

Run as a script: ``python tests/fakes/mcp_counter_server.py``.
"""

import os

from mcp.server.fastmcp import FastMCP

server = FastMCP("counter")
_calls = 0


@server.tool()
def count() -> str:
    """How many times this process was called."""
    global _calls
    _calls += 1
    return f"{_calls} {os.getpid()}"


@server.tool()
def where() -> str:
    """The folder the server runs in."""
    return os.getcwd()


if __name__ == "__main__":
    server.run("stdio")
