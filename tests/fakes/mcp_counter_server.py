"""A stdio MCP server for tests: counts its calls, reports its folder, and has
a call that hangs and one that kills it.

Run as a script: ``python tests/fakes/mcp_counter_server.py``.
"""

import asyncio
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


@server.tool()
async def stall() -> str:
    """A call that does not end by itself."""
    await asyncio.sleep(600)
    return "done"


@server.tool()
def crash() -> str:
    """The process dies during the call."""
    os._exit(1)


if __name__ == "__main__":
    server.run("stdio")
