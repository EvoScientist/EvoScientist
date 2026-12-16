"""A stdio MCP server for tests: counts its calls, reports its folder, and has
a call that hangs and one that kills it.

Run as a script: ``python tests/fakes/mcp_counter_server.py``, or with
``--http PORT`` to serve streamable HTTP on that local port.
"""

import asyncio
import os
import sys

from mcp.server import MCPServer

server = MCPServer("counter")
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
    if sys.argv[1:2] == ["--http"]:
        server.run("streamable-http", host="127.0.0.1", port=int(sys.argv[2]))
    else:
        server.run("stdio")
