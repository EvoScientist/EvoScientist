"""Tests for the langgraph dev SDK client helpers."""

from __future__ import annotations

import asyncio
import gc

import httpx
import pytest
from langgraph_sdk.stream.transport import ProtocolSseTransport

from EvoScientist.langgraph_dev import sdk
from EvoScientist.langgraph_dev.sdk import (
    LANGGRAPH_DEV_AUTH_HEADERS,
    cached_langgraph_async_client,
)


@pytest.fixture(autouse=True)
def _clean_client_cache():
    sdk._ASYNC_CLIENT_CACHE.clear()
    yield
    sdk._ASYNC_CLIENT_CACHE.clear()


def _patched_builder(monkeypatch):
    built = []

    def _fake_builder(*, url, headers, timeout=None):
        client = object()
        built.append((client, url, dict(headers), timeout))
        return client

    monkeypatch.setattr(sdk, "get_langgraph_async_client", _fake_builder)
    return built


def test_same_url_and_headers_reuse_one_client(monkeypatch):
    built = _patched_builder(monkeypatch)

    first = cached_langgraph_async_client("http://127.0.0.1:8123")
    second = cached_langgraph_async_client("http://127.0.0.1:8123")

    assert first is second
    assert len(built) == 1
    assert built[0][2] == dict(LANGGRAPH_DEV_AUTH_HEADERS)


def test_none_and_explicit_default_headers_share_one_client(monkeypatch):
    built = _patched_builder(monkeypatch)

    via_none = cached_langgraph_async_client("http://127.0.0.1:8123")
    via_explicit = cached_langgraph_async_client(
        "http://127.0.0.1:8123", headers=dict(LANGGRAPH_DEV_AUTH_HEADERS)
    )

    assert via_none is via_explicit
    assert len(built) == 1


def test_cached_read_client_capped_with_read_timeout(monkeypatch):
    """The cached read-only client is built with the 10s cap so a jammed dev
    server cannot block channel/serve dispatch for the SDK-default read=300s."""
    built = _patched_builder(monkeypatch)

    cached_langgraph_async_client("http://127.0.0.1:8123")

    assert built[0][3] == sdk._READ_CLIENT_TIMEOUT_SECONDS


def test_different_headers_get_separate_clients(monkeypatch):
    built = _patched_builder(monkeypatch)

    default = cached_langgraph_async_client("http://127.0.0.1:8123")
    custom = cached_langgraph_async_client(
        "http://127.0.0.1:8123", headers={"x-auth-scheme": "other"}
    )
    default_again = cached_langgraph_async_client("http://127.0.0.1:8123")

    assert custom is not default
    assert default_again is default
    assert len(built) == 2
    assert built[1][2] == {"x-auth-scheme": "other"}


def test_importing_server_manager_does_not_import_langgraph_sdk():
    import subprocess
    import sys
    from pathlib import Path

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import EvoScientist.langgraph_dev.manager; "
            "print('langgraph_sdk' in sys.modules)",
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def _restore_unpatched_sse_open_event_stream(monkeypatch):
    current = ProtocolSseTransport.open_event_stream
    monkeypatch.setattr(
        ProtocolSseTransport,
        "open_event_stream",
        getattr(current, "__wrapped__", current),
    )


def test_sse_ready_patch_is_idempotent(monkeypatch):
    _restore_unpatched_sse_open_event_stream(monkeypatch)

    sdk._patch_langgraph_sdk_sse_ready_future()
    once = ProtocolSseTransport.open_event_stream
    sdk._patch_langgraph_sdk_sse_ready_future()

    assert ProtocolSseTransport.open_event_stream is once
    assert getattr(once, "_evoscientist_retrieves_ready", False)


def test_sse_ready_patch_passes_through_when_sdk_transport_import_fails(monkeypatch):
    import sys

    before = ProtocolSseTransport.open_event_stream
    monkeypatch.setitem(sys.modules, "langgraph_sdk.stream.transport", None)

    sdk._patch_langgraph_sdk_sse_ready_future()

    assert ProtocolSseTransport.open_event_stream is before


def test_sse_ready_patch_passes_through_when_sdk_method_is_missing(monkeypatch):
    monkeypatch.delattr(ProtocolSseTransport, "open_event_stream")

    sdk._patch_langgraph_sdk_sse_ready_future()

    assert not hasattr(ProtocolSseTransport, "open_event_stream")


_NO_READY = object()


@pytest.mark.parametrize(
    "ready",
    [pytest.param(_NO_READY, id="missing"), pytest.param(object(), id="incompatible")],
)
def test_sse_ready_patch_passes_through_missing_or_incompatible_ready(
    monkeypatch, ready
):
    from types import SimpleNamespace

    handle = SimpleNamespace()
    if ready is not _NO_READY:
        handle.ready = ready
    calls = []

    def original(self, *args, **kwargs):
        calls.append((args, kwargs))
        return handle

    monkeypatch.setattr(ProtocolSseTransport, "open_event_stream", original)

    sdk._patch_langgraph_sdk_sse_ready_future()

    patched = ProtocolSseTransport.open_event_stream
    assert patched is not original
    assert patched(None, "params", flag=True) is handle
    assert calls == [(("params",), {"flag": True})]


async def _pre_headers_failure_loop_messages(failure):
    from langgraph_sdk._async.http import HttpClient
    from langgraph_sdk._async.threads import ThreadsClient

    def respond(request: httpx.Request) -> httpx.Response:
        if failure == "read_error":
            raise httpx.ReadError("boom", request=request)
        return httpx.Response(503, request=request)

    loop = asyncio.get_running_loop()
    loop_errors = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
    raw = httpx.AsyncClient(
        base_url="http://test",
        transport=httpx.MockTransport(respond),
    )
    try:
        threads = ThreadsClient(HttpClient(raw))
        stream = threads.stream(None, assistant_id="agent")
        async with stream:
            events = stream.events
            assert [event async for event in events] == []
        del stream, events
        gc.collect()
        await asyncio.sleep(0)

        return [context.get("message") for context in loop_errors]
    finally:
        loop.set_exception_handler(previous_handler)
        await raw.aclose()


@pytest.mark.parametrize("failure", ["read_error", "error_status"])
async def test_thread_stream_pre_headers_failure_warning_exists_without_patch(
    monkeypatch, failure
):
    """The upstream shape this quietens: a pre-header failure leaves the hidden
    ready future unretrieved when nothing retrieves its exception."""
    _restore_unpatched_sse_open_event_stream(monkeypatch)

    messages = await _pre_headers_failure_loop_messages(failure)

    assert "Future exception was never retrieved" in messages


@pytest.mark.parametrize("failure", ["read_error", "error_status"])
async def test_thread_stream_pre_headers_failure_leaves_no_unretrieved_future(
    monkeypatch,
    failure,
):
    """A raw ``stream.events`` SSE that fails before its headers must not log
    "Future exception was never retrieved" when its hidden ready future is GC'd."""
    _restore_unpatched_sse_open_event_stream(monkeypatch)

    # Building a streaming client applies the SDK patch lazily.
    sdk.get_langgraph_async_client(url="http://test")
    messages = await _pre_headers_failure_loop_messages(failure)

    assert "Future exception was never retrieved" not in messages


async def test_thread_stream_events_pass_through_after_patch(monkeypatch):
    """The wrapper returns the SDK's own handle, so a successful SSE keeps its
    events and normal close lifecycle unchanged."""
    import json

    from langgraph_sdk._async.http import HttpClient
    from langgraph_sdk._async.threads import ThreadsClient

    _restore_unpatched_sse_open_event_stream(monkeypatch)
    sdk.get_langgraph_async_client(url="http://test")
    payload = {
        "type": "event",
        "method": "custom",
        "params": {"value": 1},
        "seq": 1,
    }

    def respond(request: httpx.Request) -> httpx.Response:
        body = f"data: {json.dumps(payload)}\n\n".encode()
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    raw = httpx.AsyncClient(
        base_url="http://test",
        transport=httpx.MockTransport(respond),
    )
    try:
        threads = ThreadsClient(HttpClient(raw))
        async with threads.stream(None, assistant_id="agent") as stream:
            assert [event async for event in stream.events] == [payload]
    finally:
        await raw.aclose()


# --- #880: one client, several event loops -----------------------------------


@pytest.fixture
def keep_alive_url():
    """A local HTTP/1.1 server that keeps connections open, in a thread.

    Without keep-alive no connection is reused and the bug cannot show.
    """
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            body = json.dumps({"thread_id": "t-1", "values": {}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _reply

        def log_message(self, *_args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _use_on_two_loops(client) -> dict:
    """Create a thread on one loop and, while it stays alive, read state on
    another loop in a worker thread: the Rich CLI's shape. Closes the client."""
    import asyncio

    result: dict = {}

    def on_second_loop() -> None:
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(client.threads.get_state("t-1"))
            result["ok"] = True
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            loop.close()

    async def main() -> None:
        try:
            await client.threads.create()
            await asyncio.to_thread(on_second_loop)
        finally:
            await client.aclose()

    asyncio.run(main())
    return result


def test_one_client_works_from_two_event_loops(keep_alive_url):
    client = sdk.get_langgraph_async_client(url=keep_alive_url)

    assert _use_on_two_loops(client) == {"ok": True}


def test_the_sdk_default_client_fails_from_two_event_loops(keep_alive_url):
    """The premise of the test above, on this server: without a pool per loop
    the second loop reuses the first loop's connection."""
    import sys

    from langgraph_sdk import get_client

    if sys.platform == "win32":
        pytest.skip(
            "drives one Proactor loop's transport from another thread, "
            "which can hang that loop"
        )

    result = _use_on_two_loops(get_client(url=keep_alive_url))

    if result == {"ok": True}:
        pytest.skip("httpx no longer binds a pooled connection to one event loop")
    assert "bound to a different event loop" in result.get("error", "")


def test_each_event_loop_gets_its_own_pool_and_keeps_it(monkeypatch, keep_alive_url):
    """One pool per loop, built like the transport ``get_client`` uses."""
    import asyncio

    import httpx
    from langgraph_sdk import get_client

    sdk_retries = get_client(url=keep_alive_url).http.client._transport._pool._retries
    made: list[object] = []
    real = httpx.AsyncHTTPTransport

    class _Counting(real):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            made.append(self._pool._retries)

    # Built first: ``get_client`` inside it makes a transport of its own.
    client = sdk.get_langgraph_async_client(url=keep_alive_url)
    monkeypatch.setattr(sdk.httpx, "AsyncHTTPTransport", _Counting)

    async def two_reads() -> None:
        await client.threads.get_state("t-1")
        await client.threads.get_state("t-1")

    asyncio.run(two_reads())
    assert made == [sdk_retries]
    asyncio.run(two_reads())
    assert made == [sdk_retries, sdk_retries]


def test_the_client_keeps_the_sdk_defaults(monkeypatch):
    """Base URL, headers (with the API key the SDK reads from the environment)
    and timeouts are those ``get_client`` sets."""
    from langgraph_sdk import get_client

    monkeypatch.setenv("LANGGRAPH_API_KEY", "test-key")
    url = "http://127.0.0.1:8123"
    ours = sdk.get_langgraph_async_client(url=url).http.client
    theirs = get_client(url=url, headers=dict(LANGGRAPH_DEV_AUTH_HEADERS)).http.client

    assert ours.headers["x-api-key"] == "test-key"
    assert ours.base_url == theirs.base_url
    assert dict(ours.headers) == dict(theirs.headers)
    assert ours.timeout == theirs.timeout
    assert sdk.get_langgraph_async_client(url=url, timeout=10).http.client.timeout == (
        get_client(url=url, timeout=10).http.client.timeout
    )


def test_closing_the_client_closes_this_loops_pool_and_forgets_the_others(
    keep_alive_url,
):
    """``async with client`` (``arun_autoskill_now``) closes the calling loop's
    connections; another loop's pool is dropped without being touched."""
    import asyncio

    client = sdk.get_langgraph_async_client(url=keep_alive_url)
    transport = client.http.client._transport

    async def read() -> None:
        await client.threads.get_state("t-1")

    asyncio.run(read())  # a pool on a loop that is now closed

    async def read_then_close() -> list:
        await client.threads.get_state("t-1")
        pool = transport._pools[asyncio.get_running_loop()]
        assert len(transport._pools) == 2
        assert pool._pool.connections
        await client.aclose()
        return pool._pool.connections

    assert asyncio.run(read_then_close()) == []
    assert len(transport._pools) == 0
