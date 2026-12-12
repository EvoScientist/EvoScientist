"""The served main graph opts into the ``custom`` stream mode.

langgraph-api enables only the stream modes that a graph's registered
transformers declare. The middleware event mirror
(``EvoScientist/middleware/events.py``) writes on the ``custom`` channel via
``get_stream_writer()``; without ``CustomTransformer`` registered for the served
graph those writes hit a no-op writer and never reach the client.

The factory lives in ``langgraph_dev.stream_transformers`` (re-exported by
``main_graph``) so it can be exercised on its own. ``main_graph`` re-exports
the symbol so langgraph-api discovers it on the graph's source module.
"""

from __future__ import annotations

from langgraph.stream.transformers import CustomTransformer

from EvoScientist.langgraph_dev.stream_transformers import stream_transformers


def test_stream_transformers_returns_a_fresh_custom_factory_list():
    first = stream_transformers()
    assert first == [CustomTransformer]
    # A fresh list per call, as langgraph-api's contract requires.
    assert stream_transformers() == [CustomTransformer]
    assert stream_transformers() is not first
    # The ``custom`` mode is what carries the middleware-event mirror to clients.
    assert "custom" in first[0].required_stream_modes
