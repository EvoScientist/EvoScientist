"""Deterministic, metadata-only foreground task for the #263 TLDR demo."""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypedDict, TypeGuard

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

PAPER_SEARCH = "paper-search"
BLOCK_TAG = "<paper_records_jsonl>"
BLOCK_START = BLOCK_TAG + "\n"
BLOCK_END = "\n</paper_records_jsonl>"
ROUTING = (
    "\n\nFor foreground literature searches, use the direct "
    '`task(subagent_type="paper-search", description=<short topic query>)` tool '
    "for provider records; use `research-agent` as needed for broader search or synthesis."
)
_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
_LIMIT = 8
_MAX_BLOCK_BYTES = 64 * 1024
_MAX_RESPONSE_BYTES = 128 * 1024
_MAX_TLDR_CHARS = 2048
_MODERN_ID = re.compile(r"[0-9]{4}\.[0-9]{4,5}")


class PaperRecord(TypedDict):
    paper_id: str
    title: str
    url: str
    provider_paper_id: str
    evidence_type: str
    evidence_source: str | None
    evidence_text: str | None


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def _single_line(value: Any, limit: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isprintable()
    )


def _usable_tldr(text: Any) -> bool:
    if not isinstance(text, str) or len(text) > _MAX_TLDR_CHARS or not text.strip():
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _valid_record(row: Any) -> TypeGuard[PaperRecord]:
    if not isinstance(row, dict) or row.keys() != PaperRecord.__annotations__.keys():
        return False
    paper_id = row["paper_id"]
    if not isinstance(paper_id, str) or not paper_id.startswith("arxiv:"):
        return False
    pid = paper_id.removeprefix("arxiv:")
    if (
        not _MODERN_ID.fullmatch(pid)
        or row["url"] != f"https://arxiv.org/abs/{pid}"
        or not _single_line(row["title"], 512)
        or not _single_line(row["provider_paper_id"], 128)
    ):
        return False
    if row["evidence_type"] == "provider_tldr":
        return row["evidence_source"] == "semantic_scholar" and _usable_tldr(
            row["evidence_text"]
        )
    return (
        row["evidence_type"] == "title_only"
        and row["evidence_source"] is None
        and row["evidence_text"] is None
    )


def parse_paper_records(content: str) -> dict[str, PaperRecord]:
    """Parse a canonical task result only after the caller binds its provenance."""
    if (
        len(content) > _MAX_BLOCK_BYTES
        or not content.startswith(BLOCK_START)
        or not content.endswith(BLOCK_END)
    ):
        return {}
    try:
        if len(content.encode("utf-8")) > _MAX_BLOCK_BYTES:
            return {}
        lines = content[len(BLOCK_START) : -len(BLOCK_END)].split("\n")
        if len(lines) > _LIMIT:
            return {}
        rows = {}
        for line in lines:
            row = json.loads(line, object_pairs_hook=_unique_fields)
            if not _valid_record(row):
                return {}
            rows.setdefault(row["paper_id"].removeprefix("arxiv:"), row)
        return rows
    except (ValueError, RecursionError):
        return {}


def _provider_rows(hits: list) -> list[PaperRecord]:
    rows: dict[str, PaperRecord] = {}
    for hit in hits[:_LIMIT]:
        if not isinstance(hit, dict):
            continue
        external_ids = hit.get("externalIds")
        pid = external_ids.get("ArXiv") if isinstance(external_ids, dict) else None
        if not isinstance(pid, str) or not _MODERN_ID.fullmatch(pid):
            continue
        tldr = hit.get("tldr")
        text = tldr.get("text") if isinstance(tldr, dict) else None
        text = text if _usable_tldr(text) else None
        row = {
            "paper_id": f"arxiv:{pid}",
            "title": hit.get("title"),
            "url": f"https://arxiv.org/abs/{pid}",
            "provider_paper_id": hit.get("paperId"),
            "evidence_type": "provider_tldr" if text is not None else "title_only",
            "evidence_source": "semantic_scholar" if text is not None else None,
            "evidence_text": text,
        }
        if _valid_record(row) and (
            pid not in rows or rows[pid]["evidence_text"] is None
        ):
            rows[pid] = row
    return list(rows.values())


def _search(query: str) -> str:
    query = query.strip()
    if not _single_line(query, 512):
        return "Paper search requires a short, single-line topic query."
    key = os.environ.get("S2_API_KEY")
    if not key:
        return "Semantic Scholar lookup unavailable: S2_API_KEY is not set."
    try:
        with (
            httpx.Client(timeout=8.0, follow_redirects=False) as client,
            client.stream(
                "GET",
                _URL,
                params={
                    "query": query,
                    "limit": _LIMIT,
                    "fields": "paperId,externalIds,title,tldr",
                },
                headers={"x-api-key": key},
            ) as response,
        ):
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                    return "Semantic Scholar lookup failed: response too large."
                body.extend(chunk)
        payload = json.loads(body)
    except httpx.HTTPStatusError as exc:
        return f"Semantic Scholar lookup failed (HTTP {exc.response.status_code})."
    except (httpx.HTTPError, ValueError, RecursionError):
        return "Semantic Scholar lookup failed: request or response error."
    hits = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(hits, list):
        return "Semantic Scholar lookup failed: invalid response."
    rows = _provider_rows(hits)
    if not rows:
        return "Semantic Scholar lookup returned no usable arXiv records."
    result = (
        BLOCK_START
        + "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        + BLOCK_END
    )
    if len(result.encode("utf-8")) > _MAX_BLOCK_BYTES:
        return "Semantic Scholar lookup failed: records too large."
    return result


def _delegate(state: dict) -> dict:
    query = state["messages"][-1].text
    return {"messages": [AIMessage(content=_search(query))]}


def paper_search_spec() -> dict:
    # A sync runnable also supports the async task path via RunnableLambda's
    # executor. No nested model, inherited agent tools, or prompt rewriting.
    return {
        "name": PAPER_SEARCH,
        "description": "One bounded Semantic Scholar metadata lookup; description is a short topic query.",
        "runnable": RunnableLambda(_delegate),
    }
