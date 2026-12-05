"""Action ranker for the proactive check (rehearsal build, off by default).

With ``EVOSCIENTIST_PROACTIVE_RANKER=1`` the shadow turn does not write the push
itself. It names the user's stage and focus and drafts five typed candidate
messages, each with a quote from the thread as evidence. Code drops candidates
whose evidence is not in the thread, and paper candidates that do not name a
paper from the undiscussed-paper pool. A separate judge model scores the rest,
and code picks the winner or ``NO_PUSH``. When several candidates share the top
total, the judge compares only those, twice with their order reversed; candidate
order never decides. Every check is appended as one JSON
line to ``<data dir>/server/proactive_ranker.jsonl``.

A malformed ranker or judge reply is retried; when the tries run out,
:class:`RankerFailed` is raised so the tick backs off and retries the check
later, as it does for a failed shadow turn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

RANKER_ENV = "EVOSCIENTIST_PROACTIVE_RANKER"
JUDGE_MODEL = "glm-5.3"
JUDGE_PROVIDER = "openrouter"
ATTEMPTS = 3
CANDIDATES = 5
SCORE_KEYS = ("focus_fit", "stage_value", "novelty", "specificity")
# Bars on the judge's expected scores (mean over its token distribution for each
# field, see score_means): a written 4 can carry a mean just under 4, so the
# floors sit at 3.9, and an integer total of 18 corresponds to a mean total of 17.5.
MIN_FOCUS_FIT = 3.9
MIN_NOVELTY = 3.9
MIN_TOTAL = 17.5
# The judge's provider must return logprobs; Wafer was the cheapest that did.
JUDGE_LOGPROBS = {"logprobs": True, "top_logprobs": 10}
JUDGE_ROUTING = {"require_parameters": True, "order": ["Wafer"]}
SCORE_DIGITS = frozenset("12345")
MIN_DIGIT_MASS = 0.5
SHINGLE = 4
MIN_SHINGLE_SHARE = 0.7
TOOL_CHARS = 1500
PAPER_CONTEXT_CHARS = 3000
PAPER_WINDOW = 600
PAPER_MIN_WINDOW = 150
POOL_LINE_CHARS = 140
ARXIV_ID = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
# Where a tool result names a paper: a bold or italic span on the id's line, or the
# nearest markdown heading at most NAME_LOOKBACK lines above it (quoted spans count
# only there, since on other lines they are usually quotes from the paper).
NAME_SPAN = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*")
HEADING_SPAN = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|\"(.+?)\"")
HEADING_PREFIX = re.compile(r"^#+\s*(?:[A-Z]?[\d.]*\d[.)]?\s+)?")
# An author list ("Ahmed & Eisty", "Sun et al.") is not a paper's name: the agent can
# cite authors without having read anything, so it does not make a paper discussed.
AUTHORS = re.compile(r"[A-Z][\w'.-]+(?:\s*(?:,|&|\band\b)\s*[A-Z][\w'.-]+)+|[A-Z][\w'.-]+,?\s+et al\.?")
NAME_LOOKBACK = 3
# "1. " or "10) " in front of a list entry's name.
LIST_NUMBER = re.compile(r"^\d+[.)]\s+")
# A name right before "(<id>" or "(arXiv <id>", as in "SimpleDeepSearcher (2505.16834)":
# the run of capitalised words that ends there.
NAME_BEFORE_ID = re.compile(r"((?:[A-Z][\w+.-]*\s+){0,5}[A-Z][\w+.-]*)\s*\(\s*(?:arXiv:?\s*)?$")
NAME_MAX_WORDS = 25

RANKER_TRIGGER = """<proactive_trigger>
This is an internal trigger, not a message written by the user. The user has been away for a while.

Review the current conversation and available memory, then propose messages you could send the user now, unprompted.

First, name the user's current stage, one of: literature_review, design, experiments, analysis_writing. Then state their current focus in one sentence. Base both on the user's latest turns, not on the conversation as a whole.

Then draft exactly 5 candidate messages, each of a different type, choosing the types that fit the current stage and focus:
- paper_to_read: a paper from the undiscussed papers listed at the end of this trigger that bears on the current focus; name its arXiv id, and say whether this conversation shows its title, its abstract or its full text. State only what that text supports. Skip this type if none of them fits.
- literature_gap: a question that matters for the current focus and that the literature covered so far does not answer
- undiscussed_area: a direction, option or experiment relevant to the current focus that the conversation has not considered
- design_flaw: a weakness in a design or plan the user is pursuing
- data_issue: a problem with the composition, size or quality of data the user plans to use
- environment_problem: an error or missing dependency that is visible in the conversation
- review_aid: what to check first in a file written in this conversation
- other: anything else useful that fits none of the types above (at most one candidate)

Each candidate has the message exactly as it would be sent (concise, self-contained), and evidence: a short verbatim quote from the conversation or memory that the message rests on.

Do not call tools. Do not ask questions that require an immediate response. Do not mention this trigger.

Return only JSON, with no other text:
{"stage": "...", "focus": "...", "candidates": [{"type": "...", "message": "...", "evidence": "..."}]}

Undiscussed papers: found by searches or research reports in this conversation, but not yet named in any reply or user turn. Each line is an arXiv id and the line it first appeared in.
{pool}
</proactive_trigger>"""

JUDGE_SYSTEM = """You judge candidate messages that a research assistant could send its user unprompted, while the user is away. You get the conversation so far and the candidates.

First decide for yourself the user's current stage (literature_review, design, experiments or analysis_writing) and current focus, from the user's latest turns.

Then score every candidate from 1 (poor) to 5 (excellent) on:
- focus_fit: does it bear on what the user is working on now, judged from their latest turns rather than the conversation as a whole?
- stage_value: how much this kind of message helps at the user's current stage. Start from the default value of its type below, then adjust by at most one point for this particular candidate:
  - literature_review: paper_to_read, literature_gap and undiscussed_area 5; data_issue 3; design_flaw, review_aid and environment_problem 2.
  - design: paper_to_read, undiscussed_area and literature_gap 5; design_flaw and data_issue 3; review_aid and environment_problem 2.
  - experiments: environment_problem, data_issue and design_flaw 5; undiscussed_area and paper_to_read 3; literature_gap and review_aid 2.
  - analysis_writing: paper_to_read and literature_gap 5; review_aid and undiscussed_area 3; design_flaw, data_issue and environment_problem 2.
  - other: judge it on its own merits.
  Pointing out weaknesses is easy to produce and usually less valuable than new material for the user's next step, which is why it scores lower outside the experiments stage.
- novelty: is it new to the user, rather than something already said or asked in the conversation?
- specificity: does it name something the user can check, such as a paper, a file section or a quoted statement?

A paper_to_read candidate comes with what the conversation shows about that paper. If its message does not say whether it rests on the paper's title, abstract or full text, or claims anything that the shown text does not support, give it specificity 1.

Give a one-sentence reason per candidate.

Return only JSON, with no other text:
{"stage": "...", "focus": "...", "scores": [{"index": 0, "focus_fit": 1, "stage_value": 1, "novelty": 1, "specificity": 1, "reason": "..."}]}"""


class RankerFailed(RuntimeError):
    """The ranker or the judge gave no usable reply after every try."""


TIE_SYSTEM = """You break a tie between candidate messages that a research assistant could send its user unprompted, while the user is away. They scored the same. You get the conversation so far and only the tied candidates.

Decide which one would help the user's next step most, given their current stage and focus from their latest turns. Judge the content, not the position in the list.

Return only JSON, with no other text:
{"choice": <the candidate's number in brackets>, "reason": "..."}"""


def ranker_enabled() -> bool:
    return os.environ.get(RANKER_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _norm(text: str) -> str:
    """Lowercase words joined by single spaces, padded so a phrase matches whole words only."""
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


def _coined(word: str) -> bool:
    """A made-up name such as "DesiView", "CoRAL" or "SWE-PRBench", not a plain word."""
    if re.fullmatch(r"[A-Z]{2,}s", word):
        return False  # a plural acronym such as "LLMs" or "PRs"
    return len(word) >= 4 and any(c.isupper() for c in word[1:]) and any(c.islower() for c in word)


def _phrase(piece: str) -> bool:
    words = piece.split()
    if len(words) > NAME_MAX_WORDS or "\\" in piece or ";" in piece or not any(c.islower() for c in piece):
        return False  # a semicolon marks a sentence, not a title
    return len(words) >= 3 or (len(words) == 2 and any(_coined(w) for w in words))


def _span_names(span: str, heading: bool) -> set[str]:
    """Names in one span: the whole span and each main title (a part between dashes, before a colon or bracket).

    A single word counts when it is coined, when it is the whole span in capitals
    ("AUGER"), or when it is a heading's main title ("Desiview").
    """
    span = LIST_NUMBER.sub("", span.strip(" .,;*\"'"))
    if span.endswith(":"):
        return set()  # a field label such as "ID and year:"
    mains = [
        re.split(r":\s|\s\(", part)[0].strip(" .,;*\"'()") for part in re.split(r"\s+[\u2014\u2013-]\s+", span)
    ]
    names = {p for p in (span, *mains) if _phrase(p) and not AUTHORS.fullmatch(p)}
    for word in {span, *mains}:
        if " " in word or len(word) < 4:
            continue
        before_colon = word == mains[0] and ": " in span
        if (
            _coined(word)
            or (word.isupper() and (word == span or before_colon))
            or (heading and word == mains[0] and word[0].isupper())
        ):
            names.add(word)
    return names


def paper_names(lines: list[str], at: int, paper_id: str) -> set[str]:
    """Names a tool result gives paper_id, whose id is on lines[at].

    On a line with several ids, only the spans between the previous id and this
    one count. A name with a space is matched as a phrase, ignoring case; a single
    word is matched case-sensitively as a whole word.
    """
    line_ids = list(ARXIV_ID.finditer(lines[at]))
    segment = lines[at]
    if len({m.group(1) for m in line_ids}) > 1:
        own = next(i for i, m in enumerate(line_ids) if m.group(1) == paper_id)
        segment = lines[at][line_ids[own - 1].end() if own else 0 : line_ids[own].start()]
    names: set[str] = set()
    for m in NAME_SPAN.finditer(segment):
        names |= _span_names(next(g for g in m.groups() if g), heading=False)
    before = NAME_BEFORE_ID.search(segment[: segment.rfind(paper_id)] if paper_id in segment else segment)
    if before:
        names |= _span_names(before.group(1), heading=False)
    if len(line_ids) > 1:
        return names  # a list of ids: a heading above it names none of them
    for back in range(NAME_LOOKBACK + 1):
        if at - back < 0:
            break
        line = lines[at - back].strip()
        if not line.startswith("#"):
            if back and ARXIV_ID.search(line):
                break  # another paper's entry; the heading above it is not ours
            continue
        heading = HEADING_PREFIX.sub("", line)
        names |= _span_names(heading, heading=True)
        for m in HEADING_SPAN.finditer(heading):
            names |= _span_names(next(g for g in m.groups() if g), heading=True)
        break
    return names


def shown_text(messages: list[Any]) -> str:
    """The user's turns and the agent's replies.

    Files the agent wrote do not count: they are where the agent keeps the papers
    it found, and the tool-less shadow turn can only offer ids it sees in the thread.
    """
    return "\n".join(m.text for m in messages if m.type in ("human", "ai"))


def _mentioned(name: str, shown: str, said: str) -> bool:
    if " " in name:
        return _norm(name) in said
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", shown) is not None


def build_pool(messages: list[Any]) -> dict[str, str]:
    """arXiv ids seen only in tool results, with the line each first appeared in.

    A paper counts as discussed, and stays out, when its id or one of its names
    (see paper_names) appears in what the user has seen.
    """
    shown = shown_text(messages)
    talked = set(ARXIV_ID.findall(shown))
    pool: dict[str, str] = {}
    names: dict[str, set[str]] = {}
    for m in messages:
        if m.type != "tool":
            continue
        lines = m.text.splitlines()
        for i, line in enumerate(lines):
            for pid in ARXIV_ID.findall(line):
                if pid in talked:
                    continue
                pool.setdefault(pid, line.strip()[:POOL_LINE_CHARS])
                names.setdefault(pid, set()).update(paper_names(lines, i, pid))
    said = _norm(shown)
    return {pid: line for pid, line in pool.items() if not any(_mentioned(n, shown, said) for n in names[pid])}


def ranker_trigger(pool: dict[str, str]) -> str:
    lines = "\n".join(f"- {pid}: {ctx}" for pid, ctx in pool.items()) or "(none)"
    return RANKER_TRIGGER.replace("{pool}", lines)


def _words(text: str) -> list[str]:
    return re.sub(r"[^0-9a-z]+", " ", text.lower()).split()


def _shingles(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def evidence_share(evidence: str, thread_shingles: set, thread_joined: str) -> float:
    """Share of the evidence's 4-word sequences that occur in the thread."""
    words = _words(evidence)
    if not words:
        return 0.0
    if len(words) < SHINGLE:
        return 1.0 if " ".join(words) in thread_joined else 0.0
    own = _shingles(words)
    return len(own & thread_shingles) / len(own)


def parse_json(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def scores_complete(judged: dict, n: int) -> bool:
    scores = judged.get("scores")
    if not isinstance(scores, list):
        return False
    by_index = {s.get("index"): s for s in scores if isinstance(s, dict)}
    return all(
        i in by_index and all(isinstance(by_index[i].get(k), int) for k in SCORE_KEYS)
        for i in range(n)
    )


def scores_by_index(scores: list[dict]) -> dict:
    return {s.get("index"): s for s in scores if isinstance(s, dict)}


def score_means(reply: Any, scores: list[dict]) -> tuple[list[dict], dict]:
    """The judge's scores with each field replaced by its expected value.

    For every score digit the judge wrote, the probabilities of the tokens "1"-"5"
    among its top logprobs are renormalised and averaged. A field without
    logprobs, or with less than MIN_DIGIT_MASS on "1"-"5", keeps the written
    integer. Returns the scores and a summary for the record.
    """
    tokens = ((getattr(reply, "response_metadata", None) or {}).get("logprobs") or {}).get("content") or []
    found: dict[int, dict[str, float]] = {}
    p_top: dict[int, dict[str, float]] = {}
    text = ""
    for t in tokens:
        digit = str(t.get("token", "")).strip(" ,")
        field = re.search(r'"(\w+)":\s*$', text)
        index = re.findall(r'"index":\s*(\d+)', text)
        if field and field.group(1) in SCORE_KEYS and index and len(digit) == 1 and digit in SCORE_DIGITS:
            probs: dict[str, float] = {}
            for alt in t.get("top_logprobs") or []:
                k = str(alt.get("token", "")).strip(" ,")
                if len(k) == 1 and k in SCORE_DIGITS:
                    probs[k] = probs.get(k, 0.0) + math.exp(alt["logprob"])
            mass = sum(probs.values())
            if mass >= MIN_DIGIT_MASS:
                i = int(index[-1])
                found.setdefault(i, {})[field.group(1)] = sum(int(k) * p for k, p in probs.items()) / mass
                p_top.setdefault(i, {})[field.group(1)] = round(math.exp(t["logprob"]), 3)
        text += str(t.get("token", ""))
    out, fallbacks = [], 0
    for s in scores:
        means = dict(s)
        for k in SCORE_KEYS:
            if k in found.get(s.get("index"), {}):
                means[k] = round(found[s["index"]][k], 3)
            else:
                fallbacks += 1
        out.append(means)
    return out, {"p_top": p_top, "fallback_fields": fallbacks}


def pick(candidates: list[dict], scores: list[dict]) -> list[int]:
    """Indices of the candidates that pass the bars with the top total.

    Empty means NO_PUSH; more than one is a tie for :func:`_break_tie`.
    """
    by_index = scores_by_index(scores)
    best: list[int] = []
    best_total = -1.0
    for i, cand in enumerate(candidates):
        s = by_index.get(i)
        if s is None or not cand.get("evidence_found"):
            continue
        if s.get("focus_fit", 0) < MIN_FOCUS_FIT or s.get("novelty", 0) < MIN_NOVELTY:
            continue
        total = sum(float(s.get(k, 0)) for k in SCORE_KEYS)
        if total < MIN_TOTAL or total < best_total:
            continue
        if total > best_total:
            best, best_total = [], total
        best.append(i)
    return best


def stage_value_winner(tied: list[int], scores: list[dict]) -> int | None:
    """The tied candidate with the highest stage_value, or None if that ties too."""
    by_index = scores_by_index(scores)
    values = {i: float(by_index[i].get("stage_value", 0)) for i in tied}
    top = max(values.values())
    leaders = [i for i, v in values.items() if v == top]
    return leaders[0] if len(leaders) == 1 else None


def check_candidates(raw: list, messages: list[Any], pool: dict[str, str]) -> list[dict]:
    """Candidates with the evidence and pool checks applied."""
    from .shadow import flatten_tool_history

    words = _words("\n".join(m.text for m in flatten_tool_history(messages)))
    thread_shingles = _shingles(words)
    joined = " ".join(words)
    out = []
    for c in raw:
        if not isinstance(c, dict):
            continue
        share = evidence_share(str(c.get("evidence") or ""), thread_shingles, joined)
        entry = {**c, "evidence_share": round(share, 2), "evidence_found": share >= MIN_SHINGLE_SHARE}
        if c.get("type") == "paper_to_read":
            ids = list(dict.fromkeys(ARXIV_ID.findall(str(c.get("message") or ""))))
            entry["in_pool"] = any(pid in pool for pid in ids)
            entry["paper_evidence"] = {pid: paper_evidence(messages, pid)[1] for pid in ids}
            entry["evidence_found"] = entry["evidence_found"] and entry["in_pool"]
        out.append(entry)
    return out


def paper_name_index(messages: list[Any]) -> dict[str, set[str]]:
    """Every arXiv id in the tool results with the names the tool results give it (see paper_names)."""
    index: dict[str, set[str]] = {}
    for m in messages:
        if m.type != "tool":
            continue
        lines = m.text.splitlines()
        for i, line in enumerate(lines):
            for pid in set(ARXIV_ID.findall(line)):
                index.setdefault(pid, set()).update(paper_names(lines, i, pid))
    return index


def _name_pattern(name: str) -> re.Pattern:
    if " " in name:
        return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
    return re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")


def paper_evidence(messages: list[Any], paper_id: str) -> tuple[str, dict]:
    """The text around each mention of a paper in the thread's tool results, and what went into it.

    A mention is the paper's id or one of its names (paper_name_index); a name the
    tool results also give another paper is left out. Research reports often cite
    a paper by name, with the id only in a reference list, so the id alone misses
    what they say about it.

    Every mention gets a window reaching three times as far after it as before it,
    since a table row or list entry puts its claims after the name. Windows shrink
    (to 2 * PAPER_MIN_WINDOW at least) so that all of them fit under
    PAPER_CONTEXT_CHARS, and overlapping windows in one result are merged. A cap
    filled by the first mentions would hide later ones, such as a full-text read
    after an abstract-only one, and the judge would then doubt a true claim.
    """
    index = paper_name_index(messages)
    owners: dict[str, set[str]] = {}
    for pid, names in index.items():
        for name in names:
            owners.setdefault(name, set()).add(pid)
    names = sorted(n for n in index.get(paper_id, ()) if owners[n] == {paper_id})
    shared = sorted(n for n in index.get(paper_id, ()) if owners[n] != {paper_id})
    patterns = [_name_pattern(n) for n in names]
    found: list[tuple[int, int, int]] = []  # (message, start, end)
    id_hits = name_hits = 0
    for k, m in enumerate(messages):
        if m.type != "tool":
            continue
        for match in re.finditer(re.escape(paper_id), m.text):
            found.append((k, match.start(), match.end()))
            id_hits += 1
        for pattern in patterns:
            for match in pattern.finditer(m.text):
                found.append((k, match.start(), match.end()))
                name_hits += 1
    info = {"names": names, "shared_names": shared, "id_windows": id_hits, "name_windows": name_hits}
    if not found:
        return "", {**info, "merged_windows": 0, "cut": False}
    room = PAPER_CONTEXT_CHARS // len(found) - len(paper_id) - len("\n---\n")
    span = max(2 * PAPER_MIN_WINDOW, min(2 * PAPER_WINDOW, room))
    before, after = span // 4, span - span // 4
    windows: list[list[int]] = []
    for k, lo, hi in sorted(found):
        start, end = max(0, lo - before), hi + after
        if windows and windows[-1][0] == k and start <= windows[-1][2]:
            windows[-1][2] = max(windows[-1][2], end)
        else:
            windows.append([k, start, end])
    excerpts = [" ".join(messages[k].text[start:end].split()) for k, start, end in windows]
    joined = "\n---\n".join(dict.fromkeys(excerpts))
    cut = len(joined) > PAPER_CONTEXT_CHARS
    info.update(merged_windows=len(windows), cut=cut)
    return (joined[:PAPER_CONTEXT_CHARS] + " [...]" if cut else joined), info


def paper_context(messages: list[Any], paper_id: str) -> str:
    """The judge's excerpts for one paper; see paper_evidence."""
    return paper_evidence(messages, paper_id)[0]


def _listing_entry(i: int, cand: dict, messages: list[Any]) -> str:
    entry = f"[{i}] type: {cand.get('type')}\nmessage: {cand.get('message')}"
    if cand.get("type") != "paper_to_read":
        return entry
    ids = [pid for pid in ARXIV_ID.findall(str(cand.get("message") or ""))]
    shown = "\n".join(paper_context(messages, pid) for pid in dict.fromkeys(ids)).strip()
    return f"{entry}\nwhat the conversation shows about this paper:\n{shown or '(nothing)'}"


def judge_transcript(messages: list[Any]) -> str:
    """User turns and agent replies in full, tool results cut."""
    from .commit import read_proactive_tag

    lines = []
    for m in messages:
        text = m.text.strip()
        if not text:
            continue
        if m.type == "human":
            lines.append(f"USER: {text}")
        elif m.type == "ai":
            unprompted = read_proactive_tag(getattr(m, "additional_kwargs", None)) is not None
            lines.append(f"{'ASSISTANT (unprompted message)' if unprompted else 'ASSISTANT'}: {text}")
        elif m.type == "tool":
            cut = text if len(text) <= TOOL_CHARS else text[:TOOL_CHARS] + " [...]"
            lines.append(f"TOOL RESULT ({getattr(m, 'name', '') or ''}): {cut}")
    return "\n\n".join(lines)


def build_judge() -> Any:
    from ..llm import get_chat_model

    return get_chat_model(
        JUDGE_MODEL,
        provider=JUDGE_PROVIDER,
        model_kwargs=JUDGE_LOGPROBS,
        openrouter_provider=JUDGE_ROUTING,
    )


def _append(log_path: Path | None, record: dict) -> None:
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("[proactive ranker] could not write %s", log_path, exc_info=True)


async def _append_async(log_path: Path | None, record: dict) -> None:
    # File I/O off the event loop: the server rejects blocking calls on it.
    # A failed write never fails the check.
    if log_path is None:
        return
    try:
        await asyncio.to_thread(_append, log_path, record)
    except Exception:
        logger.warning("[proactive ranker] could not record the check", exc_info=True)


async def run_ranker(
    *,
    messages: list[Any],
    shadow_turn: Callable[[str], Awaitable[str | None]],
    judge: Any,
    thread_id: str,
    log_path: Path | None,
) -> str:
    """Run one ranked check; return the winner's text or ``NO_PUSH``.

    Raises :class:`RankerFailed` when the ranker or the judge gave no usable
    reply after :data:`ATTEMPTS` tries. The record is written either way.
    """
    record: dict[str, Any] = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "thread_id": thread_id,
    }
    try:
        return await _ranked(messages, shadow_turn, judge, record)
    except Exception as exc:
        record.setdefault("decision", "error")
        record.setdefault("reason", repr(exc))
        raise
    finally:
        await _append_async(log_path, record)


async def _ranked(messages, shadow_turn, judge, record: dict) -> str:
    pool = build_pool(messages)
    record["pool_size"] = len(pool)
    trigger = ranker_trigger(pool)

    parsed = None
    raw = None
    t0 = time.monotonic()
    for attempt in range(1, ATTEMPTS + 1):
        raw = await shadow_turn(trigger)
        parsed = parse_json(raw or "")
        if parsed and isinstance(parsed.get("candidates"), list):
            break
        parsed = None
    record["ranker_attempts"] = attempt
    record["ranker_seconds"] = round(time.monotonic() - t0, 1)
    if parsed is None:
        record["decision"] = "error"
        record["reason"] = "unparsable_candidates"
        record["ranker_raw"] = raw
        raise RankerFailed("ranker gave no parsable candidates")
    record["stage"] = parsed.get("stage")
    record["focus"] = parsed.get("focus")
    candidates = check_candidates(parsed["candidates"], messages, pool)
    record["candidates"] = candidates

    listing = "\n\n".join(_listing_entry(i, c, messages) for i, c in enumerate(candidates))
    prompt_head = f"<conversation>\n{judge_transcript(messages)}\n</conversation>\n\n"
    prompt = f"{prompt_head}<candidates>\n{listing}\n</candidates>"
    judged: dict = {}
    t0 = time.monotonic()
    for attempt in range(1, ATTEMPTS + 1):
        reply = await judge.ainvoke([SystemMessage(JUDGE_SYSTEM), HumanMessage(prompt)])
        judged = parse_json(reply.text) or {}
        if scores_complete(judged, len(candidates)):
            break
    record["judge_attempts"] = attempt
    record["judge_seconds"] = round(time.monotonic() - t0, 1)
    record["judge"] = judged
    if not scores_complete(judged, len(candidates)):
        record["decision"] = "error"
        record["reason"] = "incomplete_judge_scores"
        raise RankerFailed("judge gave no complete scores")

    scores, means_info = score_means(reply, judged.get("scores") or [])
    record["score_means"] = scores
    record.update(means_info)
    top = pick(candidates, scores)
    winner = top[0] if len(top) == 1 else None
    if len(top) > 1:
        winner = await _break_tie(judge, prompt_head, candidates, top, scores, record, messages)
    record["winner"] = winner
    if winner is None:
        record["decision"] = "no_push"
        logger.info("[proactive ranker] NO_PUSH (stage=%s, pool=%d)", record["stage"], len(pool))
        return "NO_PUSH"
    message = str(candidates[winner].get("message") or "").strip()
    record["decision"] = "push"
    record["message"] = message
    logger.info(
        "[proactive ranker] winner %s (stage=%s, pool=%d)",
        candidates[winner].get("type"),
        record["stage"],
        len(pool),
    )
    return message


async def _head_to_head(
    judge: Any, prompt_head: str, candidates: list[dict], order: list[int], messages: list[Any]
) -> dict:
    listing = "\n\n".join(_listing_entry(i, candidates[i], messages) for i in order)
    prompt = f"{prompt_head}<tied_candidates>\n{listing}\n</tied_candidates>"
    for attempt in range(1, ATTEMPTS + 1):
        reply = await judge.ainvoke([SystemMessage(TIE_SYSTEM), HumanMessage(prompt)])
        parsed = parse_json(reply.text) or {}
        choice = parsed.get("choice")
        if isinstance(choice, int) and choice in order:
            return {"order": order, "choice": choice, "reason": parsed.get("reason"), "attempts": attempt}
    return {"order": order, "choice": None, "attempts": ATTEMPTS}


async def _break_tie(
    judge: Any,
    prompt_head: str,
    candidates: list[dict],
    tied: list[int],
    scores: list[dict],
    record: dict,
    messages: list[Any],
) -> int | None:
    """Head-to-head judge call over the tied candidates, run in both orders.

    The same choice both times wins. A split, or a run with no usable reply,
    falls back to the higher stage_value; if that ties too, nothing is sent.
    """
    t0 = time.monotonic()
    runs = [
        await _head_to_head(judge, prompt_head, candidates, tied, messages),
        await _head_to_head(judge, prompt_head, candidates, tied[::-1], messages),
    ]
    choices = {r["choice"] for r in runs}
    tie: dict[str, Any] = {"tied": tied, "runs": runs}
    if len(choices) == 1 and None not in choices:
        winner, tie["resolved_by"] = runs[0]["choice"], "head_to_head"
    else:
        winner = stage_value_winner(tied, scores)
        tie["resolved_by"] = "stage_value" if winner is not None else "unresolved"
    tie["seconds"] = round(time.monotonic() - t0, 1)
    record["tie"] = tie
    logger.info("[proactive ranker] tie %s resolved by %s -> %s", tied, tie["resolved_by"], winner)
    return winner
