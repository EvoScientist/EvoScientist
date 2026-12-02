"""Tests for the proactive action ranker (rehearsal build)."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from EvoScientist.proactive import ranker


def _thread():
    return [
        HumanMessage(content="Review LLM judges for long-form answers.", id="h1"),
        AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "c1"}], id="a1"),
        ToolMessage(
            content="- Judge bias study (2401.11111): position bias in pairwise judges.\n"
            "- Calibrated judges (2402.22222): calibration with small models.",
            tool_call_id="c1",
            name="search",
            id="t1",
        ),
        AIMessage(content="The key paper is 2401.11111 on position bias.", id="a2"),
    ]


class _Reply:
    def __init__(self, text, logprobs=None):
        self.text = text
        self.response_metadata = {"logprobs": logprobs} if logprobs else {}


class _Judge:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def ainvoke(self, _messages):
        self.calls += 1
        return _Reply(self.replies.pop(0))


def _candidates(paper_id="2402.22222"):
    return {
        "stage": "literature_review",
        "focus": "LLM judges",
        "candidates": [
            {
                "type": "paper_to_read",
                "message": f"Read {paper_id}, it studies calibration with small models.",
                "evidence": "Calibrated judges (2402.22222): calibration with small models.",
            },
            {
                "type": "literature_gap",
                "message": "No paper covers judges for long-form answers.",
                "evidence": "Review LLM judges for long-form answers.",
            },
        ],
    }


def _scores(*totals):
    out = []
    for i, (ff, sv, nov, sp) in enumerate(totals):
        out.append({"index": i, "focus_fit": ff, "stage_value": sv, "novelty": nov, "specificity": sp})
    return json.dumps({"stage": "literature_review", "focus": "x", "scores": out})


def test_pool_keeps_only_ids_never_named_in_turns():
    pool = ranker.build_pool(_thread())
    assert list(pool) == ["2402.22222"]
    assert "Calibrated judges" in pool["2402.22222"]


def _named_thread(reply: str, files: str = ""):
    calls = [{"name": "write_file", "args": {"file_path": "plan.md", "content": files}, "id": "c2"}] if files else []
    return [
        HumanMessage(content="Search code review papers.", id="h1"),
        AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "c1"}], id="a1"),
        ToolMessage(
            content="### F3. Desiview: distilling desired comments\n"
            "- ID: arXiv 2412.20340. Title: *Distilling Desired Comments for Enhanced Code Review*.\n"
            "### 2.2 Empirical study: \"Go Home Copilot\" (arXiv 2607.21997) - ADJACENT (analysis)\n"
            "- **ABSTRACT ONLY - Learning to Commit: Organic Pull Requests** (arXiv:2603.26664).\n"
            "### Shortlist\n"
            "- Read in full: 2611.25918, 2401.07930. **ID and year:** a list.",
            tool_call_id="c1",
            name="search",
            id="t1",
        ),
        AIMessage(content=reply, tool_calls=calls, id="a2"),
    ]


ALL_NAMED = {"2412.20340", "2607.21997", "2603.26664", "2611.25918", "2401.07930"}


def test_pool_drops_a_paper_named_by_its_short_name_or_title():
    assert set(ranker.build_pool(_named_thread("Nothing named here."))) == ALL_NAMED
    assert "2412.20340" not in ranker.build_pool(_named_thread("Desiview reports 51.92% precision."))
    assert "2603.26664" not in ranker.build_pool(_named_thread("See Learning to Commit on PR memory."))
    assert "2607.21997" not in ranker.build_pool(_named_thread('As "Go Home Copilot" shows, replies are rare.'))


def test_pool_does_not_count_an_author_mention_as_discussed():
    thread = [
        AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "c1"}], id="a1"),
        ToolMessage(
            content='### F5. Ahmed & Eisty - "Hold on! Is my feedback useful?"\n- ID: arXiv 2501.06738.\n'
            "- **Sun et al.** (2409.10959): reviewer experience.",
            tool_call_id="c1",
            name="search",
            id="t1",
        ),
    ]
    authors_only = [*thread, AIMessage(content="Ahmed & Eisty and Sun et al. also looked at this.", id="a2")]
    assert set(ranker.build_pool(authors_only)) == {"2501.06738", "2409.10959"}
    titled = [*thread, AIMessage(content="Hold on! Is my feedback useful? asks exactly this.", id="a2")]
    assert set(ranker.build_pool(titled)) == {"2409.10959"}


def test_pool_gives_each_id_on_a_shared_line_only_its_own_name():
    line = "- **RECOMP** (2310.04408), **LongLLMLingua** (ACL 2024; 2310.06839) and Provence (2501.16214)."
    thread = [
        AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "c1"}], id="a1"),
        ToolMessage(content=line, tool_call_id="c1", name="search", id="t1"),
        AIMessage(content="LongLLMLingua compresses the context.", id="a2"),
    ]
    assert set(ranker.build_pool(thread)) == {"2310.04408", "2501.16214"}


def test_pool_ignores_labels_plain_words_and_list_headings():
    reply = "Abstract only, adjacent and ADJACENT, an empirical study, id and year, desiview, the Shortlist."
    assert set(ranker.build_pool(_named_thread(reply))) == ALL_NAMED


def test_pool_keeps_papers_only_written_into_files():
    pool = ranker.build_pool(_named_thread("Plan written.", files="[L: Desiview] and arXiv 2611.25918"))
    assert set(pool) == ALL_NAMED


def test_trigger_lists_pool_or_none():
    assert "- 2402.22222: line" in ranker.ranker_trigger({"2402.22222": "line"})
    assert "(none)" in ranker.ranker_trigger({})


def test_evidence_share_accepts_reformatted_quote_and_rejects_invented_one():
    words = ranker._words("Calibrated judges (2402.22222): calibration with small models, as reported.")
    shingles, joined = ranker._shingles(words), " ".join(words)
    assert ranker.evidence_share("calibrated judges 2402.22222 calibration with small models", shingles, joined) >= 0.7
    assert ranker.evidence_share("judges were trained on ten million labels", shingles, joined) == 0.0
    assert ranker.evidence_share("", shingles, joined) == 0.0


def test_scores_complete_needs_every_candidate_and_key():
    assert ranker.scores_complete(json.loads(_scores((5, 5, 5, 5), (4, 4, 4, 4))), 2)
    assert not ranker.scores_complete(json.loads(_scores((5, 5, 5, 5),)), 2)
    assert not ranker.scores_complete({"scores": [{"index": 0, "focus_fit": 5}]}, 1)
    assert not ranker.scores_complete({}, 1)


def test_pick_applies_evidence_and_bars():
    cands = [{"evidence_found": True}, {"evidence_found": True}, {"evidence_found": False}]
    scores = [
        {"index": 0, "focus_fit": 5, "stage_value": 5, "novelty": 3, "specificity": 5},  # novelty < 4
        {"index": 1, "focus_fit": 4, "stage_value": 5, "novelty": 4, "specificity": 5},  # 18, passes
        {"index": 2, "focus_fit": 5, "stage_value": 5, "novelty": 5, "specificity": 5},  # no evidence
    ]
    assert ranker.pick(cands, scores) == [1]
    scores[1]["specificity"] = 4  # total 17
    assert ranker.pick(cands, scores) == []


def test_pick_returns_every_candidate_tied_at_the_top():
    cands = [{"evidence_found": True}] * 3
    scores = [
        {"index": 0, "focus_fit": 4, "stage_value": 5, "novelty": 4, "specificity": 5},  # 18
        {"index": 1, "focus_fit": 5, "stage_value": 4, "novelty": 4, "specificity": 5},  # 18
        {"index": 2, "focus_fit": 4, "stage_value": 4, "novelty": 4, "specificity": 5},  # 17
    ]
    assert ranker.pick(cands, scores) == [0, 1]
    assert ranker.stage_value_winner([0, 1], scores) == 0
    scores[1]["stage_value"] = 5
    assert ranker.stage_value_winner([0, 1], scores) is None


@pytest.mark.asyncio
async def test_run_ranker_pushes_pool_paper_and_records(tmp_path):
    log = tmp_path / "r.jsonl"

    async def shadow(_trigger):
        return json.dumps(_candidates())

    judge = _Judge([_scores((5, 5, 5, 5), (4, 4, 4, 4))])
    text = await ranker.run_ranker(messages=_thread(), shadow_turn=shadow, judge=judge, thread_id="t", log_path=log)
    assert "2402.22222" in text
    record = json.loads(log.read_text().splitlines()[0])
    assert record["decision"] == "push" and record["winner"] == 0 and record["pool_size"] == 1


@pytest.mark.asyncio
async def test_paper_outside_pool_is_dropped(tmp_path):
    async def shadow(_trigger):
        return json.dumps(_candidates(paper_id="2401.11111"))  # already discussed

    judge = _Judge([_scores((5, 5, 5, 5), (3, 3, 3, 3))])
    text = await ranker.run_ranker(messages=_thread(), shadow_turn=shadow, judge=judge, thread_id="t", log_path=None)
    assert text == "NO_PUSH"


@pytest.mark.asyncio
async def test_malformed_replies_are_retried_then_fail(tmp_path):
    log = tmp_path / "r.jsonl"
    calls = []

    async def shadow(_trigger):
        calls.append(1)
        return '{"candidates": [{"type":"x":""}]}' if len(calls) < 2 else json.dumps(_candidates())

    judge = _Judge(["not json", _scores((5, 5, 5, 5),), _scores((5, 5, 5, 5), (4, 4, 4, 4))])
    text = await ranker.run_ranker(messages=_thread(), shadow_turn=shadow, judge=judge, thread_id="t", log_path=log)
    assert len(calls) == 2 and judge.calls == 3 and "2402.22222" in text

    async def broken(_trigger):
        return None

    with pytest.raises(ranker.RankerFailed):
        await ranker.run_ranker(messages=_thread(), shadow_turn=broken, judge=_Judge([]), thread_id="t", log_path=log)
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["decision"] == "error" and last["ranker_attempts"] == ranker.ATTEMPTS


def test_ranker_enabled_reads_env(monkeypatch):
    monkeypatch.delenv(ranker.RANKER_ENV, raising=False)
    assert not ranker.ranker_enabled()
    monkeypatch.setenv(ranker.RANKER_ENV, "1")
    assert ranker.ranker_enabled()


@pytest.mark.asyncio
async def test_record_write_does_not_block_the_event_loop(tmp_path):
    from blockbuster import blockbuster_ctx

    log = tmp_path / "new_dir" / "r.jsonl"

    async def shadow(_trigger):
        return json.dumps(_candidates())

    judge = _Judge([_scores((5, 5, 5, 5), (4, 4, 4, 4))])
    with blockbuster_ctx():
        text = await ranker.run_ranker(
            messages=_thread(), shadow_turn=shadow, judge=judge, thread_id="t", log_path=log
        )
    assert "2402.22222" in text
    assert json.loads(log.read_text().splitlines()[0])["decision"] == "push"


def _tie_scores():
    return _scores((5, 5, 4, 4), (5, 4, 5, 4))  # both 18; stage_value favours 0


@pytest.mark.asyncio
async def test_tie_head_to_head_agreeing_picks_that_candidate(tmp_path):
    log = tmp_path / "r.jsonl"

    async def shadow(_trigger):
        return json.dumps(_candidates())

    pick_one = json.dumps({"choice": 1, "reason": "gap matters more"})
    judge = _Judge([_tie_scores(), pick_one, pick_one])
    text = await ranker.run_ranker(messages=_thread(), shadow_turn=shadow, judge=judge, thread_id="t", log_path=log)
    assert text.startswith("No paper covers")
    record = json.loads(log.read_text().splitlines()[0])
    tie = record["tie"]
    assert tie["resolved_by"] == "head_to_head" and record["winner"] == 1
    assert [r["order"] for r in tie["runs"]] == [[0, 1], [1, 0]]


@pytest.mark.asyncio
async def test_tie_split_falls_back_to_stage_value(tmp_path):
    log = tmp_path / "r.jsonl"

    async def shadow(_trigger):
        return json.dumps(_candidates())

    # The judge prefers whichever comes first: a position bias, not a choice.
    judge = _Judge([_tie_scores(), json.dumps({"choice": 0}), json.dumps({"choice": 1})])
    text = await ranker.run_ranker(messages=_thread(), shadow_turn=shadow, judge=judge, thread_id="t", log_path=log)
    assert "2402.22222" in text
    assert json.loads(log.read_text().splitlines()[0])["tie"]["resolved_by"] == "stage_value"


@pytest.mark.asyncio
async def test_unresolved_tie_sends_nothing(tmp_path):
    log = tmp_path / "r.jsonl"

    async def shadow(_trigger):
        return json.dumps(_candidates())

    # Equal stage_value, and every head-to-head reply is unusable.
    judge = _Judge([_scores((5, 5, 4, 4), (4, 5, 5, 4))] + ["not json", json.dumps({"choice": 7})] * 3)
    text = await ranker.run_ranker(messages=_thread(), shadow_turn=shadow, judge=judge, thread_id="t", log_path=log)
    assert text == "NO_PUSH"
    record = json.loads(log.read_text().splitlines()[0])
    assert record["tie"]["resolved_by"] == "unresolved" and record["decision"] == "no_push"
    assert judge.calls == 1 + 2 * ranker.ATTEMPTS


def test_paper_candidate_shows_the_judge_what_the_thread_has_on_it():
    msgs = _thread()
    entry = ranker._listing_entry(0, _candidates()["candidates"][0], msgs)
    assert "what the conversation shows about this paper" in entry
    assert "Calibrated judges" in entry
    other = ranker._listing_entry(1, _candidates()["candidates"][1], msgs)
    assert "what the conversation shows" not in other
    unseen = ranker._listing_entry(0, {"type": "paper_to_read", "message": "Read 2499.00001."}, msgs)
    assert unseen.endswith("(nothing)")


def test_paper_context_shows_every_mention_under_the_cap():
    early = [f"ABSTRACT ONLY, list {i}: 2402.22222 " + "a" * 5000 for i in range(3)]
    late = "x" * 3000 + " 2402.22222, 6 pages, read in full. " + "y" * 3000
    msgs = [ToolMessage(content=t, tool_call_id=f"c{i}") for i, t in enumerate([*early, late])]
    ctx = ranker.paper_context(msgs, "2402.22222")
    assert "read in full" in ctx and "ABSTRACT ONLY" in ctx
    assert len(ctx) <= ranker.PAPER_CONTEXT_CHARS


def test_paper_context_windows_a_long_single_line_result():
    blob = "x" * 5000 + " 2402.22222 Calibrated judges " + "y" * 5000
    ctx = ranker.paper_context([ToolMessage(content=blob, tool_call_id="c")], "2402.22222")
    assert "Calibrated judges" in ctx and len(ctx) < 2 * ranker.PAPER_WINDOW + 50


def _token(text, probs=None):
    """One content token; probs maps alternative tokens to probabilities, the first is chosen."""
    import math

    probs = probs or {text: 1.0}
    chosen = next(iter(probs))
    return {
        "token": text,
        "logprob": math.log(probs[chosen]),
        "top_logprobs": [{"token": k, "logprob": math.log(p)} for k, p in probs.items()],
    }


def test_score_means_reads_the_digit_distribution_and_falls_back_to_the_integer():
    scores = [{"index": 0, "focus_fit": 4, "stage_value": 5, "novelty": 4, "specificity": 4}]
    tokens = [
        _token('{"scores": [{"index": 0, "focus_fit": '),
        _token("4", {"4": 0.25, "3": 0.75}),
        _token(', "stage_value": '),
        _token("5", {"5": 0.9, "4": 0.1}),
        _token(', "novelty": '),
        _token("4", {"4": 0.3, "x": 0.7}),  # mass on 1-5 below 0.5: keep the integer
        _token("}]}"),
    ]
    means, info = ranker.score_means(_Reply("", {"content": tokens}), scores)
    assert means[0]["focus_fit"] == pytest.approx(3.25)
    assert means[0]["stage_value"] == pytest.approx(4.9)
    assert means[0]["novelty"] == 4
    assert means[0]["specificity"] == 4
    assert info["fallback_fields"] == 2
    assert info["p_top"][0]["focus_fit"] == 0.25


def test_score_means_without_logprobs_keeps_the_integers():
    scores = [{"index": 0, "focus_fit": 4, "stage_value": 5, "novelty": 4, "specificity": 5}]
    means, info = ranker.score_means(_Reply("no logprobs"), scores)
    assert means == scores
    assert info["fallback_fields"] == 4


def test_pick_uses_the_mean_totals_and_floors():
    cands = [{"evidence_found": True}, {"evidence_found": True}]
    scores = [
        {"index": 0, "focus_fit": 3.95, "stage_value": 5, "novelty": 4.0, "specificity": 4.6},
        {"index": 1, "focus_fit": 3.85, "stage_value": 5, "novelty": 5, "specificity": 5},
    ]
    assert ranker.pick(cands, scores) == [0]  # 17.55 passes; candidate 1 is under the focus floor
    scores[0]["specificity"] = 4.5
    assert ranker.pick(cands, scores) == []  # 17.45 is under the bar


def test_span_names_drop_list_numbers_keep_a_short_name_before_a_colon_and_skip_sentences():
    assert ranker._span_names("10. AutoSearch", heading=False) == {"AutoSearch"}
    names = ranker._span_names("2. HALT: Verification-Aware Stopping for Retrieval-Augmented Search Agents", heading=False)
    assert "HALT" in names
    assert not any(n.startswith("2.") for n in names)
    assert ranker._span_names("Only the searcher is trained; the generator is frozen", heading=False) == set()


def test_paper_names_reads_a_name_right_before_the_id():
    assert ranker.paper_names(["- SimpleDeepSearcher (2505.16834): 69."], 0, "2505.16834") == {"SimpleDeepSearcher"}
    assert ranker.paper_names(["- Deep Research survey, Xu (2506.12594): 57."], 0, "2506.12594") == set()
    assert ranker.paper_names(["Open Deep Search (arXiv 2503.20201)"], 0, "2503.20201") == {"Open Deep Search"}


def test_paper_evidence_adds_what_a_report_says_about_the_paper_by_name():
    ids = ToolMessage(content="Citations: SimpleDeepSearcher (2505.16834): 69. Other (2506.12594): 57.", tool_call_id="c0")
    report = ToolMessage(
        content="x" * 2000 + " | SimpleDeepSearcher [12] | 871 curated SFT trajectories | SFT works. | " + "y" * 2000,
        tool_call_id="c1",
    )
    text, info = ranker.paper_evidence([ids, report], "2505.16834")
    assert "871 curated SFT trajectories" in text
    assert info["names"] == ["SimpleDeepSearcher"]
    assert info["id_windows"] == 1
    assert info["name_windows"] == 2
    assert len(text) <= ranker.PAPER_CONTEXT_CHARS + len(" [...]")


def test_paper_evidence_merges_overlapping_windows_and_skips_a_shared_name():
    msgs = [
        ToolMessage(content="- **CoRAG** (2501.14342): chains. CoRAG again here.", tool_call_id="c0"),
        ToolMessage(content="- **CoRAG** (2599.00001): a different paper with the same name.", tool_call_id="c1"),
    ]
    text, info = ranker.paper_evidence(msgs, "2501.14342")
    assert info["names"] == []
    assert info["shared_names"] == ["CoRAG"]
    assert info["merged_windows"] == 1
    assert "2599.00001" not in text


def test_pool_drops_a_paper_named_in_a_reply_by_its_listed_short_name():
    thread = [
        AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "c1"}], id="a1"),
        ToolMessage(content="**10. AutoSearch** (2604.17337): minimal search depth.", tool_call_id="c1", name="search", id="t1"),
    ]
    assert set(ranker.build_pool(thread)) == {"2604.17337"}
    named = [*thread, AIMessage(content="AutoSearch penalises over-search.", id="a2")]
    assert set(ranker.build_pool(named)) == set()


def test_a_plural_acronym_is_not_a_coined_name():
    assert not ranker._coined("LLMs")
    assert not ranker._coined("APIs")
    assert ranker._coined("SimpleDeepSearcher")
    assert ranker._coined("CoRAL")
