# `stream-json` Output Protocol

`--output-format stream-json` turns a single-shot (`-p`) EvoScientist run into a clean, line-delimited JSON (JSONL) event stream on `stdout`—designed for scripts, SDKs, and external agent runtimes.

```bash
EvoSci -p "Summarize the attention mechanism into notes.md" \
  --output-format stream-json \
  --auto-mode \
  --workdir /path/to/task
```

## Stream Contract

- **`stdout` is pure JSONL:** One complete JSON object per line—parse line by line with `json.loads`. Nothing human-formatted is ever written to `stdout`.
- **`stderr` is human logs:** Status messages, resume hints, and error panels go to `stderr`. Treat `stderr` as diagnostics, not protocol.
- **Forward-compatible dispatch:** Every object has a `type` field. Ignore unrecognized `type` values and unknown fields so new event types never break your parser.
- **Unattended by default:** `stream-json` implies `--auto-mode` so runs proceed straight to a terminal `done` (or `error`) event. Where no sandbox runs, such a run's commands need your one-time [consent](sandbox.md#unattended-runs); until then each comes back as a tool result starting with `Error:` that names the command to give it. Pass `--no-auto-mode` to emit `interrupt` / `ask_user` events instead—note that the process then ends immediately (`… → interrupt → done → EOF`) rather than blocking on `stdin` (resuming via `--resume` is experimental).

## Event Types

| `type` | Fields | Meaning |
|---|---|---|
| `thinking` | `content`, `id` | Model reasoning text |
| `text` | `content` | Assistant output chunk |
| `tool_call` | `name`, `args`, `id` | Tool invocation |
| `tool_result` | `name`, `content`, `success`, `id` | Tool output (`id` matches `tool_call`; `content` is the tool's whole output as text) |
| `file_change` | `id`, `file_change`, `subagent` and `instance_id` *(inside a sub-agent)* | What a file tool changed, after its `tool_result`; other events can come between them, so match on `id` and `instance_id` (two sub-agents' calls can share an `id`) |
| `subagent_start` | `name`, `description`, `instance_id`, `tool_call_id` | Sub-agent delegation began (`description` is the `task` call's on the `langgraph_server` gateway, empty on the local runtime or when unknown) |
| `subagent_tool_call` | `subagent`, `name`, `args`, `id`, `instance_id` | Tool call inside a sub-agent |
| `subagent_tool_result` | `subagent`, `name`, `content`, `success`, `id`, `instance_id` | Tool result inside a sub-agent (whole, as `tool_result`) |
| `subagent_text` | `subagent`, `content`, `instance_id` | Text emitted by a sub-agent |
| `subagent_end` | `name`, `instance_id`, `tool_call_id`, `paused` or `detached` *(when true)* | Sub-agent's events stopped: it finished, paused for approval/question, or goes on unseen (see below) |
| `summarization_start` | — | Context compaction started |
| `summarization` | `content` | Context compaction summary |
| `usage_stats` | `input_tokens`, `output_tokens` | Token counts (may appear multiple times; sum them) |
| `interrupt` | `interrupt_id`, `action_requests`, `review_configs`, `subagent` and `instance_id` *(when a sub-agent asks, `langgraph_server` gateway)* | HITL approval interrupt (`--no-auto-mode`) |
| `ask_user` | `interrupt_id`, `questions`, `tool_call_id`, `subagent` and `instance_id` *(when a sub-agent asks, `langgraph_server` gateway)* | Clarifying question (`--no-auto-mode`) |
| `rubric_evaluation_start` | `iteration` | Rubric grading pass began (`--rubric`) |
| `rubric_evaluation` | `iteration`, `result`, `explanation`, `criteria`, `unverified` | Rubric verdict (`satisfied`, `needs_revision`, `max_iterations_reached`, `failed`, or `grader_error`) |
| `rubric_evaluation_deferred` | `tasks`, `processes` | Interactive `/rubric` or `/goal` only (never emitted by `-p`): grading deferred until background work finishes |
| `model_retry` | `attempt`, `wait_seconds`, `reason`, `budget_left_seconds`, `cause`, `instance_id`, `subagent`, `discarded` | Transient failure scheduled for retry (`cause`: `exception` or `finish_reason`) |
| `model_output_discarded` | `instance_id`, `discarded` | Partial output dropped when a fallback model took over without a retry notice |
| `error` | `message` | Unhandled run error |
| `done` | `content`, `response`, `last_pass_response` | End of stream; `response` is the authoritative final text |

### Field Notes

- **`tool_result.content`:** The whole result as text, not shortened, even when it is too large for the model's context, so one line can be megabytes long: read lines without a size limit. The exception is a turn the server recovers from its stored messages (its live events were lost), which carries what the model got: for such a result, deepagents' short notice. A binary file `read_file` returns is a placeholder, not its data: `[OK] Image displayed: <path> (<media type>)` for a picture and `[OK] File read: <path> (<media type>)` for any other file (a PDF, audio); a result that mixes text and images (some MCP tools) is only `[OK] Image displayed`, without its text.
- **`tool_result.success`:** `false` when the tool errored, `execute` exited non-zero (even `grep` with no matches), `code_interpreter` raised, or output (other than `write_todos`) begins with `[FAILED]` / `[TOOL ERROR]` or shows an error in its first 3 lines.
- **`file_change`:** What a `write_file`, `edit_file` or `delete` call changed; its payload is in [`file_change` payloads](#file_change-payloads).
- **`discarded` on retry/fallback events:** Object `{text_chars, thinking_chars, tool_call_ids}` telling UIs what streamed output from the failed attempt to roll back. On `model_retry`, `subagent` and `instance_id` are empty for the main agent; otherwise `subagent` is the sub-agent's name, or `rubric_grader` for the grader.
- **`interrupt.action_requests`:** One entry per gated call, `{name, args, description, tool_call_id}`; `tool_call_id` matches that call's `tool_call` (or `subagent_tool_call`) event. On the local runtime, a call whose arguments lack a closing quote or bracket gets that event only when it starts, so after the approval. A call the provider sent without an ID has `tool_call_id` set to `""`, and no `tool_call` event matches it.
- **`subagent` and `instance_id` on `interrupt` and `ask_user`:** On the `langgraph_server` gateway they name the sub-agent that asks, matching its `subagent_*` events. They are absent when the main agent asks, on the local runtime, and for a sub-agent's request that a turn reads back from thread state without having seen any of that sub-agent's events.
- **`subagent_end`:** `tool_call_id` names the `task` call that started the sub-agent, as on its `subagent_start`. A plain end means its work ended (finished, or cut short when the turn failed or was stopped). Its `task` call's `tool_result` can come before or after it (its `id` is this `tool_call_id`), and a failed or stopped turn can end without one. When a turn stops at an `interrupt` or `ask_user`, the sub-agent that asked, and any sub-agent it runs inside, ends as `paused`: it continues once that is answered, and the resumed run sends a new `subagent_start` with the same `instance_id`, the same sub-agent going on. Other sub-agents still open on the `langgraph_server` gateway end as `detached`: they keep working on the server, unseen. The `tool_result` of their `task` call (`tool_call_id`) tells how they ended, but only a run that resumes the pause streams it: an interactive session that approves or answers the pause gets it in that turn, or in a later one when that turn pauses again first. A stream-json run cannot answer a pause, and a run that starts with a new message, such as `--resume`, does not resume it, so a stream-json client never gets that result; the thread's stored messages keep it. On the `langgraph_server` gateway, a call whose result never streamed, such as one cut off when its tool's connection was lost, gets its stored result when the run ends: its `tool_result`, or for a call inside a sub-agent its `subagent_tool_result`, which then comes after that sub-agent's `subagent_end`. This covers calls of sub-agents started with `task`, whose result records the sub-agent's checkpoint, but not calls inside a sub-agent's own sub-agents, nor the calls a `detached` sub-agent had open when it was detached.
- **`done.last_pass_response`:** Present once a `--rubric` run has been graded (absent when it stopped before any grading pass)—contains only the text written after the final revision feedback, empty when that pass wrote none (while `response` concatenates all passes separated by blank lines).

### `file_change` payloads

The first row that matches decides:

| When | `file_change` |
|---|---|
| The tool returned an error | no event |
| `delete` | `{path, deleted: true}`, without reading it; `path` can be a folder, deleted with everything in it |
| The file before or after is over 256,000 bytes | `{path, truncated: true}`: too large to compare, so it may not have changed |
| The file before or after cannot be read or is not UTF-8 text, or the file did not change | no event |
| The text before and after adds up to over 256,000 characters | `{path, truncated: true}`, as above |
| The diff is over 64,000 characters | `{path, added, removed, created, truncated: true}` |
| Otherwise | `{path, diff, added, removed, created}` |

`diff` is a unified diff and `created` is `true` for a new file. Match the event to its `tool_result` (`subagent_tool_result` inside a sub-agent) on `id` and `instance_id`. It follows the tool's own status, so it can come with a result whose `success` is `false` because its text looked like an error. The diff compares the file before and after the call, so another agent writing the same file at that moment shows up in it.

### History Replay

A frontend that restores a conversation replays the thread's stored messages as these same events, in order: `thinking`, `text`, `tool_call`, `tool_result`, `file_change` and `summarization`. Sub-agent work is not stored, so a `task` call replays as its call and final result. A replayed `tool_result` for a call that did not run to its end carries `ended`: `rejected` (it was asked about at an approval and did not run: refused, left unanswered, stopped there, or past the approval round limit) or `interrupted` (closed without a result when the turn was stopped, failed, or ended at an approval or question before it finished). Replay adds one event a `stream-json` run never emits:

| `type` | Fields | Meaning |
|---|---|---|
| `user_message` | `content`, `label` *(harness-added)* | A stored user message. One the harness added (a pinned skill, rubric feedback) has empty `content` and a short `label` instead |

## Example Transcript

```jsonl
{"type": "thinking", "content": "I should write the notes file.", "id": 0}
{"type": "tool_call", "name": "write_file", "args": {"file_path": "notes.md", "content": "..."}, "id": "call_1"}
{"type": "tool_result", "name": "write_file", "content": "wrote 412 bytes", "success": true, "id": "call_1"}
{"type": "file_change", "id": "call_1", "file_change": {"path": "/notes.md", "diff": "...", "added": 12, "removed": 0, "created": true}}
{"type": "text", "content": "Done — notes.md now summarizes attention."}
{"type": "usage_stats", "input_tokens": 5123, "output_tokens": 388}
{"type": "done", "content": "Done — notes.md now summarizes attention.", "response": "Done — notes.md now summarizes attention."}
```

## Implementer Checklist

- Read `stdout` line by line (never buffer as a single JSON array).
- Parse each line as a full JSON object—fields like `args`, `action_requests`, and `questions` are nested objects/arrays.
- Correlate `tool_call` and `tool_result` via `id`; accumulate `text` for live display, and treat `done.response` as final.
- Sum `usage_stats` across the run, and ignore unknown event `type`s safely.
