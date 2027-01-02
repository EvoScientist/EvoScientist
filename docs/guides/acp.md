# Editors (ACP)

`EvoSci acp` runs EvoScientist as an [Agent Client Protocol](https://agentclientprotocol.com) agent, so editors that embed agents (Zed, T3 Code, Neovim and Emacs plugins) can use it. The editor starts the command and talks to it over stdin and stdout.

## Set up

1. [Install EvoScientist](install.md), then add a custom ACP agent in the editor whose command is `EvoSci` with the argument `acp`. In Zed, add this to your settings; other editors take the same command and argument:

```json
{
  "agent_servers": {
    "EvoScientist": { "type": "custom", "command": "EvoSci", "args": ["acp"] }
  }
}
```

If the editor cannot find `EvoSci`, use the full path that `which EvoSci` prints (`where.exe EvoSci` on Windows).

2. If EvoScientist has no model credentials yet, editors that support it offer **Set up EvoScientist**: it asks for a model provider, a sign-in or key, and a model in a terminal (`EvoSci acp --onboard`). In other editors, run `EvoSci onboard` in a terminal. Then start a new session. `EvoSci onboard` also sets up everything else (skills, MCP servers, channels).

Each editor session is an EvoScientist conversation in the folder the editor opens. Turns run on the shared background server (`EvoSci server status`). It starts with the agent if it is not running (after sign-in, when EvoScientist has no credentials yet), and keeps running after the editor closes; `EvoSci server stop` stops it. The server reads your settings when it starts; a model, auxiliary model, fallback chain or recursion limit saved later applies from its next run, without a restart, except a move to a provider whose key, base URL or auth mode you saved since it started. After you sign in from the editor, a server that was started with older settings is restarted if nothing runs on it. Otherwise, and after any other change to a setting the server uses, the next session you open says so: run `EvoSci server stop` (the server's background jobs end), and your next prompt starts it with the new settings. A server that the desktop app or `EvoSci deploy` runs is never stopped from here: restart that app instead. A session that was already open keeps its model and model list.

## Modes and models

| Option | Values |
|---|---|
| Mode | **Ask**: the editor asks before shell commands, background processes, background agents, deletions and scheduled tasks. **Auto-approve**: they run without asking; a shell command that needs to write outside the sandbox's scope (`extra_write_paths`) is refused, so switch to Ask before a turn that needs one. |
| Model | The models of every provider EvoScientist has credentials for. |

A session starts in Auto-approve only when `auto_approve`, `auto_mode` or `dangerous_mode` is set in your config; otherwise it starts in Ask. Commands on your `shell_allow_list` run without asking in either mode, except one with `extra_write_paths`: Ask asks about it and Auto-approve refuses it. A turn that started in Auto-approve keeps running without asking: switching to Ask applies from your next prompt.

When the editor asks, **Allow … for this conversation** covers later calls of the same tool in that session, also those of its sub-agents; for `execute` that is every shell command except one with `extra_write_paths`. It is not offered for deletions, background agents, scheduled tasks and such a command, and switching the mode withdraws it.

**Reject** ends the turn, so your next prompt can say what to do instead. When the agent asked for several calls in one step and you allowed some of them, those run, the others are refused, and the turn carries on. A sub-agent's calls count on their own: rejecting all of them ends the turn. When another sub-agent is still working, the turn ends once it finishes and shows its result; stop the turn to cancel it instead.

## Questions

When the agent asks you something (`ask_user`), editors that support forms show one: pick a choice, or pick **Other** and type your answer. Declining the form, or submitting it with a required answer left empty (including **Other** with no text), tells the agent you chose not to answer; it gets none of the form's answers and carries on. Editors without forms get the questions as a message that ends the turn; answer them in your next prompt.

## MCP servers

MCP servers configured in the editor (stdio, HTTP or SSE) are available to that session only, next to the ones in EvoScientist's `mcp.yaml`; their tools are named `<server>_<tool>`, with `_` for characters that model providers refuse. If `mcp.yaml` has a tool with the same name, the editor's is used while its server is connected, and the one from `mcp.yaml` when that server cannot be reached after a few tries or the session has closed. EvoScientist keeps one connection per server while the session is open, so a stdio server is one process that keeps its state, started in the session's folder. Closing the session in the editor disconnects its servers at once, which also ends the stdio processes; when the editor exits without closing it, or that close fails, the same happens within a minute, or within a minute of the servers finishing their start if they were still starting. If a call finds its connection lost, it fails and EvoScientist connects to the server again; a call that is running when a remote server goes away may not return, so stop the turn if it hangs. A server that has not connected by your first prompt is reported there; EvoScientist keeps trying an HTTP or SSE server while the session is open, and its tools appear once it connects; a stdio server that does not start after a few tries needs a new session. Sub-agents of the session use the same servers; once the session has closed, a background sub-agent that still runs gets an error from them and carries on with its other tools. Scheduled tasks use only `mcp.yaml`. Like `mcp.yaml` tools, editor tools run without asking.

## Sub-agents

In editors that show sub-agents, each sub-agent the agent starts with `task` gets its own session: its task, its messages, its tool calls and its approvals appear there, and the main session shows it running, waiting for you, or done. Other editors show a sub-agent's tool calls on its `task` call. Sub-agents started from a `code_interpreter` script show on that call in every editor, and background sub-agents (by default writing and data analysis) show only the calls that start and check them.

## Past sessions

Editors can list the conversations in a folder, reopen one with its history, and delete one. The list includes conversations started in the TUI, the WebUI or a channel in that folder. A reopened conversation replays what it stores: after a context compaction, that is the summary and the messages since, and a sub-agent's work shows only as its final result. It starts with the model and mode from your config, whatever it used before. If another app left the conversation waiting at an approval or a question, your next message closes it as unanswered; while another app is running a turn in it, wait for that turn to end.

## Current limits

- Images and audio in prompts are not accepted.
- When a background process or an async sub-agent finishes, the agent is not told until you mention it.
