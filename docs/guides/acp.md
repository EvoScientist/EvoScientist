# Editors (ACP)

`EvoSci acp` runs EvoScientist as an [Agent Client Protocol](https://agentclientprotocol.com) agent, so editors that embed agents (Zed, T3 Code, Neovim and Emacs plugins) can use it. The editor starts the command and talks to it over stdin and stdout.

## Set up

1. In the editor, add a custom ACP agent whose command is `EvoSci` with the argument `acp`. In Zed, add this to your settings; other editors take the same command and argument:

```json
{
  "agent_servers": {
    "EvoScientist": { "type": "custom", "command": "EvoSci", "args": ["acp"] }
  }
}
```

If the editor cannot find `EvoSci`, use the full path that `which EvoSci` prints (`where.exe EvoSci` on Windows).

2. If EvoScientist has no model credentials yet, editors that support it offer **Set up EvoScientist**: it runs the setup wizard (`EvoSci acp --onboard`) in a terminal. In other editors, run `EvoSci onboard` in a terminal, then start a new session.

Each editor session is an EvoScientist conversation in the folder the editor opens. Turns run on the shared background server (`EvoSci server status`). It starts with the agent if it is not running (after sign-in, when EvoScientist has no credentials yet), and keeps running after the editor closes; `EvoSci server stop` stops it. The server reads your settings when it starts. After you sign in from the editor, a server that was started with older settings is restarted if nothing runs on it; otherwise, and whenever you change settings while it runs, the session says so, and `EvoSci server stop` followed by restarting the agent in your editor applies them (the server's background jobs end).

## Modes and models

| Option | Values |
|---|---|
| Mode | **Ask**: the editor asks before shell commands, background processes, deletions and scheduled tasks. **Auto-approve**: they run without asking. |
| Model | The models of every provider EvoScientist has credentials for. |

A session starts in Auto-approve only when `auto_approve`, `auto_mode` or `dangerous_mode` is set in your config; otherwise it starts in Ask. Commands on your `shell_allow_list` run without asking in either mode. A turn that started in Auto-approve keeps running without asking: switching to Ask applies from your next prompt.

When the editor asks, **Allow for this session** covers later calls of the same tool in that session; for `execute` that is every shell command. It is not offered for deletions and scheduled tasks, and switching the mode withdraws it.

**Reject** ends the turn, so your next prompt can say what to do instead. When the agent asked for several calls in one step and you allowed some of them, those run, the others are refused, and the turn carries on. A sub-agent's calls count on their own: rejecting all of them ends the turn.

## Questions

When the agent asks you something (`ask_user`), editors that support forms show one: pick a choice, or pick **Other** and type your answer. Declining the form tells the agent you chose not to answer, and it carries on. Editors without forms get the questions as a message that ends the turn; answer them in your next prompt.

## MCP servers

MCP servers configured in the editor (stdio, HTTP or SSE) are available to that session only, next to the ones in EvoScientist's `mcp.yaml`; their tools are named `<server>_<tool>`. EvoScientist keeps one connection per server while the session is open, so a stdio server is one process that keeps its state, started in the session's folder. A server that cannot connect is reported at your first prompt and left out. Sub-agents of the session use the same servers; once the session has closed, a background sub-agent that still runs gets an error from them and carries on with its other tools. Scheduled tasks use only `mcp.yaml`. Like `mcp.yaml` tools, editor tools run without asking.

## Sub-agents

In editors that show sub-agents, each sub-agent the agent starts gets its own session: its task, its messages, its tool calls and its approvals appear there, and the main session shows it running, waiting for you, or done. Other editors show a sub-agent's tool calls on its `task` call.

## Past sessions

Editors can list the conversations in a folder, reopen one with its history, and delete one. The list includes conversations started in the TUI, the WebUI or a channel in that folder, as long as they ran on the background server. A reopened conversation replays what it stores: after a context compaction, that is the summary and the messages since, and a sub-agent's work shows only as its final result. If another app left the conversation waiting at an approval or a question, your next message closes it as unanswered.

## Current limits

- Images and audio in prompts are not accepted.
- When a background process or an async sub-agent finishes, the agent is not told until you mention it.
