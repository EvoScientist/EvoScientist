# Security Policy

## Trust Model

EvoScientist is a **single-user local tool**. Its background server (port `6174`) and WebUI (port `4716`) assume anyone who can reach them *is* the machine's operator—so the WebUI, CLI, SDK clients, and LangGraph Studio all act with your local user permissions.

Keep these five boundaries in mind:

1. **Approval settings apply globally to the operator's runs.** Setting `auto_approve`, `auto_mode`, or `dangerous_mode` disables interactive confirmation for shell commands, deletions, background processes, background agents, and scheduled tasks, even if untrusted content the model reads tries to steer it. That trade-off is explicit when you disable approvals. With approvals on, a background agent can't stop to ask you, so approving its instructions also approves the commands it runs to carry them out.
2. **Hard-blocked commands vs. dangerous mode.** Privileged/destructive commands (`sudo`, `chmod`, `chown`, `mkfs`, `dd`, `shutdown`, `reboot`, `pkill`, `killall`) and catastrophic deletions (`rm -rf /`, `rm -rf ~`) are **refused as shell commands**, even in `dangerous_mode` (a sandboxed run's exceptions follow below). What `dangerous_mode` changes is lifting workspace confinement (allowing real filesystem paths), skipping heuristic dangerous-command checks (such as piping into an interpreter), and implying `auto_approve`. On a run whose commands run in the sandbox (opt-in for now, `EVOSCIENTIST_SANDBOX=1`), `chmod`, `chown` and `dd` pass, since the sandbox confines what they write (under Landlock `chmod` and `chown` stay refused), and the rest of the list still applies. The guard reads shell commands, not the code they run: a Python script that calls `os.chmod` isn't stopped. Treat it as a safety net, not a sandbox.
3. **The WebUI and the agent's file tools cannot weaken safety settings.** The settings API refuses writes to `auto_approve`, `auto_mode`, `dangerous_mode`, `shell_allow_list`, `sandbox_writable_paths`, bind hosts, `backend_allowed_origins`, and every channel setting (speech-to-text, `stt_*`, stays editable). Change those only from your own terminal (`EvoSci config set`, `EvoSci onboard`, CLI flags, env vars) or `~/.config/evoscientist/config.yaml`. The agent's file tools refuse to write or edit files in EvoScientist's config, data, and memories folders, even in a workspace that contains them (such as your home folder), except in `dangerous_mode`; deleting there follows the same approval rules as anywhere else. Still writable: profile notes, through the agent's `/memories/` path, and a workspace that itself lies inside one of these folders. *(Note: shell commands run as you, so any command that runs, with or without a prompt, can still edit `config.yaml` directly.)*
4. **Exposing `--host` is for trusted networks only.** Binding beyond `127.0.0.1` exposes an unauthenticated API that can execute shell commands. Only widen it on a private network you control (or tunnel over SSH instead—see [README.md](README.md#opening-from-another-machine)).
5. **One user per machine.** Loopback (`127.0.0.1`) blocks the network, not other local OS accounts. On a shared server, isolate each person in their own VM or container, or place authentication in front of the service.

The background server also takes runs that carry the reserved `evoscientist_close_pause` config key: such a run closes the conversation's open approval or question as rejected or unanswered, without running the agent. It can only refuse calls, never approve one, and it writes nothing a local client could not already write through the thread state API.

Behavior that follows directly from this model (such as a command running without a prompt when approvals are turned off) is expected, not a vulnerability.

## Supported Versions

Security fixes ship in the latest release. Update with:

```bash
EvoSci update
```

## Reporting a Vulnerability

Please report vulnerabilities privately via GitHub's [Private Vulnerability Reporting](https://github.com/EvoScientist/EvoScientist/security/advisories/new) (**Security** tab → **Report a vulnerability**). Do not open a public issue.
