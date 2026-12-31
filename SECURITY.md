# Security Policy

## Trust Model

EvoScientist is a **single-user local tool**. Its background server (port `6174`) and WebUI (port `4716`) assume anyone who can reach them *is* the machine's operator—so the WebUI, CLI, SDK clients, and LangGraph Studio all act with your local user permissions.

Keep these five boundaries in mind:

1. **Approval settings apply globally to the operator's runs.** Setting `auto_approve`, `auto_mode`, or `dangerous_mode` disables interactive confirmation for shell commands, deletions, background processes, background agents, and scheduled tasks, even if untrusted content the model reads tries to steer it. That trade-off is explicit when you disable approvals. With approvals on, a background agent can't stop to ask you, so approving its instructions also approves the commands it runs to carry them out.
2. **Hard-blocked commands vs. dangerous mode.** Privileged/destructive commands (`sudo`, `chmod`, `chown`, `mkfs`, `dd`, `shutdown`, `reboot`, `pkill`, `killall`) and catastrophic deletions (`rm -rf /`, `rm -rf ~`) are **refused as shell commands**, even in `dangerous_mode` (a sandboxed run's exceptions follow below). What `dangerous_mode` changes is lifting workspace confinement (allowing real filesystem paths), skipping heuristic dangerous-command checks (such as piping into an interpreter), and implying `auto_approve`. On a run whose commands run in the sandbox (opt-in for now, `EVOSCIENTIST_SANDBOX=1`), `chmod`, `chown` and `dd` pass, since the sandbox confines what they write (under Landlock `chmod` and `chown` stay refused), and the rest of the list still applies. The guard reads shell commands, not the code they run: a Python script that calls `os.chmod` isn't stopped. Treat it as a safety net, not a sandbox.
3. **The WebUI and the agent's file tools cannot weaken safety settings.** The settings API refuses writes to `auto_approve`, `auto_mode`, `dangerous_mode`, `shell_allow_list`, `sandbox_writable_paths`, bind hosts, `backend_allowed_origins`, and every channel setting (speech-to-text, `stt_*`, stays editable). Change those only from your own terminal (`EvoSci config set`, `EvoSci onboard`, CLI flags, env vars) or `~/.config/evoscientist/config.yaml`. The agent's file tools refuse to write or edit files in EvoScientist's config, data, and memories folders, even in a workspace that contains them (such as your home folder), except in `dangerous_mode`; deleting there follows the same approval rules as anywhere else. Still writable: profile notes, through the agent's `/memories/` path, and a workspace that itself lies inside one of these folders. *(Note: shell commands run as you, so any command that runs, with or without a prompt, can still edit `config.yaml` directly.)*
   The file tools also refuse to write or edit the files in your home folder that a later shell, login or git run reads, except in `dangerous_mode`: also through a link, the file a listed link points to, and a file that does not exist yet. Deleting one follows the approvals, like any other delete: with `auto_approve` and the workspace at the home folder, the agent can remove `~/.bashrc` or `~/.ssh` without asking. Sandboxed commands may not write them either, apart from `~/.ssh/known_hosts`. To change one, run a command; with the sandbox on, name it in `extra_write_paths`, which you approve (one that does not exist yet can also be created by a plain command under bubblewrap, see below). `~/.config` stands for `$XDG_CONFIG_HOME` when that is set, and `EvoSci config get sandbox_writable_paths` prints the list for your platform:
   - **Shell start-up files:** `~/.profile`, `~/.bash_profile`, `~/.bash_login`, `~/.bashrc`, `~/.bash_logout`; `~/.zshenv`, `~/.zprofile`, `~/.zshrc`, `~/.zlogin`, `~/.zlogout`, and when EvoScientist's own environment sets `ZDOTDIR` (setting it in `~/.zshenv` does not count) `$ZDOTDIR/.zshenv`, `$ZDOTDIR/.zprofile`, `$ZDOTDIR/.zshrc`, `$ZDOTDIR/.zlogin`, `$ZDOTDIR/.zlogout`; `~/.config/fish/`; on Windows `<Documents>/PowerShell/` and `<Documents>/WindowsPowerShell/`.
   - **Programs started at login:** `~/.config/autostart/` and `~/.config/systemd/user/` on Linux, `~/Library/LaunchAgents/` on macOS, the `<Startup>/` folder on Windows.
   - **Git and credentials:** `~/.gitconfig`, `~/.config/git/config`, `~/.config/git/credentials`, `~/.git-credentials`, `~/.netrc`, `~/.ssh/`.

   No such list is complete: it does not cover programs in `~/.local/bin`, a file that a start-up file loads, or the file that a link inside a listed folder points to (`~/.config/fish/config.fish` linked into a dotfiles folder): file tools refuse it through the link but not by its own path, and commands may write it. Under bubblewrap, a command can still create a listed file that does not exist yet (the next command cannot change it); rename a folder above a listed entry that does not lie directly in the home folder (such as `~/.config`, or the folder `$ZDOTDIR` names) and make a new one in its place; and replace a listed start-up file that is a link in a folder it may write. A listed credential file that is such a link turns the sandbox off. Under Landlock, a workspace at the home folder runs without the sandbox, and a listed file inside another workspace stays writable for commands. On Windows the list follows your user folder (`USERPROFILE`): a `HOME` set to another folder for Git or Git Bash is not covered.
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
