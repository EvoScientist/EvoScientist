# The command sandbox

EvoScientist runs the agent's shell commands in an OS sandbox where one can run. Commands may read everything and use the network, but write only to the workspace and a few folders EvoScientist names. At start-up EvoScientist says which sandbox runs, or why none does, and links the section of this page for that reason. The interactive CLI and the TUI keep a `sandbox:` badge in the status bar and print the full line once, when it says more than the badge: why the sandbox is off, or what it leaves open on this run (see [below](#landlock-limits)). A badge cannot carry either, and it is hidden on a narrow terminal. `EvoSci deploy` and the WebUI launcher print the line at every start; `-p`, `EvoSci serve` and editors (ACP) speak only when the sandbox is off.

The sections below keep their links when their headings change, so a message from an older release still lands in the right place.

## Where it runs

| Platform | Commands run under | [Runs nobody approves](#unattended-runs) | Notes |
|---|---|---|---|
| Linux | bubblewrap | run | Where it can start: installed, and user namespaces allowed. |
| Linux, bubblewrap blocked | Landlock | run | Ubuntu 24.04 before an [administrator allows bubblewrap](#ubuntu-apparmor), most containers. Linux 5.19 or later; [leaves some paths open](#landlock-limits). |
| macOS | Seatbelt | run | `/usr/bin/sandbox-exec`, which macOS ships. |
| Native Windows | no sandbox | run once you consent | Approvals and the command checks. For a sandbox, use WSL2 (it runs as Linux) or Docker. |
| EvoScientist's Docker image | no sandbox | run, unless you say no | The container is the boundary. |

Everywhere, `dangerous_mode` turns the sandbox off for the session. It is the only way to turn it off, and it also turns approvals off.

Programs that mount or rely on setuid (Apptainer, Singularity, FUSE tools) do not work inside the sandbox; a session that needs them needs `dangerous_mode`. `sudo` is refused with or without it: run privileged commands in your own terminal.

## What commands may write

By default, sandboxed commands may write:

- the workspace (in `--mode=run`, the run folder), apart from its `skills/` and `media/` folders. Where git tracks files in those two, a branch switch, pull, reset or stash cannot change them: `git checkout` prints `unable to unlink` yet exits 0, and a later `git commit -a` takes the old files back. Run such git commands outside EvoScientist;
- their own `$TMPDIR`, a private folder EvoScientist makes for each process (use it instead of `/tmp`);
- the research environment and the package caches (`~/.cache`, `~/.npm`, conda's `pkgs`, Triton's kernel cache on Linux, `~/Library/Caches` on macOS, and the folders their variables name, such as `PIP_CACHE_DIR` or `HF_HOME`);
- Jupyter's data folder, matplotlib's config folder and uv's Python downloads (on Linux `~/.local/share/jupyter`, `~/.config/matplotlib`, `~/.local/share/uv/python`; on macOS `~/Library/Jupyter`, `~/.matplotlib` and the same uv folder), so that `python -m ipykernel install --user` and `uv python install` work;
- the Node that `EvoSci setup` installs, which is npm's global prefix, so `npm install -g` works;
- the agent's Python environment when it is a venv or conda environment of its own, and the repository's git folder when it lies outside the workspace (a workspace in a subfolder of a repository, a worktree or a submodule);
- on Linux, a `TMPDIR` EvoScientist was started with, as clusters give each job (never `/tmp` itself);
- `~/.ssh/known_hosts`, which can be appended to but not replaced through a temporary file: `ssh-keygen -R` needs `~/.ssh` in `extra_write_paths`.

`EvoSci config get sandbox_writable_paths` prints the list for your machine, with your changes applied. Everything else is read-only for commands, including the rest of your home folder, EvoScientist's config, data and memories folders, and the files listed in [SECURITY.md](../../SECURITY.md) (shell start-up files, programs started at login, git and credential files). So by default commands cannot, for example, run `git config --global`, `pip install --user`, `uv tool install`, or `conda create` into your home folder. The agent's prompt names the folders its commands may write.

A folder from this list that does not exist yet is made before a sandboxed command runs, so the first command after a fresh install may leave new empty folders such as `~/.npm`. The repository's git folder and the agent's Python environment are not made, so that `git clone <url> .` still finds an empty place; when one of them lies outside the workspace and a command removes it, a command cannot make it again in that session. Under bubblewrap, a read-only path that does not exist yet (such as the workspace's `skills/`) can be created by a command; it is protected from the next command on.

## Writing more

There are two ways, so that turning the sandbox off is never the only one:

- **A folder for every session:** add it to `sandbox_writable_paths`, comma-separated; a path written with a leading `-` drops a built-in folder.

  ```bash
  EvoSci config set sandbox_writable_paths "/scratch/me, ~/datasets, -~/.npm"
  EvoSci config get sandbox_writable_paths   # the resulting list
  ```

  It is read when EvoScientist starts: run `EvoSci server stop` and start again. The WebUI cannot change it.
- **A folder for one command:** the agent can ask to run a command with `extra_write_paths`, which you approve on the card like any other command. Everything below such a path is writable for that command apart from EvoScientist's config, data and memories folders: with `~` named and the workspace under it, the workspace's `skills/` is writable too. On a Landlock run, a path that holds one of those folders, such as `~`, is refused. Runs that never pause for a person (scheduled tasks, background agents) cannot use it.

<a id="unattended-runs"></a>
## Runs nobody approves

Some runs never pause for a person: `auto_approve`, `auto_mode` (also the default of `-p --output-format stream-json`), the editor's Auto-approve mode, async sub-agents, scheduled tasks, the async expert container and AutoSkills. Where such a run has no sandbox, its commands run only once you have consented, once for this machine:

```bash
EvoSci config set allow_unattended_without_sandbox true    # allow
EvoSci config set allow_unattended_without_sandbox false   # refuse
EvoSci config get allow_unattended_without_sandbox         # true, false or not answered
```

- **When you are asked:** the first `EvoSci` start at a terminal (TUI, classic CLI, WebUI launcher) asks when the workspace has no sandbox and the setting is not answered; Ctrl+C leaves it unanswered. Starts that cannot ask (`-p`, `serve`, `deploy`, the desktop app) say at start-up how to allow it, until you answer.
- **Until you allow it,** each such command is refused with one line that names why and the command above, and the run's agent reports it. Creating a scheduled task that will be refused says so.
- **What a yes covers:** every run on this machine without a sandbox, whatever the reason: the machine has none (native Windows, a container where neither bubblewrap nor Landlock runs), this workspace cannot have one ([a workspace Landlock cannot confine](#landlock-workspace), [a link](#protected-links)), or a passing condition ([no temporary folder](#temporary-folder)). Where the reason has a fix, the fix gives the run its sandbox back.
- **What still guards a consented run:** the always-refused list and the dangerous-command check, which refuses a pipe into an interpreter or a network tool. That check looks at the top-level command only, not inside a quoted payload such as `bash -c '...'` or `ssh host '...'`.
- **No consent is needed** on a sandboxed run, on a run that pauses for approval (also when you answer "approve all" or the command is on `shell_allow_list`), or with `dangerous_mode`, which counts as consent as the process started with it (after changing it, restart). In [EvoScientist's Docker image](#docker) "not answered" counts as yes.

The setting is read from `config.yaml` at each command, so a change applies at once, also in a background server that is already running. No environment variable or project `.env` sets it, and the WebUI cannot change it.

## Why commands run without the sandbox

<a id="dangerous-mode"></a>
### `dangerous_mode` is on

`dangerous_mode` turns the sandbox off for the session, as well as the approvals. It is the only way to turn the sandbox off. Use it for a session that needs tools the sandbox cannot run, such as programs that mount or rely on setuid (Apptainer, Singularity, FUSE tools).

<a id="windows"></a>
### Native Windows

Native Windows has no sandbox. Commands run with approvals and the command checks, and runs nobody approves need your [consent](#unattended-runs). For a sandbox, run EvoScientist under WSL2, which runs as Linux, or in Docker.

<a id="other-platforms"></a>
### Other platforms

EvoScientist has a sandbox for Linux and macOS only. On other platforms commands run with approvals and the command checks, and runs nobody approves need your [consent](#unattended-runs).

<a id="macos"></a>
### macOS: `sandbox-exec` does not start

On macOS, commands run under Seatbelt through `/usr/bin/sandbox-exec`, which macOS ships. When it is missing or fails its start check, the start-up message gives what happened. Check that `/usr/bin/sandbox-exec` runs, then run `EvoSci server stop` and start EvoScientist again.

<a id="macos-already-sandboxed"></a>
### macOS: EvoScientist already runs in a sandbox

macOS does not start a second sandbox inside one, so EvoScientist cannot sandbox its commands when it was started from a sandboxed app. Start it outside that sandbox, for example from Terminal, after `EvoSci server stop`, so the background server restarts too.

<a id="temporary-folder"></a>
### The commands' temporary folder cannot be made

Each EvoScientist process gives sandboxed commands a private temporary folder in `/tmp` (or in a short `TMPDIR` it inherits). When it cannot be made, the message names the cause: free space in `/tmp`, mount a writable `/tmp`, or make it writable for this user (mode 1777). Then run `EvoSci server stop` and start EvoScientist again.

<a id="install-bubblewrap"></a>
### Linux: bubblewrap is not installed

On Linux, commands run under bubblewrap where it can start, and under Landlock otherwise. Install bubblewrap with your package manager (`sudo apt install bubblewrap`, `sudo dnf install bubblewrap`), then run `EvoSci server stop` and start EvoScientist again. EvoScientist looks for `bwrap` in `/usr/bin`, `/bin`, `/usr/local/bin` and, on NixOS, `/run/current-system/sw/bin`, and never on `PATH`.

<a id="ubuntu-apparmor"></a>
### Ubuntu 24.04: AppArmor blocks bubblewrap

Ubuntu 24.04 restricts user namespaces with AppArmor, which stops bubblewrap from starting. Until an administrator allows it, commands run under Landlock where it is available. These commands load a profile for the system's `bwrap` only:

```bash
printf '%s\n' 'abi <abi/4.0>,' 'include <tunables/global>' \
  'profile bwrap /usr/bin/bwrap flags=(unconfined) {' '  userns,' '}' \
  | sudo tee /etc/apparmor.d/bwrap
sudo apparmor_parser -r /etc/apparmor.d/bwrap
```

Then run `EvoSci server stop` and start EvoScientist again. The profile opens user namespaces for `bwrap` alone, unlike the setting that lifts the restriction for every program, and it does not stack a second confinement as `bwrap-userns-restrict` does.

<a id="user-namespaces"></a>
### Linux: bubblewrap cannot start

bubblewrap needs unprivileged user namespaces. When it cannot start and no AppArmor restriction is set, they may be turned off on this machine (for example with `user.max_user_namespaces=0`); ask an administrator. Commands run under Landlock where it is available.

<a id="containers"></a>
### Inside a container

In most containers (devcontainers, Codespaces, most pods) bubblewrap cannot start. Commands then run under Landlock where the kernel and the container allow it, and otherwise without a sandbox.

<a id="docker"></a>
### EvoScientist's Docker image

In the official image the container is the boundary, and no sandbox runs inside it. The host stays protected. The mounted workspace and the data volume (memories, settings, sessions) are guarded by approvals and the command checks. Runs nobody approves run commands here unless you refuse them with `EvoSci config set allow_unattended_without_sandbox false` in the container (see [Runs nobody approves](#unattended-runs)).

<a id="protected-links"></a>
### A link the sandbox cannot protect

bubblewrap keeps EvoScientist's folders and the credential files in your home folder read-only by mounting over them, and it cannot mount on a link. When a link on the way to one of them lies in a folder commands may write, a command could replace the link, so the session runs without the sandbox. The message names the link: replace it with what it points to, or work in a folder that does not hold it, then run `EvoSci server stop` and start again.

<a id="landlock"></a>
### Linux: Landlock cannot run either

Landlock needs Linux 5.19 or later (Landlock ABI 2) with Landlock turned on at boot (`landlock` in the kernel's `lsm=` option). A container's seccomp profile can refuse it too. Where neither bubblewrap nor Landlock can run, commands run without a sandbox; the message says what stops each one.

<a id="landlock-workspace"></a>
### Landlock: a workspace it cannot confine

Landlock can only grant folders, not keep part of a granted folder read-only. So under Landlock a workspace at or above the home folder, or one that overlaps EvoScientist's config or data folder, runs without the sandbox: the credentials and settings there would be writable. Start EvoScientist from a project folder. bubblewrap, where it can run, sandboxes such a workspace.

## What a sandboxed run leaves open

<a id="landlock-limits"></a>
### What Landlock does not protect

The start-up line names these in a word ("Not protected on this run: skills/, media/"), also in the interactive CLI and the TUI, where the sandbox is otherwise only a badge.

- **Paths inside the workspace** that are read-only under bubblewrap: the workspace's `skills/` and `media/`, memories placed in the workspace, and listed home-folder files that lie in the workspace.
- **Folders left out:** a folder from `sandbox_writable_paths` that holds or lies in a read-only path is not writable on such a run.
- **EvoScientist's own Python,** when it lies in a folder commands may write (uv's Python downloads): a change there runs before Landlock applies, in the next command's launcher and in EvoScientist at its next start.
- **A file's mode and owner:** Landlock does not confine them, so `chmod` and `chown` stay refused on Landlock runs.
- **Truncation by path** on kernels 5.19 to 6.1 (Landlock ABI 2).
- **9p folders** (a Windows drive under WSL2): the grant holds while EvoScientist keeps the folder open; after the folder is renamed, or removed and made again, writes there are refused until EvoScientist restarts.
- **Root:** EvoScientist run as root leaves root's privileges to commands. Run it as a regular user.

<a id="linked-start-up-files"></a>
### A start-up file behind a link

When a shell start-up file (such as `~/.bashrc`) is a link in a folder commands may write, bubblewrap keeps the file it points to read-only but cannot protect the link itself: a command can replace it. The sandbox stays on, and the start-up message names the link. Replace the link with the file it points to to close this.

## Good to know

- **The background server has its own sandbox.** Async sub-agents, scheduled tasks and the WebUI's turns run in the background server, which may have started without this session's `--dangerous` or in another environment. The start-up message names the server's sandbox when it differs, and `EvoSci server status` shows it. A workspace the launcher cannot confine (under Landlock, one at the home folder) still runs without the sandbox; the session says so.
- **`--mode=run`:** the run folder's sandbox is decided on its own. It can only be on where the workspace's is off (a workspace at the home folder under Landlock), never the other way round.
- **Filesystems:** ext4, tmpfs, overlayfs, NFSv3/v4 and FUSE were measured under Landlock. On 9p (a Windows drive under WSL2) a grant holds only while EvoScientist keeps the folder open. Lustre, GPFS, BeeGFS and other cluster filesystems are untested.
- **tmux** makes its socket in `/tmp/tmux-<uid>`, not in `$TMPDIR`, so a command that starts tmux cannot make it; start it with `TMUX_TMPDIR="$TMPDIR"`. A tmux or screen server that already runs outside the sandbox runs what a command sends it unconfined (see [SECURITY.md](../../SECURITY.md#the-command-sandbox)).
- **ssh with `ControlMaster auto`** and a `ControlPath` in `~/.ssh` cannot make its socket there, so `ssh`, `rsync` and `git push` over ssh end with exit code 255 unless a shared connection is already open outside the sandbox. `sandbox_writable_paths` cannot open `~/.ssh`, which is on the list. Use `ssh -o ControlMaster=no` (for git, `GIT_SSH_COMMAND="ssh -o ControlMaster=no"`), or a `ControlPath` in a folder added to `sandbox_writable_paths`.
- **A reason this release does not know** (from a newer background server) is shown with its own text and no link.
- **`EVOSCIENTIST_SANDBOX`**, which turned the sandbox on in earlier releases, is no longer read.

<details>
<summary>Old threads and scheduled tasks that use <code>/</code> paths</summary>

Before the sandbox, commands and file tools saw the workspace as `/` (`/report.md`). On a sandboxed run they use real paths. A file tool given `/report.md` by a saved scheduled task or an old thread refuses it and names the path to use; a command reads `/report.md` at the root of the machine instead, and cannot write there (on Landlock ABI 2 it can still [truncate](#landlock-limits) a file there that you may write). Update the task's prompt to a path relative to the workspace (`report.md`), or to its full path, before it runs again.

</details>

<a id="v0-5-0"></a>
## What changes in v0.5.0

On a run without a sandbox, v0.5.0 removes the command rewrite and the text checks on commands. Approvals and the always-refused list stay. Runs that never pause for a person (scheduled tasks, async sub-agents, unattended channels) [run commands only once you have consented](#unattended-runs); the official Docker image consents by default.
