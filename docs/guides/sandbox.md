# The command sandbox

EvoScientist runs the agent's shell commands in an OS sandbox where one can run. Commands may read everything and use the network, but write only to the workspace and a few folders EvoScientist names. At start-up EvoScientist says which sandbox runs, or why none does, and links the section of this page for that reason.

The sections below keep their links when their headings change, so a message from an older release still lands in the right place.

## Why commands run without the sandbox

<a id="dangerous-mode"></a>
### `dangerous_mode` is on

`dangerous_mode` turns the sandbox off for the session, as well as the approvals. It is the only way to turn the sandbox off. Use it for a session that needs tools the sandbox cannot run, such as programs that mount or rely on setuid (Apptainer, Singularity, `sudo`, FUSE tools).

<a id="windows"></a>
### Native Windows

Native Windows has no sandbox. Commands run with approvals and the command checks. For a sandbox, run EvoScientist under WSL2, which runs as Linux, or in Docker.

<a id="other-platforms"></a>
### Other platforms

EvoScientist has a sandbox for Linux and macOS only. On other platforms commands run with approvals and the command checks.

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

In the official image the container is the boundary, and no sandbox runs inside it. The host stays protected. The mounted workspace and the data volume (memories, settings, sessions) are guarded by approvals and the command checks.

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

The start-up message names these in a word ("Not protected on this run: skills/, media/").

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

<a id="v0-5-0"></a>
## What changes in v0.5.0

On a run without a sandbox, v0.5.0 removes the command rewrite and the text checks on commands. Approvals and the always-refused list stay. Runs that never pause for a person (scheduled tasks, unattended channels) run commands only once you have consented; the official Docker image consents by default.
