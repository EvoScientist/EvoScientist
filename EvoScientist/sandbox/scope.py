"""The write scope: which paths an agent command may write.

The scope comes in three ordered layers. Layer 1 holds what is writable,
layer 2 what stays refused even inside layer 1 (the home folder files a later
shell, login or git run reads, EvoScientist's own folders, the workspace's
``skills/`` and ``media/``), and layer 3 the few
entries inside a layer-2 folder that are writable again. A path in
``sandbox_writable_paths`` lands in layer 1 only, so the not-writable paths
win over the setting too.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)


class Kind(StrEnum):
    """What a path is, or would be when it does not exist yet."""

    FILE = "file"
    DIR = "dir"


class Role(StrEnum):
    """Why a path is in the scope."""

    WORKSPACE = "workspace"
    TMPDIR = "tmpdir"  # the commands' private TMPDIR folder
    USER_TEMP = "user_temp"  # the per-user temp folder the system gives
    CACHE = "cache"
    RESEARCH_ENV = "research_env"
    AGENT_ENV = "agent_env"
    GIT = "git"
    USER_ADDED = "user_added"
    HOME_FILE = "home_file"
    STARTUP = "startup"  # a later shell or login runs it
    CREDENTIALS = "credentials"
    EVO_CONFIG = "evo_config"
    EVO_DATA = "evo_data"
    MEMORIES = "memories"
    WS_SKILLS = "ws_skills"
    WS_MEDIA = "ws_media"
    EVO_PYTHON = "evo_python"  # the Python installation EvoScientist runs on
    AUTOSKILL = "autoskill"
    PRIVATE_NODE = "private_node"
    EXTRA = "extra"


# EvoScientist's own folders: read-only again after an extra path (see
# Launcher.wrap).
EVO_ROLES = (Role.EVO_CONFIG, Role.EVO_DATA, Role.MEMORIES)
# The roles of `listed_files`.
LISTED_ROLES = (Role.STARTUP, Role.CREDENTIALS)


@dataclass(frozen=True)
class Entry:
    path: Path  # absolute, symlinks resolved
    kind: Kind
    role: Role
    # The path as named (absolute, `~` expanded, links kept) when it differs
    # from ``path``: a command can replace the link unless the launcher keeps
    # that in place too.
    link: Path | None = None


@dataclass(frozen=True)
class WriteScope:
    """The paths one command may write, in the order a launcher applies them:
    ``writable``, ``protected`` (listed also when they do not exist yet; a
    launcher may leave a missing one out), ``reopened``, then ``extra`` (see
    :class:`~.launcher.Launcher`)."""

    writable: tuple[Entry, ...]
    protected: tuple[Entry, ...]
    reopened: tuple[Entry, ...]
    extra: tuple[Entry, ...] = ()


@dataclass(frozen=True)
class SessionFolders:
    """The folders a session's commands work with.

    ``work_dir`` is the workspace, the run folder in ``--mode=run``, or
    AutoSkills' proposal folder when ``autoskill`` is set.
    """

    work_dir: Path
    skills_dir: Path | None
    media_dir: Path | None
    autoskill: bool = False


def resolved(path: str | Path) -> Path:
    """``path`` with ``~`` expanded, made absolute, symlinks resolved."""
    return Path(os.path.realpath(os.path.expanduser(str(path))))


def is_link(path: Path) -> bool:
    """Whether *path* is a link itself, a Windows junction included."""
    try:
        os.readlink(path)
    except (OSError, ValueError):
        return False
    return True


def is_kept(entry: Entry, scope: WriteScope) -> bool:
    """Whether a launcher keeps a not-writable entry's target read-only. Not
    the target of a link that is or holds the workspace, which would turn the
    workspace read-only (`ln -s ~ ~/.zlogin`), nor a device (`ln -s /dev/null
    ~/.zlogout`), nor a target of another kind than the entry (a folder that a
    link named as a file leads to); the launcher then keeps only the link
    itself in place. A link above the entry (a linked home folder) is not the
    entry's own."""
    if entry.link is None or not is_link(entry.link):
        return True
    target = entry.path
    work = [e.path for e in scope.writable if e.role is Role.WORKSPACE]
    if any(w == target or target in w.parents for w in work):
        return False
    if not os.path.exists(target) or os.path.isfile(target):
        return True
    return entry.kind is Kind.DIR and os.path.isdir(target)


@dataclass(frozen=True)
class _Row:
    env: str | None  # the variable that moves it; None: fixed
    default: str | None  # used when the variable is unset; None: only the variable
    role: Role
    kind: Kind = Kind.DIR
    many: bool = False  # the variable holds a comma-separated list
    expand: bool = False  # the tool expands $VAR in it (conda does)
    # Unset variable: this folder under another variable, when that is set.
    under: tuple[str, str] | None = None


# The tool caches whose default lies inside the platform's cache folder are
# listed only through their variable: unset, the cache folder covers them.
_TOOL_CACHES = (
    _Row("PIP_CACHE_DIR", None, Role.CACHE),
    _Row("UV_CACHE_DIR", None, Role.CACHE),
    _Row("HF_HOME", None, Role.CACHE),
    _Row("TORCH_HOME", None, Role.CACHE),
    _Row("npm_config_cache", "~/.npm", Role.CACHE),
    _Row("CONDA_PKGS_DIRS", "~/.conda/pkgs", Role.CACHE, many=True, expand=True),
)
# uv follows XDG_DATA_HOME on macOS too; Jupyter and matplotlib follow XDG
# only on Linux.
_UV_PYTHON = _Row(
    "UV_PYTHON_INSTALL_DIR",
    "~/.local/share/uv/python",
    Role.HOME_FILE,
    under=("XDG_DATA_HOME", "uv/python"),
)
_BUILTINS: dict[str, tuple[_Row, ...]] = {
    "linux": (
        # The inherited TMPDIR, as clusters give each job; /tmp itself is
        # never added.
        _Row("TMPDIR", None, Role.USER_TEMP),
        _Row("XDG_CACHE_HOME", "~/.cache", Role.CACHE),
        *_TOOL_CACHES,
        _Row(
            "JUPYTER_DATA_DIR",
            "~/.local/share/jupyter",
            Role.HOME_FILE,
            under=("XDG_DATA_HOME", "jupyter"),
        ),
        _Row(
            "MPLCONFIGDIR",
            "~/.config/matplotlib",
            Role.HOME_FILE,
            under=("XDG_CONFIG_HOME", "matplotlib"),
        ),
        # Triton (Linux only) creates its kernel cache before it compiles, so
        # a kernel fails where the folder cannot be written.
        _Row(
            "TRITON_CACHE_DIR",
            "~/.triton/cache",
            Role.CACHE,
            under=("TRITON_HOME", ".triton/cache"),
        ),
        _UV_PYTHON,
    ),
    # pip caches under ~/Library/Caches, while uv, Hugging Face and torch use
    # ~/.cache on macOS too.
    "darwin": (
        _Row(None, "~/Library/Caches", Role.CACHE),
        _Row("XDG_CACHE_HOME", "~/.cache", Role.CACHE),
        *_TOOL_CACHES,
        _Row("JUPYTER_DATA_DIR", "~/Library/Jupyter", Role.HOME_FILE),
        # matplotlib keeps its config and its cache here on macOS.
        _Row("MPLCONFIGDIR", "~/.matplotlib", Role.HOME_FILE),
        _UV_PYTHON,
    ),
}


@dataclass(frozen=True)
class ListedFile:
    """A home folder file or folder that a later shell, login or git run
    reads: sandboxed commands may not write it, and file tools refuse it."""

    written: str  # as `config get` and SECURITY.md name it
    group: str
    env: str | None  # the variable that moves it
    entry: Entry


@dataclass(frozen=True)
class _Listed:
    # The folder it lies in: None for the home folder, a variable, or one of
    # Windows' known folders.
    folder: str | None
    name: str
    kind: Kind
    role: Role
    group: str
    platforms: tuple[str, ...] = ("linux", "darwin", "win32")

    @property
    def written(self) -> str:
        if self.folder in _KNOWN_FOLDERS:
            folder = f"<{self.folder}>"
        else:
            folder = {None: "~", "XDG_CONFIG_HOME": "~/.config"}.get(
                self.folder, f"${self.folder}"
            )
        name = f"{folder}/{self.name}" if self.name else folder
        return name + ("/" if self.kind is Kind.DIR else "")


# The variable's folder when it is unset; None: the rows are left out.
_LISTED_FOLDERS = {"XDG_CONFIG_HOME": "~/.config", "ZDOTDIR": None}
# Windows' FOLDERID_Documents and FOLDERID_Startup.
_KNOWN_FOLDERS = {
    "Documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "Startup": "{B97D20BB-F46A-4C97-BA10-5E3608430854}",
}
_SHELLS = "Shell start-up files"
_LOGIN = "Programs started at login"
_GIT = "Git and credentials"
_ZSH = (".zshenv", ".zprofile", ".zshrc", ".zlogin", ".zlogout")
_BASH = (".profile", ".bash_profile", ".bash_login", ".bashrc", ".bash_logout")
_LISTED = (
    *(_Listed(None, name, Kind.FILE, Role.STARTUP, _SHELLS) for name in _BASH),
    *(_Listed(None, name, Kind.FILE, Role.STARTUP, _SHELLS) for name in _ZSH),
    *(_Listed("ZDOTDIR", name, Kind.FILE, Role.STARTUP, _SHELLS) for name in _ZSH),
    _Listed("XDG_CONFIG_HOME", "fish", Kind.DIR, Role.STARTUP, _SHELLS),
    *(
        _Listed("Documents", name, Kind.DIR, Role.STARTUP, _SHELLS, ("win32",))
        for name in ("PowerShell", "WindowsPowerShell")
    ),
    _Listed("Startup", "", Kind.DIR, Role.STARTUP, _LOGIN, ("win32",)),
    _Listed(None, "Library/LaunchAgents", Kind.DIR, Role.STARTUP, _LOGIN, ("darwin",)),
    _Listed("XDG_CONFIG_HOME", "autostart", Kind.DIR, Role.STARTUP, _LOGIN, ("linux",)),
    _Listed(
        "XDG_CONFIG_HOME", "systemd/user", Kind.DIR, Role.STARTUP, _LOGIN, ("linux",)
    ),
    _Listed(None, ".gitconfig", Kind.FILE, Role.CREDENTIALS, _GIT),
    # git's other global config, and its credential stores: git writes
    # ~/.git-credentials unless only the XDG one exists.
    _Listed("XDG_CONFIG_HOME", "git/config", Kind.FILE, Role.CREDENTIALS, _GIT),
    _Listed("XDG_CONFIG_HOME", "git/credentials", Kind.FILE, Role.CREDENTIALS, _GIT),
    _Listed(None, ".git-credentials", Kind.FILE, Role.CREDENTIALS, _GIT),
    _Listed(None, ".netrc", Kind.FILE, Role.CREDENTIALS, _GIT),
    _Listed(None, ".ssh", Kind.DIR, Role.CREDENTIALS, _GIT),
)


def listed_files(platform: str | None = None) -> tuple[ListedFile, ...]:
    """The listed files on ``platform``, each moved by its variable when that
    is set. Not complete: a file that one of them loads is not listed."""
    platform = platform or sys.platform
    key = platform if platform in ("darwin", "win32") else "linux"
    home = os.path.expanduser("~")
    listed = []
    for row in _LISTED:
        if key not in row.platforms:
            continue
        env = row.folder if row.folder in _LISTED_FOLDERS else None
        if row.folder is None:
            folder = home
        elif env is None:
            folder = _known_folder(row.folder)
        else:
            folder = os.environ.get(env, "").strip() or _LISTED_FOLDERS[env]
            if folder is None:
                continue
        path = os.path.join(os.path.expanduser(folder), row.name)
        entry = _entry(path, row.kind, row.role)
        listed.append(ListedFile(row.written, row.group, env, entry))
    return tuple(listed)


@functools.cache
def _known_folder(name: str) -> str:
    """Where Windows keeps the user's ``name`` folder, which the user can
    move (Documents into OneDrive). Its default place, with a warning, when
    Windows does not say."""
    try:
        return _shell_folder(_KNOWN_FOLDERS[name])
    except (OSError, AttributeError) as exc:  # AttributeError: not Windows
        if name == "Documents":
            default = os.path.join("~", "Documents")
        else:
            roaming = os.environ.get("APPDATA") or os.path.join(
                "~", "AppData", "Roaming"
            )
            default = os.path.join(
                roaming, "Microsoft", "Windows", "Start Menu", "Programs", "Startup"
            )
        logger.warning(
            f"Could not ask Windows where the {name} folder is ({exc}); "
            f"protecting {default} instead."
        )
        return default


def _shell_folder(guid: str) -> str:
    """``SHGetKnownFolderPath`` for the known folder ``guid``."""
    import ctypes
    import uuid

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_uint8 * 8),
        ]

    shell32 = ctypes.WinDLL("shell32")
    ole32 = ctypes.WinDLL("ole32")
    shell32.SHGetKnownFolderPath.argtypes = [
        ctypes.POINTER(GUID),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    shell32.SHGetKnownFolderPath.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoTaskMemFree.restype = None
    folder_id = GUID.from_buffer_copy(uuid.UUID(guid).bytes_le)
    out = ctypes.c_void_p()
    # KF_FLAG_DONT_VERIFY: a folder that does not exist yet (no Startup folder,
    # or a home folder set elsewhere through USERPROFILE) is still the answer.
    result = shell32.SHGetKnownFolderPath(
        ctypes.byref(folder_id), 0x4000, None, ctypes.byref(out)
    )
    try:
        if result != 0:
            raise OSError(f"SHGetKnownFolderPath returned 0x{result & 0xFFFFFFFF:08X}")
        return ctypes.wstring_at(out.value)
    finally:
        ole32.CoTaskMemFree(out)


def _platform_key(platform: str) -> str | None:
    if platform == "win32":
        return None
    return "darwin" if platform == "darwin" else "linux"


def builtin_writable(
    platform: str | None = None, environ: Mapping[str, str] | None = None
) -> tuple[Entry, ...]:
    """The built-in writable folders on ``platform``, each moved by its
    variable when that is set. Empty on native Windows, which has no sandbox.
    """
    environ = os.environ if environ is None else environ
    key = _platform_key(platform or sys.platform)
    if key is None:
        return ()
    entries: list[Entry] = []
    for row in _BUILTINS[key]:
        value = environ.get(row.env, "").strip() if row.env else ""
        base = environ.get(row.under[0], "").strip() if row.under else ""
        if value:
            raw = [value]
        elif base:
            raw = [os.path.join(base, row.under[1])]
        elif row.default is not None:
            raw = [row.default]
        else:
            continue
        if row.many:
            raw = raw[0].split(",")
        if row.expand:
            raw = [_expand_vars(p, environ) for p in raw]
        # After the expansion: an empty variable leaves an empty item, which
        # would name the current folder.
        found = [_entry(p.strip(), row.kind, row.role) for p in raw if p.strip()]
        if row.role is Role.USER_TEMP:
            found = [e for e in found if e.path != resolved("/tmp")]
        entries.extend(found)
    if key == "darwin":
        entries.extend(_darwin_user_dirs())
    # conda's own package cache sits in its base environment.
    conda = environ.get("CONDA_EXE", "").strip()
    if conda and not environ.get("CONDA_PKGS_DIRS", "").strip():
        entries.append(_entry(Path(conda).parent.parent / "pkgs", Kind.DIR, Role.CACHE))
    return _unique(entries)


_VAR = re.compile(r"\$(\w+)|\$\{(\w+)\}")


def _expand_vars(value: str, environ: Mapping[str, str]) -> str:
    """``$VAR`` and ``${VAR}`` from ``environ``; an unknown one stays as written."""
    return _VAR.sub(lambda m: environ.get(m.group(1) or m.group(2), m.group(0)), value)


def _darwin_user_dirs() -> list[Entry]:
    """macOS's per-user temp and cache folders under ``/private/var/folders``."""
    entries = []
    # <unistd.h>'s _CS_DARWIN_USER_TEMP_DIR and _CS_DARWIN_USER_CACHE_DIR:
    # os.confstr_names has no Darwin entries, so the names would not resolve.
    for name, role in ((65537, Role.USER_TEMP), (65538, Role.CACHE)):
        try:
            value = os.confstr(name)
        except (ValueError, OSError):
            continue
        if value:
            entries.append(Entry(resolved(value), Kind.DIR, role))
    return entries


def _unique(entries: Iterable[Entry]) -> tuple[Entry, ...]:
    out: dict[Path, Entry] = {}
    for entry in entries:
        # A second link to a folder counts: it has to stay in place too.
        out.setdefault(entry.link or entry.path, entry)
    return tuple(out.values())


# --------------------------------------------------------------------------- #
# sandbox_writable_paths
# --------------------------------------------------------------------------- #
def parse_writable_paths(value: str) -> tuple[list[str], list[str]]:
    """``(adds, drops)`` from the setting: comma-separated paths, a drop
    written with a leading ``-``."""
    adds: list[str] = []
    drops: list[str] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item.startswith("-"):
            drops.append(item[1:].strip())
        else:
            adds.append(item)
    return adds, drops


def check_writable_paths(value: str) -> tuple[str, str | None]:
    """Validate the setting; return ``(value to store, warning)``.

    Raises ``ValueError`` for a path that is not absolute once ``~`` is
    expanded: it would move with the folder a process runs in. Warns, and
    still stores, for an added path that does not exist yet or goes through
    a link, and for a drop that is not a built-in folder.
    """
    adds, drops = parse_writable_paths(value)
    for path in adds + drops:
        if "\0" in path:
            raise ValueError(f"a path cannot contain a NUL byte: {path!r}")
        if not _usable(path):
            raise ValueError(
                f"expected an absolute path, or one under your home folder "
                f"(~/...): {path}"
            )
    notes = []
    listed = [
        p
        for p in adds
        if any(
            resolved(p) == f.entry.path or f.entry.path in resolved(p).parents
            for f in listed_files()
        )
    ]
    if listed:
        notes.append(
            f"{', '.join(listed)} is a file a later shell, login or git run reads, "
            "or lies in a folder of them, so it stays read-only for commands "
            "whatever this setting says; for one command, approve it in "
            "`extra_write_paths`"
        )
    missing = [
        p for p in adds if p not in listed and not os.path.exists(os.path.expanduser(p))
    ]
    if missing:
        notes.append(
            f"{', '.join(missing)} does not exist yet; a sandboxed command "
            "creates it as a folder where it can, and a link made there instead "
            "counts after a restart"
        )
    notes.extend(
        f"{p} goes through a link, so each start of EvoScientist uses the folder "
        f"it leads to then ({resolved(p)} now); to keep that folder whatever "
        "the link becomes, add the folder itself"
        for p in adds
        if _through_link(p)
    )
    builtins = {entry.path for entry in builtin_writable()}
    no_effect = [p for p in drops if resolved(p) not in builtins]
    if no_effect:
        notes.append(
            f"dropping {', '.join(no_effect)} has no effect: it is not a built-in "
            "folder (the workspace, TMPDIR, the agent's Python environment and "
            "the git folder are always writable)"
        )
    stored = ", ".join([*adds, *(f"-{p}" for p in drops)])
    return stored, "; ".join(notes) or None


def _through_link(path: str) -> bool:
    """Whether ``path``, as named, goes through a link a command could
    replace: one in a folder this user may write. A link in a folder the user
    cannot write stays put (``/var/run`` on Linux, ``/tmp`` on macOS, often
    the home folder itself). Each link's target is walked too."""
    # `..` stays: after a link it leads elsewhere than the text says.
    named = Path(os.path.expanduser(path)).absolute()
    return any(
        os.path.islink(part) and os.access(part.parent, os.W_OK) for part in way(named)
    )


# How many links macOS follows in one path (MAXSYMLINKS).
_MAX_LINKS = 32


def way(path: Path) -> Iterator[Path]:
    """Where each folder and link that ``path`` leads through really lies,
    itself included."""
    here, rest, links = path, list(path.parts), 0
    while rest:
        # macOS reads a leading "//" as "/", a rule does not.
        part = rest.pop(0).replace("//", "/")
        here = here.parent if part == ".." else here / part
        yield here
        if links < _MAX_LINKS and os.path.islink(here):
            links += 1
            rest[:0] = Path(os.readlink(here)).parts
            here = here.parent


def effective_writable(
    value: str,
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[Entry, ...]:
    """The built-in folders minus the setting's drops, plus its adds.

    A path ``config set`` would refuse (not absolute, an unknown ``~user``,
    a NUL byte), written into ``config.yaml`` by hand, is skipped with a
    warning.
    """
    adds, drops = parse_writable_paths(value)
    for path in [p for p in adds + drops if not _usable(p)]:
        _warn_skipped(path)
    adds = [p for p in adds if _usable(p)]
    drops = [p for p in drops if _usable(p)]
    dropped = {resolved(p) for p in drops}
    kept = [e for e in builtin_writable(platform, environ) if e.path not in dropped]
    added = [_entry(p, _kind(resolved(p)), Role.USER_ADDED) for p in adds]
    return _unique([*kept, *added])


def _usable(path: str) -> bool:
    """An absolute path once ``~`` is expanded, with no NUL byte."""
    return "\0" not in path and os.path.isabs(os.path.expanduser(path))


@functools.cache
def _warn_skipped(path: str) -> None:
    logger.warning(
        f"Ignoring {path!r} in sandbox_writable_paths: not a usable absolute "
        "path. Fix it with `EvoSci config set sandbox_writable_paths ...`."
    )


def _entry(path: str | Path, kind: Kind, role: Role) -> Entry:
    """The entry for a path: its target, and the path as named when a link is
    on the way (``~/.gitconfig`` linked into a dotfiles folder)."""
    # `..` stays: after a link it leads elsewhere than the text says.
    named = Path(os.path.expanduser(str(path))).absolute()
    target = resolved(named)
    return Entry(target, kind, role, link=named if named != target else None)


@functools.cache
def _own_python(prefix: str) -> Entry:
    """The Python EvoScientist runs on, resolved once: ``sys.base_prefix``
    does not change, and resolved per command it would follow a link that a
    command replaced. As named too: uv's link to it (cpython-3.13-...)."""
    return _entry(prefix, Kind.DIR, Role.EVO_PYTHON)


def _kind(path: Path) -> Kind:
    # os.path.isfile, not Path.is_file: under a folder the user cannot enter
    # the latter raises PermissionError (Python 3.11 to 3.13); such a path is
    # taken as a missing one.
    return Kind.FILE if os.path.isfile(path) else Kind.DIR


# --------------------------------------------------------------------------- #
# The scope of one command
# --------------------------------------------------------------------------- #
def build_scope(
    folders: SessionFolders,
    writable_paths: str,
    *,
    tmpdir: Path,
    git_dir: Path | None,
    agent_env: Path | None,
    config_dir: Path,
    data_dir: Path,
    memories_dir: Path,
    research_env: Path,
    extra: Sequence[str] = (),
    fixed_writable: Sequence[Entry] | None = None,
) -> WriteScope:
    """The write scope of one command. Reads nothing but the filesystem's
    symlinks and which paths are files.

    An AutoSkills session works in its proposal folder, inside memories, so
    that folder is reopened in layer 3 instead of being the workspace.
    ``fixed_writable`` are the writable entries to use instead of resolving
    them now: the session's, as when its state was decided. ``writable_paths``,
    ``tmpdir``, ``git_dir`` and ``agent_env`` are then not read.
    """
    home = Path(os.path.expanduser("~"))
    work = resolved(folders.work_dir)

    if fixed_writable is not None:
        writable = list(fixed_writable)
    else:
        writable = []
        if not folders.autoskill:
            writable.append(Entry(work, Kind.DIR, Role.WORKSPACE))
        writable.append(Entry(resolved(tmpdir), Kind.DIR, Role.TMPDIR))
        # Before the next two, for a folder that is one of them too: _unique
        # keeps the first.
        writable.extend(effective_writable(writable_paths))
        # The session looked these up; as named, so that a link in their
        # place shows.
        if agent_env is not None:
            writable.append(_entry(agent_env, Kind.DIR, Role.AGENT_ENV))
        if git_dir is not None:
            writable.append(_entry(git_dir, Kind.DIR, Role.GIT))

    protected = [
        *(listed.entry for listed in listed_files()),
        _entry(config_dir, Kind.DIR, Role.EVO_CONFIG),
        _entry(data_dir, Kind.DIR, Role.EVO_DATA),
        _entry(memories_dir, Kind.DIR, Role.MEMORIES),
    ]
    if folders.skills_dir is not None:
        protected.append(_entry(folders.skills_dir, Kind.DIR, Role.WS_SKILLS))
    if folders.media_dir is not None:
        protected.append(_entry(folders.media_dir, Kind.DIR, Role.WS_MEDIA))
    # uv's Python downloads stay writable, apart from the one EvoScientist
    # runs on: removing or reinstalling it breaks EvoScientist. A writable
    # folder inside it (conda's pkgs/ and envs/ when EvoScientist runs on
    # conda's base) leaves it writable: protecting it would refuse those.
    evo_python = _own_python(sys.base_prefix)
    if any(
        e.path == evo_python.path or e.path in evo_python.path.parents for e in writable
    ):
        protected.append(evo_python)

    reopened = [_entry(research_env, Kind.DIR, Role.RESEARCH_ENV)]
    # Not when it is a link: this layer wins over the not-writable paths, so a
    # link that a command with an extra path left there would open any file.
    known_hosts = resolved(home / ".ssh") / "known_hosts"
    if not os.path.islink(known_hosts):
        reopened.append(Entry(known_hosts, Kind.FILE, Role.HOME_FILE))
    # The Node `EvoSci setup` installs is npm's global prefix, so `npm install
    # -g` writes there. Only the Node folders: the rest of tools/ holds the
    # agent's git config and EvoScientist's own records.
    reopened.extend(
        _entry(node, Kind.DIR, Role.PRIVATE_NODE)
        for node in sorted(Path(data_dir).glob("tools/node-v*"))
        if node.is_dir()
    )
    if folders.autoskill:
        reopened.append(Entry(work, Kind.DIR, Role.AUTOSKILL))

    extras = [Entry(resolved(p), _kind(resolved(p)), Role.EXTRA) for p in extra]
    return WriteScope(
        writable=_unique(writable),
        # Whole entries: two links to one file each need their own.
        protected=tuple(dict.fromkeys(protected)),
        reopened=_unique(reopened),
        extra=_unique(extras),
    )
