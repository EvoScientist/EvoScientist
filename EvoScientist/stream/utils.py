"""
Stream utility functions and constants.

Provides tool status indicators, display limits, and formatting helpers
adapted for deepagents tool names.
"""

import html
import re
import sys
from enum import StrEnum
from functools import lru_cache
from pathlib import PurePath

# === Status marker constants ===
SUCCESS_PREFIX = "[OK]"
FAILURE_PREFIX = "[FAILED]"
# How ToolErrorHandlerMiddleware starts the result of a tool that raised.
TOOL_ERROR_PREFIX = "[TOOL ERROR]"

# A dialog takes the keyboard, so it opens only after no key was pressed for
# this long (seconds).
TYPING_PAUSE = 2.0


# === Tool status indicators ===
class ToolStatus(StrEnum):
    """Tool execution status indicators."""

    RUNNING = "\u25cf"  # Running - yellow
    SUCCESS = "\u25cf"  # Success - green
    ERROR = "\u25cf"  # Failed - red
    PENDING = "\u25cb"  # Pending - gray


def get_status_symbol(status: ToolStatus) -> str:
    """Get status symbol with ASCII fallback for terminals without Unicode."""
    try:
        supports_unicode = sys.stdout.encoding and "utf" in sys.stdout.encoding.lower()
    except Exception:
        supports_unicode = False

    if supports_unicode:
        return status.value

    fallback = {
        ToolStatus.RUNNING: "*",
        ToolStatus.SUCCESS: "+",
        ToolStatus.ERROR: "x",
        ToolStatus.PENDING: "-",
    }
    return fallback.get(status, "?")


# === Display limit constants ===
class DisplayLimits:
    """Display length limits."""

    THINKING_STREAM = 1000
    THINKING_FINAL = 2000
    ARGS_INLINE = 100
    ARGS_FORMATTED = 300
    TOOL_RESULT_STREAM = 500
    TOOL_RESULT_FINAL = 800
    TOOL_RESULT_MAX = 2000
    # What a shortened result keeps of its end, where a command reports how it ended.
    TOOL_RESULT_TAIL = 500


def has_args(args) -> bool:
    """Check if args has content (handles empty dict falsy issue)."""
    return args is not None and args != {}


def is_success(content: str) -> bool:
    """Determine if tool output indicates successful execution.

    Only checks the first few lines of output for error patterns to avoid
    false positives from code/docs that contain "Error:" as literal text.
    """
    content = content.strip()
    if content.startswith(SUCCESS_PREFIX):
        return True
    if content.startswith((FAILURE_PREFIX, TOOL_ERROR_PREFIX)):
        return False
    # Only check the first 3 lines — real tool errors appear at the top,
    # not buried deep inside file content or command output.
    head = "\n".join(content.splitlines()[:3])
    error_patterns = [
        "Traceback (most recent call last)",
        "Exception:",
        "Error:",
        "Error invoking tool",
        "Failed ",
    ]
    return not any(pattern in head for pattern in error_patterns)


def tool_result_succeeded(
    name: str, content: str, *, status: str | None = None, artifact: object = None
) -> bool:
    """Judge a tool result, preferring its structured signals over the text."""
    if status == "error":
        return False
    # The result echoes the todos or is a sub-agent's answer, so its text cannot
    # tell; a failed call sets the status.
    if name in ("write_todos", "task"):
        return True
    # deepagents' ``execute`` reports ``status="success"`` whatever the command did.
    exit_code = artifact.get("exit_code") if isinstance(artifact, dict) else None
    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
        return exit_code == 0
    # The interpreter's result ends in ``<error ...>`` or ``<result ...>``, after any stdout.
    if name == "code_interpreter":
        return not content.rstrip().endswith("</error>")
    return is_success(content)


# deepagents' status line for a failed ``execute``, and the lines it and the sandbox
# append after a command's output, last first; each appears at most once.
EXECUTE_STATUS = "[Command failed with exit code "
_EXECUTE_SUFFIXES = (
    "[Output was truncated",
    EXECUTE_STATUS,
    "Exit code: ",
    "... Output truncated at ",
)
_INTERPRETER_ERROR = re.compile(r'<error type="([^"]*)">([^\n<]*)')


def failure_summary(name: str, content: str) -> str:
    """The one line that says why a failed tool call failed, without guessing."""
    lines = [line.strip() for line in content.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    # A raised tool's result opens with a fixed header; its exception is on the next line.
    first = (
        lines[1]
        if lines[0].startswith(TOOL_ERROR_PREFIX) and len(lines) > 1
        else lines[0]
    )
    if name == "code_interpreter":
        errors = list(_INTERPRETER_ERROR.finditer(content))
        if errors:
            kind = errors[-1].group(1)
            message = html.unescape(errors[-1].group(2)).strip()
            return f"{kind}: {message.splitlines()[0]}" if message else kind
        # An error tag without a type still ends the result.
        return "error" if lines[-1].endswith("</error>") else first
    # deepagents appends the real status line after the command's own output.
    status = next(
        (line for line in reversed(lines) if line.startswith(EXECUTE_STATUS)), None
    )
    if name != "execute" or status is None:
        return first
    body = list(lines)
    for suffix in _EXECUTE_SUFFIXES:
        if body and body[-1].startswith(suffix):
            body.pop()
    if body == ["<no output>"]:
        body = []
    # A one-line output, or the sandbox's timeout notice, says why; longer output is not
    # guessed at, since its last line is often a footer or a warning.
    first = body[0].removeprefix("[stderr] ") if body else ""
    one_line = len(body) == 1 and not first.startswith(_EXECUTE_SUFFIXES)
    if one_line or first.startswith("Error: Command timed out"):
        return first
    return status


def cut_middle(text: str, limit: int, tail: int) -> str:
    """Shorten ``text`` past ``limit`` chars by cutting its middle, keeping about ``tail`` of its end."""
    if len(text) <= limit:
        return text
    head_end = limit - tail
    start = len(text) - tail
    # Keep the whole line the end starts in when it began close by; a long line is kept in part.
    line_start = text.rfind("\n", max(head_end - 1, 0), start) + 1
    if line_start and start - line_start <= tail // 4:
        start = line_start
    marker = "\n... (truncated) ...\n"
    # A cut that would hide no more than its own marker is not worth making.
    if start - head_end <= len(marker):
        return text
    return f"{text[:head_end]}{marker}{text[start:]}"


def truncate(content: str, max_length: int, suffix: str = "\n... (truncated)") -> str:
    """Truncate content to specified length."""
    if len(content) > max_length:
        return content[:max_length] + suffix
    return content


# === Compact formatting for deepagents tools ===


def _shorten_path(path: str, max_len: int = 40) -> str:
    """Shorten a file path for display."""
    if len(path) <= max_len:
        return path
    path_obj = PurePath(path)
    parts = path_obj.parts
    if len(parts) > 2:
        return ".../" + "/".join(parts[-2:])
    return path


def _tool_path_arg(args: dict | None) -> str:
    """Return the best-effort path argument used by file tools."""
    if not isinstance(args, dict):
        return ""
    return str(args.get("file_path") or args.get("path") or "")


def _text_arg(args: dict, key: str, default: str = "") -> str:
    """A tool argument as text: a model can send ``null``, another type, or half
    of an emoji, which no output can encode."""
    value = args.get(key)
    return default if value is None else str(value).encode("utf-8", "replace").decode()


BACKGROUND_AGENT_TOOLS = ("start_async_task", "update_async_task")


def approval_target(name: str, args: dict | None) -> str:
    """What a call that needs approval acts on: a command, a path, or the
    instructions of a background agent or scheduled task. Empty when it has none."""
    if not isinstance(args, dict):
        return ""
    # By tool name: an extra argument must not hide what the call does.
    if name == "start_async_task":
        agent = _text_arg(args, "subagent_type")
        brief = _text_arg(args, "description")
        return f"{agent}: {brief}" if agent and brief else agent or brief
    if name == "update_async_task":
        message, task = _text_arg(args, "message"), _text_arg(args, "task_id")
        return f"{message} (task {task})" if task else message
    if name == "schedule_task":
        title, prompt = _text_arg(args, "name"), _text_arg(args, "prompt")
        if not (title or prompt):
            return ""
        when = f"{_text_arg(args, 'cron')} {_text_arg(args, 'timezone')}".strip()
        target = f"{title} [{when}]: {prompt}"
        rubric = _text_arg(args, "rubric").strip()
        return f"{target}\nChecked against:\n{rubric}" if rubric else target
    return _text_arg(args, "file_path" if name == "delete" else "command")


def _is_memory_path(path: str) -> bool:
    """Return True when a virtual path targets the global memories directory."""
    normalized = (path or "").strip()
    return normalized == "/memories" or normalized.startswith("/memories/")


@lru_cache(maxsize=1)
def _profile_memory_headings() -> tuple[str, ...]:
    """Return profile headings from the canonical profile templates."""
    from EvoScientist.middleware.memory import PROFILE_TEMPLATES

    # First markdown heading, so a leading YAML frontmatter is skipped.
    headings = []
    for template in PROFILE_TEMPLATES.values():
        heading = next(
            (line.strip() for line in template.splitlines() if line.startswith("# ")),
            "",
        )
        if heading:
            headings.append(heading)
    return tuple(headings)


def _looks_like_profile_memory(content: str) -> bool:
    """Recognize profile-memory content when streamed without file args."""
    return any(heading in content for heading in _profile_memory_headings())


def format_tool_compact(name: str, args: dict | None) -> str:
    """Format as compact tool call string: ToolName(key_arg).

    Adapted for deepagents tool names: execute, read_file, write_file,
    edit_file, grep, glob, ls, write_todos, read_todos, task,
    tavily_search, think_tool.
    """
    if not isinstance(args, dict) or not args:
        return f"{name}()"

    name_lower = name.lower()

    # Shell execution
    if name_lower == "execute":
        cmd = _text_arg(args, "command")
        if len(cmd) > 50:
            cmd = cmd[:47] + "\u2026"
        return f"execute({cmd})"

    # File operations (with special case for memory files)
    if name_lower == "read_file":
        path = _tool_path_arg(args)
        if _is_memory_path(path):
            return "Reading memory"
        return f"read_file({_shorten_path(path)})"

    if name_lower == "write_file":
        path = _tool_path_arg(args)
        if _is_memory_path(path):
            return "Updating memory"
        return f"write_file({_shorten_path(path)})"

    if name_lower == "edit_file":
        path = _tool_path_arg(args)
        if _is_memory_path(path):
            return "Updating memory"
        return f"edit_file({_shorten_path(path)})"

    # Search operations
    if name_lower == "glob":
        pattern = _text_arg(args, "pattern")
        if len(pattern) > 40:
            pattern = pattern[:37] + "\u2026"
        return f"glob({pattern})"

    if name_lower == "grep":
        pattern = _text_arg(args, "pattern")
        path = _text_arg(args, "path", ".")
        if len(pattern) > 30:
            pattern = pattern[:27] + "\u2026"
        return f"grep({pattern}, {path})"

    # Directory listing
    if name_lower == "ls":
        path = _text_arg(args, "path", ".")
        return f"ls({path})"

    # Todo management
    if name_lower == "write_todos":
        todos = args.get("todos", [])
        if isinstance(todos, list):
            return f"write_todos({len(todos)} items)"
        return "write_todos(...)"

    if name_lower == "read_todos":
        return "read_todos()"

    # Sub-agent delegation — display as "Cooking with {agent}" instead of "task()"
    if name_lower == "task":
        sa_type = _text_arg(args, "subagent_type").strip()
        task_desc = _text_arg(args, "description", _text_arg(args, "task")).strip()
        task_desc = task_desc.split("\n")[0].strip() if task_desc else ""
        if sa_type:
            if task_desc:
                if len(task_desc) > 50:
                    task_desc = task_desc[:47] + "\u2026"
                return f"Cooking with {sa_type} — {task_desc}"
            return f"Cooking with {sa_type}"

    # Background agents: the start of the instructions
    if name_lower in BACKGROUND_AGENT_TOOLS:
        target = approval_target(name_lower, args).split("\n")[0]
        if len(target) > 60:
            target = target[:57] + "\u2026"
        return f"{name}({target})"

    # Web search, MCP tool search
    if name_lower in ("tavily_search", "internet_search", "tool_search"):
        query = _text_arg(args, "query")
        if len(query) > 40:
            query = query[:37] + "\u2026"
        return f"{name}({query})"

    # Think/reflection
    if name_lower == "think_tool":
        reflection = _text_arg(args, "reflection")
        if len(reflection) > 40:
            reflection = reflection[:37] + "\u2026"
        return f"think_tool({reflection})"

    # Default: show first few params
    params = []
    for k, v in list(args.items())[:2]:
        v_str = str(v)
        if len(v_str) > 20:
            v_str = v_str[:17] + "\u2026"
        params.append(f"{k}={v_str}")

    params_str = ", ".join(params)
    if len(params_str) > 50:
        params_str = params_str[:47] + "\u2026"

    return f"{name}({params_str})"


def format_tool_compact_with_result(
    name: str,
    args: dict | None,
    result_content: str = "",
) -> str:
    """Format tool labels with a small amount of result-based inference.

    Some providers stream sparse file-tool args, especially for memory reads
    and edits. Reuse the CLI inference here so all frontends keep the same
    display names.
    """
    compact = format_tool_compact(name, args)
    name_lower = name.lower()
    result_content = result_content or ""

    if name_lower in ("write_file", "edit_file"):
        if "/memories/" in result_content and is_success(result_content):
            return "Updating memory"
    elif name_lower == "read_file":
        path = _tool_path_arg(args)
        if not path and _looks_like_profile_memory(result_content):
            return "Reading memory"

    return compact


def format_tree_output(lines: list[str], max_lines: int = 5, indent: str = "  ") -> str:
    """Format output as tree structure.

    Example:
        └ On branch main
          Your branch is up to date
          ... +16 lines
    """
    if not lines:
        return ""

    result = []
    display_lines = lines[:max_lines]

    for i, line in enumerate(display_lines):
        prefix = "\u2514" if i == 0 else " "
        result.append(f"{indent}{prefix} {line}")

    remaining = len(lines) - max_lines
    if remaining > 0:
        result.append(f"{indent}  ... +{remaining} lines")

    return "\n".join(result)


def count_lines(content: str) -> int:
    """Count number of lines in content."""
    if not content:
        return 0
    return len(content.strip().split("\n"))


def truncate_with_line_hint(content: str, max_lines: int = 5) -> tuple[str, int]:
    """Truncate by line count, returning remaining line count."""
    lines = content.strip().split("\n")
    total = len(lines)

    if total <= max_lines:
        return content.strip(), 0

    truncated = "\n".join(lines[:max_lines])
    remaining = total - max_lines
    return truncated, remaining
