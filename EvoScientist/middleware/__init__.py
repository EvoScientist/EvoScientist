"""Middleware package for EvoScientist.

Re-exports middleware classes and factory functions so that existing
``from EvoScientist.middleware import X`` imports continue to work.
"""

from .active_team import ActiveTeamMiddleware, create_active_team_middleware
from .ask_user import (
    AskUserMiddleware,
    AskUserRequest,
    AskUserWidgetResult,
    Choice,
    Question,
)
from .code_interpreter import create_code_interpreter_middleware
from .configurable_model import ConfigurableModelMiddleware
from .context_editing import (
    compute_context_editing_trigger,
    create_context_editing_middleware,
)
from .context_overflow import ContextOverflowMapperMiddleware
from .error_normalization import (
    ErrorNormalizationMiddleware,
    ModelRefusalDetectionMiddleware,
)
from .extra_write_paths import ExtraWritePathsMiddleware
from .file_diffs import FileDiffMiddleware
from .memory import (
    EvoMemoryMiddleware,
    create_memory_middleware,
)
from .memory_lifecycle import (
    EvoMemoryLifecycleMiddleware,
    create_memory_lifecycle_middleware,
    default_memory_scheduler,
)
from .message_timestamp import (
    MessageTimestampMiddleware,
    SubagentMessageTimestampMiddleware,
)
from .model_fallback import ModelFallbackMiddleware
from .proactive_mode import ProactiveModeMiddleware, create_proactive_mode_middleware
from .runtime_context import RuntimeContextMiddleware, create_runtime_context_middleware
from .sandboxed_paths import SandboxedFilePathMiddleware
from .scheduler import (
    SchedulerMiddleware,
    create_scheduler_middleware,
)
from .session_mcp import SessionMCPMiddleware
from .skill_pin import SkillPinMiddleware
from .skills_listing import SkillsListingMiddleware
from .skills_reload import SkillsReloadMiddleware
from .summarization import create_per_run_summarization_middleware
from .tool_error_handler import ToolErrorHandlerMiddleware
from .tool_history_repair import ToolHistoryRepairMiddleware
from .tool_selector import create_tool_selector_middleware
from .utils import disable_thinking
from .windows_paths import WindowsFilePathMiddleware

__all__ = [
    "ActiveTeamMiddleware",
    "AskUserMiddleware",
    "AskUserRequest",
    "AskUserWidgetResult",
    "Choice",
    "ConfigurableModelMiddleware",
    "ContextOverflowMapperMiddleware",
    "ErrorNormalizationMiddleware",
    "EvoMemoryLifecycleMiddleware",
    "EvoMemoryMiddleware",
    "ExtraWritePathsMiddleware",
    "FileDiffMiddleware",
    "MessageTimestampMiddleware",
    "ModelFallbackMiddleware",
    "ModelRefusalDetectionMiddleware",
    "ProactiveModeMiddleware",
    "Question",
    "RuntimeContextMiddleware",
    "SandboxedFilePathMiddleware",
    "SchedulerMiddleware",
    "SessionMCPMiddleware",
    "SkillPinMiddleware",
    "SkillsListingMiddleware",
    "SkillsReloadMiddleware",
    "SubagentMessageTimestampMiddleware",
    "ToolErrorHandlerMiddleware",
    "ToolHistoryRepairMiddleware",
    "WindowsFilePathMiddleware",
    "compute_context_editing_trigger",
    "create_active_team_middleware",
    "create_code_interpreter_middleware",
    "create_context_editing_middleware",
    "create_memory_lifecycle_middleware",
    "create_memory_middleware",
    "create_per_run_summarization_middleware",
    "create_proactive_mode_middleware",
    "create_runtime_context_middleware",
    "create_scheduler_middleware",
    "create_tool_selector_middleware",
    "default_memory_scheduler",
    "disable_thinking",
]
