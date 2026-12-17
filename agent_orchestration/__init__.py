"""agent_orchestration: in-process multi-agent task orchestration.

Agents register with capabilities, a router matches each task to the
least-loaded capable agent, tools declare argument schemas that are
validated before execution, and tasks run with retries, exponential
backoff, per-attempt timeouts, an explicit state machine, and a
structured execution trace.  Standard library only.
"""

from .agents import Agent, AgentRegistry, DuplicateAgentError, UnknownAgentError
from .orchestrator import NoCapableAgentError, Orchestrator
from .tasks import IllegalTransitionError, Task, TaskState
from .tools import (
    ArgumentSpec,
    DuplicateToolError,
    Tool,
    ToolArgumentError,
    ToolRegistry,
    UnknownToolError,
)
from .trace import ExecutionTrace, TraceEvent

__all__ = [
    "Agent",
    "AgentRegistry",
    "ArgumentSpec",
    "DuplicateAgentError",
    "DuplicateToolError",
    "ExecutionTrace",
    "IllegalTransitionError",
    "NoCapableAgentError",
    "Orchestrator",
    "Task",
    "TaskState",
    "Tool",
    "ToolArgumentError",
    "ToolRegistry",
    "TraceEvent",
    "UnknownAgentError",
    "UnknownToolError",
]

__version__ = "0.1.0"
