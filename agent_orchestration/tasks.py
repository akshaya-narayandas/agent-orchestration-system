"""Tasks and their lifecycle state machine.

Every task moves through an explicit state machine::

    PENDING -> RUNNING -> SUCCEEDED
                       -> FAILED
                       -> TIMED_OUT
                       -> RETRYING -> RUNNING   (another attempt)

    PENDING -> FAILED                            (no capable agent)

Terminal states (``SUCCEEDED``, ``FAILED``, ``TIMED_OUT``) have no
outgoing transitions.  Any other transition raises
:class:`IllegalTransitionError`, which keeps orchestration bugs visible
instead of silently corrupting task state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Optional


class TaskState(Enum):
    """Lifecycle states a task can be in."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"

    @property
    def is_terminal(self) -> bool:
        """True once the task will never run again."""
        return self in _TERMINAL_STATES


_TERMINAL_STATES: FrozenSet[TaskState] = frozenset(
    {TaskState.SUCCEEDED, TaskState.FAILED, TaskState.TIMED_OUT}
)

_ALLOWED_TRANSITIONS: Dict[TaskState, FrozenSet[TaskState]] = {
    TaskState.PENDING: frozenset({TaskState.RUNNING, TaskState.FAILED}),
    TaskState.RUNNING: frozenset(
        {
            TaskState.SUCCEEDED,
            TaskState.FAILED,
            TaskState.TIMED_OUT,
            TaskState.RETRYING,
        }
    ),
    TaskState.RETRYING: frozenset({TaskState.RUNNING, TaskState.FAILED}),
    TaskState.SUCCEEDED: frozenset(),
    TaskState.FAILED: frozenset(),
    TaskState.TIMED_OUT: frozenset(),
}


class IllegalTransitionError(RuntimeError):
    """Raised when a task is asked to make a disallowed state change."""


@dataclass
class Task:
    """One unit of work submitted to the orchestrator.

    ``required_capability`` is matched against agent capabilities by the
    router.  ``payload`` is an arbitrary dict handed to the agent handler
    (for example the text to summarise).  ``max_retries`` counts retries
    *after* the first attempt, so ``0`` means "try exactly once".
    ``timeout_seconds`` bounds a single attempt; ``None`` disables the
    timeout for this task.
    """

    task_id: str
    title: str
    required_capability: str
    payload: Dict[str, Any] = field(default_factory=dict)
    max_retries: int = 0
    timeout_seconds: Optional[float] = None

    state: TaskState = field(default=TaskState.PENDING, init=False)
    attempts: int = field(default=0, init=False)
    result: Any = field(default=None, init=False)
    error: Optional[str] = field(default=None, init=False)
    assigned_agent_id: Optional[str] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not self.task_id or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not self.required_capability or not self.required_capability.strip():
            raise ValueError("required_capability must be a non-empty string")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive or None")
        # Copy the payload so later caller mutations do not change a
        # task that is already queued.
        self.payload = dict(self.payload)

    @property
    def max_attempts(self) -> int:
        """Total attempts allowed: the first try plus any retries."""
        return 1 + self.max_retries

    def can_transition_to(self, new_state: TaskState) -> bool:
        """Return True if moving to ``new_state`` is currently legal."""
        return new_state in _ALLOWED_TRANSITIONS[self.state]

    def transition(self, new_state: TaskState) -> None:
        """Move to ``new_state``, raising on an illegal transition."""
        if not self.can_transition_to(new_state):
            allowed = ", ".join(sorted(s.value for s in _ALLOWED_TRANSITIONS[self.state]))
            raise IllegalTransitionError(
                f"task {self.task_id!r} cannot move from {self.state.value} "
                f"to {new_state.value} (allowed: {allowed or 'none'})"
            )
        self.state = new_state
