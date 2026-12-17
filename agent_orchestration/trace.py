"""Structured execution trace.

The orchestrator records an ordered list of events for everything it
does: submissions, routing decisions, attempt starts/failures, retry
scheduling, and final outcomes.  Each event carries a sequence number,
a timestamp from the orchestrator's (injectable) clock, and optional
task/agent identifiers and a duration.  The trace can be inspected
programmatically or rendered as plain text for humans.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class TraceEvent:
    """One immutable entry in an execution trace."""

    sequence: int
    timestamp: float
    event_type: str
    message: str
    task_id: Optional[str] = None
    agent_id: Optional[str] = None
    duration_seconds: Optional[float] = None

    def format(self, start_time: float) -> str:
        """Render as one line, with time shown relative to ``start_time``."""
        offset = self.timestamp - start_time
        parts = [f"#{self.sequence:02d} [+{offset:7.3f}s] {self.event_type:<18}"]
        if self.task_id:
            parts.append(f"task={self.task_id}")
        if self.agent_id:
            parts.append(f"agent={self.agent_id}")
        if self.duration_seconds is not None:
            parts.append(f"duration={self.duration_seconds:.3f}s")
        parts.append(f"- {self.message}")
        return " ".join(parts)


class ExecutionTrace:
    """An append-only, ordered collection of :class:`TraceEvent`."""

    def __init__(self) -> None:
        self._events: List[TraceEvent] = []

    def record(
        self,
        event_type: str,
        message: str,
        timestamp: float,
        task_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        duration_seconds: Optional[float] = None,
    ) -> TraceEvent:
        """Append an event and return it. Sequence numbers start at 1."""
        event = TraceEvent(
            sequence=len(self._events) + 1,
            timestamp=timestamp,
            event_type=event_type,
            message=message,
            task_id=task_id,
            agent_id=agent_id,
            duration_seconds=duration_seconds,
        )
        self._events.append(event)
        return event

    @property
    def events(self) -> List[TraceEvent]:
        """All recorded events, in the order they happened (a copy)."""
        return list(self._events)

    def events_for_task(self, task_id: str) -> List[TraceEvent]:
        """Events belonging to one task, in order."""
        return [e for e in self._events if e.task_id == task_id]

    def event_types(self) -> List[str]:
        """Just the event types, in order — handy for assertions."""
        return [e.event_type for e in self._events]

    def format(self) -> str:
        """Render the whole trace as text, one event per line."""
        if not self._events:
            return "(empty trace)"
        start = self._events[0].timestamp
        return "\n".join(event.format(start) for event in self._events)

    def __len__(self) -> int:
        return len(self._events)
