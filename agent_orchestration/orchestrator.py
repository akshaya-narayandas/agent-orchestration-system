"""Router and orchestrator: match tasks to agents and run them.

Routing strategy: among the agents that advertise a task's required
capability, pick the least loaded one — fewest currently active tasks,
then fewest tasks ever assigned, then earliest registration.  The
tie-breakers make every routing decision deterministic, which keeps
tests and traces reproducible.

Execution semantics:

* Each task gets ``1 + max_retries`` attempts.  Between attempts the
  orchestrator sleeps with exponential backoff
  (``base_delay * 2 ** (attempt - 1)``) through an injectable sleeper.
* A per-attempt timeout is enforced cooperatively: the injected clock
  is read before and after the handler runs, and an attempt that took
  longer than ``timeout_seconds`` is treated as timed out even if the
  handler eventually returned.  A handler raising :class:`TimeoutError`
  is treated the same way.  (In-process code cannot be pre-empted
  safely, so a handler that blocks forever will block the orchestrator;
  see the README limitations.)
* Clock and sleeper are injectable so tests can run instantly and
  deterministically with a fake clock instead of real sleeping.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

from .agents import Agent, AgentRegistry
from .tasks import Task, TaskState
from .tools import ToolRegistry
from .trace import ExecutionTrace

Clock = Callable[[], float]
Sleeper = Callable[[float], None]


class NoCapableAgentError(RuntimeError):
    """Raised by :meth:`Orchestrator.route` when no agent can take a task."""


class Orchestrator:
    """Routes tasks to capable agents and executes them with retries."""

    def __init__(
        self,
        agents: Optional[AgentRegistry] = None,
        tools: Optional[ToolRegistry] = None,
        clock: Clock = time.monotonic,
        sleeper: Sleeper = time.sleep,
        base_backoff_seconds: float = 0.5,
    ) -> None:
        if base_backoff_seconds < 0:
            raise ValueError("base_backoff_seconds must be >= 0")
        self.agents = agents if agents is not None else AgentRegistry()
        self.tools = tools if tools is not None else ToolRegistry()
        self.trace = ExecutionTrace()
        self._clock = clock
        self._sleeper = sleeper
        self._base_backoff = base_backoff_seconds

    # -- routing ---------------------------------------------------------

    def route(self, task: Task) -> Agent:
        """Choose the least-loaded agent capable of handling ``task``.

        Raises:
            NoCapableAgentError: if no registered agent advertises the
                task's required capability.
        """
        capable = self.agents.capable_agents(task.required_capability)
        if not capable:
            raise NoCapableAgentError(
                f"no agent can handle capability {task.required_capability!r} "
                f"(task {task.task_id!r})"
            )
        registration_index = {
            agent.agent_id: i for i, agent in enumerate(self.agents.all_agents())
        }
        return min(
            capable,
            key=lambda a: (
                a.active_tasks,
                a.assigned_tasks,
                registration_index[a.agent_id],
            ),
        )

    def backoff_delay(self, failed_attempt: int) -> float:
        """Delay before the retry that follows attempt ``failed_attempt``.

        Attempt numbering starts at 1, so delays are
        ``base, 2*base, 4*base, ...``.
        """
        if failed_attempt < 1:
            raise ValueError("failed_attempt must be >= 1")
        return self._base_backoff * (2 ** (failed_attempt - 1))

    # -- execution -------------------------------------------------------

    def execute(self, task: Task) -> Task:
        """Run one task to a terminal state and return it.

        The returned task carries its final state, result or error, the
        number of attempts made, and the agent it was assigned to.
        Routing failure is reported as a ``FAILED`` task rather than an
        exception, so batch execution can continue with other tasks.
        """
        self.trace.record(
            "task_submitted",
            f"{task.title!r} requires capability {task.required_capability!r} "
            f"(max attempts: {task.max_attempts})",
            timestamp=self._clock(),
            task_id=task.task_id,
        )

        try:
            agent = self.route(task)
        except NoCapableAgentError as exc:
            task.error = str(exc)
            task.transition(TaskState.FAILED)
            self.trace.record(
                "routing_failed",
                str(exc),
                timestamp=self._clock(),
                task_id=task.task_id,
            )
            return task

        task.assigned_agent_id = agent.agent_id
        agent.assigned_tasks += 1
        capable_count = len(self.agents.capable_agents(task.required_capability))
        self.trace.record(
            "agent_selected",
            f"routed to {agent.name!r} (least loaded of {capable_count} "
            f"capable agent(s))",
            timestamp=self._clock(),
            task_id=task.task_id,
            agent_id=agent.agent_id,
        )

        last_error: Optional[str] = None
        last_was_timeout = False

        for attempt in range(1, task.max_attempts + 1):
            task.attempts = attempt
            task.transition(TaskState.RUNNING)
            agent.active_tasks += 1
            started = self._clock()
            self.trace.record(
                "attempt_started",
                f"attempt {attempt} of {task.max_attempts}",
                timestamp=started,
                task_id=task.task_id,
                agent_id=agent.agent_id,
            )
            try:
                result = agent.handler(task, self.tools)
                duration = self._clock() - started
                if (
                    task.timeout_seconds is not None
                    and duration > task.timeout_seconds
                ):
                    raise TimeoutError(
                        f"attempt took {duration:.3f}s, exceeding timeout "
                        f"of {task.timeout_seconds:.3f}s"
                    )
            except TimeoutError as exc:
                duration = self._clock() - started
                last_error = str(exc) or "attempt timed out"
                last_was_timeout = True
                self.trace.record(
                    "attempt_timed_out",
                    last_error,
                    timestamp=self._clock(),
                    task_id=task.task_id,
                    agent_id=agent.agent_id,
                    duration_seconds=duration,
                )
            except Exception as exc:  # handler failure: retry or fail
                duration = self._clock() - started
                last_error = f"{type(exc).__name__}: {exc}"
                last_was_timeout = False
                self.trace.record(
                    "attempt_failed",
                    last_error,
                    timestamp=self._clock(),
                    task_id=task.task_id,
                    agent_id=agent.agent_id,
                    duration_seconds=duration,
                )
            else:
                agent.active_tasks -= 1
                agent.succeeded_tasks += 1
                task.result = result
                task.error = None
                task.transition(TaskState.SUCCEEDED)
                self.trace.record(
                    "task_succeeded",
                    f"succeeded on attempt {attempt}",
                    timestamp=self._clock(),
                    task_id=task.task_id,
                    agent_id=agent.agent_id,
                    duration_seconds=duration,
                )
                return task

            agent.active_tasks -= 1

            if attempt < task.max_attempts:
                delay = self.backoff_delay(attempt)
                task.transition(TaskState.RETRYING)
                self.trace.record(
                    "retry_scheduled",
                    f"retrying after {delay:.3f}s backoff",
                    timestamp=self._clock(),
                    task_id=task.task_id,
                    agent_id=agent.agent_id,
                )
                self._sleeper(delay)
            else:
                task.error = last_error
                agent.failed_tasks += 1
                final_state = (
                    TaskState.TIMED_OUT if last_was_timeout else TaskState.FAILED
                )
                task.transition(final_state)
                self.trace.record(
                    "task_timed_out" if last_was_timeout else "task_failed",
                    f"gave up after {attempt} attempt(s): {last_error}",
                    timestamp=self._clock(),
                    task_id=task.task_id,
                    agent_id=agent.agent_id,
                )
                return task

        # Unreachable: the loop always returns on success or final failure.
        raise AssertionError("execute() fell through the attempt loop")

    def execute_many(self, tasks: Sequence[Task]) -> Dict[str, int]:
        """Execute tasks sequentially and return outcome counts.

        Returns a dict with ``total``, ``succeeded``, ``failed`` and
        ``timed_out`` counts covering exactly the tasks passed in.
        """
        summary = {"total": 0, "succeeded": 0, "failed": 0, "timed_out": 0}
        for task in tasks:
            self.execute(task)
            summary["total"] += 1
            if task.state is TaskState.SUCCEEDED:
                summary["succeeded"] += 1
            elif task.state is TaskState.TIMED_OUT:
                summary["timed_out"] += 1
            else:
                summary["failed"] += 1
        return summary

    def print_trace(self) -> None:
        """Print the formatted execution trace to stdout."""
        print(self.trace.format())
