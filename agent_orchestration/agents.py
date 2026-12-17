"""Agent definitions and the agent registry.

An *agent* in this project is a small in-process unit of work: it has an
identifier, a set of capability strings it can handle (for example
``"summarise"`` or ``"calculate"``), and a handler callable that performs
a task.  Agents here are plain Python callables supplied by the caller;
they are not LLM agents and make no network calls of their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional

from .tasks import Task
from .tools import ToolRegistry

# A handler receives the task being executed and the shared tool registry,
# and returns an arbitrary result value.  Raising an exception signals
# that the attempt failed.
AgentHandler = Callable[[Task, ToolRegistry], object]


class DuplicateAgentError(ValueError):
    """Raised when an agent id is registered more than once."""


class UnknownAgentError(KeyError):
    """Raised when an agent id is not present in the registry."""


@dataclass
class Agent:
    """A registered worker with a fixed set of capabilities.

    ``active_tasks`` counts tasks currently being executed by this agent
    and ``assigned_tasks`` counts every task ever routed to it.  Both are
    maintained by the orchestrator and drive least-loaded routing.
    """

    agent_id: str
    name: str
    capabilities: FrozenSet[str]
    handler: AgentHandler
    active_tasks: int = field(default=0, init=False)
    assigned_tasks: int = field(default=0, init=False)
    succeeded_tasks: int = field(default=0, init=False)
    failed_tasks: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.agent_id or not self.agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if not self.name or not self.name.strip():
            raise ValueError("agent name must be a non-empty string")
        # Normalise to a frozenset so callers cannot mutate capabilities
        # after registration and quietly change routing behaviour.
        caps = frozenset(self.capabilities)
        if any(not isinstance(c, str) or not c.strip() for c in caps):
            raise ValueError("capabilities must be non-empty strings")
        object.__setattr__(self, "capabilities", caps)
        if not callable(self.handler):
            raise ValueError("agent handler must be callable")

    def can_handle(self, capability: str) -> bool:
        """Return True if this agent advertises ``capability``."""
        return capability in self.capabilities

    @property
    def load(self) -> int:
        """Current routing load: active tasks first, then total assigned."""
        return self.active_tasks


class AgentRegistry:
    """Holds registered agents and answers capability queries.

    Registration order is preserved; the router uses it as the final
    tie-breaker so routing decisions are deterministic.
    """

    def __init__(self) -> None:
        self._agents: Dict[str, Agent] = {}
        self._order: List[str] = []

    def register(
        self,
        agent_id: str,
        name: str,
        capabilities: Iterable[str],
        handler: AgentHandler,
    ) -> Agent:
        """Register a new agent and return it.

        Raises:
            DuplicateAgentError: if ``agent_id`` is already registered.
            ValueError: if the agent definition itself is invalid.  Note
                that an empty capability set is allowed: such an agent is
                simply never selected by the router.
        """
        if agent_id in self._agents:
            raise DuplicateAgentError(f"agent id already registered: {agent_id!r}")
        agent = Agent(
            agent_id=agent_id,
            name=name,
            capabilities=frozenset(capabilities),
            handler=handler,
        )
        self._agents[agent_id] = agent
        self._order.append(agent_id)
        return agent

    def unregister(self, agent_id: str) -> Agent:
        """Remove and return an agent, raising if it is unknown."""
        try:
            agent = self._agents.pop(agent_id)
        except KeyError:
            raise UnknownAgentError(f"unknown agent id: {agent_id!r}") from None
        self._order.remove(agent_id)
        return agent

    def get(self, agent_id: str) -> Agent:
        """Return the agent with ``agent_id``, raising if unknown."""
        try:
            return self._agents[agent_id]
        except KeyError:
            raise UnknownAgentError(f"unknown agent id: {agent_id!r}") from None

    def find(self, agent_id: str) -> Optional[Agent]:
        """Return the agent with ``agent_id`` or ``None`` if absent."""
        return self._agents.get(agent_id)

    def all_agents(self) -> List[Agent]:
        """Return every registered agent in registration order."""
        return [self._agents[agent_id] for agent_id in self._order]

    def capable_agents(self, capability: str) -> List[Agent]:
        """Return agents advertising ``capability``, in registration order."""
        return [a for a in self.all_agents() if a.can_handle(capability)]

    def __len__(self) -> int:
        return len(self._agents)

    def __contains__(self, agent_id: object) -> bool:
        return agent_id in self._agents
