"""Runnable demo: ``python -m agent_orchestration.demo``.

Everything in this module is a *sample*: the sample agents are plain
Python functions (not LLM agents), the sample tools operate on tiny
in-memory data, and the sample search corpus is made up for the demo.
The demo also injects a simulated clock and sleeper, so retry backoff
is shown in the trace without the demo actually waiting.
"""

from __future__ import annotations

from typing import Dict, List

from .agents import AgentRegistry
from .orchestrator import Orchestrator
from .tasks import Task
from .tools import ArgumentSpec, ToolRegistry

# Tiny made-up corpus for the sample search tool. Not real data.
SAMPLE_CORPUS: List[str] = [
    "sample note: exponential backoff spaces out retries",
    "sample note: capability routing matches tasks to agents",
    "sample note: tool schemas validate arguments before execution",
    "sample note: an execution trace records every routing decision",
]


class SimulatedClock:
    """Deterministic clock for the demo: each read advances by a step."""

    def __init__(self, step: float = 0.01) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value

    def sleep(self, seconds: float) -> None:
        """Simulated sleeper: advance simulated time, never really wait."""
        self.now += seconds


def build_sample_tools() -> ToolRegistry:
    """Create the sample tools used by the demo, with declared schemas."""
    tools = ToolRegistry()

    def sample_calculator(operation: str, a: float, b: float) -> float:
        if operation == "add":
            return a + b
        if operation == "multiply":
            return a * b
        raise ValueError(f"unsupported sample operation: {operation!r}")

    def sample_search(query: str, limit: int = 3) -> List[str]:
        needle = query.lower()
        return [doc for doc in SAMPLE_CORPUS if needle in doc.lower()][:limit]

    def sample_word_count(text: str) -> int:
        return len(text.split())

    tools.register(
        "sample_calculator",
        "Sample tool: add or multiply two numbers.",
        sample_calculator,
        schema={
            "operation": ArgumentSpec(str),
            "a": ArgumentSpec(float),
            "b": ArgumentSpec(float),
        },
    )
    tools.register(
        "sample_search",
        "Sample tool: substring search over a tiny made-up corpus.",
        sample_search,
        schema={
            "query": ArgumentSpec(str),
            "limit": ArgumentSpec(int, required=False, default=3),
        },
    )
    tools.register(
        "sample_word_count",
        "Sample tool: count whitespace-separated words in text.",
        sample_word_count,
        schema={"text": ArgumentSpec(str)},
    )
    return tools


def build_sample_agents() -> AgentRegistry:
    """Create the sample agents used by the demo.

    These are deterministic Python functions standing in for real
    workers; they call the sample tools through the validating registry.
    """
    agents = AgentRegistry()
    # Attempt counter for the sample research agent, which simulates one
    # transient failure so the demo can show a retry succeeding.
    research_attempts: Dict[str, int] = {"count": 0}

    def sample_summariser(task: Task, tools: ToolRegistry) -> str:
        text = task.payload["text"]
        max_words = task.payload.get("max_words", 8)
        total = tools.call("sample_word_count", text=text)
        words = text.split()
        summary = " ".join(words[:max_words])
        if len(words) > max_words:
            summary += " ..."
        return f"{summary} ({total} words in sample input)"

    def sample_calculator_agent(task: Task, tools: ToolRegistry) -> float:
        return tools.call(
            "sample_calculator",
            operation=task.payload["operation"],
            a=task.payload["a"],
            b=task.payload["b"],
        )

    def sample_research_agent(task: Task, tools: ToolRegistry) -> List[str]:
        research_attempts["count"] += 1
        if research_attempts["count"] == 1:
            raise ConnectionError("simulated transient sample search failure")
        return tools.call(
            "sample_search",
            query=task.payload["query"],
            limit=task.payload.get("limit", 3),
        )

    agents.register(
        "sample-summariser",
        "Sample Summariser Agent",
        capabilities={"summarise"},
        handler=sample_summariser,
    )
    agents.register(
        "sample-calculator",
        "Sample Calculator Agent",
        capabilities={"calculate"},
        handler=sample_calculator_agent,
    )
    agents.register(
        "sample-researcher",
        "Sample Research Agent (fails once, then succeeds)",
        capabilities={"search"},
        handler=sample_research_agent,
    )
    return agents


def build_sample_tasks() -> List[Task]:
    """The sample scenario: three routable tasks and one unroutable one."""
    return [
        Task(
            task_id="sample-task-1",
            title="Summarise a sample paragraph",
            required_capability="summarise",
            payload={
                "text": (
                    "Capability based routing sends each task to an agent "
                    "that advertised the right skill, and retries with "
                    "backoff absorb transient failures."
                ),
                "max_words": 8,
            },
        ),
        Task(
            task_id="sample-task-2",
            title="Multiply two sample numbers",
            required_capability="calculate",
            payload={"operation": "multiply", "a": 6, "b": 7},
        ),
        Task(
            task_id="sample-task-3",
            title="Search the sample corpus (fails once, retries)",
            required_capability="search",
            payload={"query": "sample note", "limit": 2},
            max_retries=2,
            timeout_seconds=5.0,
        ),
        Task(
            task_id="sample-task-4",
            title="Translate text (no sample agent can do this)",
            required_capability="translate",
            payload={"text": "hello"},
        ),
    ]


def main() -> None:
    """Run the sample scenario and print routing, results, and trace."""
    clock = SimulatedClock()
    orchestrator = Orchestrator(
        agents=build_sample_agents(),
        tools=build_sample_tools(),
        clock=clock,
        sleeper=clock.sleep,
        base_backoff_seconds=0.5,
    )

    print("Agent Orchestration System - sample demo")
    print("=" * 60)
    print("Sample agents (plain Python functions, not LLM agents):")
    for agent in orchestrator.agents.all_agents():
        caps = ", ".join(sorted(agent.capabilities)) or "none"
        print(f"  - {agent.agent_id}: {agent.name} [capabilities: {caps}]")
    print("Sample tools (arguments validated against declared schemas):")
    for name in orchestrator.tools.tool_names():
        print(f"  - {orchestrator.tools.describe(name)}")
    print()
    print("Running sample tasks...")
    print("-" * 60)

    tasks = build_sample_tasks()
    for task in tasks:
        orchestrator.execute(task)
        routed = task.assigned_agent_id or "no capable agent"
        print(
            f"{task.task_id}: capability={task.required_capability!r} "
            f"routed to {routed} -> {task.state.value} "
            f"(attempts: {task.attempts})"
        )
        if task.result is not None:
            print(f"    result: {task.result}")
        if task.error is not None:
            print(f"    error:  {task.error}")

    succeeded = sum(1 for t in tasks if t.state.value == "SUCCEEDED")
    failed = sum(1 for t in tasks if t.state.value == "FAILED")
    timed_out = sum(1 for t in tasks if t.state.value == "TIMED_OUT")
    total_attempts = sum(t.attempts for t in tasks)
    retries = sum(max(0, t.attempts - 1) for t in tasks if t.attempts > 0)

    print()
    print("Sample scenario summary")
    print("-" * 60)
    print(f"tasks run:      {len(tasks)}")
    print(f"succeeded:      {succeeded}")
    print(f"failed:         {failed}")
    print(f"timed out:      {timed_out}")
    print(f"total attempts: {total_attempts} (retries: {retries})")
    print()
    print("Execution trace (simulated clock, so backoff did not really wait)")
    print("-" * 60)
    orchestrator.print_trace()


if __name__ == "__main__":
    main()
