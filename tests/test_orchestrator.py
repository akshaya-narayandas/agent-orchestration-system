"""Tests for routing, retries, backoff, timeouts, and the demo.

All timing is driven by a fake clock and a recording fake sleeper, so
the suite never actually sleeps and every delay/duration assertion is
exact.
"""

import contextlib
import io
import unittest

from agent_orchestration import demo
from agent_orchestration.agents import AgentRegistry
from agent_orchestration.orchestrator import NoCapableAgentError, Orchestrator
from agent_orchestration.tasks import Task, TaskState
from agent_orchestration.tools import ArgumentSpec, ToolRegistry


class FakeClock:
    """Manually advanced clock; also acts as a recording sleeper."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _task(task_id="t1", capability="search", **overrides):
    kwargs = {
        "task_id": task_id,
        "title": f"Task {task_id}",
        "required_capability": capability,
    }
    kwargs.update(overrides)
    return Task(**kwargs)


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.agents = AgentRegistry()
        self.tools = ToolRegistry()
        self.orchestrator = Orchestrator(
            agents=self.agents,
            tools=self.tools,
            clock=self.clock,
            sleeper=self.clock.sleep,
            base_backoff_seconds=0.5,
        )

    def test_routes_only_to_capable_agent(self):
        self.agents.register("calc", "Calc", {"calculate"}, lambda t, tools: "calc")
        self.agents.register("searcher", "Searcher", {"search"}, lambda t, tools: "found")
        task = self.orchestrator.execute(_task(capability="search"))
        self.assertEqual(task.assigned_agent_id, "searcher")
        self.assertEqual(task.result, "found")
        self.assertEqual(task.state, TaskState.SUCCEEDED)

    def test_least_loaded_agent_wins_across_tasks(self):
        self.agents.register("first", "First", {"search"}, lambda t, tools: "first")
        self.agents.register("second", "Second", {"search"}, lambda t, tools: "second")
        one = self.orchestrator.execute(_task("t1"))
        two = self.orchestrator.execute(_task("t2"))
        three = self.orchestrator.execute(_task("t3"))
        # Registration order breaks the initial tie, then assigned-task
        # counts alternate the load between the two capable agents.
        self.assertEqual(one.assigned_agent_id, "first")
        self.assertEqual(two.assigned_agent_id, "second")
        self.assertEqual(three.assigned_agent_id, "first")

    def test_route_raises_when_no_agent_is_capable(self):
        self.agents.register("calc", "Calc", {"calculate"}, lambda t, tools: 1)
        with self.assertRaises(NoCapableAgentError):
            self.orchestrator.route(_task(capability="translate"))

    def test_no_capable_agent_fails_task_without_attempts(self):
        self.agents.register("idle", "Idle", set(), lambda t, tools: "never")
        task = self.orchestrator.execute(_task(capability="translate"))
        self.assertEqual(task.state, TaskState.FAILED)
        self.assertEqual(task.attempts, 0)
        self.assertIsNone(task.assigned_agent_id)
        self.assertIn("translate", task.error)
        self.assertEqual(
            self.orchestrator.trace.event_types(),
            ["task_submitted", "routing_failed"],
        )

    def test_successful_execution_updates_agent_counters(self):
        agent = self.agents.register(
            "searcher", "Searcher", {"search"}, lambda t, tools: ["hit"]
        )
        task = self.orchestrator.execute(_task())
        self.assertEqual(task.result, ["hit"])
        self.assertEqual(task.attempts, 1)
        self.assertEqual(agent.assigned_tasks, 1)
        self.assertEqual(agent.succeeded_tasks, 1)
        self.assertEqual(agent.failed_tasks, 0)
        self.assertEqual(agent.active_tasks, 0)  # released after the run

    def test_success_trace_is_ordered(self):
        self.agents.register("searcher", "Searcher", {"search"}, lambda t, tools: "ok")
        self.orchestrator.execute(_task())
        self.assertEqual(
            self.orchestrator.trace.event_types(),
            ["task_submitted", "agent_selected", "attempt_started", "task_succeeded"],
        )

    def test_failure_then_success_on_retry(self):
        attempts = {"count": 0}

        def flaky(task, tools):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ConnectionError("transient")
            return "recovered"

        self.agents.register("flaky", "Flaky", {"search"}, flaky)
        task = self.orchestrator.execute(_task(max_retries=2))
        self.assertEqual(task.state, TaskState.SUCCEEDED)
        self.assertEqual(task.result, "recovered")
        self.assertEqual(task.attempts, 2)
        self.assertIsNone(task.error)
        self.assertEqual(self.clock.sleeps, [0.5])  # one backoff, no real sleep
        self.assertEqual(
            self.orchestrator.trace.event_types(),
            [
                "task_submitted",
                "agent_selected",
                "attempt_started",
                "attempt_failed",
                "retry_scheduled",
                "attempt_started",
                "task_succeeded",
            ],
        )

    def test_retries_exhausted_marks_task_failed(self):
        def always_fails(task, tools):
            raise ValueError("still broken")

        agent = self.agents.register("broken", "Broken", {"search"}, always_fails)
        task = self.orchestrator.execute(_task(max_retries=2))
        self.assertEqual(task.state, TaskState.FAILED)
        self.assertEqual(task.attempts, 3)
        self.assertIn("ValueError: still broken", task.error)
        # Exponential backoff: base, then double.
        self.assertEqual(self.clock.sleeps, [0.5, 1.0])
        self.assertEqual(agent.failed_tasks, 1)
        self.assertEqual(agent.active_tasks, 0)
        self.assertEqual(self.orchestrator.trace.event_types()[-1], "task_failed")

    def test_zero_retries_runs_exactly_once(self):
        calls = {"count": 0}

        def fails(task, tools):
            calls["count"] += 1
            raise RuntimeError("nope")

        self.agents.register("broken", "Broken", {"search"}, fails)
        task = self.orchestrator.execute(_task(max_retries=0))
        self.assertEqual(task.state, TaskState.FAILED)
        self.assertEqual(calls["count"], 1)
        self.assertEqual(self.clock.sleeps, [])

    def test_attempt_exceeding_timeout_times_out(self):
        def slow(task, tools):
            self.clock.advance(10.0)  # simulate a slow handler, no real wait
            return "too late"

        self.agents.register("slow", "Slow", {"search"}, slow)
        task = self.orchestrator.execute(_task(timeout_seconds=5.0))
        self.assertEqual(task.state, TaskState.TIMED_OUT)
        self.assertIsNone(task.result)  # late result is discarded
        self.assertIn("exceeding timeout", task.error)
        self.assertEqual(
            self.orchestrator.trace.event_types()[-2:],
            ["attempt_timed_out", "task_timed_out"],
        )

    def test_timeout_then_success_on_retry(self):
        attempts = {"count": 0}

        def slow_once(task, tools):
            attempts["count"] += 1
            if attempts["count"] == 1:
                self.clock.advance(10.0)
                return "too late"
            return "in time"

        self.agents.register("slow", "Slow", {"search"}, slow_once)
        task = self.orchestrator.execute(
            _task(max_retries=1, timeout_seconds=5.0)
        )
        self.assertEqual(task.state, TaskState.SUCCEEDED)
        self.assertEqual(task.result, "in time")
        self.assertEqual(task.attempts, 2)
        self.assertEqual(self.clock.sleeps, [0.5])

    def test_handler_raising_timeout_error_times_out(self):
        def times_out(task, tools):
            raise TimeoutError("upstream timed out")

        self.agents.register("slow", "Slow", {"search"}, times_out)
        task = self.orchestrator.execute(_task())
        self.assertEqual(task.state, TaskState.TIMED_OUT)
        self.assertIn("upstream timed out", task.error)

    def test_attempt_within_timeout_succeeds(self):
        def quick(task, tools):
            self.clock.advance(1.0)
            return "done"

        self.agents.register("quick", "Quick", {"search"}, quick)
        task = self.orchestrator.execute(_task(timeout_seconds=5.0))
        self.assertEqual(task.state, TaskState.SUCCEEDED)
        succeeded = self.orchestrator.trace.events[-1]
        self.assertEqual(succeeded.duration_seconds, 1.0)

    def test_backoff_delay_doubles_each_retry(self):
        self.assertEqual(self.orchestrator.backoff_delay(1), 0.5)
        self.assertEqual(self.orchestrator.backoff_delay(2), 1.0)
        self.assertEqual(self.orchestrator.backoff_delay(3), 2.0)
        with self.assertRaises(ValueError):
            self.orchestrator.backoff_delay(0)

    def test_invalid_tool_arguments_fail_the_task(self):
        executed = {"count": 0}

        def add(a, b):
            executed["count"] += 1
            return a + b

        self.tools.register(
            "add",
            "Add two numbers.",
            add,
            schema={"a": ArgumentSpec(float), "b": ArgumentSpec(float)},
        )
        # The agent passes a string where the schema requires a float.
        self.agents.register(
            "calc",
            "Calc",
            {"calculate"},
            lambda t, tools: tools.call("add", a="two", b=3),
        )
        task = self.orchestrator.execute(_task(capability="calculate"))
        self.assertEqual(task.state, TaskState.FAILED)
        self.assertIn("ToolArgumentError", task.error)
        self.assertEqual(executed["count"], 0)  # tool body never ran

    def test_agent_can_use_validated_tools(self):
        self.tools.register(
            "double",
            "Double a number.",
            lambda n: n * 2,
            schema={"n": ArgumentSpec(int)},
        )
        self.agents.register(
            "calc",
            "Calc",
            {"calculate"},
            lambda t, tools: tools.call("double", n=t.payload["n"]),
        )
        task = self.orchestrator.execute(
            _task(capability="calculate", payload={"n": 21})
        )
        self.assertEqual(task.state, TaskState.SUCCEEDED)
        self.assertEqual(task.result, 42)

    def test_execute_many_returns_outcome_counts(self):
        self.agents.register("searcher", "Searcher", {"search"}, lambda t, tools: "ok")

        def slow(task, tools):
            self.clock.advance(10.0)
            return "late"

        self.agents.register("slow", "Slow", {"crawl"}, slow)
        tasks = [
            _task("t1", capability="search"),
            _task("t2", capability="translate"),  # no capable agent
            _task("t3", capability="crawl", timeout_seconds=1.0),
        ]
        summary = self.orchestrator.execute_many(tasks)
        self.assertEqual(
            summary, {"total": 3, "succeeded": 1, "failed": 1, "timed_out": 1}
        )

    def test_negative_backoff_rejected(self):
        with self.assertRaises(ValueError):
            Orchestrator(base_backoff_seconds=-1.0)


class DemoTests(unittest.TestCase):
    def test_demo_runs_sample_scenario_with_retry(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            demo.main()
        text = output.getvalue()
        self.assertIn("Sample Summariser Agent", text)
        self.assertIn("sample_calculator", text)
        # The sample research task fails once and succeeds on retry.
        self.assertIn("sample-task-3", text)
        self.assertIn("attempts: 2", text)
        self.assertIn("retry_scheduled", text)
        # Sample scenario: 4 tasks, 3 succeed, 1 has no capable agent.
        self.assertIn("tasks run:      4", text)
        self.assertIn("succeeded:      3", text)
        self.assertIn("failed:         1", text)
        self.assertIn("routing_failed", text)

    def test_demo_sample_tools_validate_arguments(self):
        tools = demo.build_sample_tools()
        self.assertEqual(
            tools.call("sample_calculator", operation="multiply", a=6, b=7), 42
        )
        with self.assertRaises(Exception):
            tools.call("sample_calculator", operation="multiply", a="six", b=7)


if __name__ == "__main__":
    unittest.main()
