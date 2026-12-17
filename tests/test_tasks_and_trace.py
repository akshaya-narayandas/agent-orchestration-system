"""Tests for the task state machine and the execution trace."""

import unittest

from agent_orchestration.tasks import IllegalTransitionError, Task, TaskState
from agent_orchestration.trace import ExecutionTrace


def _task(**overrides):
    kwargs = {
        "task_id": "t1",
        "title": "A task",
        "required_capability": "search",
    }
    kwargs.update(overrides)
    return Task(**kwargs)


class TaskStateMachineTests(unittest.TestCase):
    def test_new_task_starts_pending(self):
        task = _task(max_retries=2)
        self.assertEqual(task.state, TaskState.PENDING)
        self.assertFalse(task.state.is_terminal)
        self.assertEqual(task.attempts, 0)
        self.assertEqual(task.max_attempts, 3)
        self.assertIsNone(task.result)
        self.assertIsNone(task.error)

    def test_zero_retries_means_exactly_one_attempt(self):
        self.assertEqual(_task(max_retries=0).max_attempts, 1)

    def test_happy_path_transition_to_succeeded(self):
        task = _task()
        task.transition(TaskState.RUNNING)
        task.transition(TaskState.SUCCEEDED)
        self.assertEqual(task.state, TaskState.SUCCEEDED)
        self.assertTrue(task.state.is_terminal)

    def test_retry_transition_path_is_legal(self):
        task = _task(max_retries=1)
        task.transition(TaskState.RUNNING)
        task.transition(TaskState.RETRYING)
        task.transition(TaskState.RUNNING)
        task.transition(TaskState.FAILED)
        self.assertTrue(task.state.is_terminal)

    def test_pending_cannot_skip_running(self):
        task = _task()
        with self.assertRaises(IllegalTransitionError):
            task.transition(TaskState.SUCCEEDED)
        self.assertEqual(task.state, TaskState.PENDING)  # unchanged

    def test_terminal_states_have_no_outgoing_transitions(self):
        for terminal in (TaskState.SUCCEEDED, TaskState.FAILED, TaskState.TIMED_OUT):
            task = _task()
            task.transition(TaskState.RUNNING)
            task.transition(terminal)
            with self.assertRaises(IllegalTransitionError):
                task.transition(TaskState.RUNNING)

    def test_pending_can_fail_without_running(self):
        # This is the "no capable agent" path used by the orchestrator.
        task = _task()
        task.transition(TaskState.FAILED)
        self.assertEqual(task.state, TaskState.FAILED)

    def test_invalid_task_definitions_rejected(self):
        with self.assertRaises(ValueError):
            _task(task_id="")
        with self.assertRaises(ValueError):
            _task(required_capability="  ")
        with self.assertRaises(ValueError):
            _task(max_retries=-1)
        with self.assertRaises(ValueError):
            _task(timeout_seconds=0)
        with self.assertRaises(ValueError):
            _task(timeout_seconds=-5)

    def test_payload_is_copied_at_construction(self):
        payload = {"query": "backoff"}
        task = _task(payload=payload)
        payload["query"] = "mutated"
        self.assertEqual(task.payload["query"], "backoff")


class ExecutionTraceTests(unittest.TestCase):
    def test_events_are_ordered_and_sequenced(self):
        trace = ExecutionTrace()
        trace.record("task_submitted", "submitted", timestamp=10.0, task_id="t1")
        trace.record(
            "agent_selected", "routed", timestamp=10.5, task_id="t1", agent_id="a1"
        )
        trace.record(
            "task_succeeded",
            "done",
            timestamp=11.0,
            task_id="t1",
            agent_id="a1",
            duration_seconds=0.5,
        )
        self.assertEqual(
            trace.event_types(), ["task_submitted", "agent_selected", "task_succeeded"]
        )
        self.assertEqual([e.sequence for e in trace.events], [1, 2, 3])
        self.assertEqual(len(trace), 3)

    def test_events_for_task_filters_by_task(self):
        trace = ExecutionTrace()
        trace.record("task_submitted", "one", timestamp=0.0, task_id="t1")
        trace.record("task_submitted", "two", timestamp=0.1, task_id="t2")
        trace.record("task_succeeded", "done", timestamp=0.2, task_id="t1")
        self.assertEqual(
            [e.event_type for e in trace.events_for_task("t1")],
            ["task_submitted", "task_succeeded"],
        )
        self.assertEqual(trace.events_for_task("missing"), [])

    def test_format_shows_relative_time_and_ids(self):
        trace = ExecutionTrace()
        trace.record("task_submitted", "submitted", timestamp=100.0, task_id="t1")
        trace.record(
            "task_succeeded",
            "done",
            timestamp=101.25,
            task_id="t1",
            agent_id="a1",
            duration_seconds=1.25,
        )
        rendered = trace.format()
        self.assertIn("[+  0.000s]", rendered)
        self.assertIn("[+  1.250s]", rendered)
        self.assertIn("task=t1", rendered)
        self.assertIn("agent=a1", rendered)
        self.assertIn("duration=1.250s", rendered)

    def test_empty_trace_formats_clearly(self):
        self.assertEqual(ExecutionTrace().format(), "(empty trace)")

    def test_events_property_returns_a_copy(self):
        trace = ExecutionTrace()
        trace.record("task_submitted", "submitted", timestamp=0.0, task_id="t1")
        trace.events.clear()
        self.assertEqual(len(trace), 1)


if __name__ == "__main__":
    unittest.main()
