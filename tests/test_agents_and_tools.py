"""Tests for the agent registry and the validating tool registry."""

import unittest

from agent_orchestration.agents import (
    AgentRegistry,
    DuplicateAgentError,
    UnknownAgentError,
)
from agent_orchestration.tools import (
    ArgumentSpec,
    DuplicateToolError,
    ToolArgumentError,
    ToolRegistry,
    UnknownToolError,
)


def _noop_handler(task, tools):
    return "ok"


class AgentRegistryTests(unittest.TestCase):
    def test_register_and_find_capable_agents(self):
        registry = AgentRegistry()
        registry.register("a1", "Agent One", {"summarise", "search"}, _noop_handler)
        registry.register("a2", "Agent Two", {"calculate"}, _noop_handler)

        self.assertEqual([a.agent_id for a in registry.capable_agents("search")], ["a1"])
        self.assertEqual([a.agent_id for a in registry.capable_agents("calculate")], ["a2"])
        self.assertEqual(registry.capable_agents("translate"), [])
        self.assertEqual(len(registry), 2)
        self.assertIn("a1", registry)

    def test_duplicate_agent_id_rejected(self):
        registry = AgentRegistry()
        registry.register("a1", "Agent One", {"search"}, _noop_handler)
        with self.assertRaises(DuplicateAgentError):
            registry.register("a1", "Agent Again", {"search"}, _noop_handler)
        self.assertEqual(len(registry), 1)

    def test_empty_capability_set_is_allowed_but_never_capable(self):
        registry = AgentRegistry()
        agent = registry.register("idle", "Idle Agent", set(), _noop_handler)
        self.assertEqual(agent.capabilities, frozenset())
        self.assertEqual(registry.capable_agents("anything"), [])

    def test_unknown_agent_lookup_and_unregister_raise(self):
        registry = AgentRegistry()
        with self.assertRaises(UnknownAgentError):
            registry.get("missing")
        with self.assertRaises(UnknownAgentError):
            registry.unregister("missing")
        self.assertIsNone(registry.find("missing"))

    def test_unregister_removes_agent(self):
        registry = AgentRegistry()
        registry.register("a1", "Agent One", {"search"}, _noop_handler)
        removed = registry.unregister("a1")
        self.assertEqual(removed.agent_id, "a1")
        self.assertEqual(len(registry), 0)
        self.assertEqual(registry.capable_agents("search"), [])

    def test_capabilities_are_copied_at_registration(self):
        registry = AgentRegistry()
        caps = {"search"}
        agent = registry.register("a1", "Agent One", caps, _noop_handler)
        caps.add("calculate")  # mutating the caller's set afterwards
        self.assertFalse(agent.can_handle("calculate"))
        self.assertTrue(agent.can_handle("search"))

    def test_invalid_agent_definitions_rejected(self):
        registry = AgentRegistry()
        with self.assertRaises(ValueError):
            registry.register("", "No Id", {"search"}, _noop_handler)
        with self.assertRaises(ValueError):
            registry.register("a1", "Bad Handler", {"search"}, handler="not-callable")
        with self.assertRaises(ValueError):
            registry.register("a2", "Bad Cap", {""}, _noop_handler)


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.calls = []

        def add(a, b):
            self.calls.append((a, b))
            return a + b

        self.tools.register(
            "add",
            "Add two numbers.",
            add,
            schema={"a": ArgumentSpec(float), "b": ArgumentSpec(float)},
        )

    def test_successful_tool_call(self):
        self.assertEqual(self.tools.call("add", a=2, b=3), 5)
        self.assertEqual(self.calls, [(2, 3)])

    def test_missing_required_argument_rejected_before_execution(self):
        with self.assertRaises(ToolArgumentError) as ctx:
            self.tools.call("add", a=2)
        self.assertIn("'b'", str(ctx.exception))
        self.assertEqual(self.calls, [])  # callable never ran

    def test_wrong_argument_type_rejected_before_execution(self):
        with self.assertRaises(ToolArgumentError) as ctx:
            self.tools.call("add", a="two", b=3)
        self.assertIn("must be float", str(ctx.exception))
        self.assertIn("str", str(ctx.exception))
        self.assertEqual(self.calls, [])

    def test_unknown_tool_rejected(self):
        with self.assertRaises(UnknownToolError):
            self.tools.call("subtract", a=2, b=1)
        with self.assertRaises(UnknownToolError):
            self.tools.validate("subtract", {})

    def test_unexpected_argument_rejected(self):
        with self.assertRaises(ToolArgumentError) as ctx:
            self.tools.call("add", a=2, b=3, c=4)
        self.assertIn("unexpected", str(ctx.exception))
        self.assertIn("c", str(ctx.exception))

    def test_optional_argument_default_is_filled_in(self):
        self.tools.register(
            "greet",
            "Greet someone.",
            lambda name, greeting="hello": f"{greeting}, {name}",
            schema={
                "name": ArgumentSpec(str),
                "greeting": ArgumentSpec(str, required=False, default="hello"),
            },
        )
        self.assertEqual(self.tools.call("greet", name="Akshaya"), "hello, Akshaya")
        self.assertEqual(
            self.tools.call("greet", name="Akshaya", greeting="hi"), "hi, Akshaya"
        )

    def test_optional_argument_without_default_is_omitted(self):
        self.tools.register(
            "shout",
            "Uppercase text, optionally with a suffix.",
            lambda text, suffix="!": text.upper() + suffix,
            schema={
                "text": ArgumentSpec(str),
                "suffix": ArgumentSpec(str, required=False),
            },
        )
        self.assertEqual(self.tools.call("shout", text="go"), "GO!")

    def test_duplicate_tool_name_rejected(self):
        with self.assertRaises(DuplicateToolError):
            self.tools.register("add", "Again.", lambda a, b: a + b)

    def test_bool_is_not_accepted_as_int(self):
        self.tools.register(
            "repeat",
            "Repeat a marker.",
            lambda count: "x" * count,
            schema={"count": ArgumentSpec(int)},
        )
        with self.assertRaises(ToolArgumentError):
            self.tools.call("repeat", count=True)
        self.assertEqual(self.tools.call("repeat", count=3), "xxx")

    def test_int_is_accepted_as_float_but_bool_is_not(self):
        self.assertEqual(self.tools.call("add", a=1, b=2), 3)
        with self.assertRaises(ToolArgumentError):
            self.tools.call("add", a=True, b=2)

    def test_unsupported_schema_type_rejected(self):
        with self.assertRaises(ValueError):
            ArgumentSpec(complex)

    def test_tool_exception_propagates_unchanged(self):
        def explode():
            raise RuntimeError("kaboom")

        self.tools.register("explode", "Always fails.", explode)
        with self.assertRaises(RuntimeError):
            self.tools.call("explode")

    def test_describe_and_listing(self):
        self.assertEqual(self.tools.tool_names(), ["add"])
        description = self.tools.describe("add")
        self.assertIn("a: float (required)", description)
        self.assertIn("Add two numbers.", description)
        self.assertIn("add", self.tools)
        self.assertEqual(len(self.tools), 1)


if __name__ == "__main__":
    unittest.main()
