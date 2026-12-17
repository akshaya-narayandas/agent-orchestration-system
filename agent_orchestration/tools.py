"""Tool registry with declared argument schemas and call validation.

A *tool* is a named callable plus a schema describing its arguments:
each argument has an expected Python type and may be required or
optional (with an optional default).  Every call through the registry is
validated *before* the underlying callable runs, so a malformed call
fails with a clear :class:`ToolArgumentError` instead of blowing up
halfway through the tool's own logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Type

# Types a schema may declare.  Keeping this closed set small makes the
# validation rules (and their error messages) predictable.
SUPPORTED_TYPES: Tuple[Type[Any], ...] = (str, int, float, bool, list, dict)


class UnknownToolError(KeyError):
    """Raised when a tool name is not present in the registry."""


class DuplicateToolError(ValueError):
    """Raised when a tool name is registered more than once."""


class ToolArgumentError(ValueError):
    """Raised when tool-call arguments do not match the declared schema."""


@dataclass(frozen=True)
class ArgumentSpec:
    """Schema for one tool argument.

    ``expected_type`` must be one of :data:`SUPPORTED_TYPES`.  Optional
    arguments may declare a ``default`` that is filled in when omitted.
    """

    expected_type: Type[Any]
    required: bool = True
    default: Any = None

    def __post_init__(self) -> None:
        if self.expected_type not in SUPPORTED_TYPES:
            names = ", ".join(t.__name__ for t in SUPPORTED_TYPES)
            raise ValueError(
                f"unsupported argument type {self.expected_type!r}; "
                f"supported types: {names}"
            )


@dataclass
class Tool:
    """A named callable together with its argument schema."""

    name: str
    description: str
    func: Callable[..., Any]
    schema: Dict[str, ArgumentSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("tool name must be a non-empty string")
        if not callable(self.func):
            raise ValueError("tool func must be callable")
        for arg_name, spec in self.schema.items():
            if not isinstance(spec, ArgumentSpec):
                raise ValueError(
                    f"schema entry for {arg_name!r} must be an ArgumentSpec"
                )


def _type_matches(value: Any, expected: Type[Any]) -> bool:
    """Return True if ``value`` satisfies the declared ``expected`` type.

    Two deliberate subtleties: ``bool`` is a subclass of ``int`` in
    Python, so booleans are *not* accepted where ``int`` is declared
    (and vice versa); and plain ``int`` values *are* accepted where
    ``float`` is declared, matching normal numeric expectations.
    """
    if expected is bool:
        return isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return (isinstance(value, float) or isinstance(value, int)) and not isinstance(
            value, bool
        )
    return isinstance(value, expected)


class ToolRegistry:
    """Registers tools and validates every call against their schemas."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        func: Callable[..., Any],
        schema: Optional[Mapping[str, ArgumentSpec]] = None,
    ) -> Tool:
        """Register ``func`` under ``name`` with an argument ``schema``.

        Raises:
            DuplicateToolError: if ``name`` is already registered.
        """
        if name in self._tools:
            raise DuplicateToolError(f"tool name already registered: {name!r}")
        tool = Tool(
            name=name,
            description=description,
            func=func,
            schema=dict(schema or {}),
        )
        self._tools[name] = tool
        return tool

    def get(self, tool_name: str) -> Tool:
        """Return the tool registered as ``tool_name``, raising if unknown."""
        try:
            return self._tools[tool_name]
        except KeyError:
            raise UnknownToolError(f"unknown tool: {tool_name!r}") from None

    def tool_names(self) -> List[str]:
        """Return registered tool names in registration order."""
        return list(self._tools)

    def describe(self, tool_name: str) -> str:
        """Return a one-line human-readable description of a tool."""
        tool = self.get(tool_name)
        parts = []
        for arg_name, spec in tool.schema.items():
            marker = "required" if spec.required else "optional"
            parts.append(f"{arg_name}: {spec.expected_type.__name__} ({marker})")
        signature = ", ".join(parts) if parts else "no arguments"
        return f"{tool.name}({signature}) - {tool.description}"

    def validate(self, tool_name: str, arguments: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate ``arguments`` for tool ``tool_name`` without executing it.

        Returns the argument dict to pass to the callable, with defaults
        filled in for omitted optional arguments.

        Raises:
            UnknownToolError: if ``tool_name`` is not registered.
            ToolArgumentError: for missing required arguments, arguments
                of the wrong type, or unexpected argument names.
        """
        tool = self.get(tool_name)
        arguments = dict(arguments)

        unexpected = sorted(set(arguments) - set(tool.schema))
        if unexpected:
            raise ToolArgumentError(
                f"tool {tool_name!r} got unexpected argument(s): "
                + ", ".join(unexpected)
            )

        validated: Dict[str, Any] = {}
        for arg_name, spec in tool.schema.items():
            if arg_name not in arguments:
                if spec.required:
                    raise ToolArgumentError(
                        f"tool {tool_name!r} is missing required argument "
                        f"{arg_name!r} ({spec.expected_type.__name__})"
                    )
                if spec.default is not None:
                    validated[arg_name] = spec.default
                continue
            value = arguments[arg_name]
            if not _type_matches(value, spec.expected_type):
                raise ToolArgumentError(
                    f"tool {tool_name!r} argument {arg_name!r} must be "
                    f"{spec.expected_type.__name__}, got "
                    f"{type(value).__name__}: {value!r}"
                )
            validated[arg_name] = value
        return validated

    def call(self, tool_name: str, **arguments: Any) -> Any:
        """Validate then execute tool ``tool_name`` and return its result.

        Validation errors raise before the callable runs; exceptions
        raised by the callable itself propagate unchanged.
        """
        tool = self.get(tool_name)
        validated = self.validate(tool_name, arguments)
        return tool.func(**validated)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools
