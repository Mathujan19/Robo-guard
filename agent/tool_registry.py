"""A registry: a lookup table from a tool's name to the function that runs it.
 
The agent asks for tools BY NAME. The registry runs the tool and wraps the outcome
in a ToolResult. A missing tool or a tool that crashes becomes a failed ToolResult
instead of crashing the whole program, so the agent can report the problem.
"""
 
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
 
from agent import tools
from models.schemas import SceneSummary
 
Tool = Callable[[SceneSummary], dict[str, Any]]
 
 
@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""
 
 
class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
 
    def register(self, name: str, function: Tool) -> None:
        if name in self._tools:
            raise ValueError(f"tool '{name}' is already registered")
        self._tools[name] = function
 
    def names(self) -> list[str]:
        return list(self._tools)  # in the order they were registered
 
    def call(self, name: str, summary: SceneSummary) -> ToolResult:
        function = self._tools.get(name)
        if function is None:
            return ToolResult(name, False, error=f"unknown tool '{name}'")
        try:
            return ToolResult(name, True, function(summary))
        except Exception as error:  # a broken tool must not crash the agent
            return ToolResult(name, False, error=f"{type(error).__name__}: {error}")
 
 
def default_registry() -> ToolRegistry:
    """A registry holding all the built-in tools."""
    registry = ToolRegistry()
    registry.register("check_scene_valid", tools.check_scene_valid)
    registry.register("count_objects", tools.count_objects)
    registry.register("zone_occupancy", tools.zone_occupancy)
    registry.register("largest_in_picture", tools.largest_in_picture)
    registry.register("moving_objects", tools.moving_objects)
    return registry