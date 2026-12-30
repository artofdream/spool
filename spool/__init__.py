"""Run a task with Swarm, or build a custom agent loop with swarm()."""

from .api import Swarm, TaskResult
from .harness import Harness, PolymarketHarness, swarm, tool
from .market_task import PolymarketTask
from .task import Task

__all__ = [
    "Harness",
    "PolymarketHarness",
    "PolymarketTask",
    "Swarm",
    "Task",
    "TaskResult",
    "swarm",
    "tool",
]
