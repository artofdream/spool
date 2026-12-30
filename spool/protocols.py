"""The chat knows about runs. Each protocol owns its participants and turn order."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .board import Board
from .data import Replay
from .research import SIZE, discuss


@dataclass(frozen=True)
class Run:
    data: Replay
    directory: Path
    question: str
    notes: str
    size: int
    base_url: str
    slots: int
    backend: str
    progress: Callable[[str, int, int], None]
    seed: int = 102729


class SwarmProtocol(Protocol):
    name: str

    def settings(self) -> dict:
        """Return public defaults, bounds and model names, never credentials."""
        ...

    def participants(self, size: int) -> dict:
        """Validate the requested population and return the run header."""
        ...

    async def run(self, request: Run) -> None: ...

    @staticmethod
    def results(path: Path, meta: dict) -> tuple[Board, dict]:
        """Rebuild the answer from a recorded run, independent of current config."""
        ...


@dataclass(frozen=True)
class PeerToPeerProtocol:
    model: str
    agents: int = 16
    name = "peer_to_peer"

    def settings(self):
        self.participants(self.agents)
        return {
            "size": self.agents,
            "min": 2 * SIZE,
            "max": 10000,
            "step": SIZE,
            "model": self.model,
        }

    def participants(self, size):
        if type(size) is not int or not 2 * SIZE <= size <= 10000 or size % SIZE:
            raise ValueError("Use a multiple of eight between 16 and 10,000 agents.")
        return {"agents": size, "model": self.model}

    async def run(self, request):
        await discuss(
            request.data,
            request.directory,
            request.base_url,
            count=request.size,
            seed=request.seed,
            model=self.model,
            question=request.question,
            notes=request.notes,
            slots=request.slots,
            progress=request.progress,
            control_run=False,
            backend=request.backend,
        )

    @staticmethod
    def results(path, meta):
        ids = [f"agent-{i:05d}" for i in range(meta["agents"])]
        return Board(path / "messages.jsonl", ids), {}
