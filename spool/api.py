"""High-level Python entry point for a complete, verified task run."""

import json
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .board import Board
from .compute import Compute, default_compute
from .config import Protocol, configure
from .harness import ROOT, Harness
from .market_task import PolymarketTask
from .task import ResearchTools, Task


@dataclass(frozen=True)
class TaskResult:
    """Only verified final voters enter answers, aggregation and evaluation."""

    answer: str | int | float
    evaluation: object
    details: dict
    board: Board

    @property
    def answers(self):
        return dict(sorted(self.board.answers.items()))


class Swarm:
    """Use the same server-owned YAML, model routes and Rust bus as Spool Chat."""

    def __init__(
        self,
        *,
        protocol: Protocol | str | None = None,
        agents: int | None = None,
        model: str | Mapping[str, str] | None = None,
        harness: type[Harness] | None = None,
        compute: Compute | None = None,
        config=ROOT / "swarm.yaml",
        base_url=None,
        seed=102729,
    ):
        if compute is not None and base_url is not None:
            raise ValueError("Choose compute or base_url, never both.")
        self.compute = compute
        self.harness = harness
        self.model = model
        self.protocol = protocol
        self.agents = agents
        self.config = Path(config)
        self.base_url = base_url
        self.seed = seed

    async def run(self, task: Task, *, output=None, progress=None) -> TaskResult:
        """Run the problem once. Pass a new directory to retain the private log."""
        from .runner import ProtocolCatalog

        if not isinstance(task, Task):
            raise TypeError("Pass a Task instance to Swarm.run()")
        task.validate()
        researchers = ResearchTools(task, self.harness)
        name, settings = configure(
            yaml.safe_load(self.config.read_text())["chat"],
            self.protocol,
            self.agents,
            self.model,
        )
        catalog = ProtocolCatalog(settings)
        protocol = catalog.select(name)
        size = protocol.settings()["size"] if self.agents is None else self.agents
        protocol.participants(size)
        compute = self.compute
        if compute is None:
            compute = default_compute(protocol.models, self.base_url)
        with (
            TemporaryDirectory() if output is None else nullcontext(output) as directory
        ):
            path = Path(directory)
            if output is not None:
                path.mkdir(mode=0o700, parents=True)
            if isinstance(task, PolymarketTask):
                (path / "snapshot.json").write_bytes(task.data.path.read_bytes())
            async with compute.connect(dict(protocol.models)) as inference:
                details, board = await catalog.execute(
                    protocol,
                    size,
                    path,
                    task,
                    task.question.strip(),
                    "",
                    progress if progress is not None else lambda *_: None,
                    seed=self.seed,
                    inference=inference,
                    researchers=researchers,
                )
            answer = task.aggregate(dict(sorted(board.answers.items())))
            evaluation = await task.evaluate(answer)
            if output is not None:
                report = json.dumps(
                    {"answer": answer, "evaluation": evaluation},
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=2,
                )
                (path / "result.json").write_text(report + "\n")
            return TaskResult(answer, evaluation, details, board)
