"""High-level Python entry point for a complete, verified task run."""

import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .board import Board
from .harness import ROOT
from .market_task import PolymarketTask
from .models import LocalModels
from .roles import PeerRole
from .task import Task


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
        protocol=None,
        agents=None,
        config=ROOT / "swarm.yaml",
        base_url=None,
        seed=102729,
    ):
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
        settings = yaml.safe_load(self.config.read_text())["chat"]
        endpoint = self.base_url or os.getenv("VLLM_BASE_URL")
        local = None if endpoint else LocalModels(private_ports=True)
        catalog = ProtocolCatalog(
            settings,
            endpoint or local.url(PeerRole.model),
            local=local,
            use_role_urls=self.base_url is None,
        )
        protocol = catalog.select(
            catalog.default if self.protocol is None else self.protocol
        )
        size = protocol.settings()["size"] if self.agents is None else self.agents
        protocol.participants(size)
        with (
            TemporaryDirectory() if output is None else nullcontext(output) as directory
        ):
            path = Path(directory)
            if output is not None:
                path.mkdir(mode=0o700, parents=True)
            if isinstance(task, PolymarketTask):
                (path / "snapshot.json").write_bytes(task.data.path.read_bytes())
            try:
                if local:
                    await local.ready(protocol.models.values())
                details, board = await catalog.execute(
                    protocol,
                    size,
                    path,
                    task,
                    task.question.strip(),
                    "",
                    progress if progress is not None else lambda *_: None,
                    seed=self.seed,
                )
            finally:
                if local:
                    await local.close()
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
