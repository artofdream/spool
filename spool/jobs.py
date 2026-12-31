"""Run one protocol at a time for a trusted host, with client-scoped results."""

import asyncio
import logging
import secrets
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import Replay
from .harness import PolymarketHarness, tool
from .research import capture
from .runner import parse_input
from .task import Task

LOG = logging.getLogger(__name__)


class SwarmJobs:
    """Only host configuration can select model routes, sizes, or market data."""

    def __init__(self, catalog, snapshot, *, live=False):
        self.catalog = catalog
        self.snapshot = snapshot
        self.live = live
        self.task = None
        self.latest = {}

    def start(self, owner, question: str | Task, protocol, notes=""):
        if self.task and not self.task.done():
            raise ValueError("A swarm is already running. Try again after it finishes.")
        selected = self.catalog.select(
            self.catalog.default if protocol is None else protocol
        )
        if isinstance(question, Task):
            question.validate()
            size = selected.settings()["size"]
            source = "task"
        else:
            question, _, notes, size = parse_input(
                {"question": question, "notes": notes}, selected
            )
            source = "live" if self.live else "replay"
        run = {
            "id": secrets.token_hex(16),
            "protocol": selected.name,
            "stage": "starting",
            "source": source,
            **selected.participants(size),
        }
        self.latest[owner] = run
        self.task = asyncio.create_task(self._run(run, selected, question, notes, size))
        return run.copy()

    async def _run(self, run, protocol, question, notes, size):
        def progress(stage, done, total):
            run.update(stage=stage, done=done, total=total)

        try:
            with TemporaryDirectory() as tmp:
                directory = Path(tmp) / run["id"]
                directory.mkdir()
                if self.catalog.local:
                    run["stage"] = "loading"
                    await self.catalog.local.ready(protocol.models.values())
                if isinstance(question, Task):
                    data = question
                    question = data.question.strip()
                else:
                    run["stage"] = "snapshot"
                    path = directory / "snapshot.json"
                    path.write_bytes(self.snapshot.read_bytes())
                    data = Replay(path)
                    if self.live:
                        data = await capture(path, data.market)
                result, board = await self.catalog.execute(
                    protocol, size, directory, data, question, notes, progress
                )
                if isinstance(data, Task):
                    answers = dict(sorted(board.answers.items()))
                    result["answer"] = data.aggregate(answers)
                run.pop("total", None)
                run.update(result)
        except Exception:
            LOG.exception("Failed to complete %s run %s", protocol.name, run["id"])
            run.update(
                stage="failed", error="Swarm could not finish. Check the host logs."
            )

    async def result(self, owner, run_id):
        run = self.latest.get(owner)
        if not run or run["id"] != run_id:
            raise ValueError(
                "Unknown run for this client. Only its latest run is retained."
            )
        if run["stage"] not in {"complete", "failed"}:
            await asyncio.wait([self.task], timeout=5)
        return run.copy()

    async def close(self):
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
        if self.catalog.local:
            await self.catalog.local.close()


class SwarmHarness(PolymarketHarness):
    """Allow an MCP client to submit a question to a separate Spool swarm."""

    def __init__(self, *args, jobs, **kwargs):
        super().__init__(*args, **kwargs)
        self.jobs = jobs

    @tool
    async def ask_swarm(
        self, question: str, protocol: str | None = None, notes: str = ""
    ):
        """Start a forecast with a protocol enabled by the host. Omit protocol for the YAML default. Poll swarm_result with the returned id."""
        return self.jobs.start(self._id, question, protocol, notes)

    @tool
    async def investigate(
        self,
        question: str,
        evidence: str | dict | list | None = None,
        choices: list[str] | None = None,
        protocol: str | None = None,
    ):
        """Ask a non-market question using supplied text or JSON evidence. Optionally restrict answers to labels. Poll swarm_result with the returned id."""
        task = Task(question, evidence=evidence, choices=choices)
        return self.jobs.start(self._id, task, protocol)

    @tool
    async def swarm_result(self, run_id: str):
        """Poll your latest run until complete or failed. Investigations return answer; forecast probabilities are YES percentages."""
        return await self.jobs.result(self._id, run_id)
