"""The chat knows about runs. Each protocol owns its participants and turn order."""

import asyncio
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from .board import Board
from .data import Replay
from .harness import Harness, PolymarketHarness, Spool
from .research import SIZE, Usage, discuss
from .roles import PeerRole, Role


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
    models: dict[str, str]
    routes: dict[str, str] | None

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


class Participants(dict):
    """Bind tools only after the router admits the identity to this run."""

    def __init__(self, bus, data, observe):
        super().__init__(user=Harness("user", bus))
        self.bus, self.data, self.observe = bus, data, observe

    def bind(self, key, *, researcher):
        if key in self:
            raise ValueError("Duplicate participant")
        self[key] = (
            PolymarketHarness(key, self.bus, self.data.market, self.data, self.observe)
            if researcher
            else Harness(key, self.bus, self.observe)
        )


class RoleProtocol:
    """Shared inference, tool binding and recording for role-based protocols."""

    def __init__(self, roles, routes=None):
        self.roles = {key: Role(**value) for key, value in roles.items()}
        self.models = {key: role.model for key, role in self.roles.items()}
        self.routes = routes

    def role_settings(self):
        return {
            "models": self.models,
            "channels": {key: role.channels for key, role in self.roles.items()},
        }

    async def run_roles(self, request, network, discussion, researchers, **fields):
        header = self.participants(request.size)
        if request.slots < 1 or request.backend not in ("llama", "vllm"):
            raise ValueError("Invalid inference configuration")
        policy = network.policy()
        log = request.directory / "messages.jsonl"
        routes = self.routes or {
            model: request.base_url for model in self.models.values()
        }
        usage = Usage()
        counts = Counter()

        def observe(owner, name, args, result):
            counts[name] += 1

        begin = time.monotonic()
        async with Spool.start(
            log,
            list(policy["access"]),
            policy,
            request.base_url,
            slots=request.slots,
            model_routes=routes,
        ) as bus:
            bus.metrics = usage
            bus.backend = request.backend
            tools = Participants(bus, request.data, observe)
            for key in network.roles:
                tools.bind(key, researcher=key in researchers)
            study = discussion(request, network, bus, tools)
            # A dynamic protocol may only know its actual population at completion.
            header.update(await study.execute() or {})

        meta = dict(
            **header,
            protocol=self.name,
            question=request.question,
            notes=request.notes,
            **fields,
            channels=self.settings()["channels"],
            seed=request.seed,
            backend=request.backend,
            tools=dict(counts),
            usage=dict(usage.total),
            timings_s=study.timings,
            completed=datetime.now(UTC).isoformat(),
            clock_s=round(time.monotonic() - begin, 3),
        )
        board, result = self.results(request.directory, meta)
        meta.update(stats=board.stats, **result)
        (request.directory / "metadata.json").write_text(json.dumps(meta, indent=2))


class StagedDiscussion:
    """A bounded set of tasks per stage. The next stage sees only finished work."""

    def __init__(self, request, network, bus, tools):
        self.run, self.network, self.bus, self.tools = request, network, bus, tools
        self.timings = {}

    async def stage(self, name, jobs, action):
        start = time.monotonic()
        done = 0
        self.run.progress(name, done, len(jobs))
        queue = iter(enumerate(jobs))

        async def worker():
            nonlocal done
            for i, item in queue:
                await action(item, i)
                done += 1
                self.run.progress(name, done, len(jobs))

        async with asyncio.TaskGroup() as group:
            for _ in range(min(len(jobs), self.run.slots * 2)):
                group.create_task(worker())
        self.timings[name] = round(time.monotonic() - start, 3)


class PeerToPeerProtocol:
    name = "peer_to_peer"

    def __init__(self, model=PeerRole.model, agents=16, **permissions):
        self.role = PeerRole(model=model, **permissions)
        self.agents = agents
        self.models = {"peer": model}
        self.routes = None
        self.participants(agents)

    def settings(self):
        return {
            "size": self.agents,
            "min": 2 * SIZE,
            "max": 10000,
            "step": SIZE,
            "model": self.role.model,
            "models": self.models,
            "channels": {"peer": self.role.channels},
        }

    def participants(self, size):
        if type(size) is not int or not 2 * SIZE <= size <= 10000 or size % SIZE:
            raise ValueError("Use a multiple of eight between 16 and 10,000 agents.")
        return {"agents": size, "model": self.role.model, "models": self.models}

    async def run(self, request):
        await discuss(
            request.data,
            request.directory,
            self.routes[self.role.model] if self.routes else request.base_url,
            count=request.size,
            seed=request.seed,
            peer=self.role,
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
        private = meta.get("private_final", False)
        return Board(path / "messages.jsonl", ids, private_final=private), {
            "private_final": private,
            "channels": meta.get("channels", {"peer": PeerRole().channels}),
            "models": {"peer": meta["model"]},
        }
