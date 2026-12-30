"""Local research chat. Shares the demo's single-run lock and inference service."""

import asyncio
import json
import logging
import os
import re
import secrets
from pathlib import Path

import httpx
from aiohttp import web

from .data import Replay, Unavailable
from .harness import ROOT
from .hierarchical import HierarchicalProtocol
from .models import model_routes
from .protocols import PeerToPeerProtocol, Run, SwarmProtocol
from .renderer import render
from .research import MARKET, capture

LOG = logging.getLogger(__name__)


def parse_input(payload, protocol=None):
    if not isinstance(payload, dict):
        raise TypeError("Enter a question and a Polymarket link.")
    protocol = protocol or PeerToPeerProtocol("")
    count = payload.get("agents", protocol.settings()["size"])
    protocol.participants(count)
    q, link, notes = (payload.get(key, "") for key in ("question", "link", "notes"))
    if not all(isinstance(v, str) for v in (q, link, notes)):
        raise ValueError("The question, link and notes must be text.")
    if not q.strip() or len(q) > 300 or len(notes) > 550 or len(link) > 550:
        raise ValueError(
            "Include a question of up to 300 characters and notes of up to 550 characters."
        )
    return q.strip(), link.strip(), notes.strip(), count


def completed(path: Path):
    meta = json.loads((path / "metadata.json").read_text())
    snapshot = Replay(path / "snapshot.json")
    protocol = meta.get("protocol", "peer_to_peer")
    reader = {p.name: p for p in (PeerToPeerProtocol, HierarchicalProtocol)}[protocol]
    board, detail = reader.results(path, meta)
    if board.stats != meta["stats"] or any(
        detail[k] != meta[k] for k in ("worker_stats", "traffic") if k in detail
    ):
        raise ValueError("Answers do not match the saved run")
    return {
        **detail,
        "protocol": protocol,
        "id": path.name,
        "question": meta["question"],
        "notes": meta["notes"],
        "agents": meta["agents"],
        "model": meta["model"],
        "completed": meta["completed"],
        "stage": "complete",
        "done": meta["agents"],
        "contract": snapshot.market["question"],
        "link": snapshot.market["url"],
        "midpoint": snapshot.snapshot["yes"],
        "as_of": snapshot.snapshot["as_of"],
        "tools": meta["tools"],
        "duration": meta["clock_s"],
        "stats": board.stats,
    }, board


async def page(request):
    return web.FileResponse(ROOT / "web/research.html")


def json_only(request):
    if request.content_type != "application/json":
        raise web.HTTPUnsupportedMediaType()
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        raise web.HTTPForbidden()


class ResearchChat:
    def __init__(self, demo):
        self.demo = demo
        self.directory = demo.directory / "research"
        config = demo.settings["chat"]
        self.default = config["default_protocol"]
        peer = PeerToPeerProtocol(demo.model, **config["peer_to_peer"])
        tree = HierarchicalProtocol(**config["hierarchical"])
        missing = []
        if demo.local:
            missing = [
                key for key in tree.models.values() if not demo.local.available(key)
            ]
            if not missing:
                tree.routes = {
                    model: demo.local.url(model) for model in tree.models.values()
                }
        else:
            tree.routes = model_routes(tree.models, demo.base_url)
        self.protocols: dict[str, SwarmProtocol] = {peer.name: peer, tree.name: tree}
        self.options = {
            name: protocol.settings() for name, protocol in self.protocols.items()
        }
        if missing:
            self.options[tree.name]["unavailable"] = (
                "Install the extra models with python scripts/local_model.py --hierarchical and restart Spool."
            )
        if self.default not in self.protocols:
            raise ValueError("Unknown default chat protocol")
        self.run = None
        self.board = None
        self.archive = None
        self.summary_lock = asyncio.Lock()
        self.model = (
            os.getenv("SPOOL_RENDER_MODEL") if os.getenv("OPENROUTER_API_KEY") else None
        )

    async def load(self, app):
        self.directory.mkdir(exist_ok=True, parents=True)
        for path in sorted(
            self.directory.glob("*/metadata.json"), key=lambda p: -p.stat().st_mtime
        ):
            if not re.fullmatch("[0-9a-f]{32}", path.parent.name):
                continue
            try:
                self.run, self.board = await asyncio.to_thread(completed, path.parent)
                break
            except (KeyError, OSError, TypeError, ValueError):
                LOG.warning("Skipping incomplete research history entry")
        yield

    async def status(self, request):
        market = Replay(MARKET).market
        return web.json_response(
            {
                "default": {"question": market["question"], "link": market["url"]},
                "run": self.run,
                "protocols": self.options,
                "default_protocol": self.default,
                "renderer": self.model,
                "model": self.demo.model,
                "busy": bool(self.demo.job and not self.demo.job.done()),
            }
        )

    async def start(self, request):
        json_only(request)
        demo = self.demo
        async with demo.starting:
            if demo.job and not demo.job.done():
                return web.json_response(
                    {"error": "A swarm is already running."}, status=409
                )
            try:
                payload = await request.json()
                if not isinstance(payload, dict) or not isinstance(
                    payload.get("protocol", self.default), str
                ):
                    raise TypeError("Expected a question and a protocol.")
                protocol = self.protocols.get(payload.get("protocol", self.default))
                if not protocol:
                    raise ValueError("Unknown swarm protocol.")
                question, link, notes, count = parse_input(payload, protocol)
                options = self.options[protocol.name]
                if "unavailable" in options:
                    raise Unavailable(options["unavailable"])
                market = await demo.data.from_link(link)
            except (ValueError, TypeError) as exc:
                return web.json_response({"error": str(exc)}, status=400)
            key = secrets.token_hex(16)
            path = self.directory / key
            path.mkdir(mode=0o700)
            self.board = None
            self.run = {
                "id": key,
                "stage": "snapshot",
                "protocol": protocol.name,
                **protocol.participants(count),
                "question": question,
                "notes": notes,
                "link": market["url"],
                "contract": market["question"],
                "done": 0,
            }
            demo.job = asyncio.create_task(
                self.run_swarm(protocol, count, path, market)
            )
            return web.json_response(self.run, status=202)

    async def run_swarm(self, protocol, size, path, market):
        def progress(stage, done, count):
            self.run.update(stage=stage, done=done, total=count)

        try:
            if self.demo.local:
                self.run["stage"] = "loading"
                await self.demo.check_ready(self.run.get("models", {}).values())
            self.run["stage"] = "snapshot"
            data = await capture(path / "snapshot.json", market)
            self.run.update(midpoint=data.snapshot["yes"], as_of=data.snapshot["as_of"])
            local = bool(self.demo.local) or os.getenv("SPOOL_BACKEND") == "llama"
            await protocol.run(
                Run(
                    data=data,
                    directory=path,
                    question=self.run["question"],
                    notes=self.run["notes"],
                    size=size,
                    base_url=self.demo.base_url,
                    progress=progress,
                    slots=3 if local else int(os.getenv("SPOOL_IN_FLIGHT", "128")),
                    backend="llama" if local else "vllm",
                )
            )
            self.run, self.board = await asyncio.to_thread(completed, path)
        except Unavailable as e:
            self.run.update(stage="failed", error=str(e))
        except Exception:
            LOG.exception("Research run failed")
            self.run.update(
                stage="failed",
                error="The run stopped before all answers were verified. Check the model and server logs.",
            )

    async def history(self, request):
        def recent():
            entries = []
            files = sorted(
                self.directory.glob("*/metadata.json"), key=lambda p: -p.stat().st_mtime
            )
            for path in files:
                if not re.fullmatch("[0-9a-f]{32}", path.parent.name):
                    continue
                try:
                    meta = json.loads(path.read_text())
                    entries.append(
                        {
                            "id": path.parent.name,
                            "question": meta["question"],
                            "protocol": meta.get("protocol", "peer_to_peer"),
                            "completed": meta["completed"],
                        }
                    )
                except (ValueError, OSError, KeyError, TypeError):
                    continue
                if len(entries) == 30:
                    break
            return entries

        return web.json_response(await asyncio.to_thread(recent))

    async def require_complete(self, request):
        key = request.match_info["id"]
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise web.HTTPNotFound()
        if self.board and key == self.run["id"]:
            return self.run, self.board
        if not self.archive or self.archive[0]["id"] != key:
            try:
                self.archive = await asyncio.to_thread(completed, self.directory / key)
            except (KeyError, OSError, TypeError, ValueError):
                raise web.HTTPNotFound() from None
        return self.archive

    async def previous(self, request):
        run, _ = await self.require_complete(request)
        return web.json_response(run)

    async def search(self, request):
        _, board = await self.require_complete(request)
        query = request.query
        return web.json_response(
            board.search(
                query.get("q", ""), query.get("type", ""), int(query.get("offset", "0"))
            )
        )

    async def summary(self, request):
        json_only(request)
        run, board = await self.require_complete(request)
        if not self.model or run["protocol"] != "peer_to_peer":
            raise web.HTTPNotFound()
        async with self.summary_lock:
            if not run.get("summary"):
                try:
                    async with httpx.AsyncClient(timeout=45, trust_env=False) as client:
                        run["summary"] = await render(
                            client,
                            os.environ["OPENROUTER_API_KEY"],
                            self.model,
                            run["contract"],
                            board,
                        )
                except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
                    raise Unavailable(
                        "Summary unavailable. The verified distribution is still available."
                    ) from None
        return web.json_response({"summary": run["summary"]})

    def attach(self, app):
        app.cleanup_ctx.append(self.load)
        app.add_routes(
            [
                web.get("/", page),
                web.get("/research", page),
                web.get("/api/research/history", self.history),
                web.get("/api/research/{id}", self.previous),
                web.get("/api/research", self.status),
                web.post("/api/research", self.start),
                web.get("/api/research/{id}/posts", self.search),
                web.post("/api/research/{id}/summary", self.summary),
            ]
        )
