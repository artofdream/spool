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

from .board import Board
from .data import Replay, Unavailable
from .harness import ROOT
from .renderer import render
from .research import MARKET, SIZE, capture, discuss

LOG = logging.getLogger(__name__)


def parse_input(payload):
    if not isinstance(payload, dict):
        raise TypeError("Enter a question and a Polymarket link.")
    count = payload.get("agents", 16)
    if type(count) is not int or not 2 * SIZE <= count <= 10000 or count % SIZE:
        raise ValueError("Use a multiple of eight between 16 and 10,000 agents.")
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
    ids = [f"agent-{i:05d}" for i in range(meta["agents"])]
    board = Board(path / "messages.jsonl", ids)
    if board.stats != meta["stats"]:
        raise ValueError("Answers do not match the saved run")
    return {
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
        self.run = None
        self.board = None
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
                question, link, notes, count = parse_input(await request.json())
                market = await demo.data.from_link(link)
            except (ValueError, TypeError) as exc:
                return web.json_response({"error": str(exc)}, status=400)
            await demo.check_ready()
            key = secrets.token_hex(16)
            path = self.directory / key
            path.mkdir(mode=0o700)
            self.board = None
            self.run = {
                "id": key,
                "stage": "snapshot",
                "agents": count,
                "question": question,
                "notes": notes,
                "link": market["url"],
                "contract": market["question"],
                "model": demo.model,
                "done": 0,
            }
            demo.job = asyncio.create_task(self.run_swarm(path, market))
            return web.json_response(self.run, status=202)

    async def run_swarm(self, path, market):
        def progress(stage, done, count):
            self.run.update(stage=stage, done=done)

        try:
            data = await capture(path / "snapshot.json", market)
            self.run.update(midpoint=data.snapshot["yes"], as_of=data.snapshot["as_of"])
            local = (
                self.demo.model_process is not None
                or os.getenv("SPOOL_BACKEND") == "llama"
            )
            await discuss(
                data,
                path,
                self.demo.base_url,
                count=self.run["agents"],
                seed=102729,
                model=self.demo.model,
                question=self.run["question"],
                notes=self.run["notes"],
                slots=3 if local else int(os.getenv("SPOOL_IN_FLIGHT", "128")),
                progress=progress,
                control_run=False,
                backend="llama" if local else "vllm",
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

    def require_complete(self, request):
        if not self.board or request.match_info["id"] != self.run["id"]:
            raise web.HTTPNotFound()

    async def search(self, request):
        self.require_complete(request)
        query = request.query
        return web.json_response(
            self.board.search(
                query.get("q", ""), query.get("type", ""), int(query.get("offset", "0"))
            )
        )

    async def summary(self, request):
        json_only(request)
        self.require_complete(request)
        if not self.model:
            raise web.HTTPNotFound()
        run, board = self.run, self.board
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
                web.get("/research", page),
                web.get("/api/research", self.status),
                web.post("/api/research", self.start),
                web.get("/api/research/{id}/posts", self.search),
                web.post("/api/research/{id}/summary", self.summary),
            ]
        )
