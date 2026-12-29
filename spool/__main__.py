"""Owner-only demo host. No proxy endpoints for arbitrary URLs, model calls or orders."""

import argparse
import asyncio
import json
import os
from contextlib import suppress
from pathlib import Path

import httpx
import yaml
from aiohttp import web

from .chat import ResearchChat
from .data import MarketData, Unavailable
from .forecast import execute, new_run
from .harness import ROOT


@web.middleware
async def errors(request, handler):
    try:
        response = await handler(request)
    except Unavailable as e:
        response = web.json_response({"error": str(e)}, status=503)
    except (ValueError, KeyError, TypeError):
        response = web.json_response(
            {"error": "Invalid request or provider data."}, status=400
        )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'"
    )
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


class Demo:
    def __init__(self):
        self.directory = Path(os.environ.get("SPOOL_RUNS", ROOT / "runs"))
        self.settings = yaml.safe_load((ROOT / "swarm.yaml").read_text())
        if not 3 <= len(self.settings["agents"]) <= 12:
            raise ValueError("This demo's exchange requires 3 to 12 agents")
        self.model = os.getenv("SPOOL_MODEL", "Qwen/Qwen3.5-2B")
        self.base_url = os.getenv("VLLM_BASE_URL")
        self.model_process = None
        self.current = None
        self.job = None
        self.starting = asyncio.Lock()
        self.contracts = {}
        self.runs = {}

    async def resources(self, app):
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in sorted(
            self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime
        )[-50:]:
            try:
                run = json.loads(path.read_text())
                self.runs[run["id"]] = run
            except (KeyError, ValueError):
                continue
        async with httpx.AsyncClient(
            timeout=20, headers={"User-Agent": "Spool-forecast/0.1"}
        ) as http:
            self.data = MarketData(http)
            if not self.base_url:
                binary = ROOT / ".local/llama/llama-server"
                weights = ROOT / ".local/qwen.gguf"
                if not binary.exists() or not weights.exists():
                    raise RuntimeError(
                        "Set VLLM_BASE_URL or run python scripts/local_model.py first."
                    )
                self.base_url = "http://127.0.0.1:18775/v1"
                self.model_process = await asyncio.create_subprocess_exec(
                    binary,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "18775",
                    "--no-ui",
                    "--parallel",
                    "3",
                    "--ctx-size",
                    "12288",
                    "--threads",
                    "3",
                    "--threads-batch",
                    "3",
                    "--poll",
                    "0",
                    "--reasoning",
                    "off",
                    "--alias",
                    self.model,
                    "-m",
                    weights,
                )
            try:
                yield
            finally:
                if self.job and not self.job.done():
                    self.job.cancel()
                    with suppress(asyncio.CancelledError):
                        await self.job
                if self.model_process and self.model_process.returncode is None:
                    self.model_process.terminate()
                    await self.model_process.wait()

    async def check_ready(self):
        if self.model_process is None:
            return
        async with httpx.AsyncClient(trust_env=False, timeout=2) as local:
            for _ in range(30):
                if self.model_process.returncode is not None:
                    raise Unavailable(
                        "The local model process stopped. Check the server log."
                    )
                with suppress(httpx.HTTPError):
                    if (await local.get("http://127.0.0.1:18775/health")).is_success:
                        return
                await asyncio.sleep(0.5)
        raise Unavailable("Local model is warming up. Please retry.")

    async def catalog(self, request):
        markets = await self.data.markets()
        self.contracts.update({m["id"]: m for m in markets})
        return web.json_response(
            [
                {k: v for k, v in m.items() if k not in ("token", "rules")}
                for m in markets
            ]
        )

    async def lookup(self, market_id):
        if not isinstance(market_id, str) or not market_id.isdecimal():
            raise web.HTTPBadRequest()
        if market_id not in self.contracts:
            previous = next(
                (
                    r["market"]
                    for r in reversed(self.runs.values())
                    if r["market"]["id"] == market_id
                ),
                None,
            )
            if previous:
                self.contracts[market_id] = previous
            else:
                await self.catalog(None)
        if market_id not in self.contracts:
            raise Unavailable("This contract is outside the current demo selection.")
        return self.contracts[market_id]

    async def market(self, request):
        m = await self.lookup(request.match_info["market"])
        what = request.match_info["what"]
        if what == "history":
            return web.json_response(
                await self.data.history(m, int(request.query.get("hours", 24)))
            )
        if what == "quote":
            return web.json_response(await self.data.quote(m))
        return web.json_response(m)

    async def start(self, request):
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        body = await request.json()
        async with self.starting:
            if self.job and not self.job.done():
                return web.json_response(
                    {"error": "A swarm is running. Open Run history to follow it."},
                    status=409,
                )
            market = await self.lookup(body["market_id"])
            await self.check_ready()
            market = await self.data.verify(market)
            await self.data.quote(
                market
            )  # refuse an unpriced contract before spending inference
            self.current = new_run(market, self.settings, self.model)
            self.runs[self.current["id"]] = self.current
            if len(self.runs) > 50:
                self.runs.pop(next(iter(self.runs)))
            self.job = asyncio.create_task(
                execute(
                    self.current,
                    self.settings,
                    self.data,
                    self.directory,
                    self.base_url,
                    slots=3 if self.model_process else None,
                )
            )
        return web.json_response(self.current, status=202)

    async def overview(self, request):
        runs = sorted(self.runs.values(), key=lambda r: -r["started"])
        latest = next((r for r in runs if r["phase"] != "failed"), None)
        return web.json_response(
            {
                "run": latest,
                "model": self.model,
                "runtime": "llama.cpp" if self.model_process else "vLLM",
                "agents": [
                    {"id": a["id"], "name": a["name"]} for a in self.settings["agents"]
                ],
            }
        )

    async def history(self, request):
        runs = sorted(self.runs.values(), key=lambda r: -r["started"])
        return web.json_response(
            [
                {
                    "id": r["id"],
                    "question": r["market"]["question"],
                    "started": r["started"],
                    "consensus": r["consensus"],
                    "quote": r["quote"],
                    "ticker": r["market"]["ticker"],
                    "phase": r["phase"],
                }
                for r in runs
            ]
        )

    async def details(self, request):
        item = self.runs.get(request.match_info["id"])
        if not item:
            raise web.HTTPNotFound()
        return web.json_response(item)

    def app(self):
        app = web.Application(middlewares=[errors], client_max_size=4096)
        app.cleanup_ctx.append(self.resources)
        ResearchChat(self).attach(app)
        app.add_routes(
            [
                web.get("/api/overview", self.overview),
                web.get("/api/markets", self.catalog),
                web.get(
                    "/api/markets/{market}/{what:quote|history|details}", self.market
                ),
                web.post("/api/runs", self.start),
                web.get("/api/runs", self.history),
                web.get("/api/runs/{id}", self.details),
                web.get("/", index),
                web.static("/assets", ROOT / "web"),
            ]
        )
        return app


async def index(request):
    return web.FileResponse(ROOT / "web/index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spool stock-forecast demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=3000, type=int)
    args = parser.parse_args()
    web.run_app(Demo().app(), host=args.host, port=args.port)
