"""Isolated demo server for HTTP and Chromium checks. Only external I/O is scripted."""

import json
import os
from contextlib import asynccontextmanager
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from spool.__main__ import Demo
from spool.data import Replay
from spool.research import MARKET
from tests.fakes import model


class RecordedMarket(Replay):
    async def markets(self):
        return [self.market]

    async def verify(self, market):
        if market["id"] != self.market["id"]:
            raise ValueError("Wrong contract")
        return self.market

    async def from_link(self, link):
        if link != self.market["url"]:
            raise ValueError("Unrecognized fixture link")
        return self.market

    async def capture(self, path, market):
        await self.verify(market)
        path.write_bytes(self.path.read_bytes())
        return Replay(path)


async def inference(request):
    payload = await request.json()
    if (
        payload.get("response_format", {}).get("json_schema", {}).get("name")
        != "forecast"
    ):
        return await model(request)
    review = "Peer evidence and opinions" in payload["messages"][-1]["content"]
    vote = {"probability": 54 if review else 49, "reason": "Recorded market evidence."}
    return web.json_response({"choices": [{"message": {"content": json.dumps(vote)}}]})


@asynccontextmanager
async def demo_site(directory, *, handler=inference, summary=False):
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    data = RecordedMarket(MARKET)
    async with TestServer(app) as server:
        env = {
            "VLLM_BASE_URL": str(server.make_url("/v1")),
            "SPOOL_RUNS": str(directory),
            "SPOOL_BACKEND": "vllm",
            "SPOOL_RENDER_MODEL": "fixture" if summary else "",
            "OPENROUTER_API_KEY": "fixture" if summary else "",
        }
        with patch.dict(os.environ, env), patch("spool.chat.capture", data.capture):
            for key in list(os.environ):
                if key.startswith("SPOOL_") and key.endswith("_URL"):
                    del os.environ[key]
            demo = Demo()
            async with TestServer(demo.app()) as site:
                demo.data = data
                yield demo, str(site.make_url("/"))
