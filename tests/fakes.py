"""Scripted model endpoint shared by the task, UI and transport tests."""

import json

from aiohttp import web

from examples.scripted import reply
from spool.research import PATTERNS


async def model(request):
    payload = await request.json()
    if "json" in payload["structured_outputs"]:
        return await reply(request)
    pattern = payload["structured_outputs"]["regex"]
    kind = next(name for name, p in PATTERNS.items() if p == pattern)
    replies = {
        "assessment": {
            "p": 51,
            "text": "Weak signal.",
            "uncertainty": 80,
            "question": "Is liquidity adequate?",
        },
        "research": {"tool": "get_market_price"},
        "ask": {"pick": 1, "text": "What about the spread?"},
        "answer": {"text": "YES bid 49 and ask 53 cents."},
        "challenge": {"text": "How does the spread change that estimate?"},
        "estimate": {"p": 51, "text": "The midpoint is 51 percent."},
    }
    content = json.dumps(replies[kind], separators=(",", ":"))
    return web.json_response({"choices": [{"message": {"content": content}}]})


def model_app():
    app = web.Application()
    app.router.add_post("/v1/chat/completions", model)
    return app
