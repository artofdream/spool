"""A loopback model fixture for the offline incident walkthrough. No inference."""

import json

from aiohttp import web
from aiohttp.test_utils import TestServer


async def reply(request):
    body = await request.json()
    schema = (
        body["response_format"]["json_schema"]["schema"]
        if "response_format" in body
        else body["structured_outputs"]["json"]
    )
    fields = schema["properties"]
    # Only the replies are scripted. The router, tools, protocols and grading run normally.
    row = {"text": "Database limit. The log reports exhausted connection slots."}
    if "enum" in fields["text"]:
        row["text"] = "database limit"
    if "uncertainty" in fields:
        row.update(uncertainty=80, question="Did the database run out of connections?")
    if "pick" in fields:
        row = {"pick": 1, "text": "What does the log say about connections?"}
    if "Ask one question" in body["messages"][-1]["content"]:
        row["text"] = "Which observation supports that explanation?"
    return web.json_response({"choices": [{"message": {"content": json.dumps(row)}}]})


def scripted_server():
    app = web.Application()
    app.router.add_post("/v1/chat/completions", reply)
    return TestServer(app)
