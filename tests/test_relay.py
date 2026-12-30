"""Exercise the tutorial through the real chat API and Rust router, offline."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from examples.relay import CONFIG
from spool.__main__ import Demo
from spool.data import Replay
from spool.harness import Harness, Spool
from spool.relay import RelayNetwork, RelayProtocol
from spool.research import MARKET, PATTERNS
from spool.runner import completed


async def snapshot(path, market):
    path.write_bytes(MARKET.read_bytes())
    return Replay(path)


class RelayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = yaml.safe_load(CONFIG.read_text())
        self.relay = self.config["chat"]["relay"]
        self.roles = self.relay["roles"]

    def test_validate_topology_before_running(self):
        for size in (0, 3, 102, True, 4.0):
            with self.subTest(size=size), self.assertRaises(ValueError):
                RelayProtocol(**{**self.relay, "agents": size})
        self.roles["reviewer"]["direct_messages"] = False
        with self.assertRaisesRegex(ValueError, "No delivery path"):
            RelayProtocol(**self.relay)

    async def test_scout_cannot_vote_or_contact_another_pair(self):
        protocol = RelayProtocol(**self.relay)
        policy = RelayNetwork(4, protocol.roles).policy()
        async with Spool.start(
            self.root / "messages.jsonl",
            list(policy["access"]),
            policy,
            "http://127.0.0.1:1/v1",
        ) as bus:
            scout = Harness("scout-0", bus)
            with self.assertRaisesRegex(ValueError, "board posting denied"):
                await scout.send_message(
                    "Vote", board="answers", message_type="final_answer"
                )
            with self.assertRaisesRegex(ValueError, "direct message denied"):
                await scout.send_message("Report", recipient_ids=["reviewer-1"])
            await scout.send_message("Report", recipient_ids=["reviewer-0"])
            self.assertEqual(await Harness("reviewer-1", bus).read_inbox(), [])

    async def run_chat(self):
        reviewers = []

        async def model(request):
            body = await request.json()
            system, task = [m["content"] for m in body["messages"]]
            kind = body["structured_outputs"]["regex"]
            if kind == PATTERNS["answer"]:
                self.assertEqual(system, self.roles["scout"]["system_prompt"])
                result = {
                    "text": "First report"
                    if "precise metric" in task
                    else "Second report"
                }
            else:
                self.assertEqual(kind, PATTERNS["estimate"])
                self.assertEqual(system, self.roles["reviewer"]["system_prompt"])
                reviewers.append(task)
                result = {
                    "p": 55 if "First report" in task else 45,
                    "text": "Checked the quote.",
                }
            message = {"content": json.dumps(result, separators=(",", ":"))}
            return web.json_response({"choices": [{"message": message}]})

        provider = web.Application()
        provider.router.add_post("/v1/chat/completions", model)
        server = await self.enterAsyncContext(TestServer(provider))
        endpoint = str(server.make_url("/v1"))
        env = {
            "VLLM_BASE_URL": endpoint,
            "SPOOL_SCOUT_URL": endpoint,
            "SPOOL_REVIEWER_URL": endpoint,
            "SPOOL_BACKEND": "vllm",
            "SPOOL_RUNS": str(self.root),
        }
        self.enterContext(patch.dict(os.environ, env))
        self.enterContext(patch("spool.chat.capture", snapshot))
        config = self.root / "relay.yaml"
        config.write_text(yaml.safe_dump(self.config))
        demo = Demo(config)
        client = await self.enterAsyncContext(TestClient(TestServer(demo.app())))
        demo.data.from_link = AsyncMock(return_value=Replay(MARKET).market)
        api = "/api/research"
        status = await (await client.get(api)).json()
        self.assertEqual(status["default_protocol"], "relay")
        self.assertEqual(status["protocols"]["relay"]["label"], "Relay")
        self.assertNotIn("system_prompt", json.dumps(status))
        response = await client.post(api, json=status["default"])
        self.assertEqual(response.status, 202)
        key = (await response.json())["id"]
        await demo.job
        run = (await (await client.get(api)).json())["run"]
        self.assertEqual(run["stage"], "complete")
        self.assertEqual(run["id"], key)
        self.assertEqual(run["stats"]["count"], 2)
        self.assertEqual(run["stats"]["mean"], 50)
        self.assertCountEqual(
            [prompt.split("Scout report: ")[-1] for prompt in reviewers],
            ["First report", "Second report"],
        )
        path = self.root / "research" / key
        replay, board = completed(path)
        self.assertEqual(run["stats"], replay["stats"])
        self.assertEqual(board.answers, {"reviewer-0": 55, "reviewer-1": 45})
        posts = await (await client.get(f"{api}/{key}/posts")).json()
        return path, posts

    async def test_default_route_and_replay(self):
        path, posts = await self.run_chat()
        self.assertEqual(posts["total"], 2)
        self.assertTrue(all(p["board"] == "answers" for p in posts["posts"]))
        log = path / "messages.jsonl"
        entries = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(len(entries), 5)
        self.assertEqual(sum(row["board"] is None for row in entries), 2)
        log.write_text("".join(json.dumps(row) + "\n" for row in entries[:-1]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            completed(path)

    async def test_board_reports_and_private_votes(self):
        self.roles["scout"].update(post_boards=True, direct_messages=False)
        self.roles["reviewer"]["post_boards"] = False
        _, posts = await self.run_chat()
        self.assertEqual(posts["total"], 2)
        self.assertTrue(all(p["message_type"] == "research" for p in posts["posts"]))

    async def test_private_requests_reports_and_votes(self):
        for role in self.roles.values():
            role.update(read_boards=False, post_boards=False)
        _, posts = await self.run_chat()
        self.assertEqual(posts["total"], 0)
