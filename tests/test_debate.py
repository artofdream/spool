"""Exercise the real Rust transport with two independent, local model endpoints."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from spool.__main__ import Demo
from spool.chat import completed
from spool.data import Replay
from spool.debate import DebateProtocol, Pairs
from spool.harness import ROOT, Spool
from spool.protocols import Run
from spool.research import MARKET, PATTERNS, valid_local


async def capture(path, market=None):
    path.write_bytes(MARKET.read_bytes())
    return Replay(path)


class DebateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = yaml.safe_load((ROOT / "swarm.yaml").read_text())
        self.settings = self.config["chat"]["debate"]
        self.roles = self.settings["roles"]

    def test_validate_before_starting(self):
        for key, values in {
            "agents": (0, 1, 3, 10002, 4.0, False),
            "rounds": (0, 4, True, "1"),
            "roles": ({"pro": self.roles["pro"]}, {"positive": {}, "negative": {}}),
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    DebateProtocol(**{**self.settings, key: value})
        self.roles["pro"].update(direct_messages=False)
        self.roles["con"].update(read_boards=False)
        with self.assertRaisesRegex(ValueError, "No delivery path"):
            DebateProtocol(**self.settings)

    def test_challenge_format_matches_on_both_backends(self):
        for text, expected in [
            ("How does a 51% midpoint support that conclusion?", True),
            ("Why does the 49.5 cent bid matter?", True),
            ("The book is thin.", False),
            ("Will the company beat its revenue target?", False),
            ("The midpoint shows that the outcome (?", False),
            ("What does the quote imply", False),
        ]:
            with self.subTest(text=text):
                row = {"text": text}
                raw = json.dumps(row, separators=(",", ":"))
                self.assertEqual(valid_local("challenge", row), expected)
                if expected:
                    self.assertRegex(raw, PATTERNS["challenge"])
                else:
                    self.assertNotRegex(raw, PATTERNS["challenge"])

    async def test_chat_two_rounds_routes_and_replays(self):
        self.config["chat"].update(
            default_protocol="debate", allow_protocol_switch=False
        )
        self.settings.update(agents=4, rounds=2)
        env = {
            "SPOOL_RUNS": str(self.directory),
            "VLLM_BASE_URL": "http://127.0.0.1:1/v1",
            "SPOOL_BACKEND": "vllm",
        }
        prompts = {"pro": [], "con": []}

        def endpoint(side):
            async def reply(request):
                body = await request.json()
                system, task = [m["content"] for m in body["messages"]]
                prompts[side].append((body["model"], system, task))
                if '"p"' in body["structured_outputs"]["regex"]:
                    result = {
                        "p": 60 if side == "pro" else 30,
                        "text": "Spread limits confidence.",
                    }
                elif "Challenge one specific" in system:
                    result = {
                        "text": "How does the spread affect the " + side + " case?"
                    }
                elif "Answer the latest" in system:
                    result = {"text": side + " concedes the spread."}
                else:
                    result = {"text": side + " opening evidence."}
                content = json.dumps(result, separators=(",", ":"))
                return web.json_response(
                    {"choices": [{"message": {"content": content}}]}
                )

            app = web.Application()
            app.router.add_post("/v1/chat/completions", reply)
            return TestServer(app)

        for side in prompts:
            self.roles[side]["model"] = side + "-model"
            server = await self.enterAsyncContext(endpoint(side))
            env["SPOOL_" + side.upper() + "_URL"] = str(server.make_url("/v1"))
        self.enterContext(patch.dict(os.environ, env))
        self.enterContext(patch("spool.chat.capture", capture))
        path = self.directory / "alternate.yaml"
        path.write_text(yaml.safe_dump(self.config))
        demo = Demo(path)
        async with TestClient(TestServer(demo.app())) as client:
            demo.data.from_link = AsyncMock(return_value=Replay(MARKET).market)
            status = await (await client.get("/api/research")).json()
            self.assertEqual(status["default_protocol"], "debate")
            self.assertEqual(status["protocols"]["debate"]["rounds"], 2)
            self.assertTrue(status["protocols"]["hierarchical"]["disabled"])
            self.assertNotIn(self.roles["con"]["system_prompt"], str(status))
            body = {
                "question": "Is the price reliable?",
                "link": Replay(MARKET).market["url"],
            }
            rejected = await client.post("/api/research", json=dict(body, agents=3))
            self.assertEqual(rejected.status, 400)
            demo.data.from_link.assert_not_called()
            accepted = await client.post("/api/research", json=body)
            self.assertEqual(accepted.status, 202)
            await demo.job
            run = (await (await client.get("/api/research")).json())["run"]
            self.assertEqual(run["stage"], "complete")
            self.assertEqual(run["stats"]["mean"], 45)
            self.assertEqual(run["team_stats"]["pro"]["mean"], 60)
            self.assertEqual(run["team_stats"]["con"]["mean"], 30)
            self.assertEqual(run["traffic"], {"board": 25, "direct": 20})
            self.assertEqual(run["tools"]["get_order_book"], 4)
            self.assertEqual(
                run["stats"]["types"],
                {"argument": 4, "challenge": 8, "rebuttal": 8, "final_answer": 4},
            )
            url = "/api/research/" + run["id"]
            posts = await (
                await client.get(url + "/posts?type=challenge&q=debate-0001")
            ).json()
            self.assertEqual(posts["total"], 4)
            self.assertTrue(all(m["board"] == "debate-0001" for m in posts["posts"]))
            for side, other in [("pro", "con"), ("con", "pro")]:
                calls = prompts[side]
                self.assertEqual(len(calls), 12)
                for model, system, task in calls:
                    self.assertEqual(model, side + "-model")
                    self.assertIn(body["question"], task)
                    if "independently forecast" in system:
                        self.assertNotIn(self.roles[side]["system_prompt"], system)
                        self.assertIn("Round 2 · " + other + " concedes", task)
                    else:
                        self.assertIn(self.roles[side]["system_prompt"], system)
                    if "Challenge one specific" in system:
                        self.assertIn(other + " opening evidence", task)
                    if "Answer the latest" in system:
                        self.assertIn("affect the " + other + " case?", task)

        # Recorded answers are independent of the active YAML and model endpoints.
        for side in prompts:
            del os.environ["SPOOL_" + side.upper() + "_URL"]
        async with TestClient(TestServer(Demo().app())) as client:
            previous = await (await client.get(url)).json()
            self.assertEqual(previous["team_stats"], run["team_stats"])
            self.assertEqual(previous["rounds"], 2)

        directory = self.directory / "research" / run["id"]
        log = directory / "messages.jsonl"
        events = [json.loads(s) for s in log.read_text().splitlines()]
        dm = next(
            i
            for i, v in enumerate(events)
            if v["message_type"] == "challenge" and not v["board"]
        )
        for bad in [
            [],
            [dict(events[dm], message="Different evidence")],
            [dict(events[dm], recipient_ids=["user"])],
            [events[dm], events[dm]],
        ]:
            altered = events[:dm] + bad + events[dm + 1 :]
            log.write_text("".join(json.dumps(m) + "\n" for m in altered))
            with self.assertRaises(ValueError):
                completed(directory)

    async def test_private_and_board_modes(self):
        async def respond(bus, key, model, common, task, kind, seed):
            if kind == "challenge":
                return {"text": "Which quote supports your claim?"}
            if kind == "answer":
                return {"text": key + " private evidence."}
            return {"text": key + " final estimate.", "p": 50}

        for direct, pro, con in [
            (True, False, False),
            (False, True, True),
            (True, False, True),
        ]:
            with (
                self.subTest(direct=direct, pro=pro, con=con),
                patch("spool.debate.generate", respond),
            ):
                for side, boards in (("pro", pro), ("con", con)):
                    self.roles[side].update(
                        direct_messages=direct, read_boards=boards, post_boards=boards
                    )
                self.settings.update(rounds=3)
                protocol = DebateProtocol(**self.settings)
                path = self.directory / f"{pro}-{con}"
                path.mkdir()
                data = await capture(path / "snapshot.json")
                await protocol.run(
                    Run(
                        data,
                        path,
                        "What is the probability?",
                        "",
                        2,
                        "http://127.0.0.1:1/v1",
                        2,
                        "vllm",
                        lambda *_: None,
                    )
                )
                run, board = completed(path)
                self.assertEqual(run["stats"]["count"], 2)
                self.assertEqual(
                    board.search(message_type="final_answer")["total"],
                    int(pro) + int(con),
                )
                self.assertEqual(
                    board.search(message_type="challenge")["total"],
                    6 if pro and con else 0,
                )
                self.assertEqual(
                    run["traffic"].get("direct", 0),
                    14 * direct + 2 * (2 - int(pro) - int(con)),
                )
                if not pro:
                    self.assertEqual(board.search("pro-0000")["total"], 0)

    async def test_router_isolates_pairs(self):
        protocol = DebateProtocol(**self.settings)
        pairs = Pairs(4, 1, protocol.roles)
        policy = pairs.policy()
        async with Spool.start(
            self.directory / "log",
            list(policy["access"]),
            policy,
            "http://127.0.0.1:1/v1",
        ) as bus:
            for body in [{"recipient_ids": ["con-0001"]}, {"board": "debate-0001"}]:
                with self.assertRaisesRegex(ValueError, "denied"):
                    await bus.request(
                        "pro-0000",
                        "send_message",
                        body={**body, "message": "Out of bounds."},
                    )
            with self.assertRaisesRegex(ValueError, "denied"):
                await bus.request(
                    "pro-0000", "read_message_boards", board="debate-0001", after_id=0
                )
