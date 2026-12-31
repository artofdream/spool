import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from spool import research
from spool.__main__ import Demo
from spool.board import Board
from spool.chat import parse_input
from spool.data import MarketData, Replay
from spool.protocols import PeerToPeerProtocol
from spool.renderer import render
from spool.research import MARKET, ResearchHarness, valid_local
from tests.fakes import model


class ResearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_solo_controls_have_matching_seeds_and_stay_private(self):
        solo, review = {}, {}

        async def respond(request):
            body = await request.json()
            prompt = body["messages"][-1]["content"]
            if "Your initial estimate:" in prompt:
                seed = body["seed"]
                if "Peer estimates:" in prompt:
                    review[seed] = prompt
                else:
                    solo[seed] = prompt
                    result = json.dumps(
                        {"p": 12, "text": "Control only."}, separators=(",", ":")
                    )
                    return web.json_response(
                        {"choices": [{"message": {"content": result}}]}
                    )
            return await model(request)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            args = [
                "research",
                "--snapshot",
                str(MARKET),
                "--out",
                str(out),
                "--count",
                "16",
                "--slots",
                "4",
                "--seed",
                "23",
            ]
            async with TestServer(app) as server:
                with (
                    patch.object(sys, "argv", args),
                    patch.dict(os.environ, VLLM_BASE_URL=str(server.make_url("/v1"))),
                ):
                    await research.main()
            self.assertEqual(len(solo), 16)
            self.assertEqual(solo.keys(), review.keys())
            for seed, prompt in solo.items():
                self.assertNotIn("Private answer", prompt)
                self.assertIn("Private answer", review[seed])
                self.assertNotIn("Control only.", review[seed])
                self.assertEqual(prompt.splitlines()[0], review[seed].splitlines()[0])
            meta = json.loads((out / "metadata.json").read_text())
            self.assertTrue(meta["control"])
            self.assertEqual(meta["usage"]["calls"], 16 * 6)
            self.assertEqual(meta["stats"]["mean"], 51)
            self.assertNotIn("Control only.", (out / "messages.jsonl").read_text())
            agents = [
                json.loads(row)
                for row in (out / "agents.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(agents), 16)
            for agent in agents:
                self.assertEqual((agent["solo"]["p"], agent["final"]["p"]), (12, 51))

    async def test_question_to_board(self):
        data = Replay(MARKET)
        question = "Does NVIDIA clear this threshold?"
        notes = "Check the exact segment. Reference https://example.org/report"
        chosen = set()

        async def capture(path, market):
            self.assertEqual(market["id"], data.market["id"])
            path.write_bytes(MARKET.read_bytes())
            return data

        async def generate(bus, owner, model, common, task, kind, seed):
            self.assertIn(question, common)
            self.assertIn(notes, common)
            self.assertIn("list_friends", common)
            self.assertIn("message_type=final_answer", common)
            if kind == "research":
                self.assertIn("Friends:", task)
                chosen.add(owner)
                return {
                    "tool": ("get_order_book", "get_price_history", "get_market_price")[
                        int(owner[-1]) % 3
                    ]
                }
            if kind == "estimate":
                if "Private answer" in task:
                    self.assertIn("An exact tie resolves No.", task)
                    return {
                        "p": 40 if int(owner[-1]) % 2 else 70,
                        "text": "See settlement rules.",
                    }
                return {"p": 50, "text": "Shared midpoint."}
            if kind == "ask":
                self.assertIn("From another board", task)
                return {"pick": 1, "text": "What if the value is exactly 125B?"}
            self.assertEqual(kind, "answer")
            self.assertIn("exactly 125B?", task)
            return {"text": "An exact tie resolves No."}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "SPOOL_RUNS": tmp,
                    "VLLM_BASE_URL": "http://127.0.0.1:1/v1",
                    "OPENROUTER_API_KEY": "",
                },
            ),
            patch("spool.chat.capture", capture),
            patch("spool.research.generate", generate),
        ):
            demo = Demo()
            async with TestClient(TestServer(demo.app())) as client:
                demo.data.from_link = AsyncMock(return_value=data.market)
                body = {
                    "question": question,
                    "link": data.market["url"],
                    "notes": notes,
                    "agents": 16,
                }
                resp = await client.post("/api/research", json=body)
                self.assertEqual(resp.status, 202)
                await demo.job
                state = await (await client.get("/api/research")).json()
                run = state["run"]
                self.assertEqual(run["stage"], "complete")
                self.assertEqual(len(chosen), 16)
                self.assertEqual(run["tools"]["list_friends"], 16)
                self.assertEqual(run["tools"]["read_message_boards"], 32)
                self.assertEqual(run["stats"]["mean"], 55)
                self.assertEqual(run["stats"]["above"], 8)
                self.assertEqual(run["stats"]["below"], 8)
                self.assertEqual(run["stats"]["histogram"][70], 8)
                url = "/api/research/" + run["id"]
                results = await (
                    await client.get(url + "/posts?type=final_answer&q=agent-00004")
                ).json()
                self.assertEqual(results["total"], 1)
                self.assertEqual(results["posts"][0]["sender"], "agent-00004")
                pub = await (await client.get(url + "/posts")).json()
                self.assertEqual(pub["total"], 32)
                self.assertIsNone(state["renderer"])
                self.assertEqual(
                    (await client.post(url + "/summary", json={})).status, 404
                )
                path = Path(tmp, "research", run["id"], "messages.jsonl")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(len(rows), 81)
                self.assertEqual(rows[0]["message_type"], "research_request")
                self.assertIn(notes, rows[0]["message"])
                self.assertEqual(
                    sum(row["message_type"] == "reply" for row in rows), 16
                )
            async with TestClient(TestServer(Demo().app())) as client:
                state = await (await client.get("/api/research")).json()
                self.assertEqual(state["run"]["stats"], run["stats"])

    async def test_search_and_integrity(self):
        post = {
            "message_type": "final_answer",
            "board": "answers",
            "sender": "a",
            "recipient_ids": [],
            "message": json.dumps({"p": 52, "text": "Thin book"}),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "messages.jsonl")
            for invalid in [
                [],
                [post, post],
                [dict(post, board="research")],
                [dict(post, sender="x")],
                [dict(post, message='{"p":true,"text":"why"}')],
                [dict(post, message='{"p":101,"text":"why"}')],
            ]:
                path.write_text("".join(json.dumps(row) + "\n" for row in invalid))
                with self.assertRaises(ValueError):
                    Board(path, ["a"])
            path.write_text(
                json.dumps(post)
                + "\n"
                + json.dumps(
                    dict(
                        post,
                        message_type="reply",
                        board=None,
                        recipient_ids=["b"],
                        message="PRIVATE",
                    )
                )
            )
            board = Board(path, ["a"])
            self.assertEqual(board.search("private")["total"], 0)
            self.assertEqual(board.search("THIN")["total"], 1)
            with self.assertRaises(ValueError):
                board.search(offset=-1)
            calls = []

            def serve(request):
                payload = json.loads(request.content)
                self.assertNotIn("PRIVATE", request.content.decode())
                calls.append(payload)
                if len(calls) == 1:
                    answer = {
                        "tool_calls": [
                            {
                                "id": "s",
                                "function": {"name": "board_stats", "arguments": "{}"},
                            },
                            {
                                "id": "q",
                                "function": {
                                    "name": "search_board",
                                    "arguments": json.dumps(
                                        {
                                            "query": "book",
                                            "message_type": "final_answer",
                                        }
                                    ),
                                },
                            },
                        ]
                    }
                else:
                    self.assertIn("Thin book", payload["messages"][-1]["content"])
                    answer = {"content": "One estimate."}
                return httpx.Response(200, json={"choices": [{"message": answer}]})

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(serve)
            ) as client:
                self.assertEqual(
                    await render(client, "test", "model", "Market?", board),
                    "One estimate.",
                )
            self.assertEqual(len(calls), 2)

    async def test_boundaries(self):
        tool = ResearchHarness("a", None, {}, None, friends=["b"])
        self.assertEqual(await tool.call("list_friends"), ["b"])
        with self.assertRaises(ValueError):
            await tool.call("send_message", recipient_ids=["x"], message="unavailable")
        for n in [0, 8, 17, 109001, True, 16.0]:
            with self.assertRaises(ValueError):
                parse_input({"agents": n, "question": "q"})
        self.assertTrue(valid_local("ask", {"pick": 1, "text": "why?"}))
        self.assertFalse(valid_local("ask", {"pick": 1, "text": "statement."}))
        self.assertFalse(valid_local("ask", {"pick": True, "text": "why?"}))
        self.assertFalse(valid_local("estimate", {"p": 101, "text": "why?"}))
        for link in [
            "https://polymarket.com@invalid.example/event/a",
            "file:///tmp/abc",
            "https://polymarket.com/event/../a",
            "https://example.org",
        ]:
            with self.assertRaises(ValueError):
                await MarketData(None).from_link(link)

    def test_peer_size_has_no_default_ceiling(self):
        peers = PeerToPeerProtocol()
        self.assertIsNone(peers.settings()["max"])
        for count in (16, 10_000, 10_008, 109_000, 200_000):
            with self.subTest(count=count):
                self.assertEqual(
                    parse_input({"question": "Q", "agents": count}, peers)[3], count
                )

    def test_peer_limit_is_an_optional_host_setting(self):
        peers = PeerToPeerProtocol(agents=16, max_agents=24)
        self.assertEqual(peers.settings()["max"], 24)
        self.assertEqual(peers.participants(24)["agents"], 24)
        with self.assertRaises(ValueError):
            parse_input({"question": "Q", "agents": 32, "max_agents": 40}, peers)
        with self.assertRaises(ValueError):
            PeerToPeerProtocol(agents=32, max_agents=24)
        for limit in (0, 8, 17, True, 16.0, "32"):
            with self.assertRaises(ValueError):
                PeerToPeerProtocol(max_agents=limit)
