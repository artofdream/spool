"""End-to-end protocol tests use the real router and three separate model servers."""

import asyncio
import json
import os
import tempfile
import unittest
from contextlib import AsyncExitStack
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from spool.__main__ import Demo
from spool.chat import completed
from spool.data import Replay
from spool.harness import ROOT, Spool
from spool.hierarchical import HierarchicalProtocol
from spool.protocols import Run
from spool.research import MARKET
from spool.tree import Tree


def settings():
    return yaml.safe_load((ROOT / "swarm.yaml").read_text())["chat"]["hierarchical"]


async def capture(path, market):
    path.write_bytes(MARKET.read_bytes())
    return Replay(path)


class HierarchyTests(unittest.IsolatedAsyncioTestCase):
    def test_invalid_settings_fail_before_inference(self):
        config = settings()
        for n in (0, 1, 201, 1.5, True):
            with self.assertRaises(ValueError):
                HierarchicalProtocol(**config).participants(n)
        for flag in ("false", None, 1):
            config["roles"]["worker"]["direct_messages"] = flag
            with self.assertRaises(ValueError):
                HierarchicalProtocol(**config)
        config["roles"]["worker"].update(direct_messages=False, read_boards=False)
        with self.assertRaisesRegex(ValueError, "No delivery path"):
            HierarchicalProtocol(**config)

    async def test_permissions_enforced_at_rust_boundary(self):
        config = settings()
        config["roles"]["orchestrator"].update(read_boards=False, post_boards=False)
        protocol = HierarchicalProtocol(**config)
        policy = Tree(protocol.roles, 2, 4).policy()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            async with Spool.start(
                path, list(policy["access"]), policy, "http://127.0.0.1:1/v1"
            ) as bus:
                for sender, to in [
                    ("worker-00000", "manager-001"),
                    ("orchestrator", "worker-00000"),
                    ("manager-000", "worker-00001"),
                    ("worker-00000", "user"),
                ]:
                    with self.assertRaisesRegex(ValueError, "denied"):
                        await bus.request(
                            sender,
                            "send_message",
                            body={"recipient_ids": [to], "message": "no"},
                        )
                for who in ("orchestrator", "worker-00001"):
                    with self.assertRaisesRegex(ValueError, "denied"):
                        await bus.request(
                            who, "read_message_boards", board="team-000", after_id=0
                        )
                    with self.assertRaisesRegex(ValueError, "denied"):
                        await bus.request(
                            who,
                            "send_message",
                            body={"board": "team-000", "message": "no"},
                        )
                with self.assertRaisesRegex(ValueError, "model unavailable"):
                    await bus.request(
                        "worker-00000",
                        "chat",
                        body={"model": protocol.models["orchestrator"]},
                    )
            self.assertEqual(path.read_text(), "")

    async def test_team_board_inspection_is_explicit(self):
        seen = []

        async def respond(bus, key, model, common, task, kind, seed):
            if kind == "answer":
                return {"text": "Check the price."}
            if key == "orchestrator":
                seen.append(task)
            return {"p": 51, "text": key + " report"}

        for inspect in (False, True):
            config = settings()
            config["inspect_worker_boards"] = inspect
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch("spool.hierarchical.generate", respond),
            ):
                path = Path(tmp)
                data = await capture(path / "snapshot.json", None)
                await HierarchicalProtocol(**config).run(
                    Run(
                        data,
                        path,
                        "Question?",
                        "",
                        4,
                        "http://127.0.0.1:1/v1",
                        2,
                        "vllm",
                        lambda *_: None,
                    )
                )
                self.assertEqual("worker-00000 report" in seen[-1], inspect)
                self.assertIn("manager-000 report", seen[-1])
        config["roles"]["worker"]["post_boards"] = False
        policy = Tree(
            HierarchicalProtocol(**config).roles, 2, 4, inspect_worker_boards=True
        ).policy()
        self.assertNotIn("team-000", policy["access"]["orchestrator"]["read"])
        self.assertEqual(policy["access"]["worker-00000"]["post"], [])
        self.assertEqual(policy["access"]["worker-00000"]["direct"], ["manager-000"])

    async def test_channels_and_large_inbox(self):
        async def respond(bus, key, model, common, task, kind, seed):
            if kind == "answer":
                return {"text": "Check the quotes."}
            return {
                "p": 65 if key == "orchestrator" else 51,
                "text": "Market midpoint.",
            }

        for direct, boards in [(True, False), (False, True), (True, True)]:
            with (
                self.subTest(direct=direct, boards=boards),
                tempfile.TemporaryDirectory() as tmp,
                patch("spool.hierarchical.generate", respond),
            ):
                config = settings()
                for role in config["roles"].values():
                    role.update(
                        direct_messages=direct, read_boards=boards, post_boards=boards
                    )
                path = Path(tmp)
                data = await capture(path / "snapshot.json", None)
                # One of these teams needs twelve reports, above the old limit of eight.
                await HierarchicalProtocol(**config).run(
                    Run(
                        data,
                        path,
                        "Question?",
                        "",
                        23,
                        "http://127.0.0.1:1/v1",
                        4,
                        "vllm",
                        lambda *_: None,
                    )
                )
                run, board = completed(path)
                self.assertEqual(run["worker_stats"]["count"], 23)
                self.assertEqual(run["worker_stats"]["mean"], 51)
                self.assertEqual(run["decision"]["p"], 65)
                self.assertEqual(
                    run["traffic"].get("direct"), 1 + 50 * direct + int(not boards)
                )
                self.assertEqual(run["traffic"].get("board", 0), 29 if boards else 0)
                self.assertEqual(board.search()["total"], 26 if boards else 0)
                self.assertEqual(board.search("Question?")["total"], 0)
                lines = (path / "messages.jsonl").read_text().splitlines()
                with (path / "messages.jsonl").open("w") as log:
                    for line in lines:
                        if json.loads(line)["sender"] != "worker-00001":
                            print(line, file=log)
                with self.assertRaises(ValueError):
                    completed(path)

    async def test_chat_routes_and_reloads(self):
        config = settings()
        seen = {key: [] for key in config["roles"]}

        def endpoint(role):
            async def reply(request):
                body = await request.json()
                seen[role].append(body)
                answer = {"text": role + " response"}
                if '"p"' in body["structured_outputs"]["regex"]:
                    answer["p"] = {"worker": 40, "manager": 50, "orchestrator": 60}[
                        role
                    ]
                return web.json_response(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        answer, sort_keys=True, separators=(",", ":")
                                    )
                                }
                            }
                        ]
                    }
                )

            app = web.Application()
            app.router.add_post("/v1/chat/completions", reply)
            return TestServer(app)

        async with AsyncExitStack() as stack:
            tmp = stack.enter_context(tempfile.TemporaryDirectory())
            env = {
                "SPOOL_RUNS": tmp,
                "VLLM_BASE_URL": "http://127.0.0.1:1/v1",
                "SPOOL_BACKEND": "vllm",
            }
            for role in seen:
                server = await stack.enter_async_context(endpoint(role))
                env[f"SPOOL_{role.upper()}_URL"] = str(server.make_url("/v1"))
            stack.enter_context(patch.dict(os.environ, env))
            stack.enter_context(patch("spool.chat.capture", capture))
            demo = Demo()
            client = await stack.enter_async_context(TestClient(TestServer(demo.app())))
            for route in ("/", "/research"):
                self.assertIn('id="ask"', await (await client.get(route)).text())
            self.assertIn('id="chart"', await (await client.get("/dashboard")).text())
            demo.data.from_link = AsyncMock(return_value=Replay(MARKET).market)
            body = {
                "protocol": "hierarchical",
                "agents": 8,
                "question": "Private question?",
                "link": Replay(MARKET).market["url"],
                "notes": "private note",
            }
            for proto in ("bogus", "committee"):
                self.assertEqual(
                    (
                        await client.post(
                            "/api/research", json={**body, "protocol": proto}
                        )
                    ).status,
                    400,
                )
            resp = await client.post("/api/research", json=body)
            self.assertEqual(resp.status, 202)
            await asyncio.wait_for(demo.job, 20)
            run = (await (await client.get("/api/research")).json())["run"]
            self.assertEqual(run["stage"], "complete")
            self.assertEqual(run["decision"]["p"], 60)
            self.assertEqual(run["agents"], 11)
            self.assertEqual(run["worker_stats"]["mean"], 40)
            log = Path(tmp, "research", run["id"], "messages.jsonl")
            events = [json.loads(x) for x in log.read_text().splitlines()]
            self.assertIsNone(events[0]["board"])
            self.assertEqual(events[0]["recipient_ids"], ["orchestrator"])
            self.assertEqual(
                [m["sender"] for m in events if m["message_type"] == "final_answer"],
                ["orchestrator"],
            )
            self.assertEqual(
                {role: len(v) for role, v in seen.items()},
                {"worker": 8, "manager": 4, "orchestrator": 2},
            )
            for role, calls in seen.items():
                for call in calls:
                    spec = config["roles"][role]
                    self.assertEqual(call["model"], spec["model"])
                    self.assertIn(spec["system_prompt"], call["messages"][0]["content"])
                    self.assertEqual(
                        "private note" in str(call), role == "orchestrator"
                    )
            self.assertIn("manager response", str(seen["orchestrator"][-1]))
            self.assertIn("worker response", str(seen["manager"][-1]))
            again = await stack.enter_async_context(
                TestClient(TestServer(Demo().app()))
            )
            url = "/api/research/" + run["id"]
            self.assertEqual(
                (await (await again.get(url)).json())["decision"], run["decision"]
            )
            self.assertEqual(
                (await (await again.get(url + "/posts?q=private")).json())["total"], 0
            )
            self.assertEqual(
                (await (await again.get("/api/research/history")).json())[0]["id"],
                run["id"],
            )
