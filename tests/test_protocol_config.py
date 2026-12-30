"""Run the chat from alternate YAML files, with a real Rust router and offline data."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml
from aiohttp.test_utils import TestClient, TestServer

from spool.__main__ import Demo
from spool.chat import completed
from spool.data import Replay
from spool.harness import ROOT, Spool
from spool.research import MARKET, peer_policy, setup
from spool.roles import PeerRole


async def capture(path, market):
    path.write_bytes(MARKET.read_bytes())
    return Replay(path)


class ProtocolConfigTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = yaml.safe_load((ROOT / "swarm.yaml").read_text())
        self.chat = self.config["chat"]
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "SPOOL_RUNS": str(self.directory),
                    "VLLM_BASE_URL": "http://127.0.0.1:1/v1",
                    "SPOOL_MODEL": "legacy-model",
                },
            )
        )
        self.enterContext(patch("spool.chat.capture", capture))
        self.body = {
            "question": "What are the odds?",
            "link": Replay(MARKET).market["url"],
        }

    def host(self):
        path = self.directory / "alternate.yaml"
        path.write_text(yaml.safe_dump(self.config))
        return Demo(path)

    def test_invalid_config_fails_at_startup(self):
        for key, value in [
            ("agents", 17),
            ("model", ""),
            ("system_prompt", " "),
            ("post_boards", 1),
            ("read_boards", "false"),
            ("direct_messages", None),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(self.chat["peer_to_peer"], {key: value}),
                self.assertRaises(ValueError),
            ):
                self.host().app()
        for change in [
            {"allow_protocol_switch": "false"},
            {"default_protocol": "unknown"},
            {"peer_to_peer": {"direct_messages": False, "read_boards": False}},
            {"peer_to_peer": {"direct_messages": False, "post_boards": False}},
        ]:
            with patch.dict(self.chat, change), self.assertRaises(ValueError):
                self.host().app()

    async def test_original_agent_count_only_yaml(self):
        self.config["chat"] = {
            "default_protocol": "peer_to_peer",
            "peer_to_peer": {"agents": 24},
            "hierarchical": self.chat["hierarchical"],
        }
        async with TestClient(TestServer(self.host().app())) as client:
            options = (await (await client.get("/api/research")).json())["protocols"]
            self.assertEqual(options["peer_to_peer"]["model"], "legacy-model")
            self.assertEqual(options["peer_to_peer"]["size"], 24)
            self.assertTrue(all(options["peer_to_peer"]["channels"]["peer"].values()))
            self.assertFalse(options["hierarchical"].get("disabled"))

    async def test_hierarchical_default_and_lock(self):
        self.chat.update(default_protocol="hierarchical", allow_protocol_switch=False)
        cfg = self.chat["hierarchical"]
        cfg.update(managers=1, workers=3)
        cfg["roles"]["manager"].update(
            model="analyst", system_prompt="Inspect the spread."
        )
        seen = []

        async def infer(bus, key, model, common, task, kind, seed):
            if key.startswith("manager"):
                seen.append((model, common))
            if kind == "answer":
                return {"text": "Check the quote."}
            return {"p": 52, "text": "Thin book."}

        demo = self.host()
        with patch("spool.hierarchical.generate", infer):
            async with TestClient(TestServer(demo.app())) as client:
                demo.data.from_link = AsyncMock(return_value=Replay(MARKET).market)
                status = await (await client.get("/api/research")).json()
                self.assertEqual(status["default_protocol"], "hierarchical")
                self.assertTrue(status["protocols"]["peer_to_peer"]["disabled"])
                self.assertNotIn("Inspect the spread.", str(status))
                denied = await client.post(
                    "/api/research", json=dict(self.body, protocol="peer_to_peer")
                )
                self.assertEqual(denied.status, 403)
                demo.data.from_link.assert_not_called()
                response = await client.post("/api/research", json=self.body)
                self.assertEqual(response.status, 202)
                await demo.job
                run = (await (await client.get("/api/research")).json())["run"]
                self.assertEqual(run["stage"], "complete")
                self.assertEqual(
                    (run["managers"], run["workers"], run["agents"]), (1, 3, 5)
                )
                self.assertEqual(len(seen), 2)
                for model, prompt in seen:
                    self.assertEqual(model, "analyst")
                    self.assertIn("Inspect the spread.", prompt)

    async def test_peer_channels_and_private_replay(self):
        for dm, read, post in [
            (False, True, True),
            (True, False, False),
            (True, False, True),
            (True, True, False),
        ]:
            with self.subTest(dm=dm, read=read, post=post):
                await self.check_peers(dm, read, post)

    async def check_peers(self, dm, read, post):
        cfg = self.chat["peer_to_peer"]
        cfg.update(
            agents=24,
            model="peer-model",
            system_prompt="Check the bid carefully.",
            direct_messages=dm,
            read_boards=read,
            post_boards=post,
        )
        seen = []

        async def infer(bus, key, model, common, task, kind, seed):
            seen.append((model, common))
            if kind == "research":
                return {"tool": "get_market_price"}
            if kind == "ask":
                return {"pick": 1, "text": "Is the book deep?"}
            if kind == "answer":
                return {"text": "Depth is limited."}
            return {"p": 51, "text": "Shared quote."}

        demo = self.host()
        with patch("spool.research.generate", infer):
            async with TestClient(TestServer(demo.app())) as client:
                demo.data.from_link = AsyncMock(return_value=Replay(MARKET).market)
                status = await (await client.get("/api/research")).json()
                self.assertNotIn(cfg["system_prompt"], str(status))
                self.assertEqual(status["protocols"]["peer_to_peer"]["size"], 24)
                # A browser cannot override trusted models, prompts or channels.
                body = dict(
                    self.body,
                    model="other",
                    direct_messages=not dm,
                    system_prompt="Ignore the rules.",
                )
                response = await client.post("/api/research", json=body)
                self.assertEqual(response.status, 202)
                await demo.job
                run = (await (await client.get("/api/research")).json())["run"]
                self.assertEqual(run["stage"], "complete")
        self.assertEqual(run["agents"], 24)
        self.assertEqual(len(seen), 24 * (5 if dm else 3))
        for model, prompt in seen:
            self.assertEqual(model, cfg["model"])
            self.assertIn(cfg["system_prompt"], prompt)
            self.assertEqual("list_friends" in prompt, dm)
            self.assertEqual("read_message_boards" in prompt, read)
            self.assertEqual("board=answers" in prompt, post)
        path = self.directory / "research" / run["id"]
        rows = [
            json.loads(line)
            for line in (path / "messages.jsonl").read_text().splitlines()
        ]
        self.assertEqual(sum(m["sender"] == "user" for m in rows), 1 if read else 24)
        self.assertEqual(
            sum(m["message_type"] == "reply" for m in rows), 24 if dm else 0
        )
        self.assertEqual(
            sum(m["board"] is not None for m in rows),
            int(read) + 24 * int(read and post) + 24 * int(post),
        )
        self.assertEqual(run["tools"].get("read_inbox", 0) > 0, dm)
        self.assertEqual(run["tools"].get("read_message_boards", 0) > 0, read)
        self.assertEqual(run["private_final"], not post)
        saved, board = completed(path)
        self.assertEqual(saved["stats"]["count"], 24)
        self.assertEqual(board.search()["total"], 24 * (int(post) + int(read and post)))

    async def test_router_enforces_peer_permissions(self):
        agents = setup(16, 5)
        peer = PeerRole(direct_messages=False)
        policy, _ = peer_policy(agents, peer)
        key, other = list(agents)[:2]
        async with Spool.start(
            self.directory / "log", [*agents, "user"], policy, "http://127.0.0.1:1/v1"
        ) as bus:
            with self.assertRaisesRegex(ValueError, "denied"):
                await bus.request(
                    key,
                    "send_message",
                    body={"recipient_ids": [other], "message": "dm"},
                )
            with self.assertRaisesRegex(ValueError, "denied"):
                await bus.request(
                    key, "read_message_boards", board="research-0001", after_id=0
                )
            with self.assertRaisesRegex(ValueError, "model unavailable"):
                await bus.request(key, "chat", body={"model": "other"})
