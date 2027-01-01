"""Three or more agents in peer and debate, and the optional reasoning budget."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spool.compute import apply_reasoning
from spool.debate import DebateProtocol, Pairs, odd_pairings, pairings
from spool.harness import ROOT
from spool.protocols import PeerToPeerProtocol, Run
from spool.research import classic_peer_size, setup
from spool.runner import completed

import yaml


async def capture(path, market=None):
    from spool.data import Replay
    from spool.research import MARKET

    path.write_bytes(MARKET.read_bytes())
    return Replay(path)


CHANNELS = {
    side: {"direct_messages": True, "post_boards": True, "read_boards": True}
    for side in ("pro", "con")
}


class SmallSwarmTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = yaml.safe_load((ROOT / "swarm.yaml").read_text())

    def test_peer_accepts_three_or_more_and_keeps_classic_groups(self):
        peers = PeerToPeerProtocol()
        self.assertEqual(peers.settings()["min"], 3)
        self.assertEqual(peers.settings()["step"], 1)
        for count in (3, 4, 5, 8, 9, 15, 16, 17, 24):
            with self.subTest(count=count):
                self.assertEqual(peers.participants(count)["agents"], count)
        for count in (0, 1, 2, True, 3.0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                peers.participants(count)
        classic = setup(16, 7)
        self.assertEqual(len({a["board"] for a in classic.values()}), 2)
        self.assertTrue(all(a["relay_to"] is not None for a in classic.values()))
        self.assertTrue(classic_peer_size(16))
        self.assertFalse(classic_peer_size(3))

    def test_small_peer_groups_stay_within_eight(self):
        for count, groups, relays in (
            (3, 1, 0),
            (8, 1, 0),
            (9, 2, 0),
            (10, 2, 10),
            (12, 2, 12),
            (17, 3, 0),
            (18, 3, 18),
        ):
            with self.subTest(count=count):
                agents = setup(count, 11)
                boards = {}
                for agent in agents.values():
                    boards.setdefault(agent["board"], []).append(agent["id"])
                self.assertEqual(len(agents), count)
                self.assertEqual(len(boards), groups)
                self.assertTrue(all(len(members) <= 8 for members in boards.values()))
                self.assertEqual(
                    sum(agent["relay_to"] is not None for agent in agents.values()),
                    relays,
                )
                for agent in agents.values():
                    if agent["relay_to"] is None:
                        self.assertIsNone(agent["relay_from"])
                    else:
                        self.assertEqual(
                            agents[agent["relay_to"]]["relay_from"], agent["id"]
                        )
                        self.assertNotEqual(
                            agents[agent["relay_to"]]["board"], agent["board"]
                        )

    def test_debate_accepts_odd_counts_and_keeps_even_pairs(self):
        settings = self.config["chat"]["debate"]
        protocol = DebateProtocol(**{**settings, "agents": 3})
        self.assertEqual(protocol.settings()["step"], 1)
        for count in (2, 3, 4, 5, 7):
            with self.subTest(count=count):
                self.assertEqual(
                    DebateProtocol(**{**settings, "agents": count}).participants(count)[
                        "agents"
                    ],
                    count,
                )
        for count in (0, 1, 10002, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                DebateProtocol(**{**settings, "agents": count})
        even = pairings(4, CHANNELS)
        self.assertEqual(even["pro-0000"].opponent, "con-0000")
        self.assertEqual(even["con-0001"].opponent, "pro-0001")
        self.assertTrue(all(len(s.targets) == 1 for s in even.values()))
        odd = odd_pairings(3, CHANNELS)
        self.assertEqual(set(odd), {"pro-0000", "con-0000", "pro-0001"})
        for key, speaker in odd.items():
            self.assertEqual(set(speaker.targets), set(odd) - {key})
        five = odd_pairings(5, CHANNELS)
        self.assertEqual(len(five), 5)
        self.assertEqual(five["pro-0002"].targets, ("con-0001",))
        self.assertEqual(five["con-0001"].targets, ("pro-0002",))

    def test_reasoning_options_are_off_until_configured(self):
        body = {"max_tokens": 198, "chat_template_kwargs": {"enable_thinking": False}}
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPOOL_REASONING_BUDGET_TOKENS", None)
            os.environ.pop("SPOOL_CHAT_TEMPLATE_KWARGS", None)
            self.assertEqual(apply_reasoning(dict(body)), body)
        with patch.dict(os.environ, {"SPOOL_REASONING_BUDGET_TOKENS": "128"}):
            changed = apply_reasoning(dict(body))
        self.assertEqual(changed["reasoning_budget_tokens"], 128)
        self.assertEqual(changed["max_tokens"], 326)
        with patch.dict(
            os.environ,
            {"SPOOL_CHAT_TEMPLATE_KWARGS": json.dumps({"enable_thinking": True})},
        ):
            changed = apply_reasoning({"max_tokens": 96})
        self.assertEqual(changed["chat_template_kwargs"], {"enable_thinking": True})
        for value in ("-1", "1.5", "no"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"SPOOL_REASONING_BUDGET_TOKENS": value}),
                self.assertRaises(ValueError),
            ):
                apply_reasoning({"max_tokens": 10})
        with (
            patch.dict(os.environ, {"SPOOL_CHAT_TEMPLATE_KWARGS": "[]"}),
            self.assertRaises(ValueError),
        ):
            apply_reasoning({"max_tokens": 10})

    async def run_protocol(self, protocol, size, name):
        async def respond(bus, key, model, common, task, kind, seed, **kwargs):
            if kind == "challenge":
                return {"text": "Which quote supports your claim?"}
            if kind in ("answer", "text"):
                return {"text": key + " evidence."}
            if kind == "ask" or kind == "text_ask":
                return {"pick": 1, "text": "What about the spread?"}
            if kind == "research":
                return {"tool": "get_market_price"}
            return {"p": 50, "text": key + " estimate."}

        path = self.directory / name
        path.mkdir()
        data = await capture(path / "snapshot.json")
        with patch("spool.debate.generate", respond), patch(
            "spool.research.generate", respond
        ):
            await protocol.run(
                Run(
                    data,
                    path,
                    "What is the probability?",
                    "",
                    size,
                    "http://127.0.0.1:1/v1",
                    2,
                    "vllm",
                    lambda *_: None,
                )
            )
        return completed(path)

    async def test_three_agent_peer_and_debate_replay(self):
        peer = PeerToPeerProtocol(agents=3)
        run, board = await self.run_protocol(peer, 3, "peer3")
        self.assertEqual(run["stats"]["count"], 3)
        self.assertEqual(board.search(message_type="final_answer")["total"], 3)

        debate = DebateProtocol(**{**self.config["chat"]["debate"], "agents": 3, "rounds": 1})
        run, board = await self.run_protocol(debate, 3, "debate3")
        self.assertEqual(run["stats"]["count"], 3)
        self.assertEqual(board.search(message_type="final_answer")["total"], 3)

    async def test_odd_debate_private_and_board_modes(self):
        roles = self.config["chat"]["debate"]["roles"]
        for direct, boards in ((True, False), (False, True), (True, True)):
            with self.subTest(direct=direct, boards=boards):
                for side in ("pro", "con"):
                    roles[side].update(
                        direct_messages=direct,
                        read_boards=boards,
                        post_boards=boards,
                    )
                protocol = DebateProtocol(
                    **{**self.config["chat"]["debate"], "agents": 5, "rounds": 1}
                )
                run, board = await self.run_protocol(
                    protocol, 5, f"debate5-{direct}-{boards}"
                )
                self.assertEqual(run["stats"]["count"], 5)
