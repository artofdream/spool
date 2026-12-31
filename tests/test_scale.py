"""Peer-to-peer qualification. Real Rust transport, fixed market, scripted HTTP inference."""

import asyncio
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from aiohttp.test_utils import TestServer

from examples.nvda import run
from spool import VLLM
from spool.runner import completed
from tests.fakes import model_app


class PeerScaleTests(unittest.TestCase):
    def test_earnings_round_trip(self):
        # Deliberately independent of machine throughput. No provider or GPU required.
        count = int(os.environ.get("SPOOL_TEST_PEERS", "128"))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "earnings"
            result = asyncio.run(self.run_question(count, output))
            self.assertEqual(result.details["model"], "Qwen/Qwen3-0.6B")
            self.assertEqual(result.details["agents"], count)
            self.assertEqual(result.details["usage"]["calls"], 5 * count)
            self.assertEqual(result.details["tools"]["list_friends"], count)
            self.assertEqual(result.details["tools"]["read_message_boards"], 2 * count)
            self.assertEqual(result.details["tools"]["read_inbox"], 3 * count)
            self.assertEqual(len(result.answers), count)
            self.assertEqual(set(result.answers.values()), {51})
            self.audit_log(output / "messages.jsonl", result.answers)
            # Replay only after closing both inference and the live Rust process.
            metadata, board = completed(output)
            self.assertEqual(metadata, result.details)
            self.assertEqual(board.answers, result.answers)

    async def run_question(self, count, output):
        async with TestServer(model_app()) as server:
            compute = VLLM(str(server.make_url("/v1")), slots=32)
            return await run(count, compute=compute, output=output)

    def audit_log(self, path, votes):
        # Stream the large file. Check actual routes, including the reverse leg of
        # every private question, independently of the counters in metadata.
        boards, relays, questions = {}, {}, {}
        types = Counter()
        with path.open() as stream:
            for index, line in enumerate(stream, start=1):
                row = json.loads(line)
                self.assertEqual(row["id"], index)
                sender, kind = row["sender"], row["message_type"]
                types[kind] += 1
                if kind in ("relay", "question", "reply"):
                    self.assertIsNone(row["board"])
                    (recipient,) = row["recipient_ids"]
                    self.assertNotEqual(sender, recipient)
                    if kind == "relay":
                        relays[sender] = recipient
                    elif kind == "question":
                        self.assertEqual(boards[sender], boards[recipient])
                        questions[sender] = recipient
                    else:
                        self.assertEqual(questions.pop(recipient), sender)
                else:
                    self.assertEqual(row["recipient_ids"], [])
                    if kind == "research":
                        boards[sender] = row["board"]
                    elif kind == "final_answer":
                        self.assertEqual(row["board"], "answers")
                    else:
                        self.assertEqual((sender, row["board"]), ("user", "requests"))
        n = len(votes)
        self.assertEqual(
            types,
            {
                "research_request": 1,
                "research": n,
                "relay": n,
                "question": n,
                "reply": n,
                "final_answer": n,
            },
        )
        self.assertFalse(questions)
        self.assertEqual(boards.keys(), votes.keys())
        self.assertEqual(set(Counter(boards.values()).values()), {8})
        self.assertEqual(relays.keys(), votes.keys())
        self.assertEqual(set(relays.values()), votes.keys())
        for sender, receiver in relays.items():
            self.assertNotEqual(boards[sender], boards[receiver])
