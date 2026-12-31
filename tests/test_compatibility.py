"""Compatibility with the public interfaces and saved runs at revision 5886faa."""

import asyncio
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer

import spool
from examples.incident import ResearchTask
from examples.scripted import reply
from spool.harness import ROOT
from spool.research import MARKET
from spool.runner import completed
from tests.fakes import model

SELECTORS = {
    "peer_to_peer": spool.PeerToPeer,
    "hierarchical": spool.Hierarchical,
    "debate": spool.Debate,
    "recursive": spool.Recursive,
    "committee": spool.Committee,
    "relay": spool.Relay,
}
BASELINE = Path(__file__).parent / "fixtures/contracts.yaml"


class CompatibilityTests(unittest.TestCase):
    def test_original_peer_log_without_role_fields_or_usage(self):
        # A write/read round trip alone misses incompatible changes made in tandem.
        # Reconstruct a saved run independently from today's metadata writer.
        scores = [48, 64] * 8
        previous = {
            "question": "Will NVIDIA clear the target?",
            "notes": "",
            "agents": 16,
            "model": "Qwen/Qwen3-0.6B",
            "completed": "2026-12-29T00:00:00+00:00",
            "clock_s": 1.5,
            "tools": {"send_message": 16},
            "stats": {
                "count": 16,
                "mean": 56,
                "median": 56,
                "above": 8,
                "below": 8,
                "even": 0,
                "histogram": [scores.count(i) for i in range(101)],
                "types": {"final_answer": 16},
                "boards": 1,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "snapshot.json").write_bytes(MARKET.read_bytes())
            meta = path / "metadata.json"
            meta.write_text(json.dumps(previous))
            votes = {f"agent-{i:05d}": p for i, p in enumerate(scores)}
            with (path / "messages.jsonl").open("w") as log:
                for index, (sender, score) in enumerate(votes.items(), 1):
                    row = {
                        "id": index,
                        "sender": sender,
                        "recipient_ids": [],
                        "board": "answers",
                        "message_type": "final_answer",
                        "message": json.dumps({"p": score, "text": "Legacy vote."}),
                    }
                    print(json.dumps(row), file=log)
            detail, board = completed(path)
            self.assertEqual(board.answers, votes)
            self.assertEqual(detail["protocol"], "peer_to_peer")
            self.assertEqual(detail["models"], {"peer": previous["model"]})
            self.assertEqual(detail["usage"], {})
            self.assertFalse(detail["private_final"])
            previous["stats"]["mean"] = 60
            meta.write_text(json.dumps(previous))
            with self.assertRaisesRegex(ValueError, "do not match"):
                completed(path)

    def test_public_imports_remain_available(self):
        public = {
            "VLLM",
            "Committee",
            "Compute",
            "Debate",
            "Harness",
            "Hierarchical",
            "HuggingFace",
            "Inference",
            "Local",
            "PeerToPeer",
            "PolymarketHarness",
            "PolymarketTask",
            "Recursive",
            "Relay",
            "Swarm",
            "Task",
            "TaskResult",
            "Vast",
            "swarm",
            "tool",
        }
        self.assertLessEqual(public, set(spool.__all__))
        for symbol in public:
            self.assertTrue(callable(getattr(spool, symbol)))

    def test_text_and_market_contracts(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, SPOOL_BACKEND="vllm", SPOOL_IN_FLIGHT="4"),
        ):
            asyncio.run(self.check_matrix(Path(directory)))

    async def check_matrix(self, root):
        baseline = yaml.safe_load(BASELINE.read_text())
        self.assertEqual(set(baseline), set(SELECTORS))
        for domain in ("text", "market"):
            observed = []

            async def record(
                request, records=observed, handler=reply if domain == "text" else model
            ):
                body = await request.json()
                records.append((body["model"], body["seed"]))
                return await handler(request)

            app = web.Application()
            app.router.add_post("/v1/chat/completions", record)
            async with TestServer(app) as server:
                url = str(server.make_url("/v1"))
                for name, selector in SELECTORS.items():
                    config = ROOT / (
                        "examples/relay.yaml" if name == "relay" else "swarm.yaml"
                    )
                    harness = (
                        spool.Harness if domain == "text" else spool.PolymarketHarness
                    )
                    variants = {
                        "legacy": spool.Swarm(
                            config=config, protocol=name, base_url=url
                        ),
                        "composed": spool.Swarm(
                            config=config,
                            protocol=selector(),
                            harness=harness,
                            compute=spool.VLLM(url, slots=4),
                        ),
                    }
                    requests = {}
                    for style, swarm in variants.items():
                        with self.subTest(task=domain, protocol=name, api=style):
                            observed.clear()
                            path = root / f"{domain}-{name}-{style}"
                            task = (
                                ResearchTask()
                                if domain == "text"
                                else spool.PolymarketTask(MARKET)
                            )
                            result = await swarm.run(task, output=path)
                            self.check_result(
                                path, result, name, domain, baseline[name], observed
                            )
                            requests[style] = Counter(observed)
                    if len(requests) == 2:
                        with self.subTest(
                            task=domain, protocol=name, field="model and seed"
                        ):
                            self.assertEqual(requests["legacy"], requests["composed"])

    def check_result(self, path, result, name, domain, expected, observed):
        answer = "database limit" if domain == "text" else 51
        self.assertEqual(result.answer, answer)
        self.assertIs(result.evaluation, True if domain == "text" else None)
        self.assertEqual(result.answers, dict.fromkeys(expected["voters"], answer))
        self.assertEqual(result.details["protocol"], name)
        self.assertEqual(result.details["models"], expected["models"])
        self.assertEqual(result.details["tools"], expected[domain + "_tools"])
        self.assertEqual(Counter(m for m, _ in observed), expected[domain + "_calls"])
        self.assertEqual(result.details["usage"]["calls"], len(observed))
        rows = [
            json.loads(line)
            for line in (path / "messages.jsonl").read_text().splitlines()
        ]
        for channel in ("direct", "board"):
            self.assertEqual(
                Counter(
                    row["message_type"]
                    for row in rows
                    if bool(row["board"]) == (channel == "board")
                ),
                expected[channel],
            )
        saved, board = completed(path)
        self.assertEqual(saved, result.details)
        self.assertEqual(board.answers, result.answers)
        self.assertEqual(
            json.loads((path / "result.json").read_text()),
            {"answer": answer, "evaluation": result.evaluation},
        )
