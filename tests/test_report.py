import unittest

from scripts.pilot_report import summaries


class ReportTests(unittest.TestCase):
    def setUp(self):
        host = {
            "kind": "host",
            "hardware": "h100",
            "repeats": 2,
            "gpus": [{}],
            "maximum": 5000,
            "deadline": 120,
            "slots": [4],
        }
        common = {
            "hardware": "h100",
            "model": "Qwen/Qwen3.5-2B",
            "slots_per_replica": 4,
            "agents": 5,
        }
        trial = dict(
            kind="trial",
            stage="confirm",
            completed=5,
            model_agents=5,
            passed=True,
            failure=None,
            seconds=100,
            calls=10,
            calls_s=0.1,
            tools={
                "get_market_price": 5,
                "get_order_book": 5,
                "get_price_history": 5,
                "send_message": 10,
                "read_inbox": 5,
                "read_message_boards": 5,
            },
            **common,
        )
        done = dict(kind="confirmed", repeats=2, ceiling_reached=False, **common)
        self.records = [host, dict(trial, utc=123), dict(trial, utc=224), done]

    def test_audit_complete_runs(self):
        self.assertEqual(next(summaries(self.records))["agents"], 5)
        self.assertEqual(list(summaries(self.records[:-1])), [])

    def test_reject_duplicated_or_incomplete_results(self):
        for bad in (
            {"utc": 123},
            {"model_agents": 4},
            {"calls": 9},
            {"passed": False},
            {"seconds": 121},
            {"stage": "probe"},
            {"tools": {}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(
                    summaries(
                        self.records[:2] + [self.records[2] | bad, self.records[-1]]
                    )
                )
