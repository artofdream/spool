"""Regression checks on the data shown in the launch film."""

import csv
import json
import unittest
from pathlib import Path

from media.aggregate import changes, gpu_inventory


class FilmDataTests(unittest.TestCase):
    def test_every_replica_must_match_the_reported_hardware(self):
        inventory = [["0", "NVIDIA H200"], ["1", "NVIDIA H200"]]
        self.assertEqual(
            gpu_inventory({"gpu": inventory, "replicas": 2}),
            {"gpus": 2, "gpu_name": "NVIDIA H200"},
        )
        for devices in (
            inventory[:1],
            [inventory[0], inventory[0]],
            [inventory[0], ["1", "NVIDIA H100"]],
        ):
            with self.subTest(devices=devices), self.assertRaises(ValueError):
                gpu_inventory({"gpu": devices, "replicas": 2})

    def test_readme_labels_each_measured_swarm_size(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text()
        with (root / "bench/vast/360s/confirmed.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 9)
        for row in rows:
            self.assertIn(f"{int(row['agents']):,} agents", readme)

    def test_crossings_exclude_ties_and_within_side_revisions(self):
        records = [
            ("a", 95, 70),
            ("b", 50, 51),
            ("c", 60, 50),
            ("d", 100, 49),
            ("e", 49, 60),
            ("f", 80, 80),
            ("g", 90, 90),
            ("h", 91, 100),
        ]
        result = changes(records)
        self.assertEqual(result["crossed_50"], 2)
        self.assertEqual(
            result["movement_by_final_bin"],
            {
                "raised": [0, 2, 0, 0, 0, 1],
                "unchanged": [0, 0, 0, 1, 1, 0],
                "lowered": [2, 0, 1, 0, 0, 0],
            },
        )

    def test_out_of_range_vote_is_rejected(self):
        for score in [-1, 101, 0.1, True]:
            with self.assertRaises(ValueError):
                changes([("a", score, 50)])

    def test_published_run(self):
        path = Path(__file__).resolve().parents[1] / "media/nvidia.json"
        data = json.loads(path.read_text())
        groups = data["movement_by_final_bin"]
        totals = {k: sum(v) for k, v in groups.items()}
        self.assertEqual(totals["raised"] + totals["lowered"], 21039)
        self.assertEqual(sum(totals.values()), data["agents"])
        self.assertEqual(
            sum(v[0] for v in groups.values()), data["at_50"] + data["below_50"]
        )
        self.assertEqual(sum(sum(v[1:]) for v in groups.values()), data["above_50"])
        self.assertEqual(sum(data["messages"].values()), 545001)
        self.assertEqual(data["messages"]["final_answer"], data["agents"])
        self.assertFalse(data["control"])
        self.assertEqual(data["calls"], 5 * data["agents"])
        self.assertEqual(data["crossed_50"], 5)
        self.assertEqual((data["gpus"], data["gpu_name"]), (8, "NVIDIA H200"))
        self.assertEqual(data["authors_asked"], 71708)
        self.assertEqual(data["seconds"], 648.687)
        self.assertEqual(
            round(data["seconds"] * data["host_usd_per_hour"] / 3600, 2), 5.72
        )
