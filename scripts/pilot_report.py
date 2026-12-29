"""Validate GPU pilot trials and write a CSV of confirmed populations."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from spool.benchmark import HARDWARE, MODELS


def confirm(host, result, attempts):
    """Require the actual completed trials behind each confirmation."""
    n = result["agents"]
    cap = result["slots_per_replica"]
    repeats = result["repeats"]
    copies = HARDWARE[host["hardware"]]
    if (
        len(host["gpus"]) != copies
        or result["model"] not in MODELS.values()
        or repeats != host["repeats"]
        or repeats < 1
        or n < 3
        or n > host["maximum"]
        or cap not in host["slots"]
        or result["ceiling_reached"] != (n == host["maximum"])
    ):
        raise ValueError("Invalid configuration in confirmation")
    matches = [
        a
        for a in attempts
        if a["stage"] == "confirm"
        and a["model"] == result["model"]
        and a["agents"] == n
        and a["slots_per_replica"] == cap
    ]
    trials = matches[-repeats:]
    if len({json.dumps(t, sort_keys=True) for t in trials}) != repeats:
        raise ValueError("Missing or duplicate timed trials")
    for trial in trials:
        if (
            not trial["passed"]
            or trial["failure"] is not None
            or trial["completed"] != n
            or trial["model_agents"] != n
            or not 0 < trial["seconds"] <= host["deadline"]
            or trial["calls"] < 2 * n
            or trial["tools"]
            != {
                "get_market_price": n,
                "get_order_book": n,
                "get_price_history": n,
                "send_message": 2 * n,
                "read_inbox": n,
                "read_message_boards": n,
            }
        ):
            raise ValueError("Incomplete trial in confirmation")
    seconds = [t["seconds"] for t in trials]
    return {
        "hardware": host["hardware"],
        "model": result["model"],
        "replicas": copies,
        "agents": n,
        "deadline_s": host["deadline"],
        "slots_per_replica": cap,
        "repeats": repeats,
        "min_s": min(seconds),
        "median_s": statistics.median(seconds),
        "max_s": max(seconds),
        "median_model_calls_per_s": statistics.median(t["calls_s"] for t in trials),
        "median_agents_per_s": round(n / statistics.median(seconds), 2),
        "retries_total": sum(t["calls"] - 2 * n for t in trials),
        "ceiling_reached": result["ceiling_reached"],
    }


def summaries(records):
    host = None
    attempts = []
    for entry in records:
        if entry["kind"] == "host":
            attempts = []
            host = entry
            continue
        if host is None or entry["hardware"] != host["hardware"]:
            raise ValueError("Missing or inconsistent GPU inventory")
        if entry["kind"] == "loading":
            attempts = []
        elif entry["kind"] == "trial":
            attempts.append(entry)
        elif entry["kind"] == "confirmed":
            yield confirm(host, entry, attempts)
            attempts = []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    rows = []
    for path in args.files:
        with path.open() as file:
            rows.extend(summaries(map(json.loads, file)))
    if not rows:
        p.error("No confirmed trials")
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__ == "__main__":
    main()
