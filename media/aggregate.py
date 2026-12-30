"""Reduce a Spool research log or its compact audit export to anonymous counts."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from spool.board import Board, distribution

DIRECT = ("relay", "question", "reply")
PUBLIC = ("research_request", "research", "final_answer")


def read_log(directory, ids, stats):
    log = directory / "messages.jsonl"
    if Board(log, ids).stats != stats:
        raise ValueError("Inconsistent research log")
    counts, boards, authors = Counter(), set(), set()
    with log.open() as f:
        for line in f:
            event = json.loads(line)
            kind = event["message_type"]
            counts[kind] += 1
            if kind in DIRECT:
                if event["board"] or len(event["recipient_ids"]) != 1:
                    raise ValueError("Expected a single direct recipient")
                if kind == "question":
                    authors.update(event["recipient_ids"])
            elif kind in PUBLIC:
                if not event["board"] or event["recipient_ids"]:
                    raise ValueError("Expected a board post")
                if kind == "research":
                    boards.add(event["board"])
            else:
                raise ValueError("Unrecognized message type")
    with (directory / "agents.jsonl").open() as f:
        pairs = [
            (a["id"], a["initial"]["p"], a["final"]["p"]) for a in map(json.loads, f)
        ]
    return pairs, counts, len(boards), len(authors)


def read_compact(directory):
    """The compact export retains both scores and the verified routing totals."""
    audit = json.loads((directory / "summary.json").read_text())["messages"]
    pairs, boards, authors = [], Counter(), Counter()
    with (directory / "agents.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            pairs.append(
                (row["agent"], int(row["initial_yes_pct"]), int(row["final_yes_pct"]))
            )
            boards[row["board"]] += 1
            authors[row["question_recipient"]] += 1
    counts = Counter(audit["types"])
    if (
        len(boards) != audit["boards"]
        or set(boards.values()) != {8}
        or len(authors) != audit["authors_asked"]
        or sum(authors.values()) != audit["matched_pairs"]
        or counts.total() != audit["messages"]
        or audit["direct"] != {k: counts[k] for k in DIRECT}
        or audit["board"] != {k: counts[k] for k in PUBLIC}
    ):
        raise ValueError("Inconsistent audit export")
    return pairs, counts, len(boards), len(authors)


def changes(pairs):
    # The movement totals and the share at or below 50% can be checked
    # independently from the rows and columns of this frequency table.
    bands = {key: [0] * 6 for key in ("raised", "unchanged", "lowered")}
    crossings = 0
    total = 0
    for _, start, end in pairs:
        if any(type(p) is not int or not 0 <= p <= 100 for p in (start, end)):
            raise ValueError("Expected integer percentages")
        direction = (
            "raised" if end > start else "lowered" if end < start else "unchanged"
        )
        bands[direction][max(0, (end - 41) // 10)] += 1
        crossings += (start - 50) * (end - 50) < 0
        total += start
    return {
        "initial_mean_pct": total / len(pairs),
        "crossed_50": crossings,
        "movement_by_final_bin": bands,
    }


def gpu_inventory(meta):
    """Check each replica before attributing the entire run to one GPU model."""
    devices = meta["gpu"]
    names = {row[1] for row in devices}
    if (
        len(names) != 1
        or len({row[0] for row in devices}) != len(devices)
        or len(devices) != meta["replicas"]
    ):
        raise ValueError("Expected one replica per GPU on a single-model host")
    return {"gpus": len(devices), "gpu_name": names.pop()}


def summarize(directory, hourly_usd):
    meta = json.loads((directory / "metadata.json").read_text())
    snapshot = json.loads((directory / "snapshot.json").read_text())
    stats = meta["stats"]
    n = meta["agents"]
    agents = {f"agent-{i:05d}" for i in range(n)}
    if (directory / "messages.jsonl").exists():
        pairs, counts, boards, authors = read_log(directory, agents, stats)
    else:
        pairs, counts, boards, authors = read_compact(directory)
    if (
        len(pairs) != n
        or {p[0] for p in pairs} != agents
        or counts
        != Counter(
            research_request=1, research=n, final_answer=n, relay=n, question=n, reply=n
        )
        or meta["tools"]["send_message"] != counts.total() - 1
        or not math.isfinite(hourly_usd)
        or hourly_usd <= 0
    ):
        raise ValueError("Inconsistent population, traffic or rate")
    checks = distribution([p[2] for p in pairs])
    if any(stats[k] != v for k, v in checks.items()):
        raise ValueError("Final estimates do not match the answer board")
    return {
        "question": meta["question"],
        "quote": {
            k: snapshot["book"][k]
            for k in ("market_id", "as_of", "bid", "ask", "yes", "no")
        },
        "model": meta["model"],
        "agents": n,
        "boards": boards,
        "authors_asked": authors,
        "messages": dict(sorted(counts.items())),
        **changes(pairs),
        "mean_yes_pct": stats["mean"],
        "above_50": stats["above"],
        "at_50": stats["even"],
        "below_50": stats["below"],
        "calls": meta["usage"]["calls"],
        "control": meta["control"],
        **gpu_inventory(meta),
        "completed": meta["completed"],
        "seconds": meta["clock_s"],
        "host_usd_per_hour": hourly_usd,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hourly-usd", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.hourly_usd), indent=2))
