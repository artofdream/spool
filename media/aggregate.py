"""Export only the aggregate counts needed for the research scenes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from spool.board import Board


def summarize(directory, hourly_usd):
    meta = json.loads((directory / "metadata.json").read_text())
    snapshot = json.loads((directory / "snapshot.json").read_text())
    log = directory / "messages.jsonl"
    agents = {f"agent-{i:05d}" for i in range(meta["agents"])}
    stats = Board(log, agents).stats
    counts, boards, authors = Counter(), set(), set()
    with log.open() as f:
        for line in f:
            event = json.loads(line)
            kind = event["message_type"]
            counts[kind] += 1
            if kind in ("relay", "question", "reply"):
                if event["board"] or len(event["recipient_ids"]) != 1:
                    raise ValueError("Expected a single direct recipient")
                if kind == "question":
                    authors.update(event["recipient_ids"])
            elif kind in ("research", "research_request", "final_answer"):
                if not event["board"] or event["recipient_ids"]:
                    raise ValueError("Expected a board post")
                if kind == "research":
                    boards.add(event["board"])
            else:
                raise ValueError("Unrecognized message type")
    if counts["research_request"] != 1 or stats != meta["stats"]:
        raise ValueError("Inconsistent research log")
    return {
        "quote": {
            k: snapshot["book"][k]
            for k in ("market_id", "as_of", "bid", "ask", "yes", "no")
        },
        "model": meta["model"],
        "agents": len(agents),
        "boards": len(boards),
        "authors_asked": len(authors),
        "messages": dict(sorted(counts.items())),
        "mean_yes_pct": stats["mean"],
        "above_50": stats["above"],
        "at_50": stats["even"],
        "below_50": stats["below"],
        "calls": meta["usage"]["calls"],
        "control": meta["control"],
        "gpus": len(meta["gpu"]),
        "gpu_name": meta["gpu"][0][1],
        "seconds": meta["clock_s"],
        "host_usd_per_hour": hourly_usd,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hourly-usd", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.hourly_usd), indent=2))
