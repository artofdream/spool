"""Launch a bounded Spool replay on Hugging Face Jobs. Dry run unless --submit is set."""

import argparse
import base64
import io
import itertools
import json
import math
import tarfile
import time
from pathlib import Path

import yaml

from scripts.hf_worker import MARKER, plan
from spool.data import Replay
from spool.harness import ROOT
from spool.research import MARKET

IMAGE = "vllm/vllm-openai:v0.22.1"
GPUS = {"rtx-pro-6000": "RTX PRO 6000", "h200": "H200", "a100-large": "A100"}
# Only ship source files needed by the worker. Never copy the checkout, local
# credentials, model weights, run directories, or the submitter's environment.
FILES = (
    "Cargo.toml",
    "Cargo.lock",
    "src/main.rs",
    "src/protocol.rs",
    "requirements.txt",
    "spool/__init__.py",
    "spool/api.py",
    "spool/board.py",
    "spool/committee.py",
    "spool/compute.py",
    "spool/config.py",
    "spool/data.py",
    "spool/debate.py",
    "spool/gpu.py",
    "spool/harness.py",
    "spool/hierarchical.py",
    "spool/market_task.py",
    "spool/models.py",
    "spool/protocols.py",
    "spool/recursive.py",
    "spool/relay.py",
    "spool/reports.py",
    "spool/research.py",
    "spool/roles.py",
    "spool/runner.py",
    "spool/task.py",
    "spool/tree.py",
    "scripts/hf_start.sh",
    "scripts/hf_worker.py",
)
BOOT = """set -euo pipefail
mkdir -p /tmp/spool
cd /tmp/spool
printf '%s' "$SPOOL_BUNDLE" | base64 -d | tar -xz
unset SPOOL_BUNDLE
exec bash scripts/hf_start.sh
"""


def request(args):
    chat = yaml.safe_load(args.config.read_text())["chat"]
    names = args.protocol or [chat["default_protocol"]]
    if len(names) > 1 and args.agents is not None:
        raise ValueError("Use the YAML population for multi-protocol runs.")
    data = Replay(args.snapshot)
    spec = {
        "chat": chat,
        "protocols": names,
        "question": args.question or data.market["question"],
        "gpu": GPUS[args.flavor],
    }
    if args.agents is not None:
        spec["agents"] = args.agents
    plan(spec)
    return spec


def bundle(spec, snapshot):
    payload = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=payload) as archive:
        for name in FILES:
            path = ROOT / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing or unsafe source file {name}")
            archive.add(path, arcname=name, recursive=False)
        for name, content in (
            ("request.json", json.dumps(spec).encode()),
            ("snapshot.json", snapshot.read_bytes()),
        ):
            item = tarfile.TarInfo(name)
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
    encoded = base64.b64encode(payload.getvalue()).decode()
    if len(encoded) > 120000:
        raise ValueError("Reduce the size of the snapshot or YAML configuration.")
    return encoded


def results(lines, spec):
    """Accept one completed summary per requested protocol, in request order."""
    _, selected, _ = plan(spec)
    records = {}
    for line in lines:
        if not line.startswith(MARKER):
            continue
        row = json.loads(line[len(MARKER) :])
        name = row["protocol"]
        if name in records:
            raise RuntimeError("Duplicate job result. Check the job logs.")
        records[name] = row
    if records.keys() != set(spec["protocols"]):
        raise RuntimeError(
            "Job results are missing or inconsistent. Check the job logs."
        )
    for protocol in selected:
        row = records[protocol.name]
        size = spec.get("agents", protocol.settings()["size"])
        expected = protocol.participants(size)
        if protocol.name == "recursive":
            depths = row["depth_counts"]
            population_valid = (
                1 <= row["agents"] <= size
                and row["max_agents"] == size
                and 1 <= len(depths) <= expected["max_depth"] + 1
                and depths[0] == 1
                and all(
                    0 < child <= parent * expected["max_children"]
                    for parent, child in itertools.pairwise(depths)
                )
                and row["agents"] == row["specialists"] + 1 == sum(depths)
                and row["agents"]
                <= row["calls"]
                <= row["call_attempts"]
                <= expected["max_calls"]
                and row["stats"]["count"] == 1
            )
        elif protocol.name == "committee":
            population_valid = (
                row["agents"] == expected["agents"] <= row["calls"]
                and row["members"] == size
                and row["groups"] == expected["groups"] == len(row["forecasts"])
                and row["committee_stats"]["count"] == row["groups"]
                and row["stats"]["count"] == 1
            )
        else:
            population_valid = row["agents"] == expected["agents"]
        if (
            spec["gpu"] not in row["gpu"]
            or not population_valid
            or row["models"] != expected["models"]
            or not math.isfinite(row["duration"])
            or row["duration"] <= 0
            or row["calls"] <= 0
            or row["stats"]["count"] != sum(row["stats"]["histogram"])
        ):
            raise RuntimeError(f"Inconsistent job result for {protocol.name}.")
    return [records[p.name] for p in selected]


def launch(api, args, spec, payload, hourly):
    job = api.run_job(
        image=IMAGE,
        command=["/bin/bash", "-c", BOOT],
        env={"SPOOL_BUNDLE": payload},
        flavor=args.flavor,
        timeout=args.timeout * 60,
        labels={"project": "spool"},
    )
    ref = {"namespace": job.owner.name, "job_id": job.id}
    print(f"Job {job.url}", flush=True)
    deadline = time.monotonic() + 60 * (args.timeout + 10)
    last = None
    try:
        while job.status.stage in ("SCHEDULING", "RUNNING"):
            if job.status.stage != last:
                print(job.status.stage, flush=True)
                last = job.status.stage
            if time.monotonic() > deadline:
                raise TimeoutError("Job exceeded the time limit including scheduling.")
            time.sleep(10)
            job = api.inspect_job(**ref)
    except BaseException:
        api.cancel_job(**ref)
        raise
    if job.status.stage != "COMPLETED":
        raise RuntimeError(f"Job ended in {job.status.stage}. See {job.url}")
    rows = results(api.fetch_job_logs(**ref, follow=False), spec)
    for row in rows:
        row["active_usd"] = round(row["duration"] * hourly / 3600, 6)
    seconds = job.durations.running_secs if job.durations else None
    report = {
        "job": job.id,
        "flavor": args.flavor,
        "question": spec["question"],
        "hourly_usd": hourly,
        "running_seconds": seconds,
        "estimated_job_usd": round(hourly * seconds / 3600, 6)
        if seconds is not None
        else None,
        "results": rows,
    }
    dest = ROOT / "runs" / "hf" / f"{job.id}.json"
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(rows)} results in {dest}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "swarm.yaml")
    parser.add_argument("--snapshot", type=Path, default=MARKET)
    parser.add_argument("--question")
    parser.add_argument(
        "--protocol", action="append", help="Repeat for multiple protocols in one job."
    )
    parser.add_argument(
        "--agents",
        type=int,
        help="Population override. Counts workers in Hierarchical, members in Committee, and caps Recursive including the lead.",
    )
    parser.add_argument("--flavor", choices=GPUS, default="rtx-pro-6000")
    parser.add_argument(
        "--timeout", type=int, default=25, help="Maximum running time in minutes."
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit a paid job and wait for completion.",
    )
    args = parser.parse_args()
    if not 1 <= args.timeout <= 120:
        parser.error("Choose a timeout between 1 and 120 minutes.")
    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        parser.error("Install the Jobs client with pip install -r requirements-hf.txt")
    spec = request(args)
    payload = bundle(spec, args.snapshot)
    api = HfApi()
    prices = {h.name: h for h in api.list_jobs_hardware()}
    hw = prices.get(args.flavor)
    if not hw or hw.unit_label != "minute" or hw.unit_cost_usd <= 0:
        parser.error("Unable to confirm the current GPU rate.")
    hourly = 60 * hw.unit_cost_usd
    print(
        f"{hw.pretty_name} at ${hourly:.2f}/h. {args.timeout} min ≈ ${hourly * args.timeout / 60:.2f}.",
        flush=True,
    )
    print(", ".join(spec["protocols"]), spec["question"], flush=True)
    if not args.submit:
        print("Dry run. Add --submit to start a paid job.")
        return
    if not get_token():
        parser.error("Sign in with hf auth login or provide HF_TOKEN to the submitter.")
    launch(api, args, spec, payload, hourly)


if __name__ == "__main__":
    main()
