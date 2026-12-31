# Hugging Face Jobs

Run one or more Spool protocols on a single GPU in [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs). The job builds the Rust router and runs Python and vLLM together. It replays a saved Polymarket snapshot so each protocol sees the same evidence. You need Python 3.12+ on the submitting machine. You can submit without local GPU drivers or model weights.

## Preview the job

From the repository root, activate a virtual environment and install the optional dependency.

```sh
python -m pip install -r requirements-hf.txt
python -m scripts.hf_jobs --protocol peer_to_peer --protocol hierarchical --protocol debate
```

This checks the [YAML](../swarm.yaml), the worker bundle and the current hardware rate. It does not book a GPU. The default flavor is `rtx-pro-6000`. The default timeout is 25 minutes of running time, including compilation, downloads and startup. A dry run cannot guarantee capacity.

To compare Recursive and Committee with the default 2B model, preview both in one job.

```sh
python -m scripts.hf_jobs --protocol recursive --protocol committee
```

Both runs use the same snapshot. For Recursive the report gives the actual population, agents at each depth, attempted calls and the configured limits. For Committee it records each group forecast separately from the judge's decision.

## Submit a paid job

Use a Hugging Face account with Jobs access and billing enabled. Sign in with `hf auth login` or supply `HF_TOKEN` through your local secret manager. Only the submitter needs that token.

```sh
python -m scripts.hf_jobs --protocol peer_to_peer --protocol hierarchical --protocol debate --submit
```

The command prints the job URL and waits for completion. Ctrl+C requests cancellation. If the submitter loses connectivity, check the printed URL and cancel the job there if needed. Closing a terminal alone may leave the job running until it completes or times out. Check your Hugging Face billing page for the final charge.

| Option | Effect |
|---|---|
| `--protocol` | Run protocols sequentially in the order supplied. Omit for `chat.default_protocol`. The YAML switch and permissions apply. |
| `--config`, `--snapshot` | Select a host configuration and recorded market. Defaults are `swarm.yaml` and [examples/nvda.json](../examples/nvda.json). |
| `--question` | Change the wording of the question. Select a matching snapshot to change the underlying contract. |
| `--agents` | Override a single protocol’s population. This counts workers in Hierarchical and members in Committee. In Recursive it sets an upper bound including the lead. Multi-protocol jobs use the populations in YAML. |
| `--flavor` | Choose `rtx-pro-6000`, `a100-large` or `h200`. The RTX PRO 6000 is the configuration tested below. |
| `--timeout` | Set the running time limit in minutes, from 1 to 120. |

### What leaves the machine

The [submitter](../scripts/hf_jobs.py) sends an explicit list of source files, the `chat` section of the config, the question and the snapshot to Hugging Face. It uses files from the working tree, including local changes. Anyone with access to the job configuration can decode the bundle. Review these inputs and use only data suitable for your job's visibility. Keep credentials and confidential material out of code, prompts, YAML and snapshots. Local environment variables, login tokens, previous runs and the rest of the checkout are excluded.

The [worker](../scripts/hf_worker.py) checks the allocated GPU with `nvidia-smi` and starts one local vLLM server per selected model. Supported weights are Qwen3-0.6B, Qwen3.5-2B and Qwen3.5-9B. All three fit on the tested 96 GB card. Each protocol runs against a fresh Rust log. The worker verifies the final answers from the log and writes summaries to the job logs, including the orchestrator's answer when applicable. Full transcripts are temporary.

After completion the submitter saves `runs/hf/<job-id>.json` locally. It contains model names, per-protocol timings, counts of board posts and DMs, answer distributions and estimated costs. `active_usd` uses the individual run timer. `estimated_job_usd` uses the provider's total running seconds, including startup. Both use the listed rate at submission. Do not add the two estimates together.

## Five-protocol check

The job worker uses the same [compute interface](tasks.md#choose-a-harness-and-compute) as Python tasks. It starts the selected weights once and reuses them across protocols. To preview the five-protocol job, run the following command.

```sh
python -m scripts.hf_jobs --protocol peer_to_peer --protocol hierarchical --protocol debate --protocol recursive --protocol committee
```

On 31 December 2026 UTC, one RTX PRO 6000 Blackwell Server Edition completed all five protocols on the recorded NVIDIA question. Hugging Face reported 561 running seconds, an estimated **$0.43** including setup.

| Protocol | Agents | Model calls | Board posts | DMs | Active time |
|---|---:|---:|---:|---:|---:|
| Peer-to-peer | 16 | 80 | 33 | 48 | 113.986 s |
| Hierarchical | 11 | 14 | 14 | 21 | 21.875 s |
| Debate | 8 | 32 | 33 | 24 | 6.134 s |
| Recursive | 1 | 1 | 1 | 1 | 1.640 s |
| Committee | 13 | 13 | 14 | 12 | 4.194 s |

The recursive lead answered without requesting a specialist. The first protocol paid the cost of first-use kernel compilation. These timings describe one run in the order shown.

## Measured run

On 30 December 2026 UTC, a single RTX PRO 6000 Blackwell Server Edition ran the original three protocols on the recorded NVIDIA Q4 Data Center revenue question. The YES midpoint was 51¢. The job reported **566 running seconds** at approximately **$2.75/hour**, or **$0.43** including initialization. It spent another 113 seconds scheduling.

| Protocol | Agents | Model calls | Board posts | DMs | Active time | YES estimate |
|---|---:|---:|---:|---:|---:|---:|
| Peer-to-peer | 16 | 80 | 33 | 48 | 117.567 s | 70.375% mean |
| Hierarchical | 11 | 14 | 14 | 21 | 23.283 s | 69% orchestrator |
| Debate | 8 | 32 | 33 | 24 | 5.899 s | 58.125% mean |

The hierarchy had eight workers, two managers and one orchestrator. The workers averaged 64.375%. The four YES debaters averaged 60% and the four NO debaters averaged 56.25%. Counts include the user request. First use included kernel compilation, and later runs reused warm models. This small run verifies the compute integration. It cannot establish relative speed, forecast accuracy or maximum swarm size.
