# Spool capacity measurements

These measurements cover a complete swarm cycle on a single machine. Each count is a lower bound demonstrated three times at the same concurrency. The 360-second deadline applies to the entire population. A trial passes only when every agent finishes.

## Results from 29 December 2026

| Host | Model | Agents per swarm | Slots per GPU | Median (s) | Slowest (s) | Calls/s | Cost per 1k |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 WS | Qwen3-0.6B | 38,003 | 512 | 325.67 | 332.76 | 233.39 | $0.0051 |
| RTX PRO 6000 WS | Qwen3.5-2B | 13,227 | 512 | 323.51 | 331.77 | 81.77 | $0.0148 |
| RTX PRO 6000 WS | Qwen3.5-9B | 4,008 | 256 | 326.00 | 326.26 | 24.59 | $0.0488 |
| H100 SXM | Qwen3-0.6B | 19,496 | 512 | 296.66 | 302.04 | 131.44 | $0.0200 |
| H100 SXM | Qwen3.5-2B | 12,144 | 512 | 336.49 | 349.79 | 72.18 | $0.0322 |
| H100 SXM | Qwen3.5-9B | 5,975 | 512 | 290.12 | 291.35 | 41.19 | $0.0654 |
| 8 × H200 | Qwen3-0.6B | 109,925 | 512 | 328.61 | 348.52 | 669.02 | $0.0294 |
| 8 × H200 | Qwen3.5-2B | 57,039 | 512 | 280.44 | 290.14 | 406.79 | $0.0575 |
| 8 × H200 | Qwen3.5-9B | 50,167 | 512 | 324.38 | 324.70 | 309.31 | $0.0654 |

Cost per 1k estimates the cost per 1,000 agents at one cycle every six minutes. It uses the GPU and disk rate at rental time, multiplied by 0.1 hours and divided by the measured population in thousands. It excludes setup, data transfers and idle time between cycles.

The 27 confirmation runs completed 929,952 agent cycles, 1,859,904 model calls, 1,859,904 sends and 1,859,904 reads. No confirmation required an extra model call.

[Open the interactive comparison](report.html) or [download the confirmed trials as CSV](360s/confirmed.csv). Each run file includes GPU inventory, concurrency probes, model call counts, p95 latency, token usage, tool counts and confirmation attempts. Times are in seconds unless marked otherwise. The recorded median call rate includes time spent exchanging messages.

* [RTX PRO 6000 Blackwell Workstation Edition](360s/rtx-pro-6000.jsonl) used one GPU with 97,887 MiB and 16 effective CPU cores on a Threadripper PRO 9955WX.
* [H100 SXM](360s/h100.jsonl) used one GPU with 81,559 MiB and 26 effective CPU cores on a Xeon Platinum 8480+.
* [Eight H200s](360s/8xh200.jsonl) used 143,771 MiB per GPU and 192 effective CPU cores on a Xeon Platinum 8568Y+ host. One independent replica ran on each GPU.

Host resources, drivers and rental conditions differ. These numbers include Python orchestration, the Rust gateway, local HTTP, vLLM inference, delivery and log writes. They cannot isolate GPU speed. A short run can pass at a higher count than the three-run result. An extensive search could find other passing counts.

## Workload

All machines replayed the same [NVIDIA Polymarket snapshot](../market.json), market 7966875. Market discovery, model download, engine startup and warmup happened outside the timer. The Python harness read price, depth and history once per agent through the replay provider. There were no live external API calls during timing.

Each agent made a first forecast, posted it to a shared board and sent its observation to two neighbors. After the exchange barrier, each agent read its inbox and up to eight board posts before making a final forecast. This amounts to two model decisions, two sends and two reads per agent. The six research roles repeat across distinct agent IDs. The host schedules tools and enforces the protocol. The model generates an integer probability and a reason of up to 64 ASCII characters using vLLM constrained generation. Forecast accuracy and autonomous tool selection were outside this test.

All checkpoints ran in BF16 with a 2,048-token context, thinking disabled, prefix caching enabled, and a 96-token output budget. The image was `vllm/vllm-openai:v0.22.1`. The following Hugging Face revisions were used.

| Model | Revision |
|---|---|
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |

## How the population was selected

After a warmup of eight agents per GPU, Spool ran 1,024 agents per GPU at 128, 256 and 512 in-flight requests per replica. Each probe ran once, in that order, so compilation and warm caches can affect the choice. The fastest passing probe supplied an initial count targeting 324 seconds. The runner could increase it if the first attempt took under 288 seconds. A timeout reduced the population and restarted confirmation. The search stopped at three consecutive passes or a ceiling of 250,000 agents. Counts in the table come from the complete timed trials.

Reproduce the sweep on each Linux GPU host after the [build and environment setup](../../docs/guide.md#run-the-gpu-matrix). Select exactly the target devices if others are present.

```sh
python -m scripts.gpu_pilot rtx-pro-6000 --deadline 360 --maximum 250000 --slots 128 256 512
python -m scripts.gpu_pilot h100 --deadline 360 --maximum 250000 --slots 128 256 512
python -m scripts.gpu_pilot 8xh200 --deadline 360 --maximum 250000 --slots 128 256 512
```

Recheck the recorded results locally without GPUs from the repository root.

```sh
python -m scripts.pilot_report bench/vast/360s/{rtx-pro-6000,h100,8xh200}.jsonl
```

## Interrupted runs and serving changes

The [earlier 120-second pilot](120s/) has a separate partial dataset. Its counts came from smaller concurrency probes and a different time budget. That pilot ended when the target changed. Its eight-GPU host used H200 NVLs. The two H100 files denote different hosts. Only the 360-second results are used above.

Initial setup attempts exposed vLLM's numeric GPU index requirement, invalid small-model output and the need to raise a file descriptor limit. A failed connection during the message exchange led to a longer server keep-alive. No failed setup or probe is counted as a passing capacity result.

For 2B, both Hopper hosts showed stalls with the default backend. This is consistent with a [reported FlashInfer problem](https://github.com/flashinfer-ai/flashinfer/issues/3986). We did not obtain a GPU trace to establish the exact cause. We kept the successful 0.6B runs, restarted on matching host specifications and selected Triton for Qwen3.5 Gated DeltaNet prefill. The RTX ran with vLLM's automatic selection. The H100 and H200 files therefore each have a second host record before the Triton trials. The current runner uses the longer keep-alive and explicitly selects Triton for Qwen3.5.
