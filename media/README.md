# One question for 109,000 agents

[Watch the film](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4) · [Poster](preview.jpg) · [Run data](nvidia.json) · [Hardware table](../bench/vast/360s/confirmed.csv)

This 24-second silent film follows a single Polymarket question. [Will NVIDIA (NVDA) Q4 Data Center revenue be above $125B?](https://polymarket.com/event/will-nvidia-nvda-q4-data-center-revenue-be-above/will-nvidia-nvda-q4-data-center-revenue-be-above-125b)

| Time | Scene |
|---|---|
| 0–2 s | A user asks the NVIDIA earnings question. |
| 2–6 s | Animated diagrams show Peer-to-peer, Hierarchical and Debate. The user selects Peer-to-peer. |
| 6–8 s | The question enters the mesh and lights up the paths between agents. |
| 8–11 s | Each point represents one Qwen3-0.6B agent. The timer and cost cover all 109,000 agents. |
| 11–16 s | A blue pulse carries a private question. The violet reply returns to Agent 07, whose YES estimate goes from 95% to 70%. The full run logged 327,000 direct messages and 218,001 board posts. |
| 16–20 s | The points split according to whether agents raised, kept or lowered their estimates. |
| 20–24 s | Each number in the closing table is the number of agents in one swarm on the listed GPU host and model. |

## What the numbers measure

**The earnings run.** The recorded swarm used the [Peer-to-peer protocol](../docs/protocols.md#peer-to-peer). The [research harness](../spool/research.py) used a shared Polymarket snapshot from 29 December 2026 at 23:12:22 UTC. The YES bid was 47¢ and the ask was 53¢. The contract requires Q4 FY2027 Data Center revenue strictly above $125 billion. The agents could consult market prices, depth, history and settlement terms. They had no web search.

The host ran eight RTX PRO 6000 Blackwell Workstation Edition GPUs with [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) in BF16 on vLLM 0.22.1. The experiment called `discuss` directly with 109,000 agents, 512 slots per replica, 4,096 tokens of context and seed 102729. The chat protocol used five model calls per agent, with `control_run=False` to omit a separate solo comparison. See the [research guide](../docs/research.md) for smaller runs.

**The exchange.** Two speech bubbles follow projected nodes on the rotating mesh. The dialogue paraphrases one sampled follow-up between agents on the same research board. The short agent IDs are aliases. The before-and-after estimates match the run. Positions and paths illustrate how the messages travel. The raw inbox logs stay private.

**Traffic.** The protocol schedules one research post, one private forward to another board, one private follow-up and one final answer per agent. Each follow-up gets a private reply. The models choose which board authors to ask. The log contained 109,000 question and reply pairs involving 71,724 distinct authors. Each board post counts once, regardless of how many agents read it. The 218,001 board messages include the user’s original question.

**Revisions.** Of the 109,000 paired estimates, 12,390 rose, 8,180 fell and 88,430 stayed the same. That gives 20,570 revisions (18.87%). Only two crossed from strictly above 50% to strictly below it. Changes to or from exactly 50% count as revisions but do not switch sides.

The mean YES estimate went from 83.78% to 84.87%. All agents shared a model and a market snapshot. The change alone cannot establish whether the messages caused it or improved accuracy. In [nvidia.json](nvidia.json), the six columns of each `movement_by_final_bin` row correspond to final estimates of 0–50, 51–60, 61–70, 71–80, 81–90 and 91–100 percent. The renderer uses the row totals to size the three particle streams.

**Machine cost.** The active timer covers router startup through validation of all final answers. The hourly rate includes the entire host and allocated disk. The cost shown is prorated from the measured runtime.

```text
381.499 seconds × $13.433333 per hour ÷ 3,600 seconds per hour ≈ $1.42
```

Including the market fetch, board setup and writing results took 383.718 seconds ($1.43). The longer interval from rental start to confirmed release, including provisioning, vLLM startup, auditing and collection, cost an estimated $2.81. All figures exclude transfers.

**Hardware comparison.** The closing [capacity benchmark](../bench/vast/README.md) used a different NVIDIA stock price contract and two model calls per agent. Each cell is an agent population that completed three consecutive runs. The bars compare hosts within each model column. The 109,925 figure belongs to that benchmark on eight H200s. The earnings run used 109,000 agents on eight RTX PRO 6000 workstations.

## Render locally

The renderer uses [Geist](../web/geist-LICENSE.txt), a C++17 compiler and FFmpeg with libx264. It reads the two committed datasets and needs no model, GPU, API key or network connection after setup. From the repository root, run the following commands. The full render replaces `media/spool.mp4`.

```sh
python -m pip install -r media/requirements.txt
python -m media.render --stills 1 3.5 5.7 7 9 12.5 13.8 14.8 17.5 22
python -m media.render
ffmpeg -y -ss 9 -i media/spool.mp4 -frames:v 1 -vf scale=1280:720 -q:v 2 media/preview.jpg
```

[networks.py](networks.py) animates the three protocol diagrams. [mesh.cpp](mesh.cpp) projects and shades the particles. [render.py](render.py) lays out each scene and streams the frames to FFmpeg. [aggregate.py](aggregate.py) computes anonymous counts from an existing local research run or its compact audit export. Keep the source logs private and supply the hourly rate for the entire host.

```sh
python -m media.aggregate runs/nvidia-study --hourly-usd 13.433333333333332
```
