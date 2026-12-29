# Spool launch film

[Watch the film](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4) · [Poster](preview.jpg)

A 60-second silent H.264 film, 1920 × 1080 at 24 fps.

| Time | Scene |
|---|---|
| 0–9 s | The [NVIDIA earnings question](https://polymarket.com/event/will-nvidia-nvda-q4-data-center-revenue-be-above/will-nvidia-nvda-q4-data-center-revenue-be-above-125b) enters the swarm. Temporary connections light up between agents. |
| 9–19 s | Separate meshes show 50,167 Qwen3.5-9B agents and 109,925 Qwen3-0.6B agents on eight H200s. |
| 19–26 s | The table compares three model sizes on one RTX PRO 6000 WS, one H100 SXM and eight H200s. |
| 26–39 s | Iris reads Nova’s board post and privately asks if exactly $125B counts. These [scripted messages](../examples/earnings.py) travel through the Rust router. |
| 39–46 s | A measured run with 10,000 Qwen3.5-2B agents produced 30,000 direct messages and 20,001 board messages. |
| 46–51 s | One dot represents each final answer. Color groups the estimates above, at and below 50% YES. |
| 51–56 s | The dots form the Spool symbol as the film shows the prorated machine cost. |
| 56–60 s | Spool and the repository URL. |

## What the numbers measure

**GPU comparison.** Each mesh draws one point per agent. Positions and moving links illustrate communication. Each [table entry](../bench/vast/360s/confirmed.csv) is a population that completed three consecutive runs. The bars compare hosts within each model column. The [capacity benchmark](../bench/vast/README.md) used a separate NVIDIA stock price contract and two model calls per agent per cycle.

**Earnings example.** The [research run](../docs/research.md) used a Polymarket snapshot from 29 December 2026 at 19:59:23 UTC. Its 46¢ YES bid and 53¢ ask gave a 49.5¢ midpoint. The same prices appear in the scripted exchange. The settlement rule requires Q4 FY2027 Data Center revenue strictly above $125 billion.

Each agent sent a research post to a board, forwarded it privately to an agent on another board, asked a board author a question, received a reply and published a final answer. Some authors answered several questions. The three private message types each accounted for 10,000 sends. The boards held 10,000 initial posts, 10,000 final answers and one user request.

The average YES estimate was 64.81%. All agents shared a model and the same market data. The distribution describes the swarm’s forecasts. Measuring accuracy requires a resolved outcome.

**Machine cost.** Four RTX PRO 6000 Blackwell Server Edition GPUs shared one host. The experiment took 206.66 seconds including the 10,000 solo reviews used for comparison, for 60,000 model calls in total. The host rate already covers all four GPUs.

```text
$6.9777778 per hour × 206.66 seconds ÷ 3,600 seconds per hour ≈ $0.40
```

The estimate covers active experiment time. Setup, idle time and data transfers are excluded. The [recorded figures](nvidia.json) contain no individual messages or rental identifiers.

## Render locally

From the repository root, prepare the [Python environment](../README.md#run-your-first-swarm) and install a C++17 compiler and FFmpeg with libx264. The render uses the committed aggregates and needs no GPU, network access or API keys. The full render replaces `media/spool.mp4`.

```sh
python -m pip install -r media/requirements.txt
cargo build --locked
python -m media.render --stills 3 7 11 16 23 30 37 43 48 54 59
python -m media.render
ffmpeg -y -ss 11 -i media/spool.mp4 -frames:v 1 -vf scale=1280:720 -q:v 2 media/preview.jpg
```

[mesh.cpp](mesh.cpp) projects and shades the particles. [render.py](render.py) obtains the demo messages, typesets the scenes with [Geist](../web/geist-LICENSE.txt) and streams frames to FFmpeg. To inspect totals from a compatible local research run, use [aggregate.py](aggregate.py) with the entire host’s hourly rate. Keep the source logs private.

```sh
python -m media.aggregate runs/nvidia-study --hourly-usd 6.977777777777778
```
