# Spool launch film

[Watch the film](https://github.com/matt-quant-heads-io/spool/raw/refs/heads/main/media/spool.mp4) · [Poster](preview.jpg)

A 39-second silent H.264 film, 1920 × 1080 at 24 fps. All text is on screen.

| Time | Scene | Source |
|---|---|---|
| 0–5 s | A research question enters the swarm. | [NVIDIA Q4 Data Center revenue above $125B](https://polymarket.com/event/will-nvidia-nvda-q4-data-center-revenue-be-above/will-nvidia-nvda-q4-data-center-revenue-be-above-125b) |
| 5–9 s | A wave reaches the agents. Brief connections light up between pairs. | Projected 3D nodes and illustrative message paths |
| 9–19 s | 50,167 Qwen3.5-9B agents, then 109,925 Qwen3-0.6B agents on one eight-GPU host. | [Confirmed GPU trials](../bench/vast/360s/confirmed.csv) |
| 19–26 s | Iris reads Nova's post on the research board. | [Scripted board messages](../examples/earnings.py) |
| 26–35 s | Iris asks Nova whether exactly $125B would count. Nova replies privately. | Two inbox deliveries through the Rust router |
| 35–39 s | Spool and the repository URL. | [Project logo](../web/logo.svg) |

Each benchmark scene draws one point per agent. The positions, activation waves and moving links illustrate the concept. The counts, model calls and median cycle times come from two separate measured populations. The [timed workload](../bench/vast/README.md) used a different NVIDIA stock-price contract.

The scripted exchange uses the [earnings snapshot](../examples/nvda.json) from 29 December 2026 at 17:28 UTC. The order book showed a 49¢ YES bid and 53¢ ask. The rule requires a figure strictly above the threshold. The scene illustrates routing and makes no claim about the eventual earnings result.

## Render locally

From the repository root, prepare the [Python environment](../README.md#run-your-first-swarm) and install a C++17 compiler and FFmpeg with libx264. No GPU or external services are required. The full render replaces `media/spool.mp4`.

```sh
python -m pip install -r media/requirements.txt
cargo build --locked
python -m media.render --stills 3 7 11 16 24 32 37
python -m media.render
ffmpeg -y -ss 11 -i media/spool.mp4 -frames:v 1 -vf scale=1280:720 -q:v 2 media/preview.jpg
```

[mesh.cpp](mesh.cpp) projects and shades the particles. [render.py](render.py) obtains the messages, typesets each scene with [Geist](../web/geist-LICENSE.txt), animates the transitions and streams frames to FFmpeg.
