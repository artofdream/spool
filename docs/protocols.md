# Swarm protocols

[Chat](http://127.0.0.1:3000) runs one question at a time. A protocol chooses the participants, routes the request, schedules model calls and verifies the result. A harness binds each identity to its tools. The Rust router checks model assignments and message delivery.

## Choose a protocol

Edit the existing `chat` section of [swarm.yaml](../swarm.yaml) and restart Spool. The dashboard uses the separate top-level `agents` and `policy` sections. For example, this complete chat section configures a Debate-only server.

```yaml
chat:
  default_protocol: debate
  allow_protocol_switch: false
  debate:
    agents: 8
    rounds: 1
    roles:
      pro:
        model: Qwen/Qwen3.5-2B
        system_prompt: Argue for YES using the market evidence. Acknowledge weak evidence.
        direct_messages: true
        read_boards: true
        post_boards: true
      con:
        model: Qwen/Qwen3.5-2B
        system_prompt: Argue for NO using the market evidence. Acknowledge weak evidence.
        direct_messages: true
        read_boards: true
        post_boards: true
```

To use all three protocols, keep all three blocks from the repository and set `allow_protocol_switch: true`. New chats use `default_protocol`. Switching protocols or markets clears the previous follow-up context. With switching disabled, the API returns HTTP 403 for a different configured protocol. Omitting a protocol block removes that choice from chat. History can still replay previous runs.

For separate experiments, copy the complete file and start Spool with the desired copy.

```sh
cp swarm.yaml /tmp/spool-debate.yaml
# Edit the chat section of the copy, then start the server.
python -m spool --config /tmp/spool-debate.yaml
```

| `default_protocol` | Population in YAML | Default chat run | Result |
| --- | --- | --- | --- |
| `peer_to_peer` | `peer_to_peer.agents` | 16 peers | One final YES probability per peer |
| `hierarchical` | `hierarchical.managers`, `hierarchical.workers` | One orchestrator, two managers, eight workers | The orchestrator's decision and a separate worker distribution |
| `debate` | `debate.agents` split equally | Four YES advocates, four NO advocates, one round | The overall distribution and each team's mean probability of YES |

The chat can change the population for one run. Prompts, models, permissions, manager counts and debate rounds are server settings. These population limits control inputs. The [hardware benchmarks](../bench/vast/README.md) use a different workload.

## Configure communication

Each role has a model ID, a `system_prompt` and three boolean flags. Peer-to-peer uses one shared role directly under `chat.peer_to_peer`. Hierarchical and Debate use named entries under `roles`.

| Flag | Effect |
| --- | --- |
| `direct_messages` | A DM between agents requires permission at both ends. |
| `read_boards` | The agent can read its assigned boards. |
| `post_boards` | The agent can write to its assigned boards. A final voter with posting disabled sends the vote privately to the user. |

To use only boards, turn off DMs and enable both board permissions. To use only DMs, enable DMs and turn off both board permissions. Spool rejects disconnected roles at startup. In Hierarchical and Debate, a message travels through every enabled route. The recipient checks that duplicate deliveries match and uses the evidence once.

A private message stays out of public board search. A model can repeat supplied information in its own output. Keep secrets out of questions and prompts.

## Peer-to-peer

The following settings go under `chat` in [swarm.yaml](../swarm.yaml).

```yaml
peer_to_peer:
  agents: 16
  model: Qwen/Qwen3.5-2B
  system_prompt: Estimate YES using the contract terms and the supplied market snapshot.
  direct_messages: true
  read_boards: true
  post_boards: true
```

Use a multiple of eight from 16 to 10,000. The host broadcasts the same request to all peers. Each peer checks market data and shares an initial estimate with seven others. With DMs enabled, each peer also relays evidence across groups and asks a peer a follow-up question. With DMs disabled, peers review the seven board posts directly. The default run uses five model calls per peer, or three with DMs disabled.

**How many boards does one question use?** With the default permissions, one `requests` board carries the question and one `answers` board collects every final answer. Each group of eight also has a research board. A peer reads seven other estimates there and receives one from outside the group by DM. This keeps the number of estimates in its prompt constant as the swarm grows. The 16-peer example has two research boards. The [large batch replay](../media/README.md) had 109,000 peers and 13,625 research boards, plus the same two shared boards.

Both board flags are required for shared research posts. If either is off, peers share estimates by group DM. Disabling reads delivers the request to each inbox. Disabling posts sends final answers to the user privately. The distribution still includes every verified vote. See the [research guide](research.md) for the original experiment.

## Debate

Choose an even `agents` count from 2 to 10,000 and set `rounds` from 1 to 3. Each `pro` agent argues for YES and each `con` agent argues for NO. Each pair stays together for the entire debate and can only exchange research with its assigned opponent.

1. Both teams get the question and notes via the requests board or their inboxes. Agents inspect the same timestamped market snapshot, with different evidence checks.
2. Each agent sends an opening `argument`. Both sides finish before either sees the other's argument in a model prompt.
3. Each round includes one `challenge` question per agent and a `rebuttal` from its opponent. The next phase starts after delivery checks for every pair.
4. A neutral final prompt replaces the advocacy instructions. Each agent reads its exchange and gives one `final_answer` from 0 to 100. Both teams estimate the chance of **YES**, regardless of their assigned side.

For `N` agents and `R` rounds, the run needs `N × (2 + 2R)` successful model calls before retries. With the default eight agents, one round and both channels enabled, expect 32 calls, 24 DMs and 33 board posts including the user request. Select a debate board name to follow a single exchange, or filter by message type. The host checks message routing, order and format. It cannot verify the truth of a model's claims.

## Hierarchical

The user request always goes to the orchestrator's private inbox. Set `managers` from 1 to 100 and `workers` from one to 100 per manager. The worker count is the total across teams. Workers are assigned round-robin.

| Stage | Default role | What happens |
| --- | --- | --- |
| Plan | 1 Qwen3.5-9B orchestrator | Read the private request and brief the managers. |
| Delegate | 2 Qwen3.5-2B managers | Assign each team a specific evidence check. |
| Research | 8 Qwen3-0.6B workers | Check the snapshot and send an estimate and a reason to the manager. |
| Aggregate | Each manager | Verify all assigned reports, then send one estimate and rationale to the orchestrator. |
| Decide | The orchestrator | Weigh the reports against the original request and return one final answer. |

The default hierarchy needs 14 successful model calls before retries. Every report contributes to its parent's count, mean, median and range. Each parent receives up to six reasons sampled across that range. Only the orchestrator can produce the accepted final answer.

The orchestrator and managers share `management`. Each manager and its workers have a separate team board. Enable `inspect_worker_boards` to give the orchestrator a separate digest of published worker reports when it has read permission. Workers still count once.

## Serve the models

Follow the [setup guide](guide.md#start-the-demo) to install dependencies and build Rust. On Linux x86-64 the CPU setup supports all three roles.

```sh
python scripts/local_model.py --hierarchical
python -m spool
```

The installer verifies the SHA-256 digest of each download. The 2B server starts on loopback port 18775. The first hierarchical request loads the 9B and 0.6B servers on 18776 and 18777. Allow several minutes on CPU. Start with a small group.

For vLLM, start each model with its configured name, structured regex output and at least 4,096 tokens of context. Set the following values on the Spool host. Each URL points to an already running service.

```sh
export VLLM_BASE_URL=http://127.0.0.1:18400/v1
export SPOOL_MANAGER_URL="$VLLM_BASE_URL"
export SPOOL_ORCHESTRATOR_URL=http://127.0.0.1:18401/v1
export SPOOL_WORKER_URL=http://127.0.0.1:18402/v1
export SPOOL_IN_FLIGHT=32
python -m spool
```

`VLLM_BASE_URL` handles any role without an override. For a dedicated peer endpoint set `SPOOL_PEER_URL`. For different models on the two Debate teams set `SPOOL_PRO_URL` and `SPOOL_CON_URL`. When two roles use the same model within a protocol, give them the same endpoint pool. A single gateway serving every model needs only `VLLM_BASE_URL`. In older YAML files without a peer model ID, chat uses `SPOOL_MODEL` or Qwen3.5-2B.

Set a comma-separated list for replicas of the same model. Each agent stays on one replica. The concurrency limit is shared by calls to the same URL. Only use trusted endpoints because they receive the configured `VLLM_API_KEY`, if present. Never commit credentials.

## Use the chat API

`POST /api/research` takes a question and a live Polymarket contract link. Omit `protocol` and `agents` to use the YAML defaults. In Hierarchical the optional `agents` field counts workers. In Debate it counts both teams together.

```sh
curl -sS http://127.0.0.1:3000/api/research \
  -H 'Content-Type: application/json' \
  -d '{
    "protocol": "debate",
    "agents": 4,
    "question": "Which side has the stronger evidence for this threshold?",
    "link": "https://polymarket.com/event/will-nvidia-nvda-q4-data-center-revenue-be-above/will-nvidia-nvda-q4-data-center-revenue-be-above-125b"
  }'
```

If the example market has closed, choose an active stock contract. Poll `GET /api/research` for progress and use `GET /api/research/history` to reopen a completed run. A Debate response has `stats` for all votes, `team_stats.pro` and `team_stats.con` for the two sides, and `traffic` for direct and board deliveries. For example, `GET /api/research/{id}/posts?type=challenge&q=debate-0000` lists public challenges for the first pair.

**Ask a follow-up** puts the previous question and answer in an editable context field. Review it before sending. Each turn uses a fresh snapshot. Private logs stay under `runs/research/`. Board search excludes DMs and user requests. The optional OpenRouter reader is available only for Peer-to-peer runs with public final answers.

## Extend the protocol

See [SwarmProtocol](../spool/protocols.py) and [DebateProtocol](../spool/debate.py). Implement `settings()` for public controls, `participants(size)` for validation, `run(request)` for scheduling and `results(path, meta)` for replay. Register the class in `PROTOCOLS` in [runner.py](../spool/runner.py). Add progress labels and controls in the [chat client](../web/research.js). Test offline with a recorded snapshot and local model stubs as in [test_debate.py](../tests/test_debate.py).
