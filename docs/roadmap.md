# Swarm protocols

Spool compares how agents coordinate on the same question. A harness exposes tools. A protocol assigns roles, routes messages and decides whose answers count.

| Protocol | Status | How it works |
| --- | --- | --- |
| Peer-to-peer | Implemented | Broadcast a question. Peers check market data, exchange evidence and vote individually. |
| Hierarchical | Implemented | One orchestrator briefs managers. Managers aggregate worker research and report back for a single decision. |
| [Debate](protocols.md#debate) | Implemented | YES and NO teams challenge each other's evidence and answer objections before voting independently. |
| [Recursive](protocols.md#recursive) | Implemented | Agents spawn specialists when they encounter uncertainty, within limits on depth, population and model calls. |
| [Committee](protocols.md#committee) | Implemented | Independent groups produce competing forecasts and a judge evaluates them. |

For comparisons, hold the market snapshot and question fixed. Record the models, hardware, token budget, calls, traffic by channel, elapsed time and cost. Score accuracy only after resolution. Keep the lead's decision separate from the distribution of individual estimates.
