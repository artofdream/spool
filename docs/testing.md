# Testing Spool

Run `bash scripts/test.sh` from the checkout after [installing the test dependencies](../CONTRIBUTING.md#local-checks). This is the same command the [workflow](../.github/workflows/ci.yml) runs on pull requests and pushes to `main`.

The suite uses the compiled Rust router, local HTTP servers, temporary files and headless Chromium. Market data comes from recorded or synthetic responses. Models return scripted answers. Dependency installation and initial Rust builds can require a network connection. The tests need no paid services.

## What a passing run checks

| Area | Expected behavior |
| --- | --- |
| [Public API](../tests/test_compatibility.py) | Both the original string and URL interface and the typed protocol, harness and compute interface produce the expected results for a text task and a Polymarket task. All five built-in protocols and [Relay](../examples/relay.yaml) run through both paths. |
| [Research](../tests/test_research.py) | Solo estimates use the same per-agent seeds as peer review. Solo answers stay out of peer prompts, messages and the final distribution. |
| [Router](../src/protocol.rs) and [gateway](../tests/test_gateway.py) | Delivery permissions, cursors, budgets, atomic rejection, durable writes, shared model slots, failed requests, cancellation and process termination work through the production paths. |
| [Market data](../tests/test_market_data.py) | Contract selection, quote identity, history, rate limits, cancellations and snapshot integrity hold. A burst of 1,000 readers shares one book request and one history request after discovery. |
| [MCP](../tests/test_bridge_cli.py) | A real bridge and four stdio launchers handle every built-in protocol. The Python MCP client checks discovery, identity, private messages, result ownership and shutdown. |
| [Chat and dashboard](../tests/test_demo.py) | Saved runs can be reopened. Concurrent submissions, damaged logs, provider errors and summary failures are handled. [Chromium](../tests/browser.py) submits all five protocols and follows a board author into an inbox on a phone-sized screen. |
| [Compute](../tests/test_compute.py) and [commands](../tests/test_cli.py) | Local startup and cleanup, provider configuration, job packaging, simulated GPU sweeps, capacity confirmation and report generation are checked. CI also recomputes the [published capacity table](../bench/vast/360s/confirmed.csv) from the checked-in logs. |

The command also runs the incident, composition, recursive composition and earnings examples. It checks combined statement and branch coverage at **90% for `spool/`** and **88% for `spool/` and `scripts/` together**. Coverage measures Python executed in the test processes. Rust, browser JavaScript, examples and standalone subprocesses have behavioral checks outside that percentage.

## Focused checks

Build once before selecting tests. Individual commands use `target/debug/spool` by default. Set `SPOOL_BIN` to select another build.

```sh
cargo build --locked
cargo test --locked
python -m unittest -v tests.test_compatibility tests.test_scale
python -m unittest -v tests.test_bridge_cli
python -m unittest -v tests.browser
```

`python -m unittest discover -s tests -v` runs the Python suite without the browser. Some MCP tests skip when the optional dependency is absent. The full script requires both dependencies and always exercises 128 peers in its scale check. To locate uncovered Python paths after a full run, use the following command.

```sh
COVERAGE_FILE=target/tests.coverage python -m coverage report -m
```

## Reproduce the 109,000-agent check

Select **Actions → Test Spool → Run workflow** on GitHub to run the standard checks plus the separate scale job. To run only the scale check on Linux, use a release build.

```sh
cargo build --release --locked
SPOOL_BIN="$PWD/target/release/spool" SPOOL_TEST_PEERS=109000 \
  python -m unittest -v tests.test_scale
```

The [scale test](../tests/test_scale.py) runs the recorded NVIDIA question through `Swarm.run`. It checks all 109,000 votes, 545,000 scripted model calls and 545,001 log entries. Those entries include the original question, 109,000 research posts, 327,000 direct messages and 109,000 final answers. It checks the eight-person boards, cross-board relays and return addresses of replies, then reloads the result after inference and the router shut down. Temporary files are removed at the end. For smaller runs choose a multiple of eight, at least 16.

## Changing an existing contract

[The compatibility fixture](../tests/fixtures/contracts.yaml) records observable behavior at [5886faa](https://github.com/matt-quant-heads-io/spool/commit/5886faa458e09319e520d602f108adaa39b12de5). It fixes eligible voters, models, model calls, tool usage and traffic by channel and message type. The tests compare paired requests by model and seed, allowing concurrent work to finish in any order.

For a bug fix, demonstrate the failure on the old behavior and keep the regression test. When changing a default intentionally, explain the user-visible change in the pull request and review the affected fixture entries individually. Preserve a case covering the previous API when it remains supported.

## Live release checks

Scripted responses make call counts repeatable. They cannot measure model quality, real GPU throughput, cloud availability or changes to an external application. For releases affecting those paths, separately verify the [native harness clients](clients.md#check-a-connection), [Hugging Face Jobs](huggingface.md) or [hardware benchmarks](../bench/vast/README.md) as appropriate. Paid jobs require a separate launch. Keep credentials and raw private logs out of shared reports.
