# ShieldMM

**A market-making agent built to stay profitable and bounded while other traders try to exploit it, plus the
exchange simulator, adversaries and statistical harness that prove it.**

[![CI](https://github.com/uthrahh/shieldmm/actions/workflows/ci.yml/badge.svg)](https://github.com/uthrahh/shieldmm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Runtime dependencies](https://img.shields.io/badge/runtime%20dependencies-0-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A market maker earns the spread by always quoting a price to buy and a price to sell. Its enemies are the
traders on the other side who know more than it does: informed traders, toxic order floods, spoofers who fake
liquidity, and manipulators who push the price to make it quote badly. ShieldMM is an Avellaneda–Stoikov
market maker with seven online defences that learn, from trades alone, how dangerous each side of the book
is right now, and a risk gate that enforces hard limits whatever the strategy decides.

> Built for the Yubi Engineering Campus Challenge, **Problem 3: Adversarial Market-Making Agent**.
> The formal 800-word write-up is [`SUBMISSION.md`](SUBMISSION.md).

**Contents:** [Results](#results-at-a-glance) · [Quick start](#quick-start) · [How it works](#how-it-works) ·
[Trusting the numbers](#how-to-trust-the-numbers) · [Attacking my own agent](#attacking-my-own-agent) ·
[Project layout](#project-layout) · [Limitations](#limitations) · [Documentation](#documentation)

## Results at a glance

30 held-out seeds, 4,000-step episodes; no parameter was tuned on these seeds. Every number below is read from
`results/*_full.json` and re-checked by `tests/test_claims.py`.

| Question | Result |
|---|---|
| Head-to-head: all four makers trade in one book (total PnL; informed flow makes every maker lose) | ShieldMM **−1,709** · textbook AS −3,972 · fixed-spread −5,843 · AS-mid −6,331 |
| Markets no tuning run ever saw (`random_mix`): mean PnL / max drawdown | ShieldMM **3,796 / 228** · AS-mid 3,318 / 528 |
| Same markets: worst episode · kill-switch trips | **−1,185** vs −2,395 · **4** vs 19 |
| Against textbook Avellaneda–Stoikov | wins all 7 regimes (Holm-adjusted p < 0.05) |
| The worst manipulation attack an optimiser found | ShieldMM 1,136 → **+2,466** per episode (without D7: −1,956) |
| Re-searched against the hardened agent: does any attack pay? | **0 of 61**: the most damaging costs the attacker 79,666 per episode |
| Parameter robustness | each of 20 parameters ×0.5 / ×1.5 keeps ≥ 82% of PnL |
| Decision latency | `decide` p99 212 µs (pure Python) |

Where it does **not** win: alone in the market, plain AS-mid beats it in the toxic-burst regime, and a
fixed-spread maker wins three head-to-head regimes by carrying large inventory. Details in
[`SUBMISSION.md`](SUBMISSION.md) §6.

## Quick start

Requirements: Python 3.11+ (no third-party packages at runtime) **or** Docker.

```bash
make run                                   # or, with no make:
PYTHONPATH=src python3 -m yubi_mm run      # PowerShell: $env:PYTHONPATH="src"; python -m yubi_mm run
docker build -t shieldmm . && docker run --rm shieldmm
```

One command, under 3 minutes (about 50 s on a laptop). It evaluates four agents on six adversarial regimes plus
randomised out-of-sample markets, runs a head-to-head arena in one shared order book, benchmarks the matching
engine, and writes `results/report_quick.html`: open it in a browser for the leaderboard, paired confidence
intervals, equity, inventory, and quotes against the hidden fair value.

| Command | What it answers |
|---|---|
| `make test` | invariants, fuzzing, known-answer estimator tests, and the claims test |
| `make bench-full` | regenerates **every** published number (30 seeds; about 45 min) |
| `make arena` | head-to-head in one book, plus weaker ShieldMM variants swapped in, paired by seed |
| `make redteam` | momentum ignition against every agent: my hand-designed attack and the optimiser's worst find |
| `make exploit` | a competitor's optimiser: searches outside order flow for the worst attack, and asks whether it *pays* |
| `make validate` | is the simulator credible? Which stylized facts of real markets hold, which do not |
| `make sensitivity` | every key parameter ×0.5 and ×1.5, one at a time: plateau or knife-edge? |
| `make explain` | *why* did it quote that? Each quote attributed to the defence that set it |
| `python -m yubi_mm evaluate --latency 3 --maker-fee -20 --max-position 10 --tag live` | change venue rules from the command line, no code edits |

## How it works

```mermaid
flowchart TB
    subgraph W["Simulated venue (world.py)"]
        direction LR
        F["Order flow: noise, informed,<br/>spoofer, predator, manipulator"] --> X["Exchange: price-time book,<br/>self-trade prevention,<br/>integer accounting"]
        B["Background makers<br/>(lagged prices)"] --> X
    end
    subgraph S["ShieldMM (agent.py)"]
        direction LR
        E["Online estimators<br/>D1 D2 D3 D5 D6"] --> Q["Avellaneda–Stoikov quotes<br/>+ D4 inventory, D7 pull"]
    end
    R["RiskGate (risk.py): position cap,<br/>price collar, no-cross, kill-switch"]
    W -- "Observation: depth, tape, own fills, position" --> S
    S -- "Decision: bid / ask, optional IOC unwind" --> R
    R -- "orders, after latency" --> W
```

Each step: decisions that have finished travelling reach the venue **through the RiskGate**, re-checked against
the position at send time; background makers re-centre on a lagged price; adversaries and noise traders arrive;
then every agent sees an `Observation` and returns a declarative `Decision`.

The agent sets a reservation price r = f̂ − γσ²H·q and an Avellaneda–Stoikov half-spread, then applies:

| Defence | Threat | Mechanism |
|---|---|---|
| **D1** impact-adjusted fair value | informed flow, pushed prices | f̂ = mid + λ̂·OFI, with a signed λ̂ fitted by forgetting least squares |
| **D2** own markouts | being picked off | per-side spread add-on from post-fill markouts; decays, so it cannot lock itself out |
| **D3** toxicity score | toxic floods | VPIN-style z-score of executed volume: widen, shrink, then pull the side being hit |
| **D4** inventory control | inventory traps | skew, size shrink, IOC unwind near the cap |
| **D5** break-even spread | adverse selection | Glosten–Milgrom: half-spread ≥ E[mid move \| taker side], learned from *every* public trade |
| **D6** marginal-lot sizing | large informed sweeps | lot *k* only fills against takers of size ≥ *k*, so it is shown only while those leave edge |
| **D7** predicted-move pull | manipulation (momentum ignition) | no resting quote in the path of a move D1 forecasts |
| Feed guard | gapped, duplicate or crossed data | widen or pull; displayed depth is never read, so spoofed size cannot steer it |

D5 and D6 came from diagnosing head-to-head losses: rival makers split the harmless flow while informed sweeps
hit everyone at the touch, so the lever was size, not spread. D7 came from the attack optimiser below.

**Invariants**, enforced by the RiskGate and checked by fuzz tests: |position| ≤ cap even if every resting
quote fills; no crossed or self-locked quotes; a price collar; IOC orders only reduce risk; a drawdown
kill-switch that pulls, flattens, cools down and re-arms; cash, position and fees sum to zero; bit-for-bit
determinism.

## How to trust the numbers

1. **Seed discipline.** Parameters were searched on train seeds 1000–1005 only; every reported number uses
   disjoint seeds 0–29. `random_mix` draws a new market per seed from ranges no tuning run saw.
2. **Paired comparisons, corrected for multiple testing.** The latent price and all flow draws are independent
   of agent behaviour (tested), so agent A − agent B on the same seed isolates the agent. Intervals are
   bootstrap 95% CIs; "wins" use sign-flip permutation p-values, Holm-corrected across all 21 comparisons.
3. **Known-answer tests.** On synthetic markets where the right estimate can be derived on paper, each online
   estimator must converge to it (`tests/test_estimators.py`), e.g. D1's λ̂ → κ(1+ρ)(1−ρ²) for delayed impact.
4. **Claims test.** `tests/test_claims.py` recomputes every figure in this README, `SUBMISSION.md` and
   `PARAMETERS.md` from `results/*_full.json`, including qualifiers such as "wins" and "ties".
5. **Parameter provenance.** [`PARAMETERS.md`](PARAMETERS.md) says where each of the 41 constants came from
   (searched, hand-set, derived, safety bound) and how much PnL survives moving it. An undocumented knob fails CI.
6. **Model risk, stated.** `validate` checks the simulated tape against seven stylized facts of real markets;
   the ones it misses (persistent order flow, concave impact) are listed in [`OPERATIONS.md`](OPERATIONS.md).
7. **CI** runs the suite and `make run` on Python 3.11–3.13, checks the run is repeatable bit for bit, and
   builds and runs the Docker image.

## Attacking my own agent

1. **By hand** (`make redteam`): momentum ignition, i.e. small one-sided bait orders, then a reverse strike, in a
   market whose background makers follow recent flow. Building it exposed two real bugs, now fixed and
   regression-tested: λ̂ was clipped at ≥ 0, so D1 could not learn that pushed prices revert; and one-step
   variance was inflated by transient pushes.
2. **By optimiser** (`make exploit`): a random search over every knob an outside trader controls found an attack
   far more damaging than mine, which ranked 43rd of 61 against the original agent. Nearly all the loss came in
   the one step of the reverse strike; D3 never fired because its self-standardised baseline had absorbed the
   persistent attack; and the inventory skew had pushed the swept quote to the top of the book. Two fixes,
   chosen on train seeds: σ² is measured over the same horizon the skew charges for, and **D7**. Two other
   fixes I tried did nothing or cost too much in normal markets; they are not in the code.
3. **The economic test**: every attack is also scored on the *attacker's* own PnL. Re-searched against the
   hardened agent (the attacker adapts), the worst attack still hurts, less than it hurts textbook AS, but it
   costs the attacker far more than it takes. That residual is an open weakness, listed rather than hidden.

## Project layout

```
src/yubi_mm/
  core.py        integer tick/lot value types; the Strategy protocol (the only interface an agent implements)
  book.py        price-time-priority limit order book (heap of levels, deque per level, lazy cancel)
  exchange.py    matching engine, self-trade prevention, exact integer accounting and fees, BLAKE2b digest
  risk.py        RiskGate: strategy-independent hard limits, plus a send-time check under latency
  agent.py       ShieldMM (defences D1–D7, feed guard, per-decision explanations, health() telemetry)
  baselines.py   fixed-spread and textbook Avellaneda–Stoikov makers (microprice or mid)
  scenarios.py   six designed regimes, random_mix, red-team scenarios
  world.py       event loop: latent price, background makers, adversarial and noise flow, venue rules
  registry.py    named agents; "shield_mm?gamma=0.05" builds a perturbed agent (typos raise)
  metrics.py     PnL, Sharpe, drawdown, markout, latency percentiles, bootstrap CIs, permutation tests, Holm
  evaluate.py    parallel paired evaluation and head-to-head arena
  exploit.py     attack optimiser, scored on damage and the attacker's own PnL
  validate.py    stylized-facts check of the simulator
  report.py      self-contained HTML dashboard
  cli.py         run | evaluate | arena | redteam | exploit | sensitivity | validate | explain | report | bench
tests/           book differential fuzz, accounting, risk-gate fuzz, determinism, agent behaviour, regimes,
                 venue-rule changes, estimator ground truth, statistics, simulator validity, claims
results/         the JSON behind every published number, and report_full.html
```

**Plugging into a tournament harness:** implement `Strategy.decide(obs) -> Decision` (see `core.py`). If the
harness speaks place/cancel messages instead of declarative quotes, wrap `ShieldMM` in a thin adapter that diffs
each `Decision` against its open orders; `world.Port.apply` is a working reference that keeps queue priority
when a quote is unchanged.

## Limitations

* The simulator, adversaries and baselines are my own. Absolute PnL describes *this* market model, not a
  production venue; what transfers is the architecture, the invariants and the paired-comparison method.
* The simulator reproduces 4 of 7 stylized facts of real markets; it lacks persistent order flow and concave
  impact, which probably flatters D6.
* The arena's rivals are my own baselines; real tournament agents will be stronger and different.
* The matching engine is single-threaded Python. [`SUBMISSION.md`](SUBMISSION.md) §7 covers what breaks at 10×
  load and the remediation.

## Documentation

| Document | Contents |
|---|---|
| [`SUBMISSION.md`](SUBMISSION.md) | 800-word technical write-up in the challenge template, including the AI assistance audit log |
| [`PARAMETERS.md`](PARAMETERS.md) | provenance of every constant, and a sensitivity column for each tuned one |
| [`OPERATIONS.md`](OPERATIONS.md) | rollout plan, live monitoring signals and alert thresholds, known model risk |
| [`results/`](results) | raw JSON for every run; `report_full.html` is the full dashboard (download to view) |

## License

[MIT](LICENSE)
