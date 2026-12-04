# Operating ShieldMM live: rollout, monitoring, kill criteria

A strategy that only exists in a backtest is a research result. This is the plan for turning it into a
desk that can be trusted with capital, written before it is needed. Every monitored number below is
already exposed by `ShieldMM.health()` or the `RiskGate`; nothing here needs new code to observe.

## Rollout: earn each stage

| stage | what runs | exit criterion (all must hold) |
|---|---|---|
| 0. replay | recorded venue tape through `Strategy.decide` (no orders) | no exceptions; `feed_alerts` explained; decision latency p99 inside budget |
| 1. shadow | live feed, decisions logged, no orders | predicted fills vs actual prints agree; D1 forecast error no worse than backtest |
| 2. canary | `--max-position 4`, 1-lot quotes | 2 weeks with markout ≥ 0 per lot, zero RiskGate invariant breaches |
| 3. scale | size and cap raised one step per week | every step: the same criteria, and PnL per unit of inventory risk not falling |

Rollback is always "stop quoting, flatten with the existing IOC path"; it is the same code path as the
drawdown kill-switch, exercised in every simulated episode.

## What to watch (from `health()`), and what each alert means

| signal | normal | alert when | likely meaning | first action |
|---|---|---|---|---|
| `own_markout_edge` (D2) | ≥ 0 | < −1 tick for 30 min | being adversely selected on own fills | widen via `min_edge`; check `taker_info_ticks` |
| `taker_info_ticks` (D5) | ≈ 0 – 0.5 | > 2 × `min_edge` | takers are informed beyond the spread floor | expect wider quotes; confirm a news event |
| `forecast_ticks` (D1) | \|x\| < 1 | D7 pulls on > 5% of steps | flow is pushing prices that then revert: possible manipulation (momentum ignition) | log the tape window; compliance review |
| `lambda` | small, either sign | sign flips repeatedly within an hour | impact model unstable | freeze size; review |
| `toxicity_z` (D3) | < 1.5 | > 3.5 often (pulls) | one-sided executed flow | none if D5 agrees; else suspect real flow persistence (see model risk) |
| `sigma_ticks` | regime-dependent | > 3 × trailing day | volatility event | the AS spread widens on its own; verify |
| `feed_alerts`, `degraded` | 0, false | any | missed or replayed market data | page; agent is already quoting 1 lot, wider |
| RiskGate `kills` | 0 | ≥ 1 | drawdown limit hit | halt the canary stage; post-mortem before re-arm |
| RiskGate `violations_blocked` | low | rising | strategy proposing out-of-policy orders | treat as a bug |

## Known model risk (from `python -m yubi_mm validate`)

The simulator reproduces bid-ask bounce, the absence of linear return predictability, heavy tails where
jumps exist, and directional impact. It does **not** reproduce persistent order flow (real order signs are
strongly autocorrelated because large orders are split) or concave impact (here, big orders are the
informed ones, so impact is convex). Consequences to expect live:

* D3 will see more one-sided runs from *uninformed* split orders: more false widening. D5 is the check:
  it only pays attention to flow that actually moves prices.
* D6's benefit is probably overstated: when impact is concave, size carries less information.
* Stage 1 must measure both before any capital is committed.

## Change control

Parameters move only through `make bench-full` on train seeds; `tests/test_claims.py` fails if a written
number drifts from the regenerated results, and `PARAMETERS.md` must record the provenance of any new knob.
