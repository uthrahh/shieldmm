# ShieldMM — Adversarial Market-Making Agent (Yubi Challenge, Problem 3)

An inventory-aware market maker that stays profitable **and bounded** against adverse selection and
toxic order flow, plus the exchange simulator, adversaries, risk layer, and test/benchmark harness
needed to prove it. Runtime is **pure Python standard library** (zero third-party runtime dependencies).

## One-command run (< 3 minutes)

```bash
make run                                   # or, with no make:
PYTHONPATH=src python3 -m yubi_mm run      # PowerShell: $env:PYTHONPATH="src"; python -m yubi_mm run
docker build -t yubi-mm . && docker run --rm yubi-mm
```

This evaluates 4 agents on 6 adversarial regimes **plus randomised out-of-sample markets** (4 held-out
seeds), runs a head-to-head arena where all agents share one order book, benchmarks the matching engine,
and writes `results/report_quick.html` (open it in a browser).

| command | what it answers |
|---|---|
| `make test` | invariants, fuzzing, known-answer estimator tests, and the claims test (below) |
| `make bench-full` | regenerates **every** number in `SUBMISSION.md` (30 held-out seeds, ablations, arena, red team, sensitivity) |
| `make arena` | head-to-head in one shared book, plus weaker ShieldMM variants swapped in, paired by seed |
| `make redteam` | momentum ignition against every agent: my hand-designed attack and the optimiser's worst find |
| `make exploit` | a competitor's optimiser: searches outside order flow for the worst attack, and asks whether it *pays* |
| `python -m yubi_mm validate` | is the simulator credible? Stylized facts of real markets: which hold, which do not |
| `make sensitivity` | every key parameter ×0.5 and ×1.5, one at a time: is performance a plateau or a knife-edge? |
| `make explain` | *why* did it quote that? Step-by-step attribution of each quote to the defence that set it |
| `python -m yubi_mm evaluate --latency 3 --maker-fee -20 --max-position 10 --tag live` | change venue rules live, no code edits |

## How to trust the numbers

1. **Seed discipline.** Parameters were searched on train seeds 1000–1004 only; every reported number uses
   disjoint seeds 0–29. `random_mix` draws a new market per seed from wide ranges no tuning run saw.
2. **Paired comparisons, corrected for multiple testing.** The latent price and all flow draws are independent
   of agent behaviour (tested), so agent A − agent B on the same seed isolates the agent. Intervals are
   bootstrap 95% CIs; "wins" use sign-flip permutation p-values, Holm-corrected across all 21 comparisons.
3. **Known-answer tests.** On synthetic markets where the right estimate is derivable on paper, each online
   estimator must converge to it (`tests/test_estimators.py`), e.g. D1's λ̂ → κ(1+ρ)(1−ρ²) for delayed impact.
4. **Claims test.** `tests/test_claims.py` recomputes every figure in `SUBMISSION.md` and `PARAMETERS.md`
   from `results/*_full.json`, including the prose qualifiers ("wins", "ties", "turns negative").
5. **Parameter provenance.** `PARAMETERS.md` says where each of the 41 constants came from (searched,
   hand-set, derived, safety bound) and how much PnL survives moving it. An undocumented knob fails CI.
6. **Model risk, stated.** `validate` checks the simulated tape against seven stylized facts of real
   markets; the ones it misses (persistent order flow, concave impact) are listed in `OPERATIONS.md`.
7. **CI** (`.github/workflows/ci.yml`) runs the suite and `make run` on Python 3.11–3.13, checks the
   run is bit-for-bit repeatable, and builds and runs the Docker image the reviewers will use.

## What is in the box

```
src/yubi_mm/
  core.py        integer-tick/lot value types, Strategy protocol (the only interface an agent implements)
  book.py        price-time-priority limit order book (heap of levels + deque per level + lazy cancel)
  exchange.py    matching engine, self-trade prevention, exact integer accounting + fees, BLAKE2b digest
  risk.py        RiskGate: strategy-independent hard guarantees + a send-time gateway check under latency
  agent.py       ShieldMM — the submission (feed-integrity guard, per-decision explanation)
  baselines.py   FixedSpreadMM, ASMicropriceMM (textbook Avellaneda-Stoikov; spoofable microprice or mid)
  scenarios.py   6 designed regimes, `random_mix` (a freshly drawn market per seed), red-team scenarios
  world.py       event loop: latent price, background makers, noise/informed/predator/spoofer flow, N agents,
                 venue rules (latency, maker/taker fees)
  registry.py    named agents; `shield_mm?gamma=0.05` builds a perturbed agent (typos raise)
  metrics.py     PnL, Sharpe, drawdown, markout, latency percentiles, bootstrap CIs
  evaluate.py    parallel paired evaluation + head-to-head arena;  report.py  self-contained HTML dashboard
  exploit.py     attack optimiser: random search over outside order flow, scored on damage AND attacker PnL
  validate.py    stylized-facts check of the simulator (model risk)
  cli.py         run | evaluate | arena | redteam | exploit | sensitivity | validate | explain | report | bench
tests/           book differential fuzz, accounting, risk-gate fuzz, determinism, agent behaviour, regimes,
                 live-constraint changes, estimator ground truth, statistics, simulator validity, hygiene, claims
```

## Execution flow (one simulation step)

1. Apply the decisions that have finished travelling to the venue (`--latency`, default 1 step),
   **through the RiskGate**, re-checked against the position at send time.
2. Background makers re-centre on a *lagged* reference price (they may sweep stale agent quotes).
3. Adversaries and flow arrive: spoofer → informed trader (sees the future price) → inventory-trap
   predator → (red team) momentum igniter → uninformed noise.
4. Each agent receives an `Observation` (top-5 depth, public tape, own fills, position), returns a
   declarative `Decision` (desired bid/ask + optional IOC unwind). The gate sanitises it.

## ShieldMM in one paragraph

Avellaneda–Stoikov reservation price and spread, plus *online-learned* defences:
**(D1)** fair value = mid + λ̂·OFI with a signed λ̂ estimated by exponentially-weighted least squares on
delayed labels; **(D2)** per-side spread add-on from realised post-fill markouts (with time decay so it
cannot lock itself out); **(D3)** VPIN-style imbalance z-score on *executed* volume that widens, shrinks,
then pulls the side being picked off; **(D4)** inventory skew, size shrink and IOC unwind;
**(D5)** a Glosten–Milgrom break-even half-spread per side, learned from the markout of *every* public
print, not only my own fills; **(D6)** marginal-lot sizing — lot *k* of a quote only fills against takers of
size ≥ *k*, so it is shown only if those takers are not, on average, informed; **(D7)** no resting quote
in the path of a move D1 itself forecasts. It never reads displayed
depth, so phantom liquidity cannot steer it. A feed guard widens or pulls quotes after a gap, duplicate,
stale or crossed observation, because missed fills mean the agent's own state is suspect.

D5/D6 came from a diagnosis, not a guess: head-to-head, rival makers split the uninformed flow while
informed sweeps still hit everyone at the touch, so size, not spread, was the lever.

## Attacking my own agent

1. **By hand** (`make redteam`): momentum ignition, i.e. small one-sided bait orders, then a reverse strike,
   in a market whose background makers follow recent flow. Building it exposed two real bugs, now fixed and
   regression-tested: λ̂ was clipped at ≥ 0, so D1 could not learn that pushed prices revert; and one-step
   variance was inflated by transient pushes.
2. **By optimiser** (`make exploit`): a random search over every knob an outside trader controls found an
   attack far more damaging than mine, which ranked 43rd of 61 against the original agent. Diagnosis: nearly all the loss came in the one
   step of the reverse strike, which sweeps any resting quote; D3 never fired because its self-standardised
   baseline had absorbed the persistent attack; and the inventory skew had pushed the swept quote to the top
   of the book. Two cheap fixes, chosen on train seeds: σ² is measured over the same horizon the skew charges
   for (so a pump that reverts inside it is not "risk"), and **D7** keeps no quote in the path of a move D1
   forecasts. Two other fixes I tried did nothing or cost too much in normal markets; they are not in the code.
3. **The economic test**: every candidate attack is also scored on the *attacker's* own PnL. An attack that
   costs more than it destroys is griefing, not a business threat. `results/exploit_full.json` re-runs the
   search against the hardened agent (the attacker adapts) and reports whether any attack pays. None does:
   the adapted worst attack still hurts (less than it hurts textbook AS), but costs the attacker far more than
   it takes from me. That residual is listed as an open weakness, not hidden.

## Plugging into a tournament harness

Implement `Strategy.decide(obs) -> Decision` (see `core.py`). If the live harness speaks
place/cancel messages instead of declarative quotes, wrap `ShieldMM` in a thin adapter that diffs the
returned `Decision` against its open orders — `world.Port.apply` is a working reference of exactly
that reconciliation (it preserves queue priority when a quote is unchanged).

## Scope and honesty notes

* The simulator, adversaries and baselines are my own constructions; absolute PnL numbers describe
  *this* market model, not Yubi's production venue. What transfers is the architecture, the
  invariants, and the paired comparison methodology.
* The arena's rivals are my own baselines; a real tournament's agents will be stronger and different.
* See `SUBMISSION.md` for the formal write-up and `results/` for the exact numbers behind it.
