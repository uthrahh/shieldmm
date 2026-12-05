# Problem 3 – Adversarial Market-Making Agent (ShieldMM)

**Candidate Name:** Pavithra Uthrah R K
**Institution & Roll Identifier:** VIT Chennai | 23BCE1818
**GitHub Repository Link:** https://github.com/uthrahh/shieldmm
**Target Commit Hash:** 8865f32bcfa747ed3b575ca65bc690fb4edfca85

## 1. Problem Definition
Quote two-sided liquidity profitably against informed traders, toxic floods, inventory traps, spoofing, manipulators and rival makers, with bounded drawdown and inventory.

## 2. Solution Approach with usecase
User: a desk or tournament harness sends `Observation`s, gets `Decision`s (bid/ask, optional IOC unwind).
1. Read top-5 book, tape, own fills, position.
2. Fair value from executed flow; Avellaneda–Stoikov skew and spread.
3. Learn how informed each side's takers are; widen, shrink or pull that side.
4. RiskGate clamps; orders reconcile, keeping queue priority.

## 3. User Interface Design
`results/report_full.html`: leaderboard, arena, paired-CI bars, equity, inventory, quotes versus fair value. `yubi_mm explain` names the defence behind each quote; `health()` feeds `OPERATIONS.md` monitoring.

## 4. System Architecture & Technical Approach
Integer ticks/lots make cash exact. Book: price-level heap, per-level FIFO deque, lazy cancel. Exchange: self-trade prevention, fees, BLAKE2b digest. Standard library only.
Reservation r = f̂ − γσ²H·q, σ² measured over H; half-spread max(min_edge, 0.7·(½γσ²H + ln(1+γ/k)/γ)). Online defences:
- **D1** f̂ = mid + λ̂·OFI, signed λ̂ by forgetting least squares.
- **D2** per-side add-on from own markouts, decaying. **D3** VPIN-style z-score widens, then pulls the hit side. **D4** inventory skew, size shrink, IOC unwind.
- **D5** Glosten–Milgrom break-even: half-spread ≥ E[mid move | taker side], learned from *every* print.
- **D6** shows lot k only while E[move | taker ≥ k lots] leaves edge.
- **D7** no resting quote in the path of a move D1 forecasts.

D5/D6 came from diagnosing arena losses, D7 from the attack optimiser (§6).

## 5. Invariants, Concurrency & Edge Conditions
- |position| ≤ cap even if every quote fills, re-checked at send time (latency).
- No crossed/self-locked quotes; price collar; IOC only reduces risk; drawdown kill-switch flattens, cools down, re-arms.
- Zero-sum cash, position and fees; no double fills; bit-for-bit determinism.
- Crashing strategies contained; gapped, duplicate or crossed feeds trigger degraded mode.

100 tests, including hostile-strategy and differential book fuzz, **known-answer estimator tests** (λ̂ → κ(1+ρ)(1−ρ²); D5 → αJ), and a claims test recomputing every number below from `results/`. CI: Python 3.11–3.13, Docker.

## 6. Empirical Benchmarks & Performance Metrics
CPython 3.13.7, 4,000-step episodes, **30 held-out seeds** (tuned on 1000–1005). Six designed regimes plus **random_mix**, a new untuned market per seed.

**Arena** (four agents, one book; total PnL): ShieldMM −1709, textbook AS −3972, fixed-spread −5843, AS-mid −6331. ShieldMM is first in vol_spike 93%, toxic_burst 73% and random_mix 67% of seeds; fixed-spread wins calm, spoofing and inventory_trap by carrying 20-lot inventory. Paired swaps: D5+D6 add +170 [+88, +261]; halving size from 6 adds +1941 [+1796, +2097]; D7 adds +60 [+7, +109]; all defences add +1416 [+1298, +1545].

**Solo** PnL/max drawdown (ShieldMM; fixed; AS-microprice; AS-mid), random_mix: 3796/228; 739/1612; 3097/586; 3318/528, worst episode −1185 versus −2395 (AS-mid), kill-switch trips 4 versus 19.

ShieldMM beats textbook AS in all 7 regimes (Holm-adjusted p < 0.05, 21 tests). Against AS-mid it wins news, vol, spoofing and random_mix, loses toxic (−166), ties calm and inventory_trap; best Sharpe in 4/7.
**Robustness:** each of 20 key parameters scaled ×0.5 or ×1.5 alone keeps ≥ 82% of PnL; 37/40 variants still beat the best baseline.
**Competitor's attack optimiser:** search over outside order flow, scored on damage *and attacker PnL*. Its worst find exposed baseline poisoning and an inventory-skew loophole; fixed, that attack now turns ShieldMM's 1136 into 2466 per episode (without D7: −1956). Re-run against the fixed agent over 61 attacks, my hand-designed one ranks 40; the worst does 3072 damage per episode and costs the attacker 79666; 0 of them pay.
**Model risk:** the simulator reproduces 4 of 7 stylized facts in most regimes, not persistent order flow or concave impact (`OPERATIONS.md`).
`decide` p99 212 µs; engine 30k ops/s.

## 7. Trade-Off Analysis & Scalability Limits
Exact integers versus float convenience; lazy O(1) cancel versus dead-entry skips; trade-based signals resist spoofing but ignore genuine depth.
At 10× load: single-threaded matcher, per-observation sort in `depth`. Fix: Rust/C++ array book with incremental top-N, per-instrument sharding, shared-memory rings, strategies out of process.

## 8. AI Assistance Audit Log
Claude Code (Sonnet 5.5, Opus 5.5) drafted code, tests and report; I reviewed. Flaws:
1. **Wrong reference model.** Differential fuzz failed: the AI's reference book ignored self-trade prevention; mine was right.
2. **Self lock-out.** D2 learned only from fills: one toxic hit widened it until fills stopped, forever. Fix: time decay, regression test.
3. **Sign clip.** The AI clamped λ̂ ≥ 0, so D1 could not learn reversion; red-teaming exposed it.
4. **A fix that did nothing.** The AI's first anti-manipulation patch keyed off D3, which the attack had poisoned: zero effect. Diagnosing the strike step found the real causes.
