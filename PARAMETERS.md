# Where every constant in ShieldMM comes from

A strategy with 41 knobs can be fitted to anything. This file accounts for each one so that a reviewer can
see which numbers were *searched*, which were *set by reasoning*, and whether the result survives
moving them. `tests/test_claims.py` checks the robustness column against `results/sensitivity_full.json`.

**Provenance key**
* **G**: grid-searched, on **train seeds 1000–1005 only** (four small grids, listed below). Never on evaluation seeds 0–29.
* **H**: hand-set from a rationale; where alternatives were tried, they are listed.
* **D**: derived from the venue, theory or another parameter. Not a free choice.
* **S**: a safety bound or an engineering switch, not a performance knob.

**Derived, not chosen:** the variance horizon equals the AS horizon H, because γσ²H charges for risk
over H steps, so σ² must be measured over H steps. (It used to be a separate knob set to 10; the attack
optimiser showed that a 10-step window lets a pump that reverts within H masquerade as inventory risk.)

**Robustness**: total solo PnL across all 7 regimes on the 30 held-out seeds when the parameter alone is
scaled by ×0.5 / ×1.5, as a % of the default's (`make sensitivity`). Integer parameters are rounded.
"–" = not swept (safety bound, venue-derived, or zero so scaling is a no-op).

The four grids: (1) `base_qty` {3,4,6} × `gamma` {0.1,0.2,0.35} × `min_edge` {0.5,0.6};
(2) `markout_alpha` {0.05,0.12} × `markout_kappa` {0.5,1.0} × `markout_target` {0,0.3,0.6} (+ D2 off);
(3) `rls_prior` {1,60,300} × `z_widen` {1.5,2.5,3.5} × `z_pull` {4,6} × `tox_kappa` {0.3,0.7};
(4) `pred_pull` {2,3,4.5}, scored on all regimes *and* the attack optimiser's worst find (D7, below).

| parameter | default | prov. | rationale | ×0.5 / ×1.5 |
|---|---|---|---|---|
| `base_qty` | 3 | G | lots per quote; the arena diagnosis showed size, not spread, decides head-to-head losses | 83% / 107% |
| `max_pos` | 20 | D | adopted from the venue's hard cap (`on_venue`), so soft and hard limits never disagree | – |
| `unwind_frac` / `unwind_to_frac` | 0.8 / 0.5 | H | start IOC unwind at 80% of the cap, stop at 50%: one full quote can still fill safely | – |
| `gamma` | 0.10 | G | Avellaneda–Stoikov risk aversion | 108% / 93% |
| `k` | 1.2 | H | AS order-arrival decay in ln(1+γ/k)/γ | 85% / 102% |
| `horizon` | 25 | H | AS horizon H in steps, of the order of the inventory half-life; σ² is measured over the same H | 109% / 92% |
| `min_edge` | 0.6 | G | floor on the half-spread, in ticks | 100% / 96% |
| `half_scale` | 0.7 | H | AS spread is a preference; competition caps it (tried 0.3, 1.0) | 105% / 88% |
| `vol_alpha` | 0.03 | H | variance EWMA, memory ≈ 33 steps | – |
| `ofi_decay` | 0.7 | H | order-flow imbalance half-life ≈ 2 steps | 99% / 96% |
| `rls_forget` | 0.998 | H | D1 memory ≈ 500 steps (1/8 of an episode) | – |
| `rls_h` | 4 | H | D1 label horizon in steps (tried 8, 20) | 99% / 100% |
| `rls_prior` | 1.0 | G | ridge shrinkage: in a noise-only market λ̂ → 0 | 100% / 100% |
| `lam_min` / `lam_max` | −1.5 / 1.5 | S | clamp on λ̂; signed so D1 can learn mean reversion (red-team fix) | – |
| `markout_h` | 6 | H | D2 markout horizon; same as `gm_h` | – |
| `markout_alpha` | 0.05 | G | D2 EWMA weight per lot | 100% / 100% |
| `markout_target` | 0.0 | G | neutral prior for D2 | – |
| `markout_kappa` | 1.0 | G | ticks of add-on per tick of adverse markout | 100% / 100% |
| `markout_cap` | 4.0 | S | maximum D2 add-on | – |
| `markout_recover` | 0.02 | H | decay toward neutral without fills (the lock-out fix, audit item 2) | 100% / 100% |
| `vpin_window` / `z_alpha` | 20 / 0.01 | H | D3 imbalance window, baseline EWMA | – |
| `z_widen` | 1.5 | G | D3 z-score that starts widening | 99% / 100% |
| `z_pull` | 3.5 | H | D3 z-score that pulls the hit side (grid tried 4, 6; lowered by hand afterwards) | 97% / 100% |
| `tox_kappa` | 0.7 | G | D3 ticks of widening per unit z | 100% / 100% |
| `pull_cooldown` | 6 | H | steps a pulled side stays out | – |
| `degraded_steps` / `degraded_widen` | 10 / 1.0 | S | feed-integrity mode after a gap, duplicate or crossed book | – |
| `penny_ticks` / `hysteresis` | 1 / 2 | H | improve the best rival quote by 1 tick; re-price only if ≥ 2 ticks away (tried 0 and 1) | – |
| `gm_h` | 6 | H | D5 markout horizon | – |
| `gm_alpha` | 0.03 | H | D5 EWMA weight per lot (tried 0.08) | 100% / 100% |
| `gm_margin` | 0.0 | D | break-even by definition; a maker fee raises it (`on_venue`) | – |
| `gm_recover` | 0.005 | H | D5 shrinkage toward zero; the stationary value is derived and tested in `test_estimators.py` | 100% / 100% |
| `max_lots` | 8 | S | D6 statistics kept for taker sizes 1..8 | – |
| `lot_decay` | 0.995 | H | D6 memory ≈ 200 steps | – |
| `lot_prior` | 4.0 | H | D6 pseudo-lots of zero information (shrinkage) | 100% / 100% |
| `lot_margin` | 0.2 | H | edge each extra lot must leave, in ticks (tried 0, 0.5) | 100% / 100% |
| `pred_pull` | 2.0 | G | D7: a forecast move (λ̂·OFI) beyond this many ticks empties the side in its path | 101% / 100% |

**Result.** The worst single change keeps 83% of default PnL (`base_qty` ×0.5); the best reaches 109% (`horizon` ×0.5). 37 of 40 perturbed agents still beat the best baseline (as_mid). A default on a plateau rather than a peak is the evidence that it was not fitted to the evaluation seeds.
