"""Episode metrics + statistics (stdlib only)."""
from __future__ import annotations

import math
import random
import statistics as st
from typing import Sequence

from .world import World

BLOCK = 200          # steps per Sharpe block
MARKOUT_H = 6        # steps for the adverse-selection measurement (independent of agent params)


def percentile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    i = min(len(s) - 1, max(0, int(math.ceil(q / 100 * len(s))) - 1))
    return s[i]


def episode_metrics(w: World, name: str) -> dict:
    port, T = w.ports[name], w.sc.steps
    eq = w.equity[name]
    acct = w.ex.accounts[name]
    blocks = [eq[min(T - 1, i + BLOCK - 1)] - eq[i - 1 if i else 0] for i in range(0, T, BLOCK)]
    sharpe = (st.mean(blocks) / st.pstdev(blocks)) if len(blocks) > 1 and st.pstdev(blocks) > 0 else 0.0
    peak, mdd = -1e18, 0.0
    for x in eq:
        peak = max(peak, x)
        mdd = max(mdd, peak - x)
    vol = adv = 0.0
    for f in port.fills_log:
        if f.oid:                                   # passive fills only
            vol += f.qty
            j = min(T - 1, f.step + MARKOUT_H)
            adv += f.qty * f.side * (w.mid[j] - f.px)
    lat = port.lat_ns
    pnl_mid = eq[-1]
    pnl_fv = acct.cash + acct.pos * w.F[T - 1] - acct.fee_c / 100
    return {
        "pnl_mid": pnl_mid, "pnl_fv": pnl_fv, "sharpe": sharpe, "max_dd": mdd,
        "max_abs_pos": w.max_abs_pos[name], "final_pos": acct.pos,
        "passive_volume": vol, "markout_per_lot": (adv / vol) if vol else 0.0,
        "quote_uptime": sum(1 for b, a in w.quote_px[name] if b is not None and a is not None) / T,
        "lat_p50_us": percentile(lat, 50) / 1e3, "lat_p99_us": percentile(lat, 99) / 1e3,
        "lat_p999_us": percentile(lat, 99.9) / 1e3,
        "kills": port.gate.kill_count, "gate_blocks": port.gate.violations_blocked,
        "errors": port.errors, "digest": w.ex.digest,
    }


def sign_flip_p(xs: Sequence[float], iters: int = 5000, seed: int = 54321) -> float:
    """Two-sided paired permutation p-value for 'mean difference = 0'. Under H0 each paired difference is
    equally likely to have either sign, so flip signs at random and count sums at least as extreme.
    Distribution-free (no normality); exact enumeration when 2^n is small."""
    n = len(xs)
    obs = abs(sum(xs)) - 1e-9
    if n <= 12:
        hits = sum(abs(sum(x if m >> i & 1 else -x for i, x in enumerate(xs))) >= obs for m in range(2 ** n))
        return hits / 2 ** n
    rng = random.Random(seed)
    hits = 0
    for _ in range(iters):
        bits = rng.getrandbits(n)
        hits += abs(sum(x if bits >> i & 1 else -x for i, x in enumerate(xs))) >= obs
    return (hits + 1) / (iters + 1)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni step-down adjustment: P(any false 'win' in the family) <= alpha, uniformly more
    powerful than plain Bonferroni. Keys are whatever identifies a comparison."""
    out, run = {}, 0.0
    order = sorted(pvals, key=pvals.get)
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = run
    return out


def bootstrap_ci(xs: Sequence[float], iters: int = 2000, seed: int = 12345, alpha: float = 0.05):
    """Percentile bootstrap CI for the mean of paired differences."""
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(alpha / 2 * iters)], means[int((1 - alpha / 2) * iters) - 1]
