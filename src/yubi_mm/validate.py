"""Is the simulator credible? Measure it against stylized facts of real markets.

Every PnL number in this repo is conditional on the simulator, and a result from a market that does not
behave like a market is worth little. This module records the public tape and mid-price of each regime
(with a listening-only strategy, so no agent shapes the data) and checks them against regularities that
are documented across real markets. Facts that do NOT hold are model risk, and are reported as such.

References: Roll (1984) bid-ask bounce; Cont (2001) "Empirical properties of asset returns: stylized facts
and statistical issues"; Lillo & Farmer (2004) long memory of order flow; Bouchaud, Farmer & Lillo (2009)
"How markets slowly digest changes in supply and demand" (impact, its concavity).
"""
from __future__ import annotations

import statistics as st

from .core import Decision
from .scenarios import get_scenario
from .world import World

H = 10          # return horizon for the return facts (steps)
IMPACT_H = 5    # steps after an order for the impact facts

# name -> (what real markets show, test applied to the measured statistic, threshold)
FACTS = {
    "bid_ask_bounce": ("1-step mid changes are negatively autocorrelated (Roll 1984)", "<", 0.0),
    "no_linear_predictability": ("|autocorrelation| of 10-step returns is small (Cont 2001)", "abs<", 0.1),
    "heavy_tails": ("10-step returns have excess kurtosis well above 0 (Cont 2001)", ">", 1.0),
    "volatility_clustering": ("|10-step returns| are positively autocorrelated (Cont 2001)", ">", 0.1),
    "order_flow_persistence": ("order signs are positively autocorrelated, lag-1 ~0.3+ (Lillo & Farmer 2004)",
                               ">", 0.2),
    "impact_positive": ("an order moves the mid in its direction (Bouchaud et al. 2009)", ">", 0.0),
    "impact_concave": ("impact grows slower than order size (square-root law): (big/small impact) / (big/small "
                       "size) < 1; inf = small orders move nothing", "<", 1.0),
}


class _Listener:
    """A strategy that only records the tape: the measured market is not shaped by any agent."""
    name = "listener"

    def __init__(self):
        self.orders: list = []          # (step, sign, size): consecutive same-side prints in a step = one order

    def decide(self, obs):
        cur = None
        for x in obs.trades:
            if cur and cur[1] == x.aggressor:
                cur[2] += x.qty
            else:
                if cur:
                    self.orders.append(tuple(cur))
                cur = [obs.step, x.aggressor, x.qty]
        if cur:
            self.orders.append(tuple(cur))
        return Decision()


def _acf(x, lag=1):
    m = st.fmean(x)
    v = sum((a - m) ** 2 for a in x)
    return sum((x[i] - m) * (x[i + lag] - m) for i in range(len(x) - lag)) / v if v else 0.0


def _excess_kurtosis(x):
    m, s2 = st.fmean(x), st.pvariance(x)
    return sum((a - m) ** 4 for a in x) / len(x) / (s2 * s2) - 3.0 if s2 else 0.0


def measure(scenario: str, seed: int) -> dict:
    """Raw statistics of one simulated episode."""
    rec = _Listener()
    w = World(get_scenario(scenario, seed), seed, {rec.name: rec}).run()
    mid = w.mid
    r1 = [mid[i + 1] - mid[i] for i in range(len(mid) - 1)]
    rh = [mid[i + H] - mid[i] for i in range(0, len(mid) - H, H)]
    net: dict = {}                       # per-step signed volume: unbiased when signs are i.i.d.
    for t, s, q in rec.orders:
        net[t] = net.get(t, 0) + s * q
    signs = [1 if v > 0 else -1 for _, v in sorted(net.items()) if v]
    move = [(q, s * (mid[min(len(mid) - 1, t + IMPACT_H)] - mid[max(0, t - 1)])) for t, s, q in rec.orders]
    small = [m for q, m in move if q <= 2]
    big = [m for q, m in move if q >= 5]
    imp_s = st.fmean(small) if small else 0.0
    imp_b = st.fmean(big) if big else 0.0
    size_ratio = (st.fmean(q for q, _ in move if q >= 5) / st.fmean(q for q, _ in move if q <= 2)) if big else 1.0
    return {
        "bid_ask_bounce": _acf(r1),
        "no_linear_predictability": _acf(rh),
        "heavy_tails": _excess_kurtosis(rh),
        "volatility_clustering": _acf([abs(x) for x in rh]),
        "order_flow_persistence": _acf(signs) if len(signs) > 10 else 0.0,
        "impact_positive": st.fmean(m for _, m in move),
        "impact_concave": (imp_b / imp_s) / size_ratio if imp_s > 0.01 else float("inf"),
        "impact_small_vs_big": [imp_s, imp_b],
    }


def _holds(fact: str, value: float) -> bool:
    _, op, thr = FACTS[fact]
    return {"<": value < thr, ">": value > thr, "abs<": abs(value) < thr}[op]


def validate(scenarios=("calm", "news_jumps", "vol_spike", "toxic_burst", "random_mix"), seeds=range(5)) -> dict:
    """Per fact: median statistic per regime (over seeds), and the regimes where the fact holds."""
    out = {}
    stats = {sc: [measure(sc, sd) for sd in seeds] for sc in scenarios}
    for fact in FACTS:
        per = {sc: st.median(m[fact] for m in ms) for sc, ms in stats.items()}
        out[fact] = {"real_markets": FACTS[fact][0], "per_regime": per,
                     "holds_in": [sc for sc, v in per.items() if _holds(fact, v)]}
    return out
