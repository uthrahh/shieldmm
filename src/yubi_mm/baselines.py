"""Reference strategies the main agent must beat (and ablate against)."""
from __future__ import annotations

import math

from .core import Decision, Observation, Quote


class FixedSpreadMM:
    """Naive: quote mid -/+ `half` ticks, constant size, no skew, no signals."""
    name = "fixed_spread"

    def __init__(self, half: int = 1, qty: int = 3):
        self.half, self.qty = half, qty

    def decide(self, obs: Observation) -> Decision:
        m = obs.mid
        if m is None:
            return Decision()
        b = math.floor(m) - self.half
        a = math.ceil(m) + self.half
        return Decision(Quote(b, self.qty), Quote(a, self.qty))


class ASMicropriceMM:
    """Textbook Avellaneda-Stoikov with a top-of-book *microprice* and EWMA
    volatility. Inventory-aware but has no flow-toxicity defence: the ablation
    baseline that isolates what ShieldMM's adverse-selection machinery adds."""
    name = "as_microprice"

    def __init__(self, gamma: float = 0.10, k: float = 1.2, horizon: float = 25.0,
                 qty: int = 4, max_pos: int = 20, min_edge: float = 0.6, vol_alpha: float = 0.03,
                 half_scale: float = 0.7, use_microprice: bool = True, name: str | None = None):
        if name:
            self.name = name
        self.use_micro = use_microprice
        self.g, self.k, self.H, self.qty, self.qmax = gamma, k, horizon, qty, max_pos
        self.min_edge, self.va, self.hs = min_edge, vol_alpha, half_scale
        self.prev = None
        self.var = 0.2

    def decide(self, obs: Observation) -> Decision:
        m = obs.mid
        if m is None:
            return Decision()
        if self.prev is not None:
            self.var += self.va * ((m - self.prev) ** 2 - self.var)
        self.prev = m
        b, a = obs.bids[0], obs.asks[0]
        micro = (b.px * a.qty + a.px * b.qty) / (a.qty + b.qty) if self.use_micro else m   # depth-weighted: spoofable
        s2 = max(self.var, 0.05)
        q = obs.position
        r = micro - self.g * s2 * self.H * q
        half = max(self.min_edge, self.hs * (0.5 * self.g * s2 * self.H + math.log(1 + self.g / self.k) / self.g))
        bid, ask = math.floor(r - half), math.ceil(r + half)
        ob = next((l.px for l in obs.bids if l.qty - (obs.my_bid.qty if obs.my_bid and obs.my_bid.px == l.px else 0) > 0), None)
        oa = next((l.px for l in obs.asks if l.qty - (obs.my_ask.qty if obs.my_ask and obs.my_ask.px == l.px else 0) > 0), None)
        if ob is not None:
            bid = min(bid, ob + 1)            # same competitive penny logic as ShieldMM
        if oa is not None:
            ask = max(ask, oa - 1)
        fb = max(0.0, 1 - max(0, q) / (0.8 * self.qmax))
        fa = max(0.0, 1 + min(0, q) / (0.8 * self.qmax))
        qb, qa = int(round(self.qty * fb)), int(round(self.qty * fa))
        return Decision(Quote(bid, qb) if qb > 0 else None, Quote(ask, qa) if qa > 0 else None)
