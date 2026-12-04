"""Event-driven market world: latent price, background liquidity, noise /
informed / predatory / spoofing flow, and any number of competing agents
trading in ONE shared order book (head-to-head arena) or alone (clean attribution).

Per-step timeline (strategies see a one-step-stale view => stale-quote risk is real):
  1. apply decisions computed at end of previous step (through RiskGate)
  2. background makers re-centre on a *lagged* reference price (may sweep stale quotes)
  3. adversaries / flow: spoof -> informed -> inventory-trap predator -> noise
  4. emit observations, run strategies, sanitise decisions for next step
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from .core import BUY, SELL, Decision, Observation, Quote, Strategy
from .exchange import Exchange
from .risk import RiskGate, RiskLimits
from .scenarios import Scenario

START_PX = 10_000.0
N_NOISE_DRAWS = 6


def _round(x: float) -> int:
    return int(math.floor(x + 0.5))


# --------------------------------------------------------------------------- path
def build_path(sc: Scenario, seed: int):
    """Latent fair value path (+ trap schedule). Independent of agent behaviour."""
    rng = random.Random(seed * 7919 + 1)
    trap_rng = random.Random(seed * 15485863 + 3)
    T = sc.steps
    lead = max([sc.base.inf_lead] + [o.get("inf_lead", 0) for _, _, o in sc.phases]) + 2
    N = T + lead + 2
    inc = [0.0] * N
    for t in range(1, N):
        p = sc.params_at(min(t, T - 1))
        g, uj, us, um = rng.gauss(0.0, 1.0), rng.random(), rng.random(), rng.random()
        inc[t] = p.drift + p.sigma * g
        if uj < p.jump_rate:
            inc[t] += (1 if us < 0.5 else -1) * p.jump_size * (0.5 + um)
    traps = {}                      # step -> direction of the predator's flow
    for t in range(T):
        p = sc.params_at(t)
        if p.trap_period and t % p.trap_period == p.trap_period // 2:
            d = 1 if trap_rng.random() < 0.5 else -1
            for s in range(t, t + p.trap_len):
                traps[s] = d
            end = t + p.trap_len
            if end < N:
                inc[end] += d * p.trap_jump       # price moves *with* the predator, after the trap
    F = [START_PX] * N
    for t in range(1, N):
        F[t] = F[t - 1] + inc[t]
    return F, traps


@dataclass(frozen=True)
class Venue:
    """Venue rules that a live defence may change. Defaults reproduce every reported number."""
    latency_steps: int = 1        # a decision made at the end of step t is live at the start of t+latency
    maker_fee_c: int = 0          # centi-ticks per passive lot (negative = rebate)
    taker_fee_c: int = 0          # centi-ticks per aggressive lot


# --------------------------------------------------------------------------- port
class Port:
    """Reconciles a declarative Decision with live orders (keeps queue priority)."""

    def __init__(self, ex: Exchange, owner: str, strat: Strategy, gate: RiskGate):
        self.ex, self.owner, self.strat, self.gate = ex, owner, strat, gate
        self.oid = {BUY: None, SELL: None}
        self.pending = Decision()
        self.inflight: deque = deque()            # decisions travelling to the venue (latency model)
        ex.account(owner)
        self.lat_ns: list[int] = []
        self.errors = 0
        self.fills_log: list = []

    def resting(self, side: int) -> Optional[Quote]:
        oid = self.oid[side]
        if oid is None:
            return None
        o = self.ex.book.orders.get(oid)
        if o is None or not o.live:
            self.oid[side] = None
            return None
        return Quote(o.px, o.qty)

    def apply(self, d: Decision) -> None:
        d = self.gate.gateway(d, self.ex.accounts[self.owner].pos)
        if d.take_qty and d.take_side:
            self.ex.market(self.owner, d.take_side, d.take_qty)
        for side, q in ((BUY, d.bid), (SELL, d.ask)):
            cur = self.resting(side)
            if q is None:
                if cur is not None:
                    self.ex.cancel(self.oid[side])
                    self.oid[side] = None
                continue
            if cur is not None and cur.px == q.px and cur.qty <= q.qty and cur.qty * 2 >= q.qty:
                continue                                   # keep: preserves queue position
            if cur is not None:
                self.ex.cancel(self.oid[side])
            oid = self.ex.limit(self.owner, side, q.px, q.qty, post_only=True)
            self.oid[side] = oid if oid else None


# --------------------------------------------------------------------------- world
class World:
    def __init__(self, scenario: Scenario, seed: int, strategies: dict,
                 limits: RiskLimits = RiskLimits(), check_invariants: bool = False, venue: Venue = Venue()):
        if venue.latency_steps < 1:
            raise ValueError("latency_steps must be >= 1")
        self.sc, self.seed, self.venue = scenario, seed, venue
        self.F, self.traps = build_path(scenario, seed)
        self.flow = random.Random(seed * 104729 + 7)
        self.ex = Exchange(venue.maker_fee_c, venue.taker_fee_c)
        for s in strategies.values():               # optional hook: tell the agent the venue's rules
            if hasattr(s, "on_venue"):
                s.on_venue(venue, limits)
        self.check = check_invariants
        self.ports = {n: Port(self.ex, n, s, RiskGate(limits)) for n, s in strategies.items()}
        self.bg: dict = {}
        self.spoof = None            # (oid, side, placed_step)
        T = scenario.steps
        self.mid = [START_PX] * T
        self.equity = {n: [0.0] * T for n in strategies}
        self.pos = {n: [0] * T for n in strategies}
        self.quote_px = {n: [(None, None)] * T for n in strategies}
        self._last_mid = START_PX
        self.bg_flow = 0.0                    # decayed signed volume the background makers lean on
        self.max_abs_pos = {n: 0 for n in strategies}

    # -- background makers ---------------------------------------------------
    def _refresh_bg(self, t: int, p) -> None:
        R = _round(self.F[max(0, t - p.bg_lag)] + p.bg_flow_follow * self.bg_flow)
        want = {}
        for k in range(p.bg_levels):
            want[(BUY, R - p.bg_half - k)] = p.bg_qty
            want[(SELL, R + p.bg_half + k)] = p.bg_qty
        book, ex = self.ex.book, self.ex
        for key in [k for k in self.bg if k not in want]:
            for oid in self.bg.pop(key):
                ex.cancel(oid)
        for (side, px), q in want.items():
            oids = [o for o in self.bg.get((side, px), ()) if o in book.orders]
            cur = sum(book.orders[o].qty for o in oids)
            if cur > q:
                for o in oids:
                    ex.cancel(o)
                oids, cur = [], 0
            if cur < q:
                oid = ex.limit("BG", side, px, q - cur, post_only=False)
                if oid:
                    oids.append(oid)
            self.bg[(side, px)] = oids

    # -- one step ------------------------------------------------------------
    def step(self, t: int) -> None:
        ex, p, r = self.ex, self.sc.params_at(t), self.flow
        ex.begin_step(t)
        # draw ALL randomness first: consumption is independent of agent behaviour
        u_n = r.random()
        sides = [r.random() for _ in range(N_NOISE_DRAWS)]
        sizes = [r.random() for _ in range(N_NOISE_DRAWS)]
        u_inf = r.random()

        for port in self.ports.values():                       # 1
            if len(port.inflight) >= self.venue.latency_steps:
                port.apply(port.inflight.popleft())
        self._refresh_bg(t, p)                                 # 2

        # 3a spoofer: flash phantom size, trade into the inflated side, cancel
        if self.spoof is not None and t >= self.spoof[2] + 1:
            oid, side, _ = self.spoof
            ex.market("SPOOF", -side, 3)
            ex.cancel(oid)
            self.spoof = None
        if p.spoof_period and self.spoof is None and t % p.spoof_period == 0:
            side = BUY if (t // p.spoof_period) % 2 == 0 else SELL
            bp = ex.book.best(side)
            if bp is not None:
                oid = ex.limit("SPOOF", side, bp, p.spoof_qty, post_only=True)
                if oid:
                    self.spoof = (oid, side, t)

        # 3b informed trader: picks off quotes that are stale w.r.t. F(t+lead)
        target = self.F[t + p.inf_lead]
        bb, ba = ex.book.best(BUY), ex.book.best(SELL)
        if u_inf < p.inf_prob and ba is not None and bb is not None:
            if target - ba >= p.inf_min_edge:
                ex.market("INFORMED", BUY, p.inf_size, limit_px=math.floor(target - p.inf_min_edge))
            elif bb - target >= p.inf_min_edge:
                ex.market("INFORMED", SELL, p.inf_size, limit_px=math.ceil(target + p.inf_min_edge))

        # 3c inventory-trap predator
        d = self.traps.get(t)
        if d:
            ex.market("TRAP", d, p.trap_size)

        # 3d red-team baiter: deterministic schedule, consumes no randomness (paired comparisons hold)
        if p.bait_period:
            phase, d = t % p.bait_period, (BUY if (t // p.bait_period) % 2 == 0 else SELL)
            if phase < p.bait_len:
                ex.market("BAIT", d, p.bait_size)
            elif phase == p.bait_len and p.bait_strike:
                ex.market("BAIT", -d, p.bait_strike)

        # 3e noise flow
        n, pn, c = 0, math.exp(-p.noise_rate), math.exp(-p.noise_rate)
        while u_n > c and n < N_NOISE_DRAWS:
            n += 1
            pn *= p.noise_rate / n
            c += pn
        for i in range(n):
            ex.market("NOISE", BUY if sides[i] < 0.5 else SELL, 1 + int(sizes[i] * p.noise_max_size))

        # 4 observe -> decide
        book = ex.book
        bids, asks = book.depth(BUY, 5), book.depth(SELL, 5)
        if bids and asks:
            self._last_mid = 0.5 * (bids[0].px + asks[0].px)
        mid = self._last_mid
        self.mid[t] = mid
        tape = tuple(ex.tape)
        if p.bg_flow_follow:
            self.bg_flow = p.bg_flow_decay * self.bg_flow + sum(x.qty * x.aggressor for x in tape)
        for name, port in self.ports.items():
            acct = ex.accounts[name]
            fills = ex.drain(name)
            port.fills_log.extend(fills)
            obs = Observation(t, bids, asks, tape, fills, acct.pos, acct.cash,
                              port.resting(BUY), port.resting(SELL))
            eq = acct.cash + acct.pos * mid - acct.fee_c / 100
            self.equity[name][t] = eq
            self.pos[name][t] = acct.pos
            if abs(acct.pos) > self.max_abs_pos[name]:
                self.max_abs_pos[name] = abs(acct.pos)
            t0 = time.perf_counter_ns()
            try:
                dec = port.strat.decide(obs)
            except Exception:                                   # a crashing agent must not crash the venue
                port.errors += 1
                dec = Decision()
            port.lat_ns.append(time.perf_counter_ns() - t0)
            port.pending = port.gate.sanitize(dec, obs, eq)
            port.inflight.append(port.pending)
            pb, pa = port.pending.bid, port.pending.ask
            self.quote_px[name][t] = (pb.px if pb else None, pa.px if pa else None)
        for owner, buf in ex.fill_buf.items():                  # non-agent reports are never read
            if owner not in self.ports:
                buf.clear()
        if self.check:
            ex.check_conservation()

    def run(self) -> "World":
        for t in range(self.sc.steps):
            self.step(t)
        return self
