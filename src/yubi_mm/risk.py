"""RiskGate: the last line of defence between *any* strategy and the exchange.

The gate is deliberately independent of strategy code. Whatever a strategy
returns (bugs, NaNs, hostile fuzz), the sanitised Decision satisfies:

  I1  |position| <= max_position at all times, including the worst case where
      every resting quote fills completely (exposure-aware sizing).
  I2  quotes never cross the book or each other (post-only safe, no self-lock).
  I3  prices stay inside a collar around mid (fat-finger protection).
  I4  IOC `take` can only reduce |position| (never opens risk).
  I5  drawdown kill-switch: breach => pull everything, flatten, then cool down.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .core import BUY, SELL, Decision, Observation, Quote


@dataclass(frozen=True)
class RiskLimits:
    max_position: int = 20
    max_quote_qty: int = 10
    collar_ticks: int = 25            # max distance of a quote from mid
    max_drawdown: float = 600.0       # ticks*lots, mid-marked, from running peak
    cooldown_steps: int = 40


class RiskGate:
    def __init__(self, limits: RiskLimits = RiskLimits()):
        self.lim = limits
        self.peak = 0.0
        self.killed_until = -1
        self.kill_count = 0
        self.violations_blocked = 0   # how many times the gate had to intervene

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _ok_int(x) -> bool:
        return isinstance(x, int) and not isinstance(x, bool)

    def _flatten(self, obs: Observation) -> Decision:
        if obs.position == 0:
            return Decision()
        side = SELL if obs.position > 0 else BUY
        book_qty = (obs.bids if side == SELL else obs.asks)
        avail = book_qty[0].qty if book_qty else 0
        return Decision(take_side=side, take_qty=min(abs(obs.position), max(avail, 0), self.lim.max_quote_qty * 2))

    # --------------------------------------------------------------- sanitise
    def sanitize(self, d: Decision, obs: Observation, cash_marked_equity: float) -> Decision:
        lim = self.lim
        mid = obs.mid
        # ---- I5 kill switch ------------------------------------------------
        self.peak = max(self.peak, cash_marked_equity)
        if obs.step >= self.killed_until and self.peak - cash_marked_equity > lim.max_drawdown:
            self.killed_until = obs.step + lim.cooldown_steps
            self.kill_count += 1
            self.peak = cash_marked_equity          # re-arm relative to the post-stop level
        if obs.step < self.killed_until:
            return self._flatten(obs)
        if mid is None or d is None:
            return Decision()

        pos = obs.position
        bb, ba = obs.best_bid, obs.best_ask

        # ---- I4 take can only reduce risk ------------------------------------
        t_side, t_qty = 0, 0
        if d.take_qty and self._ok_int(d.take_qty) and d.take_side in (BUY, SELL):
            if (pos > 0 and d.take_side == SELL) or (pos < 0 and d.take_side == BUY):
                t_side, t_qty = d.take_side, min(d.take_qty, abs(pos), lim.max_quote_qty * 2)
        pos_after_take = pos + t_side * t_qty

        bid = self._clean(d.bid, BUY, mid, bb, ba, pos_after_take)
        ask = self._clean(d.ask, SELL, mid, bb, ba, pos_after_take)
        # ---- I2 no self-lock -------------------------------------------------
        if bid and ask and bid.px >= ask.px:
            bid = ask = None
        if (bid, ask, t_qty) != (d.bid, d.ask, d.take_qty if d.take_side else 0):
            self.violations_blocked += 1
        return Decision(bid, ask, t_side, t_qty)

    def gateway(self, d: Decision, pos: int) -> Decision:
        """Pre-trade check at SEND time with the *current* position. Decisions are sized when they
        are made; with latency > 1 step the position can move before they reach the venue, so the
        exposure invariant (I1) must be re-enforced here, like an exchange gateway risk check."""
        lim = self.lim
        t_side, t_qty = d.take_side, d.take_qty
        if not ((pos > 0 and t_side == SELL) or (pos < 0 and t_side == BUY)):
            t_side, t_qty = 0, 0
        t_qty = min(t_qty, abs(pos))
        p2 = pos + t_side * t_qty
        bid, ask = d.bid, d.ask
        if bid is not None:
            n = min(bid.qty, lim.max_position - p2)
            bid = Quote(bid.px, n) if n > 0 else None
        if ask is not None:
            n = min(ask.qty, lim.max_position + p2)
            ask = Quote(ask.px, n) if n > 0 else None
        out = Decision(bid, ask, t_side, t_qty)
        if out != d:
            self.violations_blocked += 1
        return out

    def _clean(self, q: Optional[Quote], side: int, mid: float,
               bb: Optional[int], ba: Optional[int], pos: int) -> Optional[Quote]:
        if q is None:
            return None
        px, qty = q.px, q.qty
        if not (self._ok_int(px) and self._ok_int(qty)) or qty <= 0:
            return None                                   # NaN / float / garbage
        lim = self.lim
        # I1: worst-case exposure if this quote fully fills
        room = lim.max_position - pos if side == BUY else lim.max_position + pos
        qty = min(qty, lim.max_quote_qty, max(room, 0))
        if qty <= 0:
            return None
        # I3 collar
        if abs(px - mid) > lim.collar_ticks:
            return None
        # I2 post-only: must not cross the opposite touch
        if side == BUY and ba is not None and px >= ba:
            px = ba - 1
        if side == SELL and bb is not None and px <= bb:
            px = bb + 1
        return Quote(px, qty)
