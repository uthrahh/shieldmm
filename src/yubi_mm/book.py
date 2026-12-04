"""Limit order book with strict price-time priority.

Data-structure choice (see SUBMISSION.md section 4):
  * price -> deque[Order] per side   : O(1) append, O(1) pop of the oldest order
  * heap of price levels per side    : O(log L) best-price discovery, lazily cleaned
  * lazy cancellation (live flag)    : O(1) cancel; dead entries are skipped when
                                       they reach the head of their level
  * per-level live quantity cache    : O(1) depth queries and level-empty tests
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import Callable, Optional

from .core import BUY, SELL, Level


class Order:
    __slots__ = ("oid", "owner", "side", "px", "qty", "live")

    def __init__(self, oid: int, owner: str, side: int, px: int, qty: int):
        self.oid, self.owner, self.side, self.px, self.qty = oid, owner, side, px, qty
        self.live = True


class OrderBook:
    def __init__(self) -> None:
        self._levels = {BUY: {}, SELL: {}}   # px -> deque[Order]
        self._qty = {BUY: {}, SELL: {}}      # px -> live qty
        self._heap = {BUY: [], SELL: []}     # BUY stores -px so heapq is a max-heap
        self.orders: dict[int, Order] = {}

    # ------------------------------------------------------------------ rest
    def add(self, o: Order) -> None:
        lv = self._levels[o.side]
        if o.px not in lv:
            lv[o.px] = deque()
            self._qty[o.side][o.px] = 0
            heapq.heappush(self._heap[o.side], -o.px if o.side == BUY else o.px)
        lv[o.px].append(o)
        self._qty[o.side][o.px] += o.qty
        self.orders[o.oid] = o

    def cancel(self, oid: int) -> bool:
        o = self.orders.pop(oid, None)
        if o is None or not o.live:
            return False
        o.live = False
        self._qty[o.side][o.px] -= o.qty
        return True

    # ----------------------------------------------------------------- query
    def best(self, side: int) -> Optional[int]:
        h, q = self._heap[side], self._qty[side]
        while h:
            px = -h[0] if side == BUY else h[0]
            if q.get(px, 0) > 0:
                return px
            heapq.heappop(h)                       # level exhausted: clean up
            self._levels[side].pop(px, None)
            q.pop(px, None)
        return None

    def depth(self, side: int, n: int) -> tuple:
        live = [(px, q) for px, q in self._qty[side].items() if q > 0]
        live.sort(reverse=(side == BUY))
        return tuple(Level(px, q) for px, q in live[:n])

    # ----------------------------------------------------------------- match
    def sweep(self, aggressor_side: int, qty: int, limit_px: Optional[int],
              owner: str, on_fill: Callable[[Order, int, int], None]) -> int:
        """Match `qty` against the opposite side, best price first, FIFO within a
        level. Self-trade prevention: the aggressor's own resting orders are
        cancelled (cancel-resting) instead of traded against."""
        opp = -aggressor_side
        remaining = qty
        while remaining > 0:
            bp = self.best(opp)
            if bp is None:
                break
            if limit_px is not None and (
                (aggressor_side == BUY and bp > limit_px)
                or (aggressor_side == SELL and bp < limit_px)
            ):
                break
            dq = self._levels[opp][bp]
            while dq and remaining > 0:
                o = dq[0]
                if not o.live:
                    dq.popleft()
                    continue
                if o.owner == owner:               # STP: cancel resting
                    dq.popleft()
                    o.live = False
                    self._qty[opp][bp] -= o.qty
                    self.orders.pop(o.oid, None)
                    continue
                n = o.qty if o.qty < remaining else remaining
                o.qty -= n
                self._qty[opp][bp] -= n
                remaining -= n
                if o.qty == 0:
                    o.live = False
                    dq.popleft()
                    self.orders.pop(o.oid, None)
                on_fill(o, bp, n)
        return qty - remaining

    # ------------------------------------------------------------ diagnostics
    def check(self) -> None:
        """Structural invariants; used by tests and the fuzzer."""
        bb, ba = self.best(BUY), self.best(SELL)
        assert bb is None or ba is None or bb < ba, f"crossed book {bb} >= {ba}"
        for side in (BUY, SELL):
            for px, dq in self._levels[side].items():
                live = sum(o.qty for o in dq if o.live)
                assert live == self._qty[side][px], "level qty cache drift"
                assert all(o.qty > 0 for o in dq if o.live), "live order with qty<=0"
        for o in self.orders.values():
            assert o.live and o.qty > 0, "registry holds dead order"
