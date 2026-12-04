"""Order book: priority rules, cancels, STP, and differential fuzz vs a naive reference."""
import random

from yubi_mm.book import Order, OrderBook
from yubi_mm.core import BUY, SELL
from yubi_mm.exchange import Exchange


def test_price_then_time_priority():
    ex = Exchange()
    ex.limit("a", SELL, 101, 5)
    ex.limit("b", SELL, 100, 5)
    ex.limit("c", SELL, 100, 5)               # same price as b, later
    ex.market("t", BUY, 7)
    assert ex.accounts["b"].pos == -5          # best price first, then oldest
    assert ex.accounts["c"].pos == -2
    assert ex.accounts["a"].pos == 0


def test_cancel_removes_liquidity_and_cleans_level():
    ex = Exchange()
    o = ex.limit("a", BUY, 99, 3)
    ex.limit("a", BUY, 98, 3)
    assert ex.book.best(BUY) == 99
    assert ex.cancel(o) is True
    assert ex.cancel(o) is False               # idempotent: no double cancel
    assert ex.book.best(BUY) == 98
    assert ex.market("t", SELL, 10) == 3       # cancelled qty can never fill


def test_post_only_rejects_cross_and_marketable_limit_rests_remainder():
    ex = Exchange()
    ex.limit("m", SELL, 100, 2)
    assert ex.limit("x", BUY, 100, 1, post_only=True) is None
    assert ex.rejects == 1
    oid = ex.limit("x", BUY, 100, 5)           # 2 fill, 3 rest
    assert ex.accounts["x"].pos == 2 and ex.book.best(BUY) == 100 and oid
    assert ex.book.depth(BUY, 1)[0].qty == 3


def test_self_trade_prevention_cancels_resting_instead_of_trading():
    ex = Exchange()
    ex.limit("a", SELL, 100, 5)
    ex.limit("b", SELL, 101, 5)
    filled = ex.market("a", BUY, 3)
    assert filled == 3 and ex.accounts["a"].pos == 3 and ex.accounts["b"].pos == -3
    assert ex.accounts["a"].cash == -303        # traded with b at 101, never with itself
    ex.check_conservation()


def test_no_fill_larger_than_remaining_and_no_double_fill():
    ex = Exchange()
    ex.limit("m", SELL, 100, 4)
    ex.market("t1", BUY, 3)
    ex.market("t2", BUY, 3)
    assert ex.accounts["t1"].pos == 3 and ex.accounts["t2"].pos == 1
    assert ex.accounts["m"].pos == -4
    assert ex.book.best(SELL) is None


class RefBook:
    """O(n) obviously-correct reference: list of (px, seq, owner, qty)."""
    def __init__(self):
        self.o, self.seq = [], 0

    def add(self, side, px, qty, owner):
        self.seq += 1
        self.o.append([side, px, self.seq, owner, qty])
        return self.seq

    def cancel(self, seq):
        self.o = [x for x in self.o if x[2] != seq]

    def market(self, side, qty, owner):
        fills = []
        while qty > 0:
            cands = [x for x in self.o if x[0] == -side and x[3] != owner]
            own = [x for x in self.o if x[0] == -side and x[3] == owner]
            if not cands:
                for x in own:                      # walked the whole side: cancel-resting STP hits all own
                    self.o.remove(x)
                break
            best = min(cands, key=lambda x: (x[1], x[2])) if side == BUY else min(cands, key=lambda x: (-x[1], x[2]))
            # STP: own orders that sit at a better-or-equal price level and earlier are cancelled when reached
            for x in own:
                better = x[1] < best[1] if side == BUY else x[1] > best[1]
                same_earlier = x[1] == best[1] and x[2] < best[2]
                if better or same_earlier:
                    self.o.remove(x)
            n = min(qty, best[4])
            best[4] -= n
            qty -= n
            fills.append((best[1], n, best[3]))
            if best[4] == 0:
                self.o.remove(best)
        return fills


def test_differential_fuzz_against_reference():
    rng = random.Random(2024)
    for _trial in range(40):
        book, ref, live = OrderBook(), RefBook(), {}
        oid = 0
        for _ in range(250):
            r = rng.random()
            owner = rng.choice("abc")
            if r < 0.5:
                side = rng.choice((BUY, SELL))
                px = 100 + (-rng.randint(1, 6) if side == BUY else rng.randint(1, 6))
                q = rng.randint(1, 5)
                oid += 1
                book.add(Order(oid, owner, side, px, q))
                live[oid] = ref.add(side, px, q, owner)
            elif r < 0.7 and live:
                k = rng.choice(list(live))
                book.cancel(k)
                ref.cancel(live.pop(k))
            else:
                side, q = rng.choice((BUY, SELL)), rng.randint(1, 9)
                got = []
                book.sweep(side, q, None, owner, lambda o, p, n: got.append((p, n, o.owner)))
                assert got == ref.market(side, q, owner)
            book.check()
