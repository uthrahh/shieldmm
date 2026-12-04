"""Accounting identities and determinism."""
import random

from yubi_mm.core import BUY, SELL
from yubi_mm.exchange import Exchange


def _storm(seed):
    rng, ex, live = random.Random(seed), Exchange(), []
    for i in range(4000):
        ex.begin_step(i)
        r = rng.random()
        who = f"p{rng.randrange(5)}"
        if r < 0.5:
            side = rng.choice((BUY, SELL))
            px = 1000 + rng.randint(-5, 5)               # may cross: matched immediately
            oid = ex.limit(who, side, px, rng.randint(1, 6), post_only=rng.random() < 0.3)
            if oid:
                live.append(oid)
        elif r < 0.7 and live:
            ex.cancel(live.pop(rng.randrange(len(live))))
        else:
            ex.market(who, rng.choice((BUY, SELL)), rng.randint(1, 8))
        if i % 97 == 0:
            ex.check_conservation()
    ex.check_conservation()
    return ex


def test_cash_and_position_conserved_under_random_storm():
    for seed in range(5):
        ex = _storm(seed)
        assert ex.n_fills > 100


def test_exact_integer_money():
    ex = _storm(1)
    for a in ex.accounts.values():
        assert isinstance(a.cash, int) and isinstance(a.pos, int)


def test_bit_for_bit_determinism():
    assert _storm(3).digest == _storm(3).digest
    assert _storm(3).digest != _storm(4).digest
