"""RiskGate invariants against hostile / buggy strategies running in the full world."""
import dataclasses
import random

from yubi_mm.core import BUY, SELL, Decision, Observation, Quote
from yubi_mm.risk import RiskGate, RiskLimits
from yubi_mm.scenarios import SCENARIOS
from yubi_mm.world import World


class Hostile:
    """Emits garbage: huge sizes, floats, NaN, negatives, crossed and absurd prices, bad takes."""
    name = "hostile"

    def __init__(self, seed):
        self.r = random.Random(seed)

    def _q(self, mid):
        k = self.r.random()
        m = int(mid)
        if k < 0.1:
            return None
        if k < 0.2:
            return Quote(float("nan"), 5)
        if k < 0.3:
            return Quote(m, -3)
        if k < 0.4:
            return Quote(m + self.r.randint(-1000, 1000), 10 ** 6)
        if k < 0.5:
            return Quote(m, 0)
        return Quote(m + self.r.randint(-6, 6), self.r.randint(1, 500))

    def decide(self, obs):
        m = obs.mid or 10_000
        return Decision(self._q(m), self._q(m), self.r.choice((BUY, SELL, 0, 7)), self.r.randint(-5, 500))


def test_position_never_exceeds_hard_limit_under_hostile_strategy():
    lim = RiskLimits(max_position=12)
    for scen in ("news_jumps", "inventory_trap", "toxic_burst"):
        sc = dataclasses.replace(SCENARIOS[scen], steps=1500)
        for seed in range(3):
            w = World(sc, seed, {"h": Hostile(seed)}, limits=lim, check_invariants=True).run()
            assert w.max_abs_pos["h"] <= lim.max_position, (scen, seed)
            assert w.ports["h"].gate.violations_blocked > 0       # the gate really did intervene
            assert w.ports["h"].errors == 0


def test_aggressive_one_sided_quoting_cannot_breach_limit_even_in_a_trap():
    class AlwaysBid:
        name = "always_bid"
        def decide(self, obs):
            b = obs.best_bid
            return Decision(Quote(b + 1, 50), None) if b else Decision()
    lim = RiskLimits(max_position=15, max_drawdown=1e9)
    sc = dataclasses.replace(SCENARIOS["inventory_trap"], steps=2000)
    w = World(sc, 11, {"b": AlwaysBid()}, limits=lim).run()
    assert 0 < w.max_abs_pos["b"] <= 15


def _obs(pos=0, step=0):
    return Observation(step, (type("L", (), {"px": 100, "qty": 5})(),), (type("L", (), {"px": 102, "qty": 5})(),),
                       (), (), pos, 0, None, None)


def test_take_can_only_reduce_exposure():
    g = RiskGate(RiskLimits(max_position=10))
    o = _obs(pos=4)
    assert g.sanitize(Decision(take_side=BUY, take_qty=5), o, 0.0).take_qty == 0       # would add risk
    d = g.sanitize(Decision(take_side=SELL, take_qty=9), o, 0.0)
    assert (d.take_side, d.take_qty) == (SELL, 4)                                      # capped at |pos|


def test_quotes_never_cross_or_self_lock():
    g = RiskGate()
    d = g.sanitize(Decision(Quote(105, 3), Quote(95, 3)), _obs(), 0.0)                 # both through the book
    assert d.bid is None or d.bid.px < 102
    assert d.ask is None or d.ask.px > 100
    assert not (d.bid and d.ask and d.bid.px >= d.ask.px)


def test_exposure_aware_sizing_counts_resting_fill_worst_case():
    g = RiskGate(RiskLimits(max_position=10))
    d = g.sanitize(Decision(Quote(99, 8), Quote(103, 8)), _obs(pos=7), 0.0)
    assert d.bid.qty == 3                                                              # 7 + 3 == limit
    assert d.ask.qty == 8                                                              # selling reduces long


def test_price_collar_blocks_fat_finger():
    g = RiskGate(RiskLimits(collar_ticks=10))
    assert g.sanitize(Decision(Quote(50, 1), None), _obs(), 0.0).bid is None


def test_drawdown_kill_switch_pulls_quotes_flattens_then_recovers():
    lim = RiskLimits(max_drawdown=100, cooldown_steps=10)
    g = RiskGate(lim)
    g.sanitize(Decision(Quote(99, 1), None), _obs(pos=3, step=0), 0.0)
    d = g.sanitize(Decision(Quote(99, 1), Quote(103, 1)), _obs(pos=3, step=1), -150.0)  # breach
    assert d.bid is None and d.ask is None and d.take_side == SELL and d.take_qty == 3
    assert g.kill_count == 1
    d = g.sanitize(Decision(Quote(99, 1), None), _obs(pos=0, step=5), -150.0)
    assert d.bid is None                                                               # still cooling down
    d = g.sanitize(Decision(Quote(99, 1), None), _obs(pos=0, step=12), -150.0)
    assert d.bid is not None                                                           # re-enabled, re-armed


def test_strategy_exception_is_contained_and_counted():
    class Boom:
        name = "boom"
        def decide(self, obs):
            raise RuntimeError("bug")
    sc = dataclasses.replace(SCENARIOS["calm"], steps=300)
    w = World(sc, 1, {"x": Boom()}).run()
    assert w.ports["x"].errors == 300 and w.max_abs_pos["x"] == 0
