"""The live defence will change the rules. Invariants must survive every knob, and the agent must react sensibly."""
import dataclasses
import statistics as st

import pytest

from yubi_mm.agent import ShieldMM
from yubi_mm.core import BUY, SELL
from yubi_mm.exchange import VENUE, Exchange
from yubi_mm.metrics import episode_metrics
from yubi_mm.registry import AGENTS
from yubi_mm.risk import RiskLimits
from yubi_mm.scenarios import SCENARIOS
from yubi_mm.world import Venue, World

STEPS = 1200


def _w(scen, seed, venue=Venue(), limits=RiskLimits(), agents=("shield_mm",), check=True):
    sc = dataclasses.replace(SCENARIOS[scen], steps=STEPS)
    return World(sc, seed, {a: AGENTS[a]() for a in agents}, limits=limits, venue=venue,
                 check_invariants=check).run()


@pytest.mark.parametrize("latency", [1, 2, 3, 5])
def test_position_cap_holds_at_any_latency_because_gateway_rechecks(latency):
    lim = RiskLimits(max_position=10)
    for scen in ("inventory_trap", "news_jumps"):
        w = _w(scen, 7, Venue(latency_steps=latency), lim, ("shield_mm", "fixed_spread"))
        assert max(w.max_abs_pos.values()) <= 10


def test_more_latency_costs_money_monotonically_on_average():
    pnl = {}
    for lat in (1, 3, 6):
        pnl[lat] = st.mean(episode_metrics(_w("news_jumps", s, Venue(latency_steps=lat), check=False), "shield_mm")
                           ["pnl_mid"] for s in (1, 2, 3))
    assert pnl[1] > pnl[3] > pnl[6]          # stale quotes get picked off more: the model behaves physically


def test_fees_are_exact_integers_and_conserved_including_venue():
    ex = Exchange(maker_fee_c=-20, taker_fee_c=35)     # rebate 0.2 tick, fee 0.35 tick per lot
    ex.limit("m", SELL, 100, 5)
    ex.market("t", BUY, 3)
    assert ex.accounts["m"].fee_c == -60 and ex.accounts["t"].fee_c == 105 and ex.accounts[VENUE].fee_c == -45
    ex.check_conservation()


def test_agent_prices_in_maker_fees():
    a, b = ShieldMM(), ShieldMM()
    a.on_venue(Venue(maker_fee_c=0), RiskLimits())
    b.on_venue(Venue(maker_fee_c=50), RiskLimits())
    assert b.p.min_edge == pytest.approx(a.p.min_edge + 0.5)


def test_halving_position_limit_is_respected_and_agent_adapts_its_soft_limits():
    lim = RiskLimits(max_position=10)
    w = _w("inventory_trap", 3, limits=lim)
    agent = w.ports["shield_mm"].strat
    assert agent.p.max_pos == 10 and w.max_abs_pos["shield_mm"] <= 10


def test_world_rejects_impossible_latency():
    with pytest.raises(ValueError):
        World(SCENARIOS["calm"], 1, {}, venue=Venue(latency_steps=0))
