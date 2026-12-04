"""Adversarial regression suite: the agent must stay inside its guarantees in every regime."""
import dataclasses
import statistics as st

import pytest

from yubi_mm.metrics import episode_metrics
from yubi_mm.registry import AGENTS
from yubi_mm.risk import RiskLimits
from yubi_mm.scenarios import SCENARIOS
from yubi_mm.world import World

STEPS = 1600


def run(scen, seed, agent):
    sc = dataclasses.replace(SCENARIOS[scen], steps=STEPS)
    w = World(sc, seed, {agent: AGENTS[agent]()}, check_invariants=(seed == 100)).run()
    return episode_metrics(w, agent)


@pytest.mark.parametrize("scen", list(SCENARIOS))
def test_shield_respects_limits_and_never_errors(scen):
    for seed in (100, 101):
        m = run(scen, seed, "shield_mm")
        assert m["max_abs_pos"] <= RiskLimits().max_position
        assert m["errors"] == 0
        assert m["kills"] == 0, "risk kill-switch should be a last resort, not a regular event"


@pytest.mark.parametrize("scen", ["toxic_burst", "vol_spike"])
def test_shield_beats_naive_quoter_where_adverse_selection_dominates(scen):
    diffs = [run(scen, s, "shield_mm")["pnl_mid"] - run(scen, s, "fixed_spread")["pnl_mid"] for s in (100, 101, 102)]
    assert st.mean(diffs) > 0 and sum(d > 0 for d in diffs) >= 2   # per-seed noise is real (97% win-rate in the full run)


def test_shield_drawdown_far_below_naive_in_toxic_flow():
    s = run("toxic_burst", 100, "shield_mm")
    f = run("toxic_burst", 100, "fixed_spread")
    assert s["max_dd"] * 5 < f["max_dd"]


def test_spoofing_does_not_degrade_shield_vs_textbook_microprice():
    s = [run("spoofing", sd, "shield_mm")["pnl_mid"] for sd in (100, 101)]
    m = [run("spoofing", sd, "as_microprice")["pnl_mid"] for sd in (100, 101)]
    assert st.mean(s) > st.mean(m)


def test_inventory_trap_loss_is_bounded_by_hard_limit():
    m = run("inventory_trap", 100, "shield_mm")
    # worst case per trap = limit * jump; with a 12-tick jump and 20-lot cap
    assert m["max_dd"] <= RiskLimits().max_position * 12 + 100


def test_random_markets_are_deterministic_and_actually_different():
    from yubi_mm.scenarios import random_scenario
    assert random_scenario(3) == random_scenario(3)
    assert len({(random_scenario(s).base.sigma, random_scenario(s).base.inf_prob) for s in range(20)}) == 20


@pytest.mark.parametrize("seed", [100, 101, 102])
def test_shield_survives_randomised_out_of_sample_markets(seed):
    from yubi_mm.scenarios import random_scenario
    sc = dataclasses.replace(random_scenario(seed), steps=STEPS)
    w = World(sc, seed, {"s": AGENTS["shield_mm"]()}, check_invariants=True).run()
    m = episode_metrics(w, "s")
    assert m["max_abs_pos"] <= RiskLimits().max_position and m["errors"] == 0


def test_redteam_market_teaches_d1_mean_reversion():
    """In a market whose flow impact is transient, the signed impact estimate must go negative."""
    from yubi_mm.agent import ShieldMM
    from yubi_mm.scenarios import get_scenario
    a = ShieldMM()
    World(dataclasses.replace(get_scenario("bait_control", 5), steps=2000), 5, {"s": a}).run()
    assert a.lam < 0


def test_shield_stays_profitable_under_momentum_ignition_where_textbook_as_does_not():
    from yubi_mm.scenarios import get_scenario
    pnl = {}
    for ag in ("shield_mm", "as_mid"):
        pnl[ag] = st.mean(episode_metrics(World(dataclasses.replace(get_scenario("signal_baiting", sd), steps=STEPS),
                                                sd, {ag: AGENTS[ag]()}).run(), ag)["pnl_mid"] for sd in (100, 101, 102))
    assert pnl["shield_mm"] > 0 > pnl["as_mid"]


def test_optimised_attack_regression_d7_turns_a_loss_into_a_profit():
    """The attack optimiser's worst find drove the pre-D7 agent deep into loss. With D7 (no resting
    quote in the path of D1's own forecast) the same attack must leave ShieldMM profitable, and far
    better off than the identical agent without D7. Held-out seeds, not the search's train seeds."""
    from yubi_mm.scenarios import get_scenario
    pnl = {}
    for ag in ("shield_mm", "shield_no_pred_pull"):
        pnl[ag] = st.mean(episode_metrics(World(dataclasses.replace(get_scenario("optimised_attack", sd), steps=STEPS),
                                                sd, {ag: AGENTS[ag]()}).run(), ag)["pnl_mid"] for sd in (100, 101, 102))
    assert pnl["shield_mm"] > 0 and pnl["shield_mm"] > pnl["shield_no_pred_pull"] + 500
