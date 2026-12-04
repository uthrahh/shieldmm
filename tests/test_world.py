"""Determinism, common random numbers, and whole-world conservation."""
import dataclasses

from yubi_mm.agent import ShieldMM
from yubi_mm.baselines import ASMicropriceMM, FixedSpreadMM
from yubi_mm.scenarios import SCENARIOS
from yubi_mm.world import World


def _short(name, steps=900):
    return dataclasses.replace(SCENARIOS[name], steps=steps)


def test_same_seed_same_agent_is_bit_identical():
    a = World(_short("news_jumps"), 5, {"s": ShieldMM()}).run()
    b = World(_short("news_jumps"), 5, {"s": ShieldMM()}).run()
    assert a.ex.digest == b.ex.digest and a.equity["s"] == b.equity["s"]


def test_different_seed_differs():
    a = World(_short("news_jumps"), 5, {"s": ShieldMM()}).run()
    b = World(_short("news_jumps"), 6, {"s": ShieldMM()}).run()
    assert a.ex.digest != b.ex.digest


def test_common_random_numbers_across_agents():
    """Agents must face the same latent path and consume identical flow randomness."""
    a = World(_short("toxic_burst", 1100), 9, {"x": FixedSpreadMM()}).run()
    b = World(_short("toxic_burst", 1100), 9, {"x": ShieldMM()}).run()
    assert a.F == b.F
    assert a.flow.getstate() == b.flow.getstate()


def test_global_conservation_in_every_scenario_with_three_agents():
    for name in SCENARIOS:
        w = World(_short(name, 700), 3,
                  {"f": FixedSpreadMM(), "a": ASMicropriceMM(), "s": ShieldMM()}, check_invariants=True).run()
        w.ex.check_conservation()                    # cash and position sum to exactly zero
        for n in ("f", "a", "s"):
            assert w.max_abs_pos[n] <= 20
