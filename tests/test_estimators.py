"""Known-answer tests: synthetic markets where the correct estimate is derivable on paper.

An estimator that merely "seems to help" in a backtest can be wrong in a way that happens to pay.
These tests pin each online estimator to its analytical target.
"""
import random

import pytest

from yubi_mm.agent import ShieldMM, ShieldParams
from yubi_mm.core import Level, Observation, Trade


def _obs(t, mid2, trades):
    """mid2 = 2*mid (integer); book is mid +/- 2 ticks."""
    lo = (mid2 - 4) // 2
    return Observation(t, (Level(lo, 4),), (Level(lo + 4, 4),), tuple(trades), (), 0, 0, None, None)


def _flow(rng):
    v = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
    return v


def _run_lambda(kappa, delay, steps=6000, seed=1):
    """Signed flow v_t; the mid moves kappa*v_{t-delay} (impact arrives `delay` steps late, like a
    lagging background book). D1 regresses mid(t+h)-mid(t) on OFI(t)=sum rho^j v_{t-j}."""
    rng = random.Random(seed)
    a = ShieldMM()
    v_hist, mid = [], 20000.0                      # mid in half-ticks*... kept as float, quantised below
    for t in range(steps):
        v = _flow(rng)
        v_hist.append(v)
        if len(v_hist) > delay:
            mid += kappa * v_hist[-1 - delay] * 2   # *2: we track 2*mid
        m2 = int(round(mid))
        a.decide(_obs(t, m2, [Trade(t, m2 // 2, abs(v), 1 if v > 0 else -1)]))
    return a


def test_efficient_market_gives_no_spurious_impact_alpha():
    """Impact is immediate and permanent: the FUTURE move is unpredictable from past flow, so the
    predictive coefficient must be ~0 (a naive 'flow is momentum' prior would be wrong here)."""
    a = _run_lambda(kappa=0.5, delay=0)
    assert abs(a.lam) < 0.05


def test_delayed_impact_recovers_analytical_coefficient():
    """mid moves kappa*v_{t-2}. With OFI decay rho and horizon h=4:
    Cov(OFI_t, y_t) = kappa*s2*(1+rho), Var(OFI_t) = s2/(1-rho^2)  =>  lambda* = kappa(1+rho)(1-rho^2)."""
    kappa = 0.3
    a = _run_lambda(kappa=kappa, delay=2)
    rho = a.p.ofi_decay
    target = kappa * (1 + rho) * (1 - rho ** 2)
    assert a.lam == pytest.approx(target, rel=0.25)


def _run_gm(recover, steps=36000, seed=7, alpha=0.3, J=2):
    """Glosten-Milgrom market: one 1-lot trade every P = gm_h+1 steps, random side; with probability
    alpha the taker is informed and the mid then moves J ticks their way, permanently.
    Spacing the trades by gm_h+1 makes markout windows disjoint, so each sample is i.i.d.
    (with overlapping windows, earlier same-side samples already contain part of the move being
    learned, which biases a running mean down by ~w*(h-1)/2*alpha*J: a property of the test market,
    not of the estimator, so it is excluded here)."""
    rng = random.Random(seed)
    a = ShieldMM(ShieldParams(gm_recover=recover))
    P, m2, acc, n = a.p.gm_h + 1, 20000, {1: 0.0, -1: 0.0}, 0
    for t in range(steps):
        trades = []
        if t % P == 0:
            side = 1 if rng.random() < 0.5 else -1
            trades = [Trade(t, m2 // 2, 1, side)]
        a.decide(_obs(t, m2, trades))
        if trades and rng.random() < alpha:
            m2 += 2 * J * trades[0].aggressor
        if t >= steps // 6:
            n += 1
            for s_ in (1, -1):
                acc[s_] += a.gm[s_]
    return a, {s_: acc[s_] / n for s_ in (1, -1)}, P


def test_gm_recovers_informed_fraction_times_jump():
    """E[taker-signed move | trade] = alpha*J on both sides; with no decay D5's long-run mean must hit it."""
    _, avg, _ = _run_gm(recover=0.0)
    for side in (1, -1):
        assert avg[side] == pytest.approx(0.3 * 2, rel=0.12)


def test_gm_decay_is_the_documented_shrinkage():
    """The anti-lock-out decay r is a deliberate prior toward 0. Per step a side is updated with
    probability k = 0.5/P at weight w, then decays by r, so the stationary mean is
    (1-r) k w mu / (r + k w (1-r)): evidence-weighted, never a free parameter in disguise."""
    a, avg, P = _run_gm(recover=ShieldParams().gm_recover)
    w, r, k = a.p.gm_alpha, a.p.gm_recover, 0.5 / P
    target = (1 - r) * k * w * 0.6 / (r + k * w * (1 - r))
    for side in (1, -1):
        assert avg[side] == pytest.approx(target, rel=0.15)


def test_gm_is_zero_when_flow_is_uninformed_even_if_heavily_one_sided():
    """The red-team property: one-sided but uninformative flow must not raise D5 (costly to fake)."""
    a = ShieldMM()
    for t in range(3000):
        a.decide(_obs(t, 20000, [Trade(t, 10000, 2, 1)]))      # every trade a buy, price never moves
    assert abs(a.gm[1]) < 0.05
