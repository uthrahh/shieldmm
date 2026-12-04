"""Behavioural unit tests for ShieldMM on synthetic observations."""
import dataclasses

from yubi_mm.agent import ShieldMM, ShieldParams
from yubi_mm.baselines import ASMicropriceMM
from yubi_mm.core import BUY, SELL, Fill, Level, Observation, Trade
from yubi_mm.scenarios import SCENARIOS
from yubi_mm.world import World


def obs(step, pos=0, bids=((100, 4),), asks=((104, 4),), trades=(), fills=(), my_bid=None, my_ask=None):
    return Observation(step, tuple(Level(*b) for b in bids), tuple(Level(*a) for a in asks),
                       tuple(trades), tuple(fills), pos, 0, my_bid, my_ask)


def warm(agent, n=30, **kw):
    d = None
    for t in range(n):
        d = agent.decide(obs(t, **kw))
    return d, n


def test_symmetric_when_flat_and_quiet():
    d, _ = warm(ShieldMM())
    assert d.bid.px < 102 < d.ask.px and d.bid.qty == d.ask.qty
    assert abs((102 - d.bid.px) - (d.ask.px - 102)) <= 1


def test_inventory_skew_long_lowers_quotes_and_shrinks_bid():
    flat, _ = warm(ShieldMM())
    long_, _ = warm(ShieldMM(), pos=12)
    assert long_.ask.px <= flat.ask.px and long_.bid.px <= flat.bid.px
    assert long_.bid.qty < flat.bid.qty and long_.ask.qty >= flat.ask.qty


def test_unwind_ioc_triggers_only_near_limit():
    d, _ = warm(ShieldMM(), pos=10)
    assert d.take_qty == 0
    d, _ = warm(ShieldMM(), pos=17)
    assert d.take_side == SELL and d.take_qty == 17 - 10


def test_one_sided_buy_flood_widens_or_pulls_ask_but_not_bid():
    a, b = ShieldMM(), ShieldMM()
    warm(a), warm(b)
    base = b.decide(obs(30))
    for t in range(30, 40):
        flood = [Trade(t, 104, 4, BUY)] * 3
        d = a.decide(obs(t, trades=flood))
    assert d.ask is None or d.ask.px > base.ask.px or d.ask.qty < base.ask.qty
    assert d.bid is not None                                   # the safe side keeps quoting


def test_markout_penalty_decays_when_there_are_no_fills():
    a = ShieldMM()
    warm(a)
    for t in range(30, 36):                                   # toxic fills: we sold, price ran away
        a.decide(obs(t, fills=[Fill(t, 5, SELL, 103, 3)], bids=((110, 4),), asks=((114, 4),)))
    for t in range(36, 44):                                   # let the 6-step markouts mature
        a.decide(obs(t, bids=((110, 4),), asks=((114, 4),)))
    hurt = a.edge_ewma[SELL]
    assert hurt < a.p.markout_target - 1.0
    for t in range(44, 400):
        a.decide(obs(t, bids=((110, 4),), asks=((114, 4),)))
    assert a.edge_ewma[SELL] > hurt + 0.5 * (a.p.markout_target - hurt)   # recovers without needing fills


def test_ignores_displayed_depth_spoof_but_textbook_microprice_does_not():
    sh_a, sh_b = ShieldMM(), ShieldMM()
    mp_a, mp_b = ASMicropriceMM(), ASMicropriceMM()
    for agent in (sh_a, sh_b, mp_a, mp_b):
        warm(agent)
    normal = dict(bids=((100, 4),), asks=((104, 4),))
    spoof = dict(bids=((100, 400),), asks=((104, 4),))        # phantom size on the bid
    s1, s2 = sh_a.decide(obs(30, **normal)), sh_b.decide(obs(30, **spoof))
    m1, m2 = mp_a.decide(obs(30, **normal)), mp_b.decide(obs(30, **spoof))
    assert (s1.bid.px, s1.ask.px) == (s2.bid.px, s2.ask.px)   # unmoved
    assert m2.ask.px > m1.ask.px                              # moved: vulnerable


def test_learns_positive_price_impact_online():
    w = World(dataclasses.replace(SCENARIOS["toxic_burst"], steps=1200), 4, {"s": ShieldMM()})
    agent = w.ports["s"].strat
    w.run()
    assert 0.0 < agent.lam <= agent.p.lam_max


def test_ablation_flags_are_real_switches():
    p = dataclasses.replace(ShieldParams(), use_impact=False, use_markout=False, use_toxicity=False, use_unwind=False)
    a = ShieldMM(p)
    d = None
    for t in range(40):
        d = a.decide(obs(t, pos=18, trades=[Trade(t, 104, 6, BUY)]))
    assert d.take_qty == 0


def test_no_quote_when_book_one_sided():
    d = ShieldMM().decide(obs(0, asks=()))
    assert d.bid is None and d.ask is None


def _feed(agent, t0, n, trade_qty, mid_drift):
    """Buyer-initiated prints of size `trade_qty`; mid then drifts by `mid_drift` per step."""
    mid = 102
    for t in range(t0, t0 + n):
        mid += mid_drift
        b = int(mid) - 2
        agent.decide(obs(t, bids=((b, 4),), asks=((b + 4, 4),), trades=[Trade(t, b + 4, trade_qty, BUY)]))
    return int(mid) - 2


def test_gm_break_even_learns_information_content_of_market_trades():
    informed, noise = ShieldMM(), ShieldMM()
    warm(informed), warm(noise)
    _feed(informed, 30, 60, 3, 0.5)            # buys followed by rising prices: informative
    _feed(noise, 30, 60, 3, 0.0)               # buys with no follow-through: uninformative
    assert informed.gm[BUY] > 1.0
    assert abs(noise.gm[BUY]) < 0.2


def test_marginal_lot_sizing_cuts_size_only_when_big_takers_are_informed():
    big = ShieldMM(dataclasses.replace(ShieldParams(), base_qty=6))
    small = ShieldMM(dataclasses.replace(ShieldParams(), base_qty=6))
    warm(big), warm(small)
    _feed(big, 30, 80, 8, 0.5)                 # 8-lot informed sweeps reach every lot I show
    _feed(small, 30, 80, 1, 0.0)               # 1-lot noise only touches my first lot
    assert big._lot_cap(BUY, 1.0) < small._lot_cap(BUY, 1.0)
    assert big._lot_cap(BUY, 1.0) >= 1          # always shows at least one lot
    assert small._lot_cap(BUY, 1.0) == small.p.max_lots


def test_duplicate_or_out_of_order_observation_pulls_quotes():
    a = ShieldMM()
    warm(a, n=20)
    d = a.decide(obs(10))                          # step goes backwards: replayed packet
    assert d.bid is None and d.ask is None and a.feed_alerts == 1


def test_feed_gap_enters_degraded_mode_then_recovers():
    a = ShieldMM()
    warm(a, n=20)
    normal = a.decide(obs(20))
    d = a.decide(obs(25))                          # steps 21-24 missing: I may have missed fills
    assert a.feed_alerts == 1 and d.bid.qty == 1 and d.ask.qty == 1
    assert d.bid.px <= normal.bid.px and d.ask.px >= normal.ask.px
    for t in range(26, 40):
        d = a.decide(obs(t))
    assert d.bid.qty > 1                           # degraded mode expires


def test_crossed_book_is_never_quoted_into():
    a = ShieldMM()
    warm(a)
    d = a.decide(obs(30, bids=((105, 4),), asks=((104, 4),)))
    assert d.bid is None and d.ask is None


def test_explain_attributes_a_toxic_flow_reaction_and_is_off_by_default():
    assert ShieldMM().p.explain is False
    a = ShieldMM(dataclasses.replace(ShieldParams(), explain=True))
    warm(a)
    for t in range(30, 45):
        a.decide(obs(t, trades=[Trade(t, 104, 6, BUY)]))
    text = " ".join(a.explain["reasons"])
    assert a.explain["step"] == 44 and ("D3" in text or "D1" in text or "D2" in text)


def test_registry_overrides_are_typed_and_typos_fail_loudly():
    """Sensitivity studies build agents from strings; a misspelt knob must not silently run the default."""
    import pytest

    from yubi_mm.registry import make
    a = make("shield_mm?gamma=0.05&base_qty=1.5&use_gm=0")
    assert (a.p.gamma, a.p.base_qty, a.p.use_gm) == (0.05, 2, False)
    assert make("shield_mm").p == ShieldParams()
    with pytest.raises(AttributeError):
        make("shield_mm?gamm=0.05")
    with pytest.raises(ValueError):
        make("as_mid?gamma=0.05")


def test_d7_empties_the_side_in_the_path_of_a_forecast_move():
    """D1 forecasts a large down-move (negative lambda x heavy buying): no bid may rest in its path."""
    a = ShieldMM(dataclasses.replace(ShieldParams(), lam_min=-0.5, lam_max=-0.5, explain=True))
    d = None
    for t in range(12):
        d = a.decide(obs(t, trades=[Trade(t, 104, 5, BUY)]))
    assert a.lam * a.ofi < -a.p.pred_pull
    assert d.bid is None and d.ask is not None
    assert any(r.startswith("D7 bid pulled") for r in a.explain["reasons"])
    off = ShieldMM(dataclasses.replace(ShieldParams(), lam_min=-0.5, lam_max=-0.5, use_pred_pull=False))
    for t in range(12):
        d = off.decide(obs(t, trades=[Trade(t, 104, 5, BUY)]))
    assert d.bid is not None


def test_health_snapshot_is_complete_and_side_effect_free():
    a = ShieldMM()
    warm(a, n=20, trades=[Trade(1, 102, 2, BUY)])
    before = (a.lam, a.ofi, a.z, dict(a.gm), a.feed_alerts)
    h = a.health()
    assert (a.lam, a.ofi, a.z, dict(a.gm), a.feed_alerts) == before
    assert {"forecast_ticks", "toxicity_z", "own_markout_edge", "taker_info_ticks", "sigma_ticks",
            "feed_alerts", "degraded", "d7_pulled"} <= set(h)
    a.decide(obs(25))                                   # a gap of 5 steps -> degraded mode is visible
    assert a.health()["degraded"] and a.health()["feed_alerts"] == 1
