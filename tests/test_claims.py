"""Every number in SUBMISSION.md and PARAMETERS.md is recomputed from results/*_full.json.

A write-up that drifts from its own data is the most common benchmark bug, and the hardest for a reader
to detect. Regenerate the data with `make bench-full`; if a number changes, this suite says which claim
to update. Prose qualifiers ("wins", "ties", "turns negative") are checked too, not only digits.
"""
import dataclasses
import json
import math
import pathlib
import re

import pytest

from yubi_mm.agent import ShieldParams
from yubi_mm.cli import SENS_PARAMS
from yubi_mm.registry import MAIN

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUB = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8").replace("−", "-")
PAR = (ROOT / "PARAMETERS.md").read_text(encoding="utf-8").replace("−", "-")


def _load(name):
    return json.loads((ROOT / "results" / f"{name}_full.json").read_text())


EV, AR, RT, SN, BN, XP, VA = (_load(n) for n in ("evaluation", "arena", "redteam", "sensitivity", "bench",
                                                  "exploit", "validate"))
T, PAIRED = EV["table"], EV["paired"]
ROUND = 0.5 + 1e-9                     # a number printed with .0f is within 0.5 of the data


def _nums(pattern, text=SUB):
    m = re.search(pattern, text)
    assert m, f"claim not found (reworded? update this test): {pattern}"
    return [float(g) for g in m.groups()]


def test_arena_totals_and_first_place_rates():
    got = _nums(r"ShieldMM (-?\d+), textbook AS (-?\d+), fixed-spread (-?\d+), AS-mid (-?\d+)")
    assert got == pytest.approx([AR["total"][a] for a in ("shield_mm", "as_microprice", "fixed_spread", "as_mid")],
                                abs=ROUND)
    assert max(AR["total"], key=AR["total"].get) == "shield_mm"
    first = _nums(r"first in vol_spike (\d+)%, toxic_burst (\d+)% and random_mix (\d+)%")
    want = [AR["by_scenario"][s]["shield_first"] * 100 for s in ("vol_spike", "toxic_burst", "random_mix")]
    assert first == pytest.approx(want, abs=ROUND)
    assert "fixed-spread wins calm, spoofing and inventory_trap" in SUB
    for s in ("calm", "spoofing", "inventory_trap"):
        row = AR["by_scenario"][s]["mean_pnl"]
        assert max(row, key=row.get) == "fixed_spread", s


@pytest.mark.parametrize("label,phrase", [("D5+D6 (market-wide GM, lots)", "D5\\+D6 add"),
                                          ("double size (base_qty 6)", "halving size from 6 adds"),
                                          ("D7 (predicted-move pull)", "D7 adds"),
                                          ("all defences off", "all defences add")])
def test_arena_ablation_deltas(label, phrase):
    got = _nums(phrase + r" ([+-]\d+) \[([+-]\d+), ([+-]\d+)\]")
    assert got == pytest.approx(AR["ablations"][label]["delta"], abs=ROUND)


@pytest.mark.parametrize("regime", ["random_mix"])
def test_solo_pnl_and_drawdown_lines(regime):
    got = _nums(regime + r": " + "; ".join([r"(-?\d+)/(\d+)"] * 4))
    want = [v for a in ("shield_mm", "fixed_spread", "as_microprice", "as_mid")
            for v in (T[regime][a]["pnl_mean"], T[regime][a]["max_dd"])]
    assert got == pytest.approx(want, abs=ROUND)


def test_random_mix_tail_claims():
    w, wm, k, km = _nums(r"worst episode (-?\d+) versus (-?\d+) \(AS-mid\), kill-switch trips (\d+) versus (\d+)")
    r = T["random_mix"]
    assert [w, wm] == pytest.approx([r["shield_mm"]["pnl_worst"], r["as_mid"]["pnl_worst"]], abs=ROUND)
    assert [k, km] == [r["shield_mm"]["kills"], r["as_mid"]["kills"]]


def test_paired_significance_claims():
    assert "beats textbook AS in all 7 regimes (Holm-adjusted p < 0.05" in SUB
    assert len(PAIRED["as_microprice"]) == 7
    assert all(v["lo"] > 0 and v["p_holm"] < 0.05 for v in PAIRED["as_microprice"].values())
    p = PAIRED["as_mid"]
    assert "Against AS-mid it wins news, vol, spoofing and random_mix" in SUB
    for s in ("news_jumps", "vol_spike", "spoofing", "random_mix"):
        assert p[s]["lo"] > 0 and p[s]["p_holm"] < 0.05, s
    toxic = _nums(r"loses toxic \((-?\d+)\), ties calm and inventory_trap")[0]
    assert toxic == pytest.approx(p["toxic_burst"]["mean"], abs=ROUND)
    assert p["toxic_burst"]["hi"] < 0 and p["toxic_burst"]["p_holm"] < 0.05
    for s in ("calm", "inventory_trap"):                 # "ties" = not significant after Holm correction
        assert p[s]["p_holm"] >= 0.05, s
    n_best = _nums(r"best Sharpe in (\d)/7")[0]
    assert n_best == sum(max(MAIN, key=lambda a: T[s][a]["sharpe"]) == "shield_mm" for s in T)


def test_sensitivity_claims():
    n, floor_pct, beat, total = _nums(r"each of (\d+) key parameters scaled .{0,20}? keeps ≥ (\d+)% of PnL; "
                                      r"(\d+)/(\d+) variants still beat the best baseline")
    rows = SN["perturbations"].values()
    assert n == len(SENS_PARAMS) and total == 2 * n == len(rows)
    assert floor_pct == math.floor(min(r["retained"] for r in rows) * 100)
    assert beat == sum(r["beats_best_baseline"] for r in rows)


def test_red_team_and_attack_search_claims():
    opt = RT["attacks"]["optimised_attack"]
    got = _nums(r"turns ShieldMM's (-?\d+) into (-?\d+) per episode \(without D7: (-?\d+)\)")
    assert got == pytest.approx([opt["shield_mm"]["control"], opt["shield_mm"]["attacked"],
                                 opt["shield_no_pred_pull"]["attacked"]], abs=ROUND)
    n, rank = _nums(r"Re-run against the fixed agent over (\d+) attacks, my hand-designed one ranks (\d+)")
    assert [n, rank] == [XP["n_attacks"], XP["hand_rank"]]
    worst = XP["confirmed"]["worst"]["agents"]["shield_mm"]
    dmg, cost = _nums(r"the worst does (\d+) damage per episode and costs the attacker (\d+)")
    assert [dmg, cost] == pytest.approx([worst["damage"][0], -worst["attacker_pnl"]], abs=ROUND)
    assert _nums(r"(\d+) of them pay")[0] == XP["n_paying"]


def test_simulator_validity_claims():
    k = _nums(r"reproduces (\d) of 7 stylized facts in most regimes")[0]
    assert k == sum(len(v["holds_in"]) > len(v["per_regime"]) / 2 for v in VA.values())
    for fact in ("order_flow_persistence", "impact_concave"):      # the gaps SUBMISSION and OPERATIONS.md name
        assert len(VA[fact]["holds_in"]) <= 1, fact


def test_latency_and_throughput_claims():
    p99 = _nums(r"`decide` p99 (\d+) µs")[0]
    assert p99 == pytest.approx(BN["decide_p99_us"], abs=ROUND)
    kops = _nums(r"engine (\d+)k ops/s")[0]
    assert kops == pytest.approx(BN["ops_per_sec"] / 1000, abs=ROUND)


# ------------------------------------------------------------------ README.md headline table
RD = re.sub(r"(?<=\d),(?=\d{3}\b)", "", (ROOT / "README.md").read_text(encoding="utf-8").replace("−", "-"))


def test_readme_headline_results_match_data():
    got = _nums(r"ShieldMM \*\*(-?\d+)\*\* · textbook AS (-?\d+) · fixed-spread (-?\d+) · AS-mid (-?\d+)", RD)
    assert got == pytest.approx([AR["total"][a] for a in ("shield_mm", "as_microprice", "fixed_spread", "as_mid")],
                                abs=ROUND)
    r = T["random_mix"]
    got = _nums(r"ShieldMM \*\*(\d+) / (\d+)\*\* · AS-mid (\d+) / (\d+)", RD)
    assert got == pytest.approx([r["shield_mm"]["pnl_mean"], r["shield_mm"]["max_dd"],
                                 r["as_mid"]["pnl_mean"], r["as_mid"]["max_dd"]], abs=ROUND)
    w, wm, k, km = _nums(r"\*\*(-?\d+)\*\* vs (-?\d+) · \*\*(\d+)\*\* vs (\d+)", RD)
    assert [w, wm] == pytest.approx([r["shield_mm"]["pnl_worst"], r["as_mid"]["pnl_worst"]], abs=ROUND)
    assert [k, km] == [r["shield_mm"]["kills"], r["as_mid"]["kills"]]
    assert "wins all 7 regimes (Holm-adjusted p < 0.05)" in RD
    assert all(v["lo"] > 0 and v["p_holm"] < 0.05 for v in PAIRED["as_microprice"].values())
    opt = RT["attacks"]["optimised_attack"]
    got = _nums(r"ShieldMM (-?\d+) → \*\*\+(\d+)\*\* per episode \(without D7: (-?\d+)\)", RD)
    assert got == pytest.approx([opt["shield_mm"]["control"], opt["shield_mm"]["attacked"],
                                 opt["shield_no_pred_pull"]["attacked"]], abs=ROUND)
    pay, n, cost = _nums(r"\*\*(\d+) of (\d+)\*\*: the most damaging costs the attacker (\d+) per episode", RD)
    assert [pay, n] == [XP["n_paying"], XP["n_attacks"]]
    assert cost == pytest.approx(-XP["confirmed"]["worst"]["agents"]["shield_mm"]["attacker_pnl"], abs=ROUND)
    n, floor_pct = _nums(r"each of (\d+) parameters ×0\.5 / ×1\.5 keeps ≥ (\d+)% of PnL", RD)
    rows = SN["perturbations"].values()
    assert n == len(SENS_PARAMS) and floor_pct == math.floor(min(r["retained"] for r in rows) * 100)
    assert _nums(r"`decide` p99 (\d+) µs", RD)[0] == pytest.approx(BN["decide_p99_us"], abs=ROUND)
    assert _nums(r"reproduces (\d) of 7 stylized facts", RD)[0] == _nums(r"reproduces (\d) of 7 stylized facts")[0]


def test_test_count_claim(request):
    files = {p.name for p in (ROOT / "tests").glob("test_*.py")}
    if files - {item.path.name for item in request.session.items}:
        pytest.skip("only meaningful when the whole suite is collected")
    assert _nums(r"(\d+) tests, including")[0] == len(request.session.items)


# ------------------------------------------------------------------ PARAMETERS.md
KNOBS = [f.name for f in dataclasses.fields(ShieldParams) if not isinstance(f.default, bool)]


def test_every_numeric_knob_is_documented_with_provenance():
    """Adding a constant without saying where it came from fails CI."""
    for name in KNOBS:
        row = next((ln for ln in PAR.splitlines() if ln.startswith("|") and f"`{name}`" in ln), None)
        assert row, f"{name} missing from PARAMETERS.md"
        assert re.search(r"\| [GHDS] \|", row), f"{name}: no provenance code"
    assert _nums(r"A strategy with (\d+) knobs", PAR)[0] == len(KNOBS)


def test_parameters_robustness_column_matches_sensitivity_run():
    by = {(r["param"], r["factor"]): r for r in SN["perturbations"].values()}
    for name in SENS_PARAMS:
        row = next(ln for ln in PAR.splitlines() if ln.startswith(f"| `{name}`"))
        lo, hi = _nums(r"\| (\d+)% / (\d+)% \|$", row)
        assert [lo, hi] == pytest.approx([by[(name, 0.5)]["retained"] * 100, by[(name, 1.5)]["retained"] * 100],
                                         abs=ROUND), name
