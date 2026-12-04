"""Command line: `python -m yubi_mm <run|evaluate|arena|report|explain|redteam|sensitivity|exploit|bench>`."""
from __future__ import annotations

import argparse
import json
import os
import time

from .bench import engine_benchmark
from .evaluate import adjust_family, arena, evaluate, paired, summarize
from .metrics import bootstrap_ci
from .registry import ABLATIONS, EVAL_SEEDS, MAIN
from .report import render
from .risk import RiskLimits
from .world import Venue


def _fmt_table(table: dict) -> str:
    hdr = f"{'scenario':15s}{'agent':20s}{'PnL mean':>10s}{'sd':>7s}{'worst':>8s}{'Sharpe':>8s}{'maxDD':>8s}{'|pos|':>6s}{'markout':>9s}{'kill':>5s}{'p99 us':>8s}"
    lines = [hdr, "-" * len(hdr)]
    for scen, ba in table.items():
        for a, m in ba.items():
            lines.append(f"{scen:15s}{a:20s}{m['pnl_mean']:10.0f}{m['pnl_sd']:7.0f}{m['pnl_worst']:8.0f}{m['sharpe']:8.2f}"
                         f"{m['max_dd']:8.0f}{m['max_abs_pos']:6d}{m['markout']:9.2f}{m['kills']:5d}{m['lat_p99_us']:8.1f}")
    return "\n".join(lines)


def _fmt_paired(p: dict, a: str, b: str) -> str:
    lines = [f"\nPaired PnL difference  {a} - {b}   (mean [95% bootstrap CI], win-rate, Holm-adjusted p)"]
    for s, v in p.items():
        lines.append(f"  {s:15s}{v['mean']:+9.0f}  [{v['lo']:+8.0f},{v['hi']:+8.0f}]  win {v['win']*100:3.0f}%"
                     f"  p_holm {v.get('p_holm', v['p']):.4f}")
    return "\n".join(lines)


def _add_venue_flags(p) -> None:
    """Live-defence switches: every rule an interviewer might change, without editing code."""
    g = p.add_argument_group("venue / risk overrides (defaults reproduce the reported numbers)")
    g.add_argument("--latency", type=int, default=1, help="decision-to-venue delay in steps")
    g.add_argument("--maker-fee", type=int, default=0, help="centi-ticks per passive lot (negative = rebate)")
    g.add_argument("--taker-fee", type=int, default=0, help="centi-ticks per aggressive lot")
    g.add_argument("--max-position", type=int, default=20, help="hard inventory cap enforced by the RiskGate")


def _venue(a):
    v = Venue(getattr(a, "latency", 1), getattr(a, "maker_fee", 0), getattr(a, "taker_fee", 0))
    lim = RiskLimits(max_position=getattr(a, "max_position", 20))
    if v != Venue() or lim != RiskLimits():
        print(f"# NON-DEFAULT RULES: {v}, max_position={lim.max_position}")
    return v, lim


def cmd_evaluate(a) -> None:
    seeds = EVAL_SEEDS[: a.seeds]
    agents = list(MAIN) + (list(ABLATIONS) if a.ablations else [])
    t0 = time.time()
    venue, lim = _venue(a)
    res = evaluate(agents, seeds, workers=a.workers, venue=venue, limits=lim)
    table = summarize(res)
    print(f"# evaluation: {len(seeds)} held-out seeds x {len(table)} scenarios x {len(agents)} agents "
          f"({time.time()-t0:.0f}s)\n")
    print(_fmt_table(table))
    # two families, each Holm-corrected as a whole: 3 rivals x 7 regimes, and the ablations
    pv = {b: paired(res, "shield_mm", b) for b in ("fixed_spread", "as_microprice", "as_mid")}
    adjust_family(pv)
    abl = {b: paired(res, "shield_mm", b) for b in ABLATIONS} if a.ablations else {}
    if abl:
        adjust_family(abl)
    for b, p in {**pv, **abl}.items():
        print(_fmt_paired(p, "shield_mm", b))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"evaluation_{a.tag}.json"), "w") as f:
        json.dump({"seeds": list(seeds), "table": table, "paired": {**pv, **abl}}, f, indent=1)
    with open(os.path.join(a.out, f"report_{a.tag}.html"), "w", encoding="utf-8") as f:
        f.write(render({s: {k: v for k, v in ba.items() if k in MAIN} for s, ba in table.items()}, pv))
    print(f"\nwrote {a.out}/evaluation_{a.tag}.json and {a.out}/report_{a.tag}.html")


ARENA_VARIANTS = {
    "D5+D6 (market-wide GM, lots)": "shield_mm?use_gm=0&use_lot_sizing=0",
    "double size (base_qty 6)": "shield_mm?base_qty=6",
    "D7 (predicted-move pull)": "shield_no_pred_pull",
    "all defences off": "shield_base",
}


def cmd_arena(a) -> None:
    seeds = EVAL_SEEDS[: a.seeds]
    venue, lim = _venue(a)
    res = arena(list(MAIN), seeds, workers=a.workers, venue=venue, limits=lim)
    print(f"# head-to-head arena: all agents trade in ONE shared book ({len(seeds)} held-out seeds)\n")
    print(f"{'scenario':15s}" + "".join(f"{x:>15s}" for x in MAIN) + "   shield 1st  shield-vs-best-rival [95% CI]")
    tot = {x: 0.0 for x in MAIN}
    out = {}
    for scen, by_seed in res.items():
        row = {x: sum(m[x]["pnl_mid"] for m in by_seed.values()) / len(by_seed) for x in MAIN}
        first = sum(max(MAIN, key=lambda x: m[x]["pnl_mid"]) == "shield_mm" for m in by_seed.values()) / len(by_seed)
        diff = [m["shield_mm"]["pnl_mid"] - max(m[x]["pnl_mid"] for x in MAIN if x != "shield_mm")
                for m in by_seed.values()]
        lo, hi = bootstrap_ci(diff)
        for x in MAIN:
            tot[x] += row[x]
        out[scen] = {"mean_pnl": row, "shield_first": first, "vs_best_rival": [sum(diff) / len(diff), lo, hi]}
        print(f"{scen:15s}" + "".join(f"{row[x]:15.0f}" for x in MAIN)
              + f"   {first*100:8.0f}%   {sum(diff)/len(diff):+7.0f} [{lo:+.0f}, {hi:+.0f}]")
    print(f"{'TOTAL':15s}" + "".join(f"{tot[x]:15.0f}" for x in MAIN))
    markout = {x: sum(m[x]["markout_per_lot"] for r in res.values() for m in r.values()) / (len(res) * len(seeds))
               for x in MAIN}
    print("passive markout, ticks/lot:  " + "  ".join(f"{x} {markout[x]:+.2f}" for x in MAIN))
    abl = {}
    if a.ablations:                      # same seeds and rivals, ShieldMM swapped for a weaker variant
        print("\nhead-to-head ablation: total PnL of default ShieldMM minus variant, paired by seed")
        rivals = [x for x in MAIN if x != "shield_mm"]
        for label, spec in ARENA_VARIANTS.items():
            rv = arena(rivals + [spec], seeds, workers=a.workers, venue=venue, limits=lim)
            d = [sum(res[s][sd]["shield_mm"]["pnl_mid"] - rv[s][sd][spec]["pnl_mid"] for s in res) for sd in seeds]
            lo, hi = bootstrap_ci(d)
            abl[label] = {"spec": spec, "delta": [sum(d) / len(d), lo, hi]}
            print(f"  {label:28s}{sum(d)/len(d):+7.0f} [{lo:+.0f}, {hi:+.0f}]   ({spec})")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"arena_{a.tag}.json"), "w") as f:
        json.dump({"seeds": list(seeds), "agents": list(MAIN), "by_scenario": out, "total": tot,
                   "markout_per_lot": markout, "ablations": abl}, f, indent=1)


def cmd_report(a) -> None:
    """Re-render the dashboard from saved JSON (evaluation + optional arena) without re-simulating."""
    with open(os.path.join(a.out, f"evaluation_{a.tag}.json")) as f:
        ev = json.load(f)
    ar = None
    ap = os.path.join(a.out, f"arena_{a.tag}.json")
    if os.path.exists(ap):
        with open(ap) as f:
            ar = json.load(f)
    table = {s: {k: v for k, v in ba.items() if k in MAIN} for s, ba in ev["table"].items()}
    pv = {b: ev["paired"][b] for b in ("fixed_spread", "as_microprice", "as_mid") if b in ev["paired"]}
    path = os.path.join(a.out, f"report_{a.tag}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(table, pv, arena=ar))
    print(f"wrote {path}")


def cmd_explain(a) -> None:
    """Why did the agent quote what it quoted? Step-by-step attribution to each defence."""
    from dataclasses import replace as _replace

    from .agent import ShieldMM, ShieldParams
    from .scenarios import get_scenario
    from .world import World

    agent = ShieldMM(_replace(ShieldParams(), explain=True))
    log = {}
    real = agent.decide

    def traced(obs):
        d = real(obs)
        log[obs.step] = (dict(agent.explain), len(obs.fills) and sum(f.qty * f.side for f in obs.fills))
        return d
    agent.decide = traced
    venue, lim = _venue(a)
    sc = _replace(get_scenario(a.scenario, a.seed), steps=max(a.to + 1, 50))
    w = World(sc, a.seed, {"shield_mm": agent}, limits=lim, venue=venue).run()
    print(f"# explain: {a.scenario} seed {a.seed}, steps {a.frm}-{a.to}   (F = hidden fair value)")
    print(f"{'step':>5} {'F':>9} {'mid':>8} {'pos':>4} {'fill':>5} {'bid':>12} {'ask':>12}  why")
    for t in range(a.frm, a.to + 1):
        e, fill = log.get(t, ({}, 0))
        b = e.get("bid", (None, 0))
        k = e.get("ask", (None, 0))
        bs = f"{b[1]}@{b[0]}" if b[1] else "-"
        ks = f"{k[1]}@{k[0]}" if k[1] else "-"
        print(f"{t:5d} {w.F[t]:9.1f} {e.get('mid', 0):8.1f} {e.get('pos', 0):4d} {fill:+5d} {bs:>12} {ks:>12}  "
              + "; ".join(e.get("reasons", [])))


def cmd_redteam(a) -> None:
    """Momentum ignition against flow-following makers: my hand-designed attack and the attack optimiser's
    worst find (scenarios.REDTEAM), each measured against the same unattacked control market."""
    seeds = EVAL_SEEDS[: a.seeds]
    attacks = ("signal_baiting", "optimised_attack")
    agents = list(MAIN) + ["shield_no_pred_pull"]
    res = evaluate(agents, seeds, scenarios=["bait_control", *attacks], workers=a.workers)
    out = {}
    for atk in attacks:
        print(f"# red team: {atk}, {len(seeds)} held-out seeds (damage = control - attacked)")
        out[atk] = {}
        for ag in agents:
            c = [res["bait_control"][ag][s]["pnl_mid"] for s in seeds]
            k = [res[atk][ag][s]["pnl_mid"] for s in seeds]
            dmg = [x - y for x, y in zip(c, k)]
            lo, hi = bootstrap_ci(dmg)
            out[atk][ag] = {"control": sum(c) / len(c), "attacked": sum(k) / len(k),
                            "damage": [sum(dmg) / len(dmg), lo, hi]}
            print(f"  {ag:20s} control {out[atk][ag]['control']:7.0f}  attacked {out[atk][ag]['attacked']:7.0f}  "
                  f"damage {out[atk][ag]['damage'][0]:+6.0f} [{lo:+.0f}, {hi:+.0f}]")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"redteam_{a.tag}.json"), "w") as f:
        json.dump({"seeds": list(seeds), "attacks": out}, f, indent=1)


# every grid-searched parameter (PARAMETERS.md) except markout_target (=0: scaling is a no-op),
# plus the hand-set ones that move quotes most. Safety clamps and venue-derived values are excluded.
SENS_PARAMS = ("gamma", "k", "horizon", "half_scale", "min_edge", "base_qty", "ofi_decay", "rls_h",
               "rls_prior", "markout_alpha", "markout_kappa", "markout_recover", "z_widen", "z_pull", "tox_kappa",
               "gm_alpha", "gm_recover", "lot_margin", "lot_prior", "pred_pull")


def cmd_sensitivity(a) -> None:
    """Plateau or knife-edge? Scale each tuned parameter by x0.5 and x1.5, one at a time, on held-out seeds."""
    from .agent import ShieldParams
    from .registry import make

    base, seeds = ShieldParams(), EVAL_SEEDS[: a.seeds]
    specs = {(n, f): f"shield_mm?{n}={getattr(base, n) * f:g}" for n in SENS_PARAMS for f in (0.5, 1.5)}
    rivals = [x for x in MAIN if x != "shield_mm"]
    t0 = time.time()
    res = evaluate(["shield_mm", *rivals, *specs.values()], seeds, workers=a.workers)

    def per_seed(agent):                     # total PnL across all regimes, per seed (paired by seed)
        return [sum(res[s][agent][sd]["pnl_mid"] for s in res) for sd in seeds]

    ref = per_seed("shield_mm")
    ref_tot = sum(ref) / len(ref)
    best = max(rivals, key=lambda x: sum(per_seed(x)))
    best_tot = sum(per_seed(best)) / len(seeds)
    print(f"# sensitivity: one parameter at a time x0.5 / x1.5, solo, {len(res)} regimes x {len(seeds)} held-out "
          f"seeds ({time.time()-t0:.0f}s)\n# default total {ref_tot:.0f}; best baseline {best} {best_tot:.0f}\n")
    print(f"{'parameter':16s}{'default':>9s}{'x0.5 ->':>9s}{'retained':>9s}{'x1.5 ->':>9s}{'retained':>9s}"
          f"   worst delta vs default [95% CI]")
    rows, worst = {}, (2.0, None)
    for n in SENS_PARAMS:
        cells, deltas = [], []
        for f in (0.5, 1.5):
            spec = specs[(n, f)]
            s = per_seed(spec)
            d = [x - y for x, y in zip(s, ref)]
            lo, hi = bootstrap_ci(d)
            tot = sum(s) / len(s)
            rows[spec] = {"param": n, "factor": f, "value": getattr(make(spec).p, n), "total": tot,
                          "retained": tot / ref_tot, "delta": [sum(d) / len(d), lo, hi], "beats_best_baseline": tot > best_tot}
            cells.append(rows[spec])
            deltas.append(rows[spec])
            worst = min(worst, (tot / ref_tot, spec))
        w = min(deltas, key=lambda r: r["delta"][0])
        print(f"{n:16s}{getattr(base, n):9g}{cells[0]['value']:9g}{cells[0]['retained']*100:8.0f}%"
              f"{cells[1]['value']:9g}{cells[1]['retained']*100:8.0f}%   {w['delta'][0]:+7.0f} [{w['delta'][1]:+.0f}, {w['delta'][2]:+.0f}]")
    n_beat = sum(r["beats_best_baseline"] for r in rows.values())
    print(f"\nworst single perturbation keeps {worst[0]*100:.0f}% of default PnL ({worst[1]}); "
          f"{n_beat}/{len(rows)} perturbed agents still beat the best baseline.")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"sensitivity_{a.tag}.json"), "w") as f:
        json.dump({"seeds": list(seeds), "default_total": ref_tot, "best_baseline": [best, best_tot],
                   "perturbations": rows}, f, indent=1)


def cmd_exploit(a) -> None:
    """A competitor's optimiser: which outside order flow hurts ShieldMM most, and does it pay the attacker?"""
    from .evaluate import _map
    from .exploit import confirm, search
    from .registry import TRAIN_SEEDS

    t0 = time.time()
    rows = search("shield_mm", a.candidates, TRAIN_SEEDS[: a.train_seeds], a.workers, _map)
    hand = next(i for i, r in enumerate(rows) if r["hand_designed"])
    print(f"# attack search: {len(rows)} attacks x {a.train_seeds} train seeds vs shield_mm ({time.time()-t0:.0f}s)"
          f"\n# my hand-designed attack ranks {hand + 1}/{len(rows)}\n")
    print(f"{'damage':>8s}{'attacker':>10s}  attack")
    for r in rows[:8]:
        print(f"{r['damage']:8.0f}{r['attacker_pnl']:10.0f}  {r['attack']}{'  <- hand-designed' if r['hand_designed'] else ''}")
    picks = {"worst": rows[0]}
    paying = [r for r in rows if r["attacker_pnl"] >= 0 and r["damage"] > 0]
    if paying:
        picks["worst_that_pays"] = paying[0]
    seeds, conf = EVAL_SEEDS[: a.seeds], {}
    for label, r in picks.items():
        conf[label] = {"attack": r["attack"], "agents": confirm(r["attack"], list(MAIN), seeds, a.workers, _map)}
        print(f"\n{label} attack on {len(seeds)} held-out seeds: {r['attack']}")
        for ag, v in conf[label]["agents"].items():
            d = v["damage"]
            print(f"  {ag:15s} control {v['control']:7.0f}  attacked {v['attacked']:7.0f}  "
                  f"damage {d[0]:+6.0f} [{d[1]:+.0f}, {d[2]:+.0f}]  attacker PnL {v['attacker_pnl']:+7.0f}")
    if not paying:
        print("\nno attack in the search both hurt shield_mm and paid for itself")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"exploit_{a.tag}.json"), "w") as f:
        json.dump({"train_seeds": list(TRAIN_SEEDS[: a.train_seeds]), "eval_seeds": list(seeds), "hand_rank": hand + 1,
                   "n_attacks": len(rows), "n_paying": len(paying), "search": rows, "confirmed": conf}, f, indent=1)


def cmd_validate(a) -> None:
    """Model risk: which stylized facts of real markets does the simulator reproduce, and which not?"""
    from .validate import validate
    res = validate(seeds=range(a.seeds))
    regs = list(next(iter(res.values()))["per_regime"])
    print(f"# simulator vs stylized facts of real markets (median over {a.seeds} seeds per regime)\n")
    print(f"{'fact':26s}" + "".join(f"{r[:11]:>12s}" for r in regs) + "   holds in")
    for fact, v in res.items():
        print(f"{fact:26s}" + "".join(f"{v['per_regime'][r]:12.3f}" for r in regs)
              + f"   {len(v['holds_in'])}/{len(regs)}   <- real markets: {v['real_markets']}")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"validate_{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


def cmd_bench(a) -> None:
    r = engine_benchmark(a.ops)
    print(f"matching engine: {r['ops_per_sec']:,.0f} ops/s  ({r['ops']:,} mixed ops, {r['fills']:,} fills)  "
          f"latency p50 {r['p50_us']:.1f}us  p99 {r['p99_us']:.1f}us  p99.9 {r['p999_us']:.1f}us\n"
          f"ShieldMM.decide (one quiet process): p50 {r['decide_p50_us']:.1f}us  p99 {r['decide_p99_us']:.1f}us")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"bench_{getattr(a, 'tag', 'adhoc')}.json"), "w") as f:
        json.dump(r, f, indent=1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="yubi_mm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="solo paired evaluation + HTML report")
    e.add_argument("--seeds", type=int, default=4)
    e.add_argument("--ablations", action="store_true")
    e.add_argument("--workers", type=int, default=0)
    e.add_argument("--out", default="results")
    e.add_argument("--tag", default="quick")
    _add_venue_flags(e)
    e.set_defaults(fn=cmd_evaluate)
    r = sub.add_parser("run", help="end-to-end sample evaluation (< 3 min): evaluate + arena + engine bench")
    r.add_argument("--workers", type=int, default=0)
    r.set_defaults(fn=lambda a: (cmd_evaluate(argparse.Namespace(seeds=4, ablations=False, workers=a.workers,
                                                                 out="results", tag="quick")),
                                 print(), cmd_arena(argparse.Namespace(seeds=3, workers=a.workers, tag="quick", ablations=False)),
                                 print(), cmd_bench(argparse.Namespace(ops=100_000, tag="quick")),
                                 cmd_report(argparse.Namespace(tag="quick", out="results"))))
    rp = sub.add_parser("report", help="re-render HTML dashboard from saved results")
    rp.add_argument("--tag", default="quick")
    rp.add_argument("--out", default="results")
    rp.set_defaults(fn=cmd_report)
    ar = sub.add_parser("arena")
    ar.add_argument("--seeds", type=int, default=3)
    ar.add_argument("--workers", type=int, default=0)
    ar.add_argument("--tag", default="adhoc")
    ar.add_argument("--ablations", action="store_true", help="also replay with weaker ShieldMM variants")
    _add_venue_flags(ar)
    ar.set_defaults(fn=cmd_arena)
    x = sub.add_parser("explain", help="per-step attribution of ShieldMM's quotes")
    x.add_argument("--scenario", default="news_jumps")
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--from", dest="frm", type=int, default=214)
    x.add_argument("--to", type=int, default=232)
    _add_venue_flags(x)
    x.set_defaults(fn=cmd_explain)
    rt = sub.add_parser("redteam", help="white-box momentum-ignition attack on every agent")
    rt.add_argument("--seeds", type=int, default=10)
    rt.add_argument("--workers", type=int, default=0)
    rt.add_argument("--tag", default="adhoc")
    rt.set_defaults(fn=cmd_redteam)
    sn = sub.add_parser("sensitivity", help="scale each tuned parameter x0.5/x1.5: plateau or knife-edge?")
    sn.add_argument("--seeds", type=int, default=10)
    sn.add_argument("--workers", type=int, default=0)
    sn.add_argument("--tag", default="adhoc")
    sn.set_defaults(fn=cmd_sensitivity)
    xp = sub.add_parser("exploit", help="competitor's attack search: worst outside order flow, and does it pay?")
    xp.add_argument("--candidates", type=int, default=60)
    xp.add_argument("--train-seeds", type=int, default=6)
    xp.add_argument("--seeds", type=int, default=10, help="held-out seeds for confirming the worst attacks")
    xp.add_argument("--workers", type=int, default=0)
    xp.add_argument("--tag", default="adhoc")
    xp.set_defaults(fn=cmd_exploit)
    va = sub.add_parser("validate", help="model risk: does the simulator reproduce stylized facts of real markets?")
    va.add_argument("--seeds", type=int, default=5)
    va.add_argument("--tag", default="adhoc")
    va.set_defaults(fn=cmd_validate)
    b = sub.add_parser("bench")
    b.add_argument("--ops", type=int, default=200_000)
    b.add_argument("--tag", default="adhoc")
    b.set_defaults(fn=cmd_bench)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
