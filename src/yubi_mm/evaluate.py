"""Evaluation harness: solo (paired, clean attribution) + arena (head-to-head)."""
from __future__ import annotations

import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor

from .metrics import bootstrap_ci, episode_metrics, holm, sign_flip_p
from .registry import make
from .scenarios import ALL_REGIMES, get_scenario
from .risk import RiskLimits
from .world import Venue, World


def run_one(job):
    scen, seed, agent, venue, limits = job
    w = World(get_scenario(scen, seed), seed, {agent: make(agent)}, limits=limits, venue=venue).run()
    return scen, seed, agent, episode_metrics(w, agent)


def run_arena_one(job):
    scen, seed, agents, venue, limits = job
    w = World(get_scenario(scen, seed), seed, {a: make(a) for a in agents}, limits=limits, venue=venue).run()
    return scen, seed, {a: episode_metrics(w, a) for a in agents}


def _map(fn, jobs, workers):
    workers = workers or min(os.cpu_count() or 1, 8)
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs, chunksize=4))


def evaluate(agents, seeds, scenarios=None, workers=0, venue: Venue = Venue(), limits: RiskLimits = RiskLimits()):
    scenarios = scenarios or list(ALL_REGIMES)
    jobs = [(s, seed, a, venue, limits) for s in scenarios for seed in seeds for a in agents]
    out: dict = {}
    for scen, seed, agent, m in _map(run_one, jobs, workers):
        out.setdefault(scen, {}).setdefault(agent, {})[seed] = m
    return out


def arena(agents, seeds, scenarios=None, workers=0, venue: Venue = Venue(), limits: RiskLimits = RiskLimits()):
    scenarios = scenarios or list(ALL_REGIMES)
    jobs = [(s, seed, tuple(agents), venue, limits) for s in scenarios for seed in seeds]
    res: dict = {}
    for scen, seed, ms in _map(run_arena_one, jobs, workers):
        res.setdefault(scen, {})[seed] = ms
    return res


def summarize(results: dict) -> dict:
    """results[scen][agent][seed] -> metrics  =>  aggregate table."""
    table: dict = {}
    for scen, by_agent in results.items():
        for agent, by_seed in by_agent.items():
            ms = [by_seed[s] for s in sorted(by_seed)]
            pnl = [m["pnl_mid"] for m in ms]
            table.setdefault(scen, {})[agent] = {
                "n": len(ms),
                "pnl_mean": st.mean(pnl),
                "pnl_sd": st.pstdev(pnl),
                "pnl_worst": min(pnl),
                "sharpe": st.mean(m["sharpe"] for m in ms),
                "max_dd": st.mean(m["max_dd"] for m in ms),
                "max_abs_pos": max(m["max_abs_pos"] for m in ms),
                "markout": st.mean(m["markout_per_lot"] for m in ms),
                "volume": st.mean(m["passive_volume"] for m in ms),
                "uptime": st.mean(m["quote_uptime"] for m in ms),
                "kills": sum(m["kills"] for m in ms),
                "errors": sum(m["errors"] for m in ms),
                "lat_p50_us": st.mean(m["lat_p50_us"] for m in ms),
                "lat_p99_us": st.mean(m["lat_p99_us"] for m in ms),
                "lat_p999_us": max(m["lat_p999_us"] for m in ms),
            }
    return table


def paired(results: dict, a: str, b: str, key: str = "pnl_mid") -> dict:
    """Paired difference a-b per scenario (same seed => same market): mean, 95% CI, win rate."""
    out = {}
    for scen, by_agent in results.items():
        if a not in by_agent or b not in by_agent:
            continue
        seeds = sorted(set(by_agent[a]) & set(by_agent[b]))
        d = [by_agent[a][s][key] - by_agent[b][s][key] for s in seeds]
        lo, hi = bootstrap_ci(d)
        out[scen] = {"mean": st.mean(d), "lo": lo, "hi": hi, "win": sum(x > 0 for x in d) / len(d),
                     "p": sign_flip_p(d)}
    return out


def adjust_family(family: dict) -> None:
    """family[rival][scenario] -> paired stats; adds 'p_holm', corrected across the WHOLE family."""
    adj = holm({(b, s): v["p"] for b, by_s in family.items() for s, v in by_s.items()})
    for (b, s), q in adj.items():
        family[b][s]["p_holm"] = q
