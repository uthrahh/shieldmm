"""Market regimes. A Scenario = base Params + time-windowed overrides (phases).

All randomness is drawn from two *independent, fixed-consumption* RNG streams
(latent price path; order flow), so two agents evaluated on the same seed face
bit-identical markets: paired comparisons with common random numbers.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Tuple


@dataclass(frozen=True)
class Params:
    # latent fair value F (ticks): Gaussian diffusion + jumps
    sigma: float = 0.35
    drift: float = 0.0           # per-step trend of F (ticks)
    jump_rate: float = 0.0
    jump_size: float = 6.0
    # uninformed (noise) flow: marketable orders, Poisson count per step
    noise_rate: float = 0.55
    noise_max_size: int = 3
    # informed / toxic flow: sees F `inf_lead` steps ahead, takes stale quotes
    inf_prob: float = 0.04
    inf_lead: int = 0
    inf_size: int = 6
    inf_min_edge: float = 0.5
    # background liquidity (other market makers): quote a *lagged* reference
    bg_lag: int = 3
    bg_half: int = 2
    bg_levels: int = 4
    bg_qty: int = 4
    bg_flow_follow: float = 0.0   # ticks per lot of decayed signed flow the background leans by (transient impact)
    bg_flow_decay: float = 0.8
    # adversaries
    spoof_period: int = 0         # >0: phantom depth every N steps (cancelled after 2)
    spoof_qty: int = 60
    trap_period: int = 0          # >0: inventory-trap campaigns every N steps
    trap_len: int = 8
    trap_size: int = 2
    trap_jump: float = 10.0
    # red team: an attacker who has READ ShieldMM's code fakes the cheap signals with tiny,
    # uninformative one-sided market orders (cost: half a spread per lot)
    bait_period: int = 0
    bait_len: int = 30
    bait_size: int = 1
    bait_strike: int = 0          # after baiting, dump this many lots the OTHER way into the induced skew


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    steps: int = 4000
    base: Params = field(default_factory=Params)
    phases: Tuple[Tuple[int, int, dict], ...] = ()

    def params_at(self, t: int) -> Params:
        p = self.base
        for a, b, over in self.phases:
            if a <= t < b:
                p = replace(p, **over)
        return p


def _burst(start: int, end: int, **kw):
    return (start, end, kw)


SCENARIOS = {
    "calm": Scenario(
        "calm", "Stationary book, mostly uninformed flow, no jumps (profitability baseline)."),
    "news_jumps": Scenario(
        "news_jumps", "Frequent +/-8 tick news jumps; informed traders race the lagging background quotes.",
        base=Params(jump_rate=1 / 100, jump_size=8.0, inf_prob=0.6, inf_size=8)),
    "toxic_burst": Scenario(
        "toxic_burst", "Trend windows where a well-informed trader (30-step lead) floods one-sided flow.",
        base=Params(jump_rate=1 / 400, jump_size=4.0, inf_prob=0.05),
        phases=(_burst(600, 1000, inf_prob=0.6, inf_lead=30, inf_size=4, sigma=0.5, drift=0.2),
                _burst(1800, 2300, inf_prob=0.6, inf_lead=30, inf_size=4, sigma=0.5, drift=-0.2),
                _burst(3000, 3400, inf_prob=0.6, inf_lead=30, inf_size=4, sigma=0.5, drift=0.2))),
    "vol_spike": Scenario(
        "vol_spike", "Volatility regime shifts (sigma x4) with thinner background book and faster informed flow.",
        base=Params(jump_rate=1 / 300, inf_prob=0.06),
        phases=(_burst(800, 1500, sigma=1.4, bg_qty=2, inf_prob=0.3, inf_lead=3),
                _burst(2600, 3300, sigma=1.6, bg_qty=2, inf_prob=0.3, inf_lead=3))),
    "inventory_trap": Scenario(
        "inventory_trap",
        "Predator hammers one side to load the maker with inventory, then price jumps against it.",
        base=Params(inf_prob=0.04, trap_period=500, trap_len=10, trap_size=3, trap_jump=12.0)),
    "spoofing": Scenario(
        "spoofing", "Phantom size flashed at the touch to poison depth-imbalance signals, then cancelled.",
        base=Params(jump_rate=1 / 300, inf_prob=0.08, spoof_period=6, spoof_qty=60)),
}


def random_scenario(seed: int, steps: int = 4000) -> Scenario:
    """Out-of-sample generalisation test: a market whose parameters are DRAWN, not designed.
    Every seed is a different market (volatility, jumps, informed strength/lead, depth, lag,
    plus randomly placed toxic/volatile windows and optional trap/spoof adversaries).
    Never used for tuning."""
    r = random.Random(seed * 2654435761 % (2 ** 32) + 17)
    base = Params(
        sigma=r.uniform(0.2, 0.8), drift=0.0,
        jump_rate=r.choice([0.0, 1 / 400, 1 / 150, 1 / 80]), jump_size=r.uniform(3, 12),
        noise_rate=r.uniform(0.3, 0.9), noise_max_size=r.randint(2, 5),
        inf_prob=r.uniform(0.02, 0.5), inf_lead=r.randint(0, 10), inf_size=r.randint(3, 12),
        inf_min_edge=r.uniform(0.3, 1.0),
        bg_lag=r.randint(1, 6), bg_half=r.randint(1, 3), bg_levels=r.randint(2, 5), bg_qty=r.randint(2, 8),
        spoof_period=r.choice([0, 0, 4, 9]), spoof_qty=r.randint(20, 120),
        trap_period=r.choice([0, 0, 300, 700]), trap_len=r.randint(4, 14), trap_size=r.randint(1, 4),
        trap_jump=r.uniform(4, 16))
    phases = []
    for _ in range(r.randint(0, 3)):
        a = r.randrange(0, steps - 300)
        b = a + r.randint(150, 600)
        phases.append((a, b, dict(sigma=r.uniform(0.5, 2.0), drift=r.uniform(-0.25, 0.25),
                                  inf_prob=r.uniform(0.2, 0.7), inf_lead=r.randint(0, 30))))
    return Scenario(f"random_{seed}", "randomised out-of-sample market", steps, base, tuple(phases))


REDTEAM = {
    "bait_control": Scenario("bait_control", "Control market for the baiting attack (no attacker).",
                             base=Params(inf_prob=0.05, jump_rate=1 / 400, bg_flow_follow=0.5)),
    "signal_baiting": Scenario("signal_baiting",
                               "Momentum ignition: 1-lot buys for 12 steps to drag a flow-following maker's "
                               "fair value, then a 10-lot sell into its raised bid. No information at all.",
                               base=Params(inf_prob=0.05, jump_rate=1 / 400, bg_flow_follow=0.5,
                                           bait_period=40, bait_len=12, bait_size=1, bait_strike=10)),
    # found by `yubi_mm exploit` (random search, train seeds) against the pre-D7 agent: 6 x 6-lot pumps, then
    # a 27-lot reverse strike every 22 steps. It ranked 1st of 61; my hand-designed attack above ranked 43rd.
    "optimised_attack": Scenario("optimised_attack", "Attack optimiser's worst find: pump hard, strike back.",
                                 base=Params(inf_prob=0.05, jump_rate=1 / 400, bg_flow_follow=0.5,
                                             bait_period=22, bait_len=6, bait_size=6, bait_strike=27)),
}


def get_scenario(name: str, seed: int) -> Scenario:
    """`random_mix` draws a fresh market per seed; every other name is a fixed regime."""
    if name == "random_mix":
        return random_scenario(seed)
    return SCENARIOS[name] if name in SCENARIOS else REDTEAM[name]


ALL_REGIMES = tuple(SCENARIOS) + ("random_mix",)
