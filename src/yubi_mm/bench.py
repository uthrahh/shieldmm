"""Matching-engine micro-benchmark (single thread, pure Python)."""
from __future__ import annotations

import random
import time

from .core import BUY, SELL
from .exchange import Exchange
from .metrics import percentile


def engine_benchmark(n_ops: int = 100_000, seed: int = 7) -> dict:
    rng = random.Random(seed)
    ex = Exchange()
    live: list[int] = []
    lat: list[int] = []
    t_all = time.perf_counter()
    for i in range(n_ops):
        r = rng.random()
        t0 = time.perf_counter_ns()
        if r < 0.55:                                   # passive limit near the touch
            side = BUY if rng.random() < 0.5 else SELL
            px = 10_000 + (-1 if side == BUY else 1) * rng.randint(1, 8)
            oid = ex.limit(f"m{rng.randrange(4)}", side, px, rng.randint(1, 5), post_only=True)
            if oid:
                live.append(oid)
        elif r < 0.85 and live:                        # cancel
            ex.cancel(live.pop(rng.randrange(len(live))))
        else:                                          # marketable order
            ex.market("taker", BUY if rng.random() < 0.5 else SELL, rng.randint(1, 6))
        lat.append(time.perf_counter_ns() - t0)
        if i % 5000 == 0:
            ex.tape.clear()                            # bound memory like a real tape consumer
            for b in ex.fill_buf.values():
                b.clear()
    dt = time.perf_counter() - t_all
    ex.check_conservation()
    return {
        "ops": n_ops, "ops_per_sec": n_ops / dt, "fills": ex.n_fills,
        "p50_us": percentile(lat, 50) / 1e3, "p99_us": percentile(lat, 99) / 1e3,
        "p999_us": percentile(lat, 99.9) / 1e3, **decide_latency(),
    }


def decide_latency(scenario: str = "news_jumps", seed: int = 0) -> dict:
    """ShieldMM.decide wall time in ONE quiet process: latency measured inside a parallel evaluation
    mostly measures CPU contention, so the reported figure comes from here."""
    from .registry import make
    from .scenarios import get_scenario
    from .world import World
    w = World(get_scenario(scenario, seed), seed, {"shield_mm": make("shield_mm")}).run()
    lat = w.ports["shield_mm"].lat_ns
    return {"decide_p50_us": percentile(lat, 50) / 1e3, "decide_p99_us": percentile(lat, 99) / 1e3}
