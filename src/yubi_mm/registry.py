"""Named strategy factories (fresh instance per episode: strategies are stateful)."""
from __future__ import annotations

import math
from dataclasses import replace

from .agent import ShieldMM, ShieldParams
from .baselines import ASMicropriceMM, FixedSpreadMM

_P = ShieldParams()

AGENTS = {
    "fixed_spread": lambda: FixedSpreadMM(),
    "as_microprice": lambda: ASMicropriceMM(),
    "as_mid": lambda: ASMicropriceMM(use_microprice=False, name="as_mid"),
    "shield_mm": lambda: ShieldMM(_P),
    # ablations: one defence removed at a time
    "shield_no_impact": lambda: ShieldMM(replace(_P, use_impact=False), name="shield_no_impact"),
    "shield_no_markout": lambda: ShieldMM(replace(_P, use_markout=False), name="shield_no_markout"),
    "shield_no_toxicity": lambda: ShieldMM(replace(_P, use_toxicity=False), name="shield_no_toxicity"),
    "shield_no_gm": lambda: ShieldMM(replace(_P, use_gm=False), name="shield_no_gm"),
    "shield_no_lots": lambda: ShieldMM(replace(_P, use_lot_sizing=False), name="shield_no_lots"),
    "shield_no_pred_pull": lambda: ShieldMM(replace(_P, use_pred_pull=False), name="shield_no_pred_pull"),
    "shield_base": lambda: ShieldMM(replace(_P, use_impact=False, use_markout=False, use_toxicity=False,
                                           use_unwind=False, use_gm=False, use_lot_sizing=False,
                                           use_pred_pull=False),
                                    name="shield_base"),   # all defences off
}
MAIN = ("fixed_spread", "as_microprice", "as_mid", "shield_mm")
ABLATIONS = ("shield_no_impact", "shield_no_markout", "shield_no_toxicity", "shield_no_gm", "shield_no_lots",
             "shield_no_pred_pull", "shield_base")


def make(spec: str):
    """Fresh strategy from a registry name, or a perturbed ShieldMM for robustness studies:
    'shield_mm?gamma=0.05&base_qty=2'. A misspelt parameter raises instead of being ignored."""
    base, _, query = spec.partition("?")
    if not query:
        return AGENTS[base]()
    if base != "shield_mm":
        raise ValueError(f"parameter overrides are defined for shield_mm only, not {base!r}")
    kw = {}
    for item in query.split("&"):
        key, val = item.split("=", 1)
        cur = getattr(_P, key)
        if isinstance(cur, bool):
            kw[key] = val.lower() in ("1", "true")
        elif isinstance(cur, int):
            kw[key] = max(1, math.floor(float(val) + 0.5))
        else:
            kw[key] = float(val)
    return ShieldMM(replace(_P, **kw), name=spec)


# Seed discipline: parameters were tuned ONLY on TRAIN seeds; reported numbers use EVAL seeds.
TRAIN_SEEDS = tuple(range(1000, 1020))   # all tuning used seeds 1000..1005 only (PARAMETERS.md)
EVAL_SEEDS = tuple(range(0, 30))
