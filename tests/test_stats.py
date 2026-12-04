"""The statistics behind every 'wins' claim are themselves checked against known answers."""
import random

import pytest

from yubi_mm.metrics import bootstrap_ci, holm, sign_flip_p


def test_sign_flip_exact_on_small_sample():
    """Ten positive differences: only the all-plus and all-minus sign patterns are as extreme."""
    assert sign_flip_p(list(range(1, 11))) == 2 / 1024


def test_sign_flip_is_calibrated_under_the_null():
    """With no real difference, p < 0.05 must happen about 5% of the time, not more."""
    rng = random.Random(3)
    ps = [sign_flip_p([rng.gauss(0, 1) for _ in range(30)], iters=400, seed=i) for i in range(200)]
    assert 0.01 <= sum(p < 0.05 for p in ps) / len(ps) <= 0.10


def test_holm_matches_hand_computation():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_bootstrap_ci_covers_true_mean():
    rng = random.Random(5)
    lo, hi = bootstrap_ci([rng.gauss(2.0, 1.0) for _ in range(200)])
    assert lo < 2.0 < hi and hi - lo < 0.6
