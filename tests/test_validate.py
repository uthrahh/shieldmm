"""The simulator-credibility statistics are themselves checked on inputs with known answers."""
import random

from yubi_mm.validate import FACTS, _acf, _excess_kurtosis, measure


def test_statistics_on_known_distributions():
    rng = random.Random(1)
    gauss = [rng.gauss(0, 1) for _ in range(20000)]
    laplace = [rng.expovariate(1) * rng.choice((-1, 1)) for _ in range(20000)]   # excess kurtosis = 3
    assert _acf([1, -1] * 50) < -0.95
    assert abs(_acf(gauss)) < 0.03 and abs(_excess_kurtosis(gauss)) < 0.15
    assert 2.4 < _excess_kurtosis(laplace) < 3.6


def test_simulator_reproduces_bounce_and_directional_impact():
    m = measure("news_jumps", 0)
    assert set(FACTS) <= set(m)
    assert m["bid_ask_bounce"] < 0 and m["impact_positive"] > 0
