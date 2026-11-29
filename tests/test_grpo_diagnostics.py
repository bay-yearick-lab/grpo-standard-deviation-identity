"""Tests for the closed forms exposed in ``scripts/grpo_diagnostics.py``.

Each function is checked against an independent computation (direct
standardization of a reward vector, brute-force enumeration of all 2^G
outcomes, finite differences), not against its own formula.
"""

from itertools import product
from math import asin, sqrt

import numpy as np
import pytest

import checks
import grpo_diagnostics as gd


def rewards(k, G):
    return np.array([1.0] * k + [0.0] * (G - k))


@pytest.mark.parametrize("G", [2, 3, 5, 8, 16, 33])
def test_per_prompt_gradient_is_group_std(G):
    for k in range(G + 1):
        assert np.isclose(gd.per_prompt_gradient(k, G), rewards(k, G).std())


@pytest.mark.parametrize("G", [2, 5, 8, 16])
def test_per_prompt_gradient_matches_standardized_update(G):
    # g = (1/G) sum_i A_i (y_i - b) for any baseline b
    for k in range(1, G):
        r = rewards(k, G)
        for b in (0.0, 0.3, 0.9):
            g = np.mean(checks.grpo_advantage(r) * (r - b))
            assert np.isclose(gd.per_prompt_gradient(k, G), g)


def test_per_prompt_gradient_vectorized_and_zero_when_unanimous():
    G = 10
    ks = np.arange(G + 1)
    out = gd.per_prompt_gradient(ks, G)
    assert out.shape == ks.shape
    assert out[0] == 0.0 and out[-1] == 0.0
    assert np.argmax(out) == G // 2


def brute_force(p, G):
    """Silent rate and E[g] by enumerating every reward vector in {0,1}^G."""
    silent = expected = 0.0
    for y in product((0, 1), repeat=G):
        k = sum(y)
        prob = p**k * (1 - p) ** (G - k)
        if k in (0, G):
            silent += prob
        expected += prob * np.array(y, float).std()
    return silent, expected


@pytest.mark.parametrize("G", [2, 3, 6, 10])
@pytest.mark.parametrize("p", [0.05, 0.3, 0.5, 0.8])
def test_silent_rate_and_expected_gradient_by_enumeration(p, G):
    silent, expected = brute_force(p, G)
    assert np.isclose(gd.silent_rate(p, G), silent)
    assert np.isclose(gd.expected_gradient(np.array(p), G), expected)


def test_expected_gradient_accepts_scalars_and_arrays():
    ps = np.array([0.1, 0.5, 0.9])
    vec = gd.expected_gradient(ps, 8)
    assert vec.shape == ps.shape
    for p, v in zip(ps, vec):
        assert np.isclose(gd.expected_gradient(float(p), 8), v)
    # symmetric in p <-> 1 - p
    assert np.isclose(vec[0], vec[2])


@pytest.mark.parametrize("G", [1030, 2000, 10000])
def test_expected_gradient_finite_at_large_G(G):
    # regression: comb(G, k) as a float overflowed for G > ~1030
    ps = np.array([0.0, 0.01, 0.05, 0.4, 0.5, 1.0])
    out = gd.expected_gradient(ps, G)
    assert np.all(np.isfinite(out))
    assert out[0] == 0.0 and out[-1] == 0.0
    # below the sqrt(p(1-p)) limit, and off the first-order attenuation by
    # no more than the O((G p(1-p))^-2) remainder
    inner = ps[1:-1]
    v = inner * (1 - inner)
    ratio = out[1:-1] / np.sqrt(v)
    assert np.all(ratio < 1)
    assert np.all(np.abs(ratio - gd.attenuation(inner, G)) < (1 / (G * v)) ** 2)


@pytest.mark.parametrize("p", [0.2, 0.5, 0.7])
def test_attenuation_is_first_order_expansion(p):
    # exact ratio E[g]/sqrt(p(1-p)) = 1 - 1/(8Gp(1-p)) + O(G^-2): the gap
    # times G must shrink as G grows.
    def gap(G):
        exact = gd.expected_gradient(np.array(p), G) / sqrt(p * (1 - p))
        return abs(exact - gd.attenuation(p, G))

    gaps = [gap(G) * G for G in (50, 100, 200, 400)]
    assert all(b < a for a, b in zip(gaps, gaps[1:]))
    assert gap(400) < 1e-4


@pytest.mark.parametrize("eps", [0.1, 0.05, 0.01])
@pytest.mark.parametrize("p", [0.05, 0.1, 0.3, 0.5])
def test_group_size_for_epsilon_inverts_attenuation(eps, p):
    G = int(gd.group_size_for_epsilon(eps, p))
    assert gd.attenuation(p, G) >= 1 - eps - 1e-12
    assert gd.attenuation(p, G - 1) < 1 - eps


@pytest.mark.parametrize("p", [0.05, 0.25, 0.5, 0.9])
def test_difficulty_weight_is_arcsine_derivative(p):
    h = 1e-6
    fd = (2 * asin(sqrt(p + h)) - 2 * asin(sqrt(p - h))) / (2 * h)
    assert np.isclose(gd.difficulty_weight(p), fd, rtol=1e-6)


def test_mass_weight_matches_large_G_gradients():
    # GRPO's expected gradient tends to sqrt(p(1-p)); raw REINFORCE is p(1-p)
    ps = np.array([0.1, 0.4, 0.75])
    assert np.allclose(gd.mass_weight(ps), np.sqrt(ps * (1 - ps)))
    assert np.allclose(gd.mass_weight(ps, normalize_std=False), ps * (1 - ps))
    assert np.allclose(gd.expected_gradient(ps, 2000), gd.mass_weight(ps), rtol=1e-3)


@pytest.mark.parametrize("normalize_std", [True, False])
def test_mass_share_partitions_budget(normalize_std):
    rng = np.random.default_rng(0)
    ps = rng.uniform(0.01, 0.99, size=50)
    mask = ps < 0.2
    a = gd.mass_share(ps, mask, normalize_std)
    b = gd.mass_share(ps, ~mask, normalize_std)
    assert 0 < a < 1 and np.isclose(a + b, 1.0)
    # standardization moves budget toward hard (low-p) prompts
    if normalize_std:
        assert a > gd.mass_share(ps, mask, normalize_std=False)


def test_paper_checks_script():
    """The paper's numerical checks (``make verify``) as part of the suite."""
    checks.main()
