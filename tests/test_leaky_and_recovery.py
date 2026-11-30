"""Leaky aquifers (Hantush-Jacob) and recovery tests against textbook results."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import exp1, k0

from wellfield import (hantush_W, hantush_drawdown, theis_drawdown, fit_hantush, fit_pumping_test,
                       fit_recovery)

T, S, Q, R = 500.0, 1e-4, 1200.0, 60.0
TIMES = np.logspace(np.log10(1 / 1440), np.log10(2.0), 40)       # 1 minute to 2 days


def test_hantush_value_and_limits():
    # W(0.01, r/B = 0.1) = 3.8150; r/B -> 0 gives Theis; u -> 0 gives 2 K0(r/B)
    assert hantush_W(0.01, 0.1) == pytest.approx(3.8150, abs=1e-4)
    u = np.array([1e-6, 1e-2, 1.0])
    assert hantush_W(u, 0.0) == pytest.approx(exp1(u), rel=1e-12)
    assert hantush_W(u, 1e-7) == pytest.approx(exp1(u), rel=1e-6)
    beta = np.array([0.05, 0.5, 2.0])
    assert hantush_W(1e-12, beta) == pytest.approx(2 * k0(beta), rel=1e-6)


@pytest.mark.parametrize('u,beta', [(1e-8, 0.01), (1e-3, 0.5), (0.3, 1.0), (1e-5, 2.0), (2.0, 0.05)])
def test_hantush_matches_direct_integration(u, beta):
    exact = quad(lambda y: np.exp(-y - beta ** 2 / (4 * y)) / y, u, np.inf, limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    assert hantush_W(u, beta) == pytest.approx(exact, rel=1e-9)


def test_hantush_fit_recovers_parameters():
    s = hantush_drawdown(TIMES, R, T, S, Q, 300.0)
    f = fit_hantush(TIMES, s, Q, R)
    assert (f['T'], f['S'], f['B']) == pytest.approx((T, S, 300.0), rel=1e-4)
    assert f['leakance'] == pytest.approx(T / 300.0 ** 2, rel=1e-3)


@pytest.mark.parametrize('B,model', [(np.inf, 'theis'), (300.0, 'hantush'), (1000.0, 'hantush')])
def test_model_choice_with_noisy_data(B, model):
    rng = np.random.default_rng(7)
    s = hantush_drawdown(TIMES, R, T, S, Q, B) + rng.normal(0, 0.004, TIMES.size)
    f = fit_pumping_test(TIMES, s, Q, R)
    assert f['model'] == model
    assert f['T'] == pytest.approx(T, rel=0.03)
    if model == 'hantush':
        assert f['B'] == pytest.approx(B, rel=0.1)


def test_recovery_theis():
    # residual drawdown after 1 day of pumping, by superposition
    tp, tr = 1.0, np.logspace(np.log10(1 / 1440), 0, 30)
    sr = theis_drawdown(tp + tr, R, T, 2e-4, Q) - theis_drawdown(tr, R, T, 2e-4, Q)
    f = fit_recovery(tr, sr, Q, tp, R)
    assert (f['T'], f['S']) == pytest.approx((T, 2e-4), rel=1e-4)
    assert f['line']['T'] == pytest.approx(T, rel=0.02)              # Theis recovery straight line
    assert abs(f['line']['intercept']) < 0.01                        # through the origin


def test_recovery_leaky_with_known_B():
    tp, tr = 2.0, np.logspace(np.log10(1 / 1440), 0, 30)
    sr = hantush_drawdown(tp + tr, R, T, 2e-4, Q, 400.0) - hantush_drawdown(tr, R, T, 2e-4, Q, 400.0)
    f = fit_recovery(tr, sr, Q, tp, R, B=400.0)
    assert (f['T'], f['S']) == pytest.approx((T, 2e-4), rel=1e-4)
