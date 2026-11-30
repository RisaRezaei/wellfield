"""Retardation and first-order decay against the analytical solution's limits and a numerical solver."""
import numpy as np
import pytest

from wellfield import ade_1d, ogata_banks, crank_nicolson_1d, streamtube_breakthrough


def test_reduces_to_ogata_banks():
    tR = np.linspace(0.01, 5, 300)
    assert np.array_equal(ade_1d(tR, 10.0), ogata_banks(tR, 10.0))
    # retardation alone: the same curve, R times later
    assert ade_1d(2.5 * tR, 10.0, R=2.5) == pytest.approx(ogata_banks(tR, 10.0), abs=1e-12)


def test_steady_state_with_decay():
    # long after the start, C/C0 = exp(Pe (1 - sqrt(1 + 4 lambda tau R / Pe)) / 2)
    Pe, R, decay = 10.0, 2.0, 0.8
    k = np.sqrt(1 + 4 * decay * R / Pe)
    assert ade_1d(np.array([200.0]), Pe, R, decay)[0] == pytest.approx(np.exp(Pe * (1 - k) / 2), rel=1e-9)


@pytest.mark.parametrize('R,half_life', [(2.5, None), (1.0, 150.0), (3.0, 400.0)])
def test_matches_crank_nicolson(R, half_life):
    L, v, alpha = 200.0, 1.0, 20.0
    lam = 0.0 if half_life is None else np.log(2) / half_life
    t, c = crank_nicolson_1d(L, v, alpha * v, t_end=4 * R * L / v, dt=0.05 * R, R=R, lam=lam)
    assert np.max(np.abs(c - ade_1d(t / (L / v), L / alpha, R, lam * L / v))) < 0.005


def test_large_peclet_stays_finite():
    c = ade_1d(np.array([1.0, 2.0, 4.0]), 5000.0, R=2.0, decay=0.3)
    assert np.all(np.isfinite(c)) and c[1] == pytest.approx(0.5 * np.exp(-0.6), rel=0.02)


def test_streamtubes_with_sorption_and_decay():
    t = np.linspace(0, 3000, 600)
    plain = streamtube_breakthrough([300.0, 400.0], [200.0, 250.0], 10.0, t)
    slow = streamtube_breakthrough([300.0, 400.0], [200.0, 250.0], 10.0, t, R=2.0)
    decaying = streamtube_breakthrough([300.0, 400.0], [200.0, 250.0], 10.0, t, half_life=100.0)
    assert np.all(slow <= plain + 1e-12) and np.all(decaying <= plain + 1e-12)
    lam = np.log(2) / 100.0
    tubes = [(300.0, 200.0), (400.0, 250.0)]          # each tube settles at exp(Pe (1 - k) / 2)
    steady = np.mean([np.exp(L / 10 * (1 - np.sqrt(1 + 4 * lam * tau / (L / 10))) / 2) for tau, L in tubes])
    assert decaying[-1] == pytest.approx(steady, rel=1e-3)
