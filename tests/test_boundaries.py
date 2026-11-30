"""Rivers and no-flow boundaries (method of images) against textbook results."""
import numpy as np
import pytest

from wellfield import FlowField, Well, Boundary, isochrones, polygon_area, river_share

T, B, N = 800.0, 25.0, 0.25
D = 150.0                                     # well to river (m)
RIVER = Boundary('river', 0, -100, 0, 100)    # the line x = 0; the aquifer is x > 0
BARRIER = Boundary('barrier', 0, -100, 0, 100)


def test_river_holds_constant_head_and_barrier_holds_no_flow():
    ys = 1e-9 + 1j * np.linspace(-800, 800, 41)
    river = FlowField(T, B, N, qx=-1.2, wells=[Well('W', D, 0, 1500.0)], boundary=RIVER)
    barrier = FlowField(T, B, N, qy=1.2, wells=[Well('W', D, 0, 1500.0)], boundary=BARRIER)
    assert np.abs(river.velocity(ys).imag).max() < 1e-10      # no flow along a line of constant head
    assert np.abs(barrier.velocity(ys).real).max() < 1e-10    # no flow across a barrier


def test_shortest_travel_time_from_the_river():
    # no regional flow: along the shortest path t = 2 pi n b d^2 / (3 Q); released 0.5 m from the well
    Q = 1500.0
    f = FlowField(T, B, N, wells=[Well('W', D, 0, Q)], boundary=RIVER)
    res = f.track(np.array([D - 0.5 + 0j]), backward=True, keep_paths=False)
    x1 = D - 0.5
    exact = np.pi * N * B / (D * Q) * (D ** 2 * x1 - x1 ** 3 / 3)     # -> 2 pi n b d^2 / (3 Q) at the well
    assert res['status'][0] == 'river'
    assert res['time'][0] == pytest.approx(exact, rel=1e-3)
    assert exact == pytest.approx(2 * np.pi * N * B * D ** 2 / (3 * Q), rel=0.01)


def test_without_regional_flow_the_water_comes_from_the_river():
    f = FlowField(T, B, N, wells=[Well('W', D, 0, 1500.0)], boundary=RIVER)
    assert river_share(f, 'W')['share'] > 0.97


@pytest.mark.parametrize('factor,draws', [(0.9, False), (1.15, True)])
def test_critical_rate_pi_q0_d(factor, draws):
    # regional flow q0 toward the river: the well draws river water only above Q = pi q0 d
    q0 = 1.6
    Qc = np.pi * q0 * D
    f = FlowField(T, B, N, qx=-q0, wells=[Well('W', D, 0, factor * Qc)], boundary=RIVER)
    r = river_share(f, 'W')
    assert r['critical_rate'] == pytest.approx(Qc)
    assert (r['share'] > 0) == draws


def test_stagnation_point_between_river_and_well():
    # below the critical rate: x = sqrt(d^2 - Q d / (pi q0)) on the line from the river to the well
    q0, Q = 1.6, 600.0
    f = FlowField(T, B, N, qx=-q0, wells=[Well('W', D, 0, Q)], boundary=RIVER)
    stag = f.stagnation_points()
    assert len(stag) == 1
    assert stag[0][0] == pytest.approx(np.sqrt(D ** 2 - Q * D / (np.pi * q0)), abs=0.1)


def test_isochrone_area_next_to_a_barrier():
    # a barrier takes no water away: the t-day zone still holds Q t / (n b), even where it meets the barrier
    f = FlowField(T, B, N, wells=[Well('W', D, 0, 1000.0)], boundary=BARRIER)
    for days in (50, 2000):            # the 2000-day zone reaches the barrier
        zone = isochrones(f, 'W', days=[days], n=360)[float(days)]
        assert polygon_area(zone) == pytest.approx(1000 * days / (N * B), rel=0.005)
        assert min(x for x, _ in zone) >= -1e-6


def test_regional_flow_must_suit_the_boundary():
    with pytest.raises(ValueError, match='right angles'):
        FlowField(T, B, N, qy=1.6, wells=[Well('W', D, 0, 1500.0)], boundary=RIVER)     # along the river
    with pytest.raises(ValueError, match='along the barrier'):
        FlowField(T, B, N, qx=1.6, wells=[Well('W', D, 0, 1500.0)], boundary=BARRIER)   # into the barrier
    a = np.radians(8)                  # 8 degrees off: turned onto the right direction, with a note
    f = FlowField(T, B, N, qx=-1.6 * np.cos(a), qy=1.6 * np.sin(a), wells=[Well('W', D, 0, 1500.0)], boundary=RIVER)
    assert f.qy == 0 and f.qx == pytest.approx(-1.6 * np.cos(a)) and '8.0°' in f.flow_note


def test_wells_must_be_on_one_side():
    with pytest.raises(ValueError, match='both sides'):
        FlowField(T, B, N, wells=[Well('A', D, 0, 1500.0), Well('B', -D, 0, 1500.0)], boundary=RIVER)
