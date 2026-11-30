"""Protection zones, injection-to-supply connections, river water in wells
and well-siting scans."""
import numpy as np

from .flowfield import FlowField, Well


def isochrones(field: FlowField, well_name, days=(50, 365), n=180, r_stop=None):
    """Time-of-travel zones around an extraction well.

    Each zone is the area from which groundwater reaches the well within the
    given number of days (e.g. 50 days for a drinking-water protection zone).
    Built by tracking particles backward from the well for that time.
    Returns {days: [(x, y), ...]} closed polygons.
    """
    w = field.well(well_name)
    if w.Q <= 0:
        raise ValueError(f'{well_name} is not an extraction well')
    out = {}
    for d in days:
        res = field.track(field.ring(w, n), backward=True, t_max=float(d), keep_paths=False,
                          r_stop=r_stop or 1e6, center=w.z)
        poly = [(float(p.real), float(p.imag)) for p in res['end']]
        poly.append(poly[0])
        out[float(d)] = poly
    return out


def polygon_area(poly):
    p = np.asarray(poly)
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def connection(field: FlowField, source, sink, n=360, r_stop=None):
    """Does water injected at `source` reach the extraction well `sink`?

    Particles are released evenly around the injection well, so each carries
    the same share of the injected flow. Returns the share of injected water
    captured, the share of the sink's water that comes from the source, the
    share that flows into a river boundary, and the travel times and path
    lengths of the captured particles.
    """
    s, k = field.well(source), field.well(sink)
    if s.Q >= 0:
        raise ValueError(f'{source} is not an injection well')
    if k.Q <= 0:
        raise ValueError(f'{sink} is not an extraction well')
    span = abs(s.z - k.z)
    res = field.track(field.ring(s, n), r_stop=r_stop or max(5000.0, 4 * span), center=k.z, keep_paths=False)
    cap = res['status'] == 'well:' + k.name
    frac = float(cap.mean())
    return dict(captured_fraction=frac,
                share_of_sink_water=frac * abs(s.Q) / k.Q,
                to_river=float((res['status'] == 'river').mean()),
                n_particles=n,
                unresolved=int((res['status'] == 'stalled').sum()),
                times=res['time'][cap].tolist(),
                lengths=res['length'][cap].tolist(),
                first_arrival=float(res['time'][cap].min()) if cap.any() else None,
                median_travel_time=float(np.median(res['time'][cap])) if cap.any() else None)


def siting_scan(field: FlowField, sink, injection_rate, distances, angle=0.0, n=120):
    """Share of the sink's water that would come from a new injection well,
    placed at each distance from the sink.

    angle: direction of the new well relative to regional flow, in degrees
    (0 = down-gradient, 90 = cross-gradient to the left, 180 = up-gradient).
    Places beyond a boundary (or within 1 m of it) are skipped (share None).
    Returns the curve and the smallest distance beyond which none is captured.
    """
    k = field.well(sink)
    direction = field.flow_dir * np.exp(1j * np.radians(angle))
    shares = []
    for d in distances:
        zi = k.z + d * direction
        if field.boundary is not None and field._aq * field.boundary.side(zi) < 1.0:
            shares.append(np.nan)
            continue
        new = Well('new injection', zi.real, zi.imag, -abs(injection_rate))
        f2 = field.with_wells(field.wells + [new])
        c = connection(f2, 'new injection', sink, n=n)
        shares.append(c['share_of_sink_water'])
    shares = np.array(shares, float)
    ok = np.isfinite(shares)
    safe = None
    for i in range(len(distances)):
        if ok[i] and np.all(shares[i:][ok[i:]] == 0):
            safe = float(distances[i])
            break
    return dict(distances=[float(d) for d in distances], share=[float(x) if np.isfinite(x) else None for x in shares],
                safe_distance=safe, angle=angle, beyond_boundary_from=float(distances[np.argmin(ok)]) if not ok.all() else None)


def river_share(field: FlowField, well_name, n=360, r_stop=None, young_days=50.0):
    """How much of an extraction well's water comes from the river (bank filtration)?

    Particles are tracked backward from a ring around the well; each carries
    the same share of the pumped flow. Returns the share that started in the
    river, the first and median travel times from the river, the share of all
    pumped water that left the river less than `young_days` ago, and the
    critical rate at which this well, pumping alone, starts to draw river water.
    """
    bd = field.boundary
    if bd is None or bd.kind != 'river':
        raise ValueError('river_share needs a river boundary')
    w = field.well(well_name)
    if w.Q <= 0:
        raise ValueError(f'{well_name} is not an extraction well')
    d = field.distance_to_boundary(well_name)
    res = field.track(field.ring(w, n), backward=True, keep_paths=False,
                      r_stop=r_stop or max(5000.0, 50 * d), center=w.z)
    riv = res['status'] == 'river'
    tt = res['time'][riv]
    # regional flow toward the river (+) or away from it (-), per unit width
    toward = -float(np.sign(bd.side(w.z))) * (np.conj(bd.u) * complex(field.qx, field.qy)).imag
    q_c = np.pi * toward * d if toward > 0 else 0.0
    return dict(share=float(riv.mean()),
                distance_to_river=d,
                n_particles=n,
                unresolved=int((res['status'] == 'stalled').sum()),
                share_from_aquifer=float((res['status'] == 'out').mean()),
                times=tt.tolist(),
                first_arrival=float(tt.min()) if riv.any() else None,
                median_travel_time=float(np.median(tt)) if riv.any() else None,
                young_days=float(young_days),
                share_younger=float((riv & (res['time'] < young_days)).mean()),
                critical_rate=float(q_c),
                regional_flow_toward_river=toward)


def doublet_critical_distance(Q, q0):
    """Spacing above which an equal-rate injection well placed straight
    down-gradient of an extraction well does not recirculate: d = 2Q / (pi q0)."""
    return 2 * Q / (np.pi * q0)
