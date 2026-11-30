"""Steady 2D flow of wells in a confined aquifer with uniform regional flow.

Analytic element superposition: uniform flow plus one point sink/source per
well. Optionally one straight boundary, by the method of images: a river or
lake shore held at constant head (each well gets an image of opposite sign),
or a no-flow barrier such as a fault or the edge of the aquifer (an image of
the same sign). Particle tracking uses 4th-order Runge-Kutta with steps
shortened near wells and near stagnation points.

Sign convention: well rate Q > 0 extracts (pumping), Q < 0 injects.
Units: metres and days. Coordinates: any projected system in metres.
"""
from dataclasses import dataclass, field as dc_field
import numpy as np
from scipy.optimize import root


@dataclass
class Well:
    name: str
    x: float
    y: float
    Q: float          # m3/day, + extraction, - injection

    @property
    def z(self):
        return complex(self.x, self.y)


@dataclass
class Boundary:
    """A straight boundary of infinite length through (x1, y1) and (x2, y2).

    kind 'river': constant head (a river, canal or lake shore in full contact
    with the aquifer). kind 'barrier': no flow across it (a fault, a clay wall,
    the edge of the aquifer).
    """
    kind: str
    x1: float
    y1: float
    x2: float
    y2: float
    note: str = dc_field(default='', compare=False)

    def __post_init__(self):
        k = str(self.kind).strip().lower()
        k = {'constant-head': 'river', 'lake': 'river', 'no-flow': 'barrier', 'noflow': 'barrier',
             'impermeable': 'barrier', 'fault': 'barrier'}.get(k, k)
        if k not in ('river', 'barrier'):
            raise ValueError(f"boundary kind must be 'river' or 'barrier', not {self.kind!r}")
        self.kind = k
        if np.hypot(self.x2 - self.x1, self.y2 - self.y1) < 1e-6:
            raise ValueError('the two boundary points are the same; give two different points on the line')

    @property
    def p(self):
        return complex(self.x1, self.y1)

    @property
    def u(self):
        """Unit vector along the line."""
        d = complex(self.x2 - self.x1, self.y2 - self.y1)
        return d / abs(d)

    def side(self, z):
        """Signed distance (m) from the line; positive to the left of p1 -> p2."""
        return (np.conj(self.u) * (np.asarray(z, complex) - self.p)).imag

    def mirror(self, z):
        """Mirror image of points z across the line."""
        return self.p + self.u * np.conj(np.conj(self.u) * (np.asarray(z, complex) - self.p))


class FlowField:
    def __init__(self, T, b, n, qx=0.0, qy=0.0, wells=(), boundary=None, tolerance_deg=15.0):
        """T transmissivity (m2/day), b aquifer thickness (m), n effective porosity,
        qx, qy regional discharge per unit width (m2/day) = -T * dh/dx, -T * dh/dy.

        With a boundary, the regional flow must cross a river at right angles
        and run along a barrier; a direction within `tolerance_deg` of that is
        turned onto it (the change is kept in `self.flow_note`), a larger
        difference is an error.
        """
        self.T, self.b, self.n = float(T), float(b), float(n)
        self.qx, self.qy = float(qx), float(qy)
        self.wells = list(wells)
        self.boundary = boundary
        self.flow_note = ''
        self._aq = 1.0
        self._key = None
        if boundary is not None:
            self._setup_boundary(tolerance_deg)

    def _setup_boundary(self, tol):
        bd = self.boundary
        if self.wells:
            s = bd.side([w.z for w in self.wells])
            if np.any(np.abs(s) < 0.5):
                raise ValueError('a well lies on the boundary line; move it at least 0.5 m into the aquifer')
            if not (np.all(s > 0) or np.all(s < 0)):
                raise ValueError('wells lie on both sides of the boundary; all wells must be on the aquifer side')
            self._aq = float(np.sign(s[0]))
        q = complex(self.qx, self.qy)
        if abs(q) == 0:
            return
        along = (np.conj(bd.u) * q).real            # component along the line
        across = (np.conj(bd.u) * q).imag           # component across it
        keep, drop = (across, along) if bd.kind == 'river' else (along, across)
        ang = np.degrees(np.arctan2(abs(drop), abs(keep)))
        if ang > tol:
            need = 'cross the river at right angles' if bd.kind == 'river' else 'run along the barrier'
            raise ValueError(f'the regional flow must {need} for this method; it is {ang:.0f}° off. '
                             'Check the flow direction and the boundary line, or leave the boundary out.')
        qn = bd.u * (1j * across if bd.kind == 'river' else along)
        self.qx, self.qy = float(qn.real), float(qn.imag)
        if ang >= 0.05:
            self.flow_note = (f'regional flow turned by {ang:.1f}° to {"cross the river at right angles" if bd.kind == "river" else "run along the barrier"} '
                              f'(discharge {abs(q):.3f} -> {abs(qn):.3f} m²/day)')

    @classmethod
    def from_gradient(cls, T, b, n, A, B, wells=(), boundary=None):
        """Regional flow from the head plane h = A x + B y + C."""
        return cls(T, b, n, qx=-T * A, qy=-T * B, wells=wells, boundary=boundary)

    @property
    def q0(self):
        return float(np.hypot(self.qx, self.qy))

    @property
    def flow_dir(self):
        """Unit vector of regional flow as a complex number."""
        return complex(self.qx, self.qy) / self.q0 if self.q0 > 0 else 1 + 0j

    def well(self, name):
        for w in self.wells:
            if w.name == name:
                return w
        raise KeyError(f'no well named {name!r}')

    def with_wells(self, wells):
        f = FlowField(self.T, self.b, self.n, self.qx, self.qy, wells, self.boundary)
        f.flow_note = self.flow_note
        return f

    def in_aquifer(self, z):
        """True for points on the aquifer side of the boundary (everywhere if there is none)."""
        if self.boundary is None:
            return np.ones(np.shape(z), bool)
        return self._aq * self.boundary.side(z) > 0

    def images(self):
        """Image wells that make the boundary condition hold."""
        if self.boundary is None:
            return []
        sgn = -1.0 if self.boundary.kind == 'river' else 1.0
        return [Well(w.name + ' (image)', *(lambda m: (m.real, m.imag))(complex(self.boundary.mirror(w.z))), sgn * w.Q)
                for w in self.wells]

    def distance_to_boundary(self, name):
        if self.boundary is None:
            return None
        return float(abs(self.boundary.side(self.well(name).z)))

    # -- field ---------------------------------------------------------------
    def _elements(self):
        """Positions and rates of the wells and their images, cached until the well list is
        replaced or grows (build a new field with with_wells to change a well)."""
        key = (id(self.wells), len(self.wells))
        if key != self._key:
            allw = self.wells + self.images()
            self._zs = np.array([w.z for w in allw], complex)
            self._qs = np.array([w.Q for w in allw], float) / (2 * np.pi)
            self._pairs = list(zip(self._zs.tolist(), self._qs.tolist()))
            self._key = key
        return self._zs, self._qs

    def discharge(self, z):
        """Complex discharge Qx - i Qy (m2/day) at complex points z."""
        z = np.asarray(z, complex)
        self._elements()
        w = np.full(z.shape, self.qx - 1j * self.qy, dtype=complex)
        with np.errstate(divide='ignore', invalid='ignore'):
            for zw, q in self._pairs:
                w -= q / (z - zw)
        return w

    def discharge_gradient(self, z):
        """Derivative of the complex discharge with respect to z (1/day)."""
        z = np.asarray(z, complex)
        self._elements()
        g = np.zeros(z.shape, complex)
        with np.errstate(divide='ignore', invalid='ignore'):
            for zw, q in self._pairs:
                g += q / (z - zw) ** 2
        return g

    def velocity(self, z):
        """Seepage velocity vx + i vy (m/day)."""
        return np.conj(self.discharge(z)) / (self.n * self.b)

    def stagnation_points(self, extent=None, grid=120):
        """Points where the groundwater stands still, found from a grid of starts."""
        if not self.wells:
            return []
        xs = [w.x for w in self.wells]
        ys = [w.y for w in self.wells]
        if extent is None:
            pad = 3 * max(abs(w.Q) for w in self.wells) / (2 * np.pi * max(self.q0, 1e-9))
            pad = min(max(pad, 200.0), 20000.0)
            extent = (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)
        gx, gy = np.meshgrid(np.linspace(extent[0], extent[1], grid), np.linspace(extent[2], extent[3], grid))
        mag = np.abs(self.discharge(gx + 1j * gy))
        mag[~self.in_aquifer(gx + 1j * gy)] = np.nan
        found = []
        allw = self.wells + self.images()
        for i in range(1, grid - 1):
            for j in range(1, grid - 1):
                v = mag[i, j]
                if not np.isfinite(v) or v > np.nanmin(mag[i - 1:i + 2, j - 1:j + 2]):
                    continue
                sol = root(lambda p: [self.discharge(p[0] + 1j * p[1]).real,
                                      self.discharge(p[0] + 1j * p[1]).imag], [gx[i, j], gy[i, j]])
                if not sol.success:
                    continue
                zc = complex(*sol.x)
                if not self.in_aquifer(zc):
                    continue
                if min(abs(zc - w.z) for w in allw) < 1.0:
                    continue
                if abs(self.discharge(zc)) > 1e-6 * max(self.q0, 1e-3):
                    continue
                if all(abs(zc - f) > 1.0 for f in found):
                    found.append(zc)
        return [(round(f.real, 1), round(f.imag, 1)) for f in found]

    # -- particle tracking ---------------------------------------------------
    def track(self, z0, backward=False, t_max=np.inf, ds_max=5.0, r_stop=5000.0,
              center=None, capture_radius=1.0, max_steps=200000, keep_paths=True):
        """Track particles from complex starts z0.

        Forward particles end in extraction wells, backward ones in injection
        wells; both end at a river ('river'). Particles are held on the aquifer
        side of a barrier. Stops at t_max (days), beyond r_stop (m) from `center`
        (default: mean well position), or at a well.
        Returns dict with paths, end status ('well:<name>', 'river', 'time',
        'out', 'stalled'), travel time (days) and path length (m) per particle.
        """
        z = np.atleast_1d(np.asarray(z0, complex)).copy()
        n = z.size
        sign = -1.0 if backward else 1.0
        if center is None:
            center = np.mean([w.z for w in self.wells]) if self.wells else 0j
        sinks = [w for w in self.wells if (w.Q > 0) != backward and w.Q != 0]
        zw_all = self._elements()[0] if self.wells else np.array([np.inf + 0j])
        bd = self.boundary
        t = np.zeros(n)
        L = np.zeros(n)
        status = np.array([''] * n, dtype=object)
        alive = np.ones(n, bool)
        paths = [[p] for p in z] if keep_paths else None

        def vel(zz):
            return sign * self.velocity(zz)

        # a particle slower than this sits within about a centimetre of a stagnation point: it stops there
        v_stall = 1e-4 * max(self.q0, 1e-3) / (self.n * self.b)

        for _ in range(max_steps):
            if not alive.any():
                break
            idx = np.where(alive)[0]
            zi = z[idx]
            dmin = np.min(np.abs(zi[:, None] - zw_all[None, :]), axis=1)   # wells and their images
            step = np.clip(0.15 * dmin, 0.02, ds_max)
            k1 = vel(zi)
            sp = np.abs(k1)
            # near a stagnation point |v| / |dv/dz| is the distance to it: shorter steps there
            g = np.abs(self.discharge_gradient(zi)) / (self.n * self.b)
            with np.errstate(divide='ignore', invalid='ignore'):
                step = np.minimum(step, np.where(g > 0, 0.2 * sp / g, np.inf))
            stalled = sp < v_stall
            h = np.where(stalled, 0.0, step / np.where(stalled, 1, sp))
            h = np.minimum(h, t_max - t[idx])
            k2 = vel(zi + 0.5 * h * k1)
            k3 = vel(zi + 0.5 * h * k2)
            k4 = vel(zi + h * k3)
            znew = zi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            bad = ~np.isfinite(znew)
            znew = np.where(bad, zi, znew)
            hit_river = np.zeros(idx.size, bool)
            if bd is not None:
                crossed = (self._aq * bd.side(znew) <= 0) & ~bad
                if bd.kind == 'river':
                    # end on the river line, where the step crossed it, with the time cut in proportion
                    s0, s1 = bd.side(zi), bd.side(znew)
                    f = np.clip(np.where(crossed, s0 / np.where(s0 - s1 == 0, 1, s0 - s1), 1.0), 0, 1)
                    znew = zi + f * (znew - zi)
                    h = h * f
                    hit_river = crossed
                else:
                    znew = np.where(crossed, bd.mirror(znew), znew)
            z[idx] = znew
            t[idx] += h
            L[idx] += np.abs(znew - zi)
            if keep_paths:
                for j, p in zip(idx, znew):
                    paths[j].append(p)
            done = np.zeros(idx.size, bool)
            status[idx[hit_river]] = 'river'
            done |= hit_river
            for w in sinks:
                hit = (np.abs(znew - w.z) < capture_radius) & ~done
                status[idx[hit]] = 'well:' + w.name
                done |= hit
            out = (np.abs(znew - center) > r_stop) & ~done
            status[idx[out]] = 'out'
            done |= out
            tm = (t[idx] >= t_max - 1e-9) & ~done
            status[idx[tm]] = 'time'
            done |= tm
            st = (stalled | bad) & ~done
            status[idx[st]] = 'stalled'
            done |= st
            alive[idx[done]] = False
        status[alive] = 'stalled'
        return dict(paths=paths, status=status, time=t, length=L, end=z)

    def ring(self, well, n=72, r=0.5):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n
        return well.z + r * np.exp(1j * a)
