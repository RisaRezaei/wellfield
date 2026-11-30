"""Command line: python -m wellfield config.toml

Reads the CSV files named in the config, runs every analysis the config asks
for, and writes results.json, report.md, figures and zones.geojson.
"""
import argparse
import csv
import json
import os
import tomllib

import numpy as np

from .pumping_test import (fit_pumping_test, fit_recovery, model_drawdown, theis_drawdown, hantush_drawdown,
                           TIME_UNITS)
from .regional_flow import fit_plane, compass
from .flowfield import FlowField, Well, Boundary
from .zones import isochrones, polygon_area, connection, siting_scan, doublet_critical_distance, river_share
from .transport import streamtube_breakthrough



def read_csv(path, required):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f'{path}: no rows')
    cols = {c.strip().lower(): c for c in rows[0].keys()}
    missing = [c for c in required if c not in cols]
    if missing:
        raise SystemExit(f'{path}: missing column(s) {missing}; found {list(cols)}')
    return [{k: r[cols[k]].strip() for k in cols} for r in rows]


def run(cfg_path, theme=None):
    base = os.path.dirname(os.path.abspath(cfg_path))
    with open(cfg_path, 'rb') as f:
        cfg = tomllib.load(f)
    set_theme(theme or cfg.get('figures', {}).get('theme', 'day'))
    p = lambda name: os.path.join(base, name)
    out_dir = p(cfg.get('output', 'out'))
    os.makedirs(out_dir, exist_ok=True)
    R = {'title': cfg.get('title', '')}
    report = [f"# {cfg.get('title', 'wellfield report')}", '']

    aq = cfg['aquifer']
    b, n = float(aq['thickness']), float(aq['porosity'])

    # 1 pumping test (and recovery) ----------------------------------------------
    T = aq.get('transmissivity')
    pt = cfg.get('pumping_test')
    fit = None
    if pt:
        unit = pt.get('time_unit', 'minutes')
        if unit not in TIME_UNITS:
            raise SystemExit(f'pumping_test.time_unit must be one of {list(TIME_UNITS)}')
        k = TIME_UNITS[unit]
        rows = read_csv(p(pt['file']), ['time', 'drawdown'])
        t = np.array([float(r['time']) for r in rows]) * k
        s = np.array([float(r['drawdown']) for r in rows])
        Qp, rp = float(pt['rate']), float(pt['distance'])
        try:
            fit = fit_pumping_test(t, s, Qp, rp, pt.get('model', 'auto'))
        except ValueError as e:
            raise SystemExit(f'pumping test: {e}')
        R['pumping_test'] = fit
        if T is None:
            T = fit['T']
        th = fit if fit['model'] == 'theis' else fit['theis']
        report += ['## Pumping test', f"- Model: {fit['choice']}"]
        if fit['model'] == 'hantush':
            report += [f"- Hantush–Jacob (leaky aquifer): T = {fit['T']:.0f} m²/day (95 %: {fit['T_95'][0]:.0f}–{fit['T_95'][1]:.0f}), "
                       f"S = {fit['S']:.2e}, leakage factor B = {fit['B']:.0f} m (95 %: {fit['B_95'][0]:.0f}–{fit['B_95'][1]:.0f}), "
                       f"RMSE = {fit['rmse'] * 1000:.0f} mm",
                       f"- Aquitard leakance K′/b′ = T / B² = {fit['leakance']:.1e} per day "
                       f"(hydraulic resistance {1 / fit['leakance']:,.0f} days)",
                       f"- Theis, for comparison: T = {th['T']:.0f} m²/day, RMSE = {th['rmse'] * 1000:.0f} mm"]
        else:
            report.append(f"- Theis: T = {th['T']:.0f} m²/day (95 %: {th['T_95'][0]:.0f}–{th['T_95'][1]:.0f}), "
                          f"S = {th['S']:.2e}, RMSE = {th['rmse'] * 1000:.0f} mm")
            if th['cooper_jacob']:
                report.append(f"- Cooper–Jacob check: T = {th['cooper_jacob']['T']:.0f} m²/day, S = {th['cooper_jacob']['S']:.2e}")
        report.append(f"- Hydraulic conductivity K = T / b = {fit['T'] / b:.1f} m/day")
        rec = rec_data = None
        if pt.get('recovery_file'):
            if 'pumping_duration' not in pt:
                raise SystemExit('pumping_test.pumping_duration (in time_unit) is needed with recovery_file')
            rows = read_csv(p(pt['recovery_file']), ['time', 'drawdown'])
            tr = np.array([float(r['time']) for r in rows]) * k
            sr = np.array([float(r['drawdown']) for r in rows])
            tpump = float(pt['pumping_duration']) * k
            try:
                rec = fit_recovery(tr, sr, Qp, tpump, rp, B=fit['B'] if fit['model'] == 'hantush' else None)
            except ValueError as e:
                raise SystemExit(f'recovery test: {e}')
            rec_data = (tr / k, sr, tpump)
            R['recovery_test'] = rec
            diff = (rec['T'] / fit['T'] - 1) * 100
            report.append(f"- Recovery after {float(pt['pumping_duration']):g} {unit} of pumping (superposition fit"
                          f"{', with B from the pumping test' if rec['leaky'] else ''}): T = {rec['T']:.0f} m²/day "
                          f"(95 %: {rec['T_95'][0]:.0f}–{rec['T_95'][1]:.0f}), S = {rec['S']:.2e}; "
                          + ('T matches the pumping test' if abs(diff) < 1 else
                             f"T is {abs(diff):.0f} % {'higher' if diff >= 0 else 'lower'} than from the pumping test"))
            if rec['S_at_bound']:
                report.append('- The recovery data do not pin down S (the fit ends at the edge of its range); use S from the pumping test')
            if not rec['leaky']:
                ln = rec['line']
                off = abs(ln['intercept']) > 0.05 * float(np.max(sr))
                report.append(f"- Theis recovery line: T = {ln['T']:.0f} m²/day from {ln['n_points']} late readings; "
                              + ("it does not pass through the origin, which points to a boundary or leakage"
                                 if off else "it passes through the origin, as it should"))
        report.append('')
        plot_pumping_test(t / k, s, fit, Qp, rp, k, unit, os.path.join(out_dir, 'pumping_test.png'), rec, rec_data)
    if T is None:
        raise SystemExit('give aquifer.transmissivity or a [pumping_test] section')
    T = float(T)
    R['aquifer'] = dict(T=T, b=b, n=n, K=T / b)

    # 2 regional flow ----------------------------------------------------------
    rf = cfg.get('regional_flow', {})
    if 'file' in rf:
        rows = read_csv(p(rf['file']), ['name', 'x', 'y', 'head'])
        plane = fit_plane([float(r['x']) for r in rows], [float(r['y']) for r in rows], [float(r['head']) for r in rows])
        A, B = plane['A'], plane['B']
    else:
        i, az = float(rf.get('gradient', 0.0)), float(rf.get('flow_azimuth', 0.0))
        A, B = -i * np.sin(np.radians(az)), -i * np.cos(np.radians(az))
        plane = dict(A=A, B=B, C=None, gradient=i, flow_azimuth=az, rmse=0.0)
    q0 = T * plane['gradient']
    v0 = T / b * plane['gradient'] / n
    plane.update(q0=q0, seepage_velocity=v0, direction=compass(plane['flow_azimuth']))
    R['regional_flow'] = plane
    report += ['## Regional flow',
               f"- Gradient {plane['gradient']:.4f} toward {plane['flow_azimuth']:.0f}° ({plane['direction']})",
               f"- Seepage velocity {v0:.3f} m/day ({v0 * 365:.0f} m/year)"]
    if fit and fit['model'] == 'hantush':
        report.append('- Flow paths and zones treat the aquifer as confined. With leakage, part of the pumped water comes '
                      'down through the aquitard, so the zones in the aquifer are drawn on the large side, and the ground '
                      'above them belongs to the catchment too.')
    report.append('')

    # wells and flow field -----------------------------------------------------
    rows = read_csv(p(cfg['wells']['file']), ['name', 'x', 'y', 'rate'])
    wells = [Well(r['name'], float(r['x']), float(r['y']), float(r['rate'])) for r in rows]
    bc = cfg.get('boundary')
    boundary = None
    if bc:
        pts = bc.get('points')
        if not pts or len(pts) != 2 or any(len(q) != 2 for q in pts):
            raise SystemExit('boundary.points must be two points on the line, e.g. [[0, -500], [0, 500]]')
        try:
            boundary = Boundary(bc.get('type', 'river'), *map(float, pts[0]), *map(float, pts[1]))
        except ValueError as e:
            raise SystemExit(f'boundary: {e}')
    try:
        field = FlowField.from_gradient(T, b, n, A, B, wells, boundary)
    except ValueError as e:
        raise SystemExit(f'boundary: {e}')
    stag = field.stagnation_points()
    R['wells'] = [dict(name=w.name, x=w.x, y=w.y, rate=w.Q) for w in wells]
    R['stagnation_points'] = stag
    if boundary is not None:
        dist = {w.name: field.distance_to_boundary(w.name) for w in wells}
        near = min(dist, key=dist.get)
        R['boundary'] = dict(type=boundary.kind, points=pts, distance_to_wells=dist, flow_note=field.flow_note)
        what = ('River (constant head)' if boundary.kind == 'river' else 'Barrier (no flow)')
        report += [f"## {what}",
                   f"- Straight line through ({pts[0][0]:g}, {pts[0][1]:g}) and ({pts[1][0]:g}, {pts[1][1]:g}), "
                   f"modelled with image wells; nearest well: {near}, {dist[near]:.0f} m away"]
        if field.flow_note:
            report.append(f"- Note: {field.flow_note}")
        report.append('')
        if boundary.kind == 'river':
            R['river_water'] = {}
            young = float(bc.get('young_days', 50))
            names = bc.get('wells') or [w.name for w in wells if w.Q > 0]
            report.append('## River water in the wells')
            for nm in names:
                rs = river_share(field, nm, young_days=young)
                R['river_water'][nm] = {k_: v for k_, v in rs.items() if k_ != 'times'}
                w = field.well(nm)
                head = f"- {nm} ({w.Q:,.0f} m³/day, {rs['distance_to_river']:.0f} m from the river): "
                if rs['share'] > 0:
                    line = (head + f"{rs['share'] * 100:.0f} % of its water comes from the river; the first river water "
                            f"arrives after {rs['first_arrival']:.0f} days and half of it within {rs['median_travel_time']:.0f} days; "
                            + (f"{rs['share_younger'] * 100:.0f} % of the pumped water left the river less than {young:g} days ago"
                               if rs['share_younger'] > 0 else f"none of it left the river less than {young:g} days ago"))
                else:
                    line = head + 'none of its water comes from the river'
                if rs['critical_rate'] > 0:
                    line += f" (pumping alone, it draws river water above π q₀ d = {rs['critical_rate']:,.0f} m³/day)"
                elif rs['regional_flow_toward_river'] < 0:
                    line += ' (the river feeds the aquifer here, so some river water reaches any well downstream of it)'
                report.append(line)
            report.append('')

    # 3 protection zones -------------------------------------------------------
    zones = {}
    pz = cfg.get('protection_zones')
    if pz:
        report.append('## Protection zones (time of travel)')
        for name in pz['wells']:
            iso = isochrones(field, name, days=pz.get('days', [50, 365]))
            zones[name] = iso
            for d, poly in iso.items():
                report.append(f"- {name}, {d:g} days: {polygon_area(poly) / 1e4:.1f} ha, reaches "
                              f"{max(np.hypot(x - field.well(name).x, y - field.well(name).y) for x, y in poly):.0f} m from the well")
        report.append('')
    R['protection_zones'] = {k: {f'{d:g}': dict(area_ha=polygon_area(pl) / 1e4) for d, pl in v.items()} for k, v in zones.items()}

    # 4 connections + breakthrough --------------------------------------------
    R['connections'] = []
    curves = []
    for c in cfg.get('connection', []):
        con = connection(field, c['source'], c['sink'])
        entry = {k: con[k] for k in ['captured_fraction', 'share_of_sink_water', 'first_arrival',
                                     'median_travel_time', 'unresolved']}
        entry.update(source=c['source'], sink=c['sink'])
        line = (f"- {c['source']} → {c['sink']}: {con['captured_fraction'] * 100:.0f} % of the injected water reaches "
                f"the well ({con['share_of_sink_water'] * 100:.0f} % of what it pumps)")
        if con['to_river'] > 0:
            line += f"; {con['to_river'] * 100:.0f} % flows into the river"
        if con['times']:
            alpha = float(c.get('dispersivity', 0.1 * np.median(con['lengths'])))
            Rf = float(c.get('retardation', 1.0))
            hl = c.get('half_life_days')
            if Rf < 1 or (hl is not None and float(hl) <= 0):
                raise SystemExit('connection: retardation must be ≥ 1 and half_life_days > 0')
            reactive = Rf != 1 or bool(hl)
            t_end = max(5 * np.median(con['times']) * Rf, 365.0)
            tt = np.linspace(0, t_end, 1500)
            share = con['share_of_sink_water']
            cr = streamtube_breakthrough(con['times'], con['lengths'], alpha, tt, R=Rf, half_life=hl) * share
            cr0 = streamtube_breakthrough(con['times'], con['lengths'], alpha, tt) * share if reactive else None
            c0, cb = c.get('source_concentration'), c.get('background', 0.0)
            entry.update(dispersivity=alpha, retardation=Rf, half_life_days=hl)
            line += f"; first water after {con['first_arrival']:.0f} days (advection)"
            if reactive:
                line += (f"; the solute moves {Rf:g} times slower than the water" if Rf != 1 else '') + \
                        (f"{' and' if Rf != 1 else ';'} breaks down with a half-life of {float(hl):g} days" if hl else '')
            if c0 is not None:
                conc = cb + (c0 - cb) * cr
                conc0 = cb + (c0 - cb) * cr0 if reactive else None
                lim = c.get('limit')
                unit = c.get('unit', '')

                def first_above(x):
                    return float(tt[np.argmax(x >= lim)]) if (x >= lim).any() else None
                if lim is not None:
                    hit = first_above(conc)
                    entry['days_to_limit'] = hit
                    line += (f"; above {lim:g} {unit} after {hit:.0f} days" if hit is not None
                             else f"; stays below {lim:g} {unit} (at most {conc.max():.2g} {unit} by day {t_end:.0f})")
                    if reactive:
                        hit0 = first_above(conc0)
                        entry['days_to_limit_conservative'] = hit0
                        line += ('; without sorption and breakdown it would pass the limit after '
                                 f'{hit0:.0f} days' if hit0 is not None else '; it would stay below even without sorption and breakdown')
                curves.append((c, tt, conc, lim, conc0))
            else:
                curves.append((c, tt, cr, None, cr0))
        R['connections'].append(entry)
        report.append(line)
    if cfg.get('connection'):
        report.insert(len(report) - len(cfg['connection']), '## Injection → extraction')
        report.append('')
    if curves:
        plot_breakthrough(curves, os.path.join(out_dir, 'breakthrough.png'))

    # 5 siting scan ------------------------------------------------------------
    st = cfg.get('siting')
    if st:
        dists = np.arange(st.get('step', 50), st.get('max_distance', 1500) + 1e-9, st.get('step', 50))
        scans = [siting_scan(field.with_wells([w for w in wells if w.name == st['sink']]), st['sink'],
                             st['injection_rate'], dists, angle=a) for a in st.get('directions', [0, 90, 180])]
        R['siting'] = scans
        Qs = field.well(st['sink']).Q
        report.append('## Where can a new injection well go?')
        names = {0: 'down-gradient', 90: 'cross-gradient', 180: 'up-gradient'}
        for sc in scans:
            nm = names.get(int(sc['angle']), f"{sc['angle']:g}° from flow")
            report.append(f"- {nm}: " + (f"safe from {sc['safe_distance']:.0f} m" if sc['safe_distance']
                                         else 'not safe within the scanned distances')
                          + (f" (beyond the {field.boundary.kind} from {sc['beyond_boundary_from']:.0f} m)"
                             if sc.get('beyond_boundary_from') else ''))
        if abs(Qs - st['injection_rate']) < 1e-9:
            report.append(f"- equal-rate doublet check: 2Q/(π q₀) = {doublet_critical_distance(Qs, q0):.0f} m")
        report.append('')
        plot_siting(scans, os.path.join(out_dir, 'siting.png'))

    plot_map(field, zones, stag, os.path.join(out_dir, 'flow_map.png'), title=cfg.get('title', ''))
    write_geojson(field, zones, os.path.join(out_dir, 'zones.geojson'), cfg.get('crs'))
    with open(os.path.join(out_dir, 'results.json'), 'w') as f:
        json.dump(R, f, indent=1, default=float)
    with open(os.path.join(out_dir, 'report.md'), 'w') as f:
        f.write('\n'.join(report) + '\n')
    print('\n'.join(report))
    print(f'outputs in {out_dir}')
    return R


# -- figures ------------------------------------------------------------------
# Two looks: "day" (light background, the default) and "night" (dark navy). Both use the same blue / teal / amber
# colours: blue for groundwater reaching wells, teal for river water and fitted curves, amber for injected water.
THEMES = {
    'day': dict(fig='#ffffff', ax='#ffffff', ink='#0f1b2d', ink2='#33425a', muted='#5b6b84', line='#c9d2de', grid='#edf1f6',
                blue='#2a6fd0', teal='#0f8f84', amber='#c27a00', grey='#9aa6b8', zone='#5b6b84',
                river_fill='#dcebf8', river_edge='#2a6fd0', barrier_fill='#eceff3', barrier='#4a5568', halo='#ffffff'),
    'night': dict(fig='#0b1220', ax='#0e1626', ink='#e7edf7', ink2='#c3cddd', muted='#8d9bb3', line='#26344d', grid='#172338',
                  blue='#3987e5', teal='#4fd1c5', amber='#e0a43a', grey='#5d6c86', zone='#b9c4d6',
                  river_fill='#0f2f4d', river_edge='#60a5fa', barrier_fill='#151d2c', barrier='#c3cddd', halo='#0e1626'),
}
P = dict(THEMES['day'])
_FONTS = {}


def set_theme(name):
    name = (name or 'day').lower()
    if name not in THEMES:
        raise SystemExit(f"figures.theme must be one of {list(THEMES)}")
    P.clear()
    P.update(THEMES[name])
    P['name'] = name


def _font(names, fallback):
    """First installed font family of `names` (Inter and JetBrains Mono when present)."""
    key = tuple(names)
    if key not in _FONTS:
        from matplotlib import font_manager
        have = {f.name for f in font_manager.fontManager.ttflist}
        _FONTS[key] = next((nm for nm in names if nm in have), fallback)
    return _FONTS[key]


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': _font(['Inter'], 'DejaVu Sans'), 'font.size': 10,
                         'figure.facecolor': P['fig'], 'savefig.facecolor': P['fig'], 'axes.facecolor': P['ax'],
                         'text.color': P['ink'], 'axes.labelcolor': P['ink2'], 'axes.edgecolor': P['line'],
                         'xtick.color': P['muted'], 'ytick.color': P['muted'], 'legend.labelcolor': P['ink2'],
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': P['grid'], 'grid.linewidth': 0.8})
    return plt


def _style(ax, title=None):
    """Ticks in a monospaced font, no tick marks, title on the left."""
    mono = _font(['JetBrains Mono'], 'DejaVu Sans Mono')
    for lab in ax.get_xticklabels(which='both') + ax.get_yticklabels(which='both'):
        lab.set_fontfamily(mono)
        lab.set_fontsize(8)
    ax.tick_params(which='both', length=0, pad=5)
    if title:
        ax.set_title(title, loc='left', fontsize=11, fontweight='semibold', color=P['ink'], pad=10)


def _halo():
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=3.2, foreground=P['halo'])]


def plot_pumping_test(t_raw, s, fit, Q, r, k, unit, path, rec=None, rec_data=None):
    plt = _plt()
    fig, axes = plt.subplots(1, 2 if rec else 1, figsize=(12, 4) if rec else (6.4, 4), squeeze=False)
    ax = axes[0, 0]
    tt = np.logspace(np.log10(t_raw.min()), np.log10(t_raw.max()), 200)
    ax.plot(t_raw, s, 'o', ms=5, color=P['blue'], mec=P['ax'], mew=0.8, label='Measured', zorder=3)
    if fit['model'] == 'hantush':
        ax.plot(tt, model_drawdown(fit, tt * k, r, Q), color=P['teal'], lw=2.2,
                label=f"Hantush–Jacob: T = {fit['T']:.0f} m²/d, B = {fit['B']:.0f} m")
        th = fit['theis']
        ax.plot(tt, theis_drawdown(tt * k, r, th['T'], th['S'], Q), ls=(0, (2, 3)), color=P['muted'], lw=1.6,
                label=f"Theis (no leakage): T = {th['T']:.0f} m²/d")
    else:
        ax.plot(tt, theis_drawdown(tt * k, r, fit['T'], fit['S'], Q), color=P['teal'], lw=2.2,
                label=f"Theis: T = {fit['T']:.0f} m²/d, S = {fit['S']:.1e}")
        cj = fit['cooper_jacob']
        if cj:
            line = cj['slope_per_log_cycle'] * np.log10(tt * k / cj['t0'])
            ax.plot(tt[line > 0], line[line > 0], ls=(0, (5, 3)), color=P['amber'], lw=1.6,
                    label=f"Cooper–Jacob: T = {cj['T']:.0f} m²/d")
    ax.set_xscale('log')
    ax.set_xlabel(f'Time since pumping started ({unit})')
    ax.set_ylabel('Drawdown (m)')
    ax.legend(frameon=False)
    _style(ax, f'Pumping test, observation well at {r:g} m')
    if rec:
        tr, sr, tpump = rec_data
        ax = axes[0, 1]
        ratio = (tpump + tr * k) / (tr * k)
        ax.plot(ratio, sr, 'o', ms=5, color=P['blue'], mec=P['ax'], mew=0.8, label='Measured', zorder=3)
        tm = np.logspace(np.log10(tr.min() * k), np.log10(tr.max() * k), 200)
        B = fit['B'] if rec['leaky'] else np.inf
        model = hantush_drawdown(tpump + tm, r, rec['T'], rec['S'], Q, B) - hantush_drawdown(tm, r, rec['T'], rec['S'], Q, B)
        ax.plot((tpump + tm) / tm, model, color=P['teal'], lw=2.2,
                label=f"Superposition fit: T = {rec['T']:.0f} m²/d, S = {rec['S']:.1e}")
        if not rec['leaky']:
            ln = rec['line']
            xr = np.logspace(0, np.log10(ratio.max()), 50)
            ax.plot(xr, ln['slope_per_log_cycle'] * np.log10(xr) + ln['intercept'], ls=(0, (5, 3)), color=P['amber'], lw=1.6,
                    label=f"Theis recovery line: T = {ln['T']:.0f} m²/d")
        ax.set_xscale('log')
        ax.set_xlabel("t / t′ (time since pumping started / time since it stopped)")
        ax.set_ylabel('Residual drawdown (m)')
        ax.legend(frameon=False)
        _style(ax, 'Recovery after the pump stopped')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_map(field, zones, stag, path, title=''):
    plt = _plt()
    xs, ys = [w.x for w in field.wells], [w.y for w in field.wells]
    big = max(abs(w.Q) for w in field.wells)
    spread = max(max(xs) - min(xs), max(ys) - min(ys))
    pad = float(np.clip(max(3 * big / (2 * np.pi * max(field.q0, 1e-6)), 0.6 * spread), 400, 3000))
    ext = [min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad]
    bd0 = field.boundary
    if bd0 is not None:
        # show only a strip beyond a boundary that runs roughly along an axis
        keep = 0.12 * (ext[1] - ext[0])
        if abs(bd0.u.real) < 0.3:          # roughly north-south
            xb = [bd0.x1 + (y - bd0.y1) * bd0.u.real / bd0.u.imag for y in ext[2:]]
            if field._aq * bd0.side(complex(bd0.x1 - 1, bd0.y1)) < 0:
                ext[0] = max(ext[0], min(xb) - keep)
            else:
                ext[1] = min(ext[1], max(xb) + keep)
        elif abs(bd0.u.imag) < 0.3:        # roughly east-west
            yb = [bd0.y1 + (x - bd0.x1) * bd0.u.imag / bd0.u.real for x in ext[:2]]
            if field._aq * bd0.side(complex(bd0.x1, bd0.y1 - 1)) < 0:
                ext[2] = max(ext[2], min(yb) - keep)
            else:
                ext[3] = min(ext[3], max(yb) + keep)
    fig, ax = plt.subplots(figsize=(7, 7 * (ext[3] - ext[2]) / (ext[1] - ext[0])))
    ax.grid(False)
    ctr = complex((ext[0] + ext[1]) / 2, (ext[2] + ext[3]) / 2)
    rr = 1.6 * max(ext[1] - ext[0], ext[3] - ext[2])

    def draw(res, color, lw, alpha, river_color=None):
        for path_, st in zip(res['paths'], res['status']):
            q = np.array(path_)
            c = river_color if (river_color and st == 'river') else color
            ax.plot(q.real, q.imag, color=c, lw=lw, alpha=alpha, solid_capstyle='round', zorder=2)

    bd = field.boundary
    if bd is not None:
        far = 4 * max(ext[1] - ext[0], ext[3] - ext[2])
        a, b = bd.p - bd.u * far, bd.p + bd.u * far
        out = -field._aq * 1j * bd.u          # unit normal pointing away from the aquifer
        side = [a, b, b + out * far, a + out * far]
        river = bd.kind == 'river'
        ax.fill([z.real for z in side], [z.imag for z in side], color=P['river_fill'] if river else P['barrier_fill'],
                lw=0, zorder=0, hatch=None if river else '///', edgecolor=P['line'])
        ax.plot([a.real, b.real], [a.imag, b.imag], color=P['river_edge'] if river else P['barrier'],
                lw=2.6 if river else 2.0, ls='-' if river else (0, (6, 3)), zorder=4, solid_capstyle='butt')

    # regional flow
    u = field.flow_dir
    perp = u * 1j
    starts = np.array([ctr - u * rr / 2 + perp * s for s in np.linspace(-rr / 2, rr / 2, 25)])
    if bd is not None:
        cross = (np.conj(bd.u) * u).imag
        bad = ~field.in_aquifer(starts)
        if abs(cross) > 1e-9:       # flow leaves the river: start the lines on the river bank
            starts[bad] = starts[bad] - bd.side(starts[bad]) / cross * u + 0.5 * u
            bad = ~field.in_aquifer(starts)
        starts = starts[~bad]
    if starts.size:
        draw(field.track(starts, r_stop=rr, center=ctr, ds_max=15), P['grey'], 0.7, 0.75)
    for w in field.wells:
        if w.Q > 0:
            draw(field.track(field.ring(w, 36), backward=True, r_stop=rr, center=ctr, ds_max=8), P['blue'], 0.9, 0.9,
                 river_color=P['teal'])
        elif w.Q < 0:
            draw(field.track(field.ring(w, 36), r_stop=rr, center=ctr, ds_max=8), P['amber'], 0.9, 0.95)
    for name, iso in zones.items():
        for d, poly in sorted(iso.items(), reverse=True):
            q = np.array(poly)
            first = d == min(iso)
            ax.fill(q[:, 0], q[:, 1], color=P['zone'], alpha=0.12 if first else 0.05, lw=0, zorder=1)
            ax.plot(q[:, 0], q[:, 1], color=P['zone'], lw=1.1, ls='-' if first else (0, (4, 3)), zorder=3)
            right = q[np.argmax(q[:, 0])]
            ax.annotate(f'{d:g} d', right, xytext=(4, 0), textcoords='offset points', va='center', fontsize=8,
                        color=P['ink2'], fontfamily=_font(['JetBrains Mono'], 'DejaVu Sans Mono'), path_effects=_halo(), zorder=6)
    for x, y in stag:
        ax.plot(x, y, 'D', ms=5.5, color=P['teal'], mec=P['ax'], mew=1, zorder=5)
    for w in field.wells:
        ax.plot(w.x, w.y, 'o', ms=9, mfc=P['ax'], mec=P['blue'] if w.Q > 0 else P['amber'], mew=2.2, zorder=6)
        ax.annotate(w.name, (w.x, w.y), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=9,
                    fontweight='semibold', color=P['ink'], path_effects=_halo(), zorder=7)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    for k in ('left', 'bottom'):
        ax.spines[k].set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=P['grey'], label='Regional flow'), Line2D([], [], color=P['blue'], label='Water reaching extraction wells')]
    if bd is not None and bd.kind == 'river':
        h += [Line2D([], [], color=P['teal'], label='River water reaching wells'),
              Line2D([], [], color=P['river_edge'], lw=2.6, label='River (constant head)')]
    elif bd is not None:
        h.append(Line2D([], [], color=P['barrier'], lw=2.0, ls=(0, (6, 3)), label='Barrier (no flow)'))
    if any(w.Q < 0 for w in field.wells):
        h.append(Line2D([], [], color=P['amber'], label='Water from injection wells'))
    if zones:
        h.append(Line2D([], [], color=P['zone'], label='Time-of-travel zones'))
    if stag:
        h.append(Line2D([], [], marker='D', ls='', color=P['teal'], label='Stagnation point'))
    leg = ax.legend(handles=h, loc='lower left', fontsize=8, framealpha=0.92, facecolor=P['ax'], edgecolor=P['line'], fancybox=False)
    leg.set_zorder(8)
    _style(ax, title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_breakthrough(curves, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4))
    colors = [P['amber'], P['blue'], P['teal']]
    for i, (c, tt, conc, lim, conc0) in enumerate(curves):
        col = colors[i % 3]
        ax.plot(tt, conc, color=col, lw=2.2, label=f"{c['source']} → {c['sink']}")
        if conc0 is not None:
            ax.plot(tt, conc0, ls=(0, (4, 3)), color=col, lw=1.5, label='same, without sorption or breakdown')
        if lim is not None:
            ax.axhline(lim, color=P['muted'], lw=1)
            ax.annotate(f"limit {lim:g} {c.get('unit', '')}", (tt[-1], lim), xytext=(-4, -12), textcoords='offset points', ha='right',
                        fontsize=8, color=P['ink2'], fontfamily=_font(['JetBrains Mono'], 'DejaVu Sans Mono'))
    ax.set_xlabel('Days since injection started')
    unit = curves[0][0].get('unit', '')
    ax.set_ylabel(f'Concentration in pumped water ({unit})' if unit else 'Concentration in pumped water')
    ax.legend(frameon=False, loc='best')
    _style(ax, 'Breakthrough at the extraction well')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_siting(scans, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4))
    names = {0: 'Down-gradient', 90: 'Cross-gradient', 180: 'Up-gradient'}
    colors = [P['blue'], P['teal'], P['amber']]
    for i, sc in enumerate(scans):
        ax.plot(sc['distances'], np.array(sc['share'], float) * 100, color=colors[i % 3], lw=2.2,
                label=names.get(int(sc['angle']), f"{sc['angle']:g}°"))
    ax.set_xlabel('Distance from the extraction well (m)')
    ax.set_ylabel('Share of pumped water from the new well (%)')
    ax.set_ylim(-3, 105)
    ax.legend(frameon=False)
    _style(ax, 'Where can a new injection well go?')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_geojson(field, zones, path, crs=None):
    feats = []
    for w in field.wells:
        feats.append({'type': 'Feature', 'properties': {'kind': 'well', 'name': w.name, 'rate_m3_day': w.Q},
                      'geometry': {'type': 'Point', 'coordinates': [w.x, w.y]}})
    for name, iso in zones.items():
        for d, poly in iso.items():
            feats.append({'type': 'Feature',
                          'properties': {'kind': 'time_of_travel_zone', 'well': name, 'days': d,
                                         'area_ha': round(polygon_area(poly) / 1e4, 2)},
                          'geometry': {'type': 'Polygon', 'coordinates': [[[round(x, 2), round(y, 2)] for x, y in poly]]}})
    bd = field.boundary
    if bd is not None:
        feats.append({'type': 'Feature', 'properties': {'kind': bd.kind},
                      'geometry': {'type': 'LineString', 'coordinates': [[bd.x1, bd.y1], [bd.x2, bd.y2]]}})
    gj = {'type': 'FeatureCollection', 'features': feats}
    if crs:
        gj['crs'] = {'type': 'name', 'properties': {'name': crs}}
    with open(path, 'w') as f:
        json.dump(gj, f)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='wellfield', description=__doc__.split('\n')[0])
    ap.add_argument('config', help='TOML file describing the site')
    ap.add_argument('--theme', choices=sorted(THEMES), help='look of the figures (default: figures.theme in the config, else day)')
    a = ap.parse_args(argv)
    run(a.config, a.theme)


if __name__ == '__main__':
    main()
