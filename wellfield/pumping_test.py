"""Pumping-test interpretation for confined and leaky confined aquifers.

Theis (1935) type-curve fit by least squares and the Cooper-Jacob (1946)
straight-line method; the Hantush-Jacob (1955) solution for an aquifer that
receives water through an aquitard (leaky aquifer); a choice between the two
by the corrected Akaike information criterion; and the analysis of the
recovery after the pump stops (Theis recovery line and a superposition fit).
Units: metres and days.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import exp1

TIME_UNITS = {'seconds': 1 / 86400, 'minutes': 1 / 1440, 'hours': 1 / 24, 'days': 1.0}

# Gauss-Legendre nodes for the Hantush well function: 96 panels x 8 points on [0, 1]
_GX, _GW = np.polynomial.legendre.leggauss(8)
_PANELS = 96
_X = ((np.arange(_PANELS)[:, None] + (_GX[None, :] + 1) / 2) / _PANELS).ravel()
_W = np.tile(_GW / (2 * _PANELS), _PANELS)


def theis_drawdown(t, r, T, S, Q):
    """Theis drawdown (m) at distance r (m) and time t (days).

    T transmissivity (m2/day), S storativity (-), Q pumping rate (m3/day).
    Returns 0 for t <= 0.
    """
    t = np.asarray(t, float)
    s = np.zeros_like(t)
    m = t > 0
    s[m] = Q / (4 * np.pi * T) * exp1(r * r * S / (4 * T * t[m]))
    return s


def hantush_W(u, beta):
    """Hantush-Jacob leaky well function W(u, r/B).

    W(u, b) = integral from u to infinity of exp(-y - b^2 / (4 y)) / y dy,
    computed as the integral over s = ln(y / u) from 0 to ln(50 / u) with
    composite Gauss-Legendre quadrature. b = 0 gives the Theis function E1(u);
    u -> 0 gives 2 K0(b).
    """
    u, beta = np.broadcast_arrays(np.asarray(u, float), np.asarray(beta, float))
    out = np.zeros(u.shape)
    pos = u > 0
    theis = pos & (beta < 1e-10)
    out[theis] = exp1(u[theis])
    m = pos & ~theis & (u < 50)
    if m.any():
        uu, bb = u[m], beta[m]
        top = np.log(50 / uu)
        y = uu[:, None] * np.exp(top[:, None] * _X[None, :])
        out[m] = top * (np.exp(-y - bb[:, None] ** 2 / (4 * y)) @ _W)
    return out


def hantush_drawdown(t, r, T, S, Q, B):
    """Hantush-Jacob drawdown (m) in a leaky confined aquifer.

    B leakage factor (m) = sqrt(T b' / K'), with b' and K' the thickness and
    vertical conductivity of the aquitard. B = inf gives Theis.
    Returns 0 for t <= 0.
    """
    t = np.asarray(t, float)
    s = np.zeros_like(t)
    m = t > 0
    beta = 0.0 if not np.isfinite(B) else r / B
    s[m] = Q / (4 * np.pi * T) * hantush_W(r * r * S / (4 * T * t[m]), beta)
    return s


def fit_cooper_jacob(t, s, Q, r, T=None, S=None, u_max=0.05):
    """Cooper-Jacob straight line through the late data.

    Uses points with u = r^2 S / (4 T t) < u_max, where T and S are a first
    estimate (by default from a straight line through the later half of the data).
    Returns T, S, the slope per log cycle and the time window used.
    """
    t, s = np.asarray(t, float), np.asarray(s, float)
    if T is None or S is None:
        late = t >= np.median(t)
    else:
        late = r * r * S / (4 * T * t) < u_max
    if late.sum() < 3:
        raise ValueError('fewer than 3 points satisfy the Cooper-Jacob condition; the test is too short '
                         'or the observation well too far away')
    b1, b0 = np.polyfit(np.log10(t[late]), s[late], 1)
    if b1 <= 0:
        raise ValueError('drawdown does not increase with time in the late data')
    T_cj = 2.3 * Q / (4 * np.pi * b1)
    t0 = 10 ** (-b0 / b1)
    S_cj = 2.25 * T_cj * t0 / r ** 2
    return dict(T=T_cj, S=S_cj, slope_per_log_cycle=b1, t0=t0,
                n_points=int(late.sum()), t_from=float(t[late].min()))


def _ranges(fit, names):
    """95 % ranges of log10 parameters from the Jacobian at the optimum."""
    n, k = fit.fun.size, fit.x.size
    out = {}
    try:
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * np.sum(fit.fun ** 2) / max(n - k, 1)
        sd = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sd = np.full(k, np.nan)
    for i, nm in enumerate(names):
        lo, hi = np.clip([fit.x[i] - 1.96 * sd[i], fit.x[i] + 1.96 * sd[i]], -300, 300)
        out[nm + '_95'] = [float(10 ** lo), float(10 ** hi)]
    return out


def _aicc(resid, k):
    """Corrected Akaike information criterion for least squares; the residual sum
    has a floor of 0.1 mm per point, the resolution of a pressure logger."""
    n = resid.size
    rss = max(float(np.sum(resid ** 2)), n * 1e-8)
    return n * np.log(rss / n) + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)


def _clean(t, s):
    t, s = np.asarray(t, float), np.asarray(s, float)
    keep = (t > 0) & np.isfinite(s)
    return t[keep], s[keep]


def fit_theis(t, s, Q, r):
    """Least-squares Theis fit on log10 T and log10 S.

    Returns T, S, their approximate 95 % ranges, the RMSE (m), the AICc, and
    the Cooper-Jacob check computed with the Theis estimates.
    """
    t, s = _clean(t, s)
    first = fit_cooper_jacob(t, s, Q, r)
    x0 = [np.log10(first['T']), np.log10(max(first['S'], 1e-7))]

    def resid(p):
        return theis_drawdown(t, r, 10 ** p[0], 10 ** p[1], Q) - s

    fit = least_squares(resid, x0=x0)
    T, S = 10 ** fit.x[0], 10 ** fit.x[1]
    rmse = float(np.sqrt(np.sum(fit.fun ** 2) / t.size))
    rng = _ranges(fit, ['T', 'S'])
    try:
        cj = fit_cooper_jacob(t, s, Q, r, T=T, S=S)
    except ValueError:
        cj = None
    return dict(model='theis', T=T, S=S, T_95=rng['T_95'], S_95=rng['S_95'], rmse=rmse, n_points=int(t.size),
                aicc=float(_aicc(fit.fun, 2)), cooper_jacob=cj)


def fit_hantush(t, s, Q, r, beta_bounds=(1e-3, 4.0)):
    """Least-squares Hantush-Jacob fit on log10 T, log10 S and log10 (r/B).

    Several starting values of r/B are tried and the best fit is kept.
    Returns T, S, the leakage factor B (m), r/B, the leakance K'/b' = T / B^2
    (1/day), approximate 95 % ranges, the RMSE (m) and the AICc.
    """
    t, s = _clean(t, s)
    th = fit_theis(t, s, Q, r)
    lo = [-3.0, -9.0, np.log10(beta_bounds[0])]
    hi = [7.0, 0.0, np.log10(beta_bounds[1])]

    def resid(p):
        return Q / (4 * np.pi * 10 ** p[0]) * hantush_W(r * r * 10 ** p[1] / (4 * 10 ** p[0] * t), 10 ** p[2]) - s

    best = None
    for b0 in (0.01, 0.05, 0.2, 0.6, 1.5):
        x0 = np.clip([np.log10(th['T']), np.log10(th['S']), np.log10(b0)], np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        fit = least_squares(resid, x0=x0, bounds=(lo, hi))
        if best is None or fit.cost < best.cost:
            best = fit
    T, S, beta = 10 ** best.x
    rng = _ranges(best, ['T', 'S', 'r_over_B'])
    B = r / beta
    return dict(model='hantush', T=T, S=S, B=B, r_over_B=beta, leakance=T / B ** 2,
                T_95=rng['T_95'], S_95=rng['S_95'], B_95=sorted([r / x for x in rng['r_over_B_95']]),
                at_bound=bool(np.isclose(best.x[2], lo[2], atol=1e-3) or np.isclose(best.x[2], hi[2], atol=1e-3)),
                rmse=float(np.sqrt(np.sum(best.fun ** 2) / t.size)), n_points=int(t.size),
                aicc=float(_aicc(best.fun, 3)))


def fit_pumping_test(t, s, Q, r, model='auto'):
    """Fit Theis, Hantush-Jacob, or both and keep the better one.

    model 'auto' fits both and chooses Hantush-Jacob only when its AICc is
    lower by more than 2 (clear support for the extra leakage parameter) and
    r/B is not stuck at a bound. Returns the chosen fit with the other one
    and the reason under 'choice'.
    """
    model = model.lower()
    if model not in ('auto', 'theis', 'hantush'):
        raise ValueError("model must be 'auto', 'theis' or 'hantush'")
    th = fit_theis(t, s, Q, r)
    if model == 'theis':
        return dict(th, choice='Theis (asked for)')
    ha = fit_hantush(t, s, Q, r)
    if model == 'hantush':
        return dict(ha, theis=th, choice='Hantush–Jacob (asked for)')
    d = th['aicc'] - ha['aicc']
    if d > 2 and not ha['at_bound']:
        return dict(ha, theis=th, choice=f'Hantush–Jacob (leaky aquifer): fits clearly better than Theis (AICc {d:.1f} lower)')
    why = 'r/B ends at a bound of its range' if ha['at_bound'] and d > 2 else f'AICc difference {d:.1f}, not above 2'
    return dict(th, hantush=ha, choice=f'Theis: no clear sign of leakage ({why})')


def model_drawdown(fit, t, r, Q):
    """Drawdown from a fit returned by fit_theis, fit_hantush or fit_pumping_test."""
    if fit.get('model') == 'hantush':
        return hantush_drawdown(t, r, fit['T'], fit['S'], Q, fit['B'])
    return theis_drawdown(t, r, fit['T'], fit['S'], Q)


def fit_recovery(t_since_stop, s_resid, Q, t_pump, r, B=None, u_max=0.05):
    """Recovery test: residual drawdown after the pump stops.

    t_since_stop t' (days), s_resid residual drawdown s' (m), t_pump length of
    pumping (days), r distance (m). B: leakage factor from the pumping test,
    if the aquifer is leaky (the straight line then is only a rough check).

    Theis recovery line: s' = (2.3 Q / 4 pi T) log10(t / t'), t = t_pump + t',
    fitted to the late recovery (u' = r^2 S / (4 T t') < u_max); it should
    pass close to the origin. Superposition fit: s'(t') = s(t_pump + t') - s(t')
    by least squares on log10 T and log10 S.
    """
    tp, sp = _clean(t_since_stop, s_resid)
    if tp.size < 4:
        raise ValueError('need at least 4 recovery readings')
    ratio = np.log10((t_pump + tp) / tp)
    B = np.inf if B is None else float(B)

    def line(sel):
        m, c = np.polyfit(ratio[sel], sp[sel], 1)
        if m <= 0:
            raise ValueError('residual drawdown does not fall as the ratio t/t\' falls')
        return m, c

    m, c = line(tp >= np.median(tp))
    T_line = 2.3 * Q / (4 * np.pi * m)

    def resid(p):
        T, S = 10 ** p[0], 10 ** p[1]
        return (hantush_drawdown(t_pump + tp, r, T, S, Q, B) - hantush_drawdown(tp, r, T, S, Q, B)) - sp

    best = None
    lo, hi = [-3, -9], [7, 0]
    for s0 in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        fit = least_squares(resid, x0=[np.log10(T_line), np.log10(s0)], bounds=(lo, hi))
        if best is None or fit.cost < best.cost:
            best = fit
    T, S = 10 ** best.x
    late = r * r * S / (4 * T * tp) < u_max
    if late.sum() >= 3:
        m, c = line(late)
        T_line = 2.3 * Q / (4 * np.pi * m)
    rng = _ranges(best, ['T', 'S'])
    return dict(T=float(T), S=float(S), T_95=rng['T_95'], S_95=rng['S_95'],
                rmse=float(np.sqrt(np.sum(best.fun ** 2) / tp.size)), n_points=int(tp.size),
                leaky=bool(np.isfinite(B)),
                S_at_bound=bool(np.isclose(best.x[1], lo[1], atol=1e-3) or np.isclose(best.x[1], hi[1], atol=1e-3)),
                line=dict(T=float(T_line), slope_per_log_cycle=float(m), intercept=float(c),
                          n_points=int(late.sum()) if late.sum() >= 3 else int((tp >= np.median(tp)).sum())))
