"""Gaia astrometric orbit catalog v2.4. Evaluate the appendix template and its selection test."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..gaiamock import _orbit_derivatives
from .long_period import _kepler

MIN_TRANSITS = 20
Z_MIN = 4.0


@lru_cache(maxsize=1)
def _table():
    table = np.genfromtxt(Path(__file__).parent / 'data' / 'field-template.csv',
                          delimiter=',', names=True, dtype=None, encoding='utf8')
    knots = {}
    for term, count in [('offset', 217), ('slope', 55)]:
        for field in (0, 1):
            rows = table[(table['term'] == term) & (table['fov'] == field)]
            t = rows['time_yr_from_2017_5']
            if len(rows) != count or not np.all(np.diff(t) > 0):
                raise ValueError('Unexpected coefficient table')
            knots[term, field] = t, rows['linear0'], rows['linear1']
    return knots


def field_template(t, transit_id, bp_rp):
    """Return the unit-amplitude T in mas for one source at times in years from J2017.5.

    Use the original integer transit IDs. The low bits encode the field of view,
    CCD row and across-scan coordinate. Missing BP-RP uses the pivot color 1.9.
    """
    t = np.asarray(t, float)
    tid = np.asarray(transit_id)
    if t.ndim != 1 or tid.shape != t.shape or tid.dtype.kind not in 'iu':
        raise ValueError('Supply aligned 1D arrays and integer transit IDs')
    if not np.all(np.isfinite(t)) or np.any((t < -2.75) | (t > 2.60)):
        raise ValueError('Expected DR4 times in years from J2017.5')
    field = (tid >> 15) & 1
    row = ((tid >> 12) & 7).astype(float)
    if np.any(row == 0):
        raise ValueError('Invalid astrometric field row')
    u = (4. - row + ((tid & 4095).astype(float) - 1000.) / 2000.) / 3.5
    color = 1.9 if bp_rp is None or not np.isfinite(bp_rp) else float(bp_rp)
    x = (np.clip(color, -0.7, 4.5) - 1.9) / 2.6
    T = np.empty_like(t)
    knots = _table()
    for f in (0, 1):
        mask = field == f
        tb, b0, b1 = knots['offset', f]
        td, d0, d1 = knots['slope', f]
        T[mask] = (np.interp(t[mask], tb, b0 + x*b1)
                   + u[mask]*np.interp(t[mask], td, d0 + x*d1))
    return T


def template_score(t, psi, pf, y, sigma, template):
    """Return the signed within-group score Z for one source after upstream epoch selection.

    Provide sorted times relative to J2017.5 in years, scan angles psi in radians,
    AL parallax factors pf, perspective-corrected AL observations y in mas, and
    sigma = k * formal AL error in mas. Below 20 transits leave Z unevaluated.
    If selected, fit the full T as one extra column in each astrometric model.
    """
    t, psi, pf, y, sigma = (np.asarray(a, float) for a in (t, psi, pf, y, sigma))
    T = np.asarray(template, float)
    if (t.ndim != 1 or any(a.shape != t.shape or not np.isfinite(a).all() for a in (t, psi, pf, y, sigma, T))
            or np.any(sigma <= 0) or np.any(np.diff(t) < 0)):
        raise ValueError('Expected sorted, finite, aligned epochs with positive errors')
    if len(t) < MIN_TRANSITS:
        return np.nan
    w = 1. / sigma
    starts = np.r_[True, np.diff(t)*365.25 > 0.3]
    if starts.all():
        return 0.
    idx = np.flatnonzero(starts)
    means = np.add.reduceat(T*w*w, idx) / np.add.reduceat(w*w, idx)
    v = w * (T - means[starts.cumsum() - 1])
    s, c = np.sin(psi), np.cos(psi)
    A = np.column_stack([s, c, pf, t*s, t*c]) * w[:, None]
    v -= A @ np.linalg.lstsq(A, v, rcond=None)[0]
    norm = np.linalg.norm(v)
    return float((v*w/norm) @ y) if norm > 1e-10 else 0.


def _configure(c_funcs):
    fp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    ip = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS')
    c_funcs.astfit_prescreen.argtypes = [fp]*5 + [ctypes.c_int, ip]
    c_funcs.astfit_prescreen.restype = None
    c_funcs.run_astfit_v2_template.argtypes = [fp]*6 + [ctypes.c_double]*2 + [fp, ctypes.c_int]
    c_funcs.run_astfit_v2_template.restype = None


def _search(c_funcs, t, psi, pf, y, sigma, template, pmin, pmax):
    """Best and runner-up (period, phase, eccentricity, chi2), profiling alpha at each trial."""
    arrays = [np.ascontiguousarray(x, dtype=float) for x in (t, psi, pf, y, sigma, template)]
    if any(x.shape != (len(t),) for x in arrays) or len(t) < 14:
        raise ValueError('Expected aligned arrays with at least 14 transits')
    out = np.full(8, np.nan)
    c_funcs.run_astfit_v2_template(*arrays, pmin, pmax, out, len(t))
    if not np.isfinite(out[:4]).all() or out[0] <= 0:
        raise ArithmeticError('Template period search failed')
    return out


def _covariance(t, psi, sigma, sol, E, design, q, chi2):
    """Joint Gauss-Newton covariance in THETA_NAMES order with alpha last."""
    P, _, ecc = sol[:3]
    A, B, F, G = q[-4:]
    se, ce = np.sin(E), np.cos(E)
    c, s = np.cos(psi), np.sin(psi)
    dP, de, dphi = _orbit_derivatives(t, s, c, se, ce, P, ecc, A, B, F, G)
    # Columns are the five astrometric parameters, alpha, A B F G, P, phase, e.
    J = np.column_stack([design, dP, dphi, de]) / sigma[:, None]
    n, p = J.shape
    # Match the catalog's CCD-equivalent scaling for binned measurements.
    dof = 8*n - p
    inflation = (7*n + chi2) / dof / (1 - 2/(9*dof))**3
    scale = np.linalg.norm(J, axis=0)
    if np.any(scale == 0):
        raise np.linalg.LinAlgError('Singular orbit')
    mat = J / scale
    cov = np.linalg.inv(mat.T @ mat) / np.outer(scale, scale) * inflation
    np.linalg.cholesky(cov)
    order = [0, 1, 2, 3, 4, 10, 12, 11, 6, 7, 8, 9, 5]
    return cov[np.ix_(order, order)]


def _fit_joint(c_funcs, t, psi, pf, y, sigma, template, pmin):
    """13-parameter v2.4 fit. Keep the original model choice throughout clipping."""
    arrays = [np.ascontiguousarray(x, dtype=float) for x in (t, psi, pf, y, sigma, template)]
    if any(x.shape != (len(t),) or not np.isfinite(x).all() for x in arrays) or len(t) < MIN_TRANSITS:
        raise ValueError('Expected aligned finite data with at least 20 transits')
    mask = np.empty(len(t), np.int32)
    c_funcs.astfit_prescreen(*arrays[:5], len(t), mask)
    keep = mask.astype(bool)
    s, c = np.sin(psi), np.cos(psi)
    base = np.column_stack([s, c, pf, t*s, t*c, template])
    b = y / sigma
    # Four clipping updates, a final fit and, if too many points were
    # rejected, one last fit on all transits.
    fallback = False
    for step in range(6):
        sol = _search(c_funcs, *(a[keep] for a in arrays), pmin, 1.e4)
        P, phi, ecc = sol[:3]
        E = _kepler(2*np.pi*365.25*t/P - phi, ecc)
        X, Y = np.cos(E) - ecc, np.sqrt(1 - ecc**2)*np.sin(E)
        design = np.column_stack([base, X*c, X*s, Y*c, Y*s])
        W = design / sigma[:, None]
        q, _, rank, _ = np.linalg.lstsq(W[keep], b[keep], rcond=None)
        if rank != W.shape[1]:
            raise np.linalg.LinAlgError('Rank-deficient template fit')
        residual = b - W @ q
        r = residual[keep]
        chi2 = r @ r
        if not np.isclose(chi2, sol[3], rtol=1.e-6, atol=2.e-5):
            raise ArithmeticError('Inconsistent profiled chi2')
        if not fallback and step < 4:
            trial = np.abs(residual) < 4 * max(1., 1.4826*np.median(np.abs(r)))
            if trial.sum() < MIN_TRANSITS:
                trial[:] = True
            if not np.array_equal(keep, trial):
                keep = trial
                continue
        if not fallback and (~keep).sum() > 3:
            keep[:] = True
            fallback = True
            continue
        break
    cov = _covariance(t[keep], psi[keep], sigma[keep], sol, E[keep], design[keep], q, chi2)
    theta = np.r_[q[:5], P, ecc, phi, q[-4:]]
    return theta, q[5], cov, keep, sol, r
