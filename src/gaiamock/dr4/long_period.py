"""Posterior sampling of long-period orbits (P > 1000 d) and the long-period flag.

For P comparable to or longer than the baseline the chi2 surface is not parabolic, and the Hessian can give a small sigma_a0 for an
orbit whose period and semimajor axis are only bounded from below. sample_orbit() draws from the posterior of (P, e, phi), starting
from the best fit, and returns percentiles of P, a0 and f_m. The flag (long_period_flag) is set when

    a0 / sigma (sampled) = median(a0) / [half of the 16-84 percentile range of a0]  <  A0E_MIN = 3 .

Target: prior uniform in f = 1/P over [1/Pmax, 1/Pmin], uniform in e (0-1) and in phi; likelihood exp(-chi2/2) profiled over the nine
linear parameters and the template amplitude when selected. Pmin = min(1000, 0.7 P_fit), Pmax = max(10000, 2.5 P_fit) d.
Proposals (importance sampling; all draws are weighted by prior x likelihood / mixture of every proposal used):
  1. N_LOC draws from a Student-t (nu = 4) at the best fit with 1.5 x the Hessian widths, and N_BR draws from the prior at f < f_fit + 4 sigma_f;
  2. two rounds of N_AD draws from NCEN Student-t kernels centered on draws resampled by weight, each with the local weighted covariance;
     further rounds of 1000 draws while the effective sample size is below ESS_MIN.
Then K draws are resampled by weight, and for each the linear parameters are drawn NLIN times from their Gaussian at fixed (P, e, phi).
phi is gaiamock's phi_p: mean anomaly M = 2 pi t / P - phi.
"""
import ctypes
from math import lgamma, log, pi
import numpy as np

A0E_MIN = 3.0                       # flag threshold on the sampled a0/sigma
P_MIN_SAMPLE = 1000.0               # only solutions with P above this are sampled
P_RANGE = (1000.0, 1e4)
N_LOC, N_BR, N_AD, NCEN = 500, 500, (500, 500), 30
ESS_MIN, MAX_EXTRA = 300, 6
K, NLIN = 800, 3
NU = 4.0
_CT = lgamma((NU + 3) / 2) - lgamma(NU / 2) - 1.5 * log(NU * pi)
NAMES = ['lp_a0_over_error', 'lp_a0_16', 'lp_a0_50', 'lp_a0_84', 'lp_P_025', 'lp_P_16', 'lp_P_50', 'lp_P_84', 'lp_P_975',
         'lp_fm_16', 'lp_fm_50', 'lp_fm_84', 'lp_prob_P_gt_1p3']
COLUMNS = ['lp_ess', 'lp_n_draws', 'lp_dchi2_best'] + NAMES


def long_period_flag(P, a0_over_error_sampled):
    """True where the orbit has P > 1000 d and a sampled a0/sigma below 3 (or no valid sampling result)."""
    P, s = np.asarray(P, float), np.asarray(a0_over_error_sampled, float)
    return (P > P_MIN_SAMPLE) & ~(s >= A0E_MIN)


def _wrap(x):
    return (x + pi) % (2 * pi) - pi


def _kepler(M, e):
    M = _wrap(M)
    E = M + .85 * e * np.sign(M)
    for _ in range(10):
        s, c = np.sin(E), np.cos(E)
        f = E - e * s - M
        d = 1 - e * c
        dE = -f / (d - .5 * f * e * s / d)
        E = E + dE
        if np.abs(dE).max() < 1e-9:
            break
    return E


def _kepler_bracketed(M, e):
    """slower, safe solver for the Hessian"""
    M = _wrap(M)
    E = M + .85 * e * np.sign(M)
    lo, hi = np.where(M >= 0, 0., -pi), np.where(M >= 0, pi, 0.)
    for _ in range(12):
        f = E - e * np.sin(E) - M
        lo, hi = np.where(f < 0, E, lo), np.where(f >= 0, E, hi)
        En = E - f / (1 - e * np.cos(E))
        E = np.where((En <= lo) | (En >= hi), .5 * (lo + hi), En)
    for _ in range(3):
        s, c = np.sin(E), np.cos(E)
        E = E - (E - e * s - M) / (1 - e * c)
    return E


def _design(t, psi, pf, P, phi, ec, template=None):
    """Linear model with columns ra, pmra, dec, pmdec, plx, [alpha], B, G, A, F"""
    E = _kepler_bracketed(2 * pi * t[None] * 365.25 / P - phi, np.array([[ec]]))
    X, Y = np.cos(E) - ec, np.sqrt(1 - ec**2) * np.sin(E)
    s, c, o = np.sin(psi), np.cos(psi), np.ones((1, len(t)))
    base = [o * s, o * (t * s), o * c, o * (t * c), o * pf]
    if template is not None:
        base.append(o * template)
    return np.stack(base + [X * s, Y * s, X * c, Y * c], axis=2)[0]


def nonlinear_covariance(t, psi, pf, y, e, P, phi, ec, template=None):
    """covariance of (f, e, phi) at the best fit, marginalized over the linear parameters (Gauss-Newton)"""
    f = 1 / P
    D = _design(t, psi, pf, P, phi, ec, template) / e[:, None]
    sc = np.sqrt((D**2).sum(0))
    Q, R = np.linalg.qr(D / sc)
    mu = np.linalg.solve(R, Q.T @ (y / e)) / sc
    h = np.array([f * 1e-4, 1e-4, 1e-4])
    x0 = np.array([f, ec, phi])
    J = []
    for j in range(3):
        m = []
        for sgn in (1, -1):
            x = x0.copy()
            x[j] += sgn * h[j]
            m.append(_design(t, psi, pf, 1 / x[0], x[2], x[1], template) @ mu / e)
        J.append((m[0] - m[1]) / (2 * h[j]))
    J = np.array(J).T
    J = J - Q @ (Q.T @ J)
    s = np.sqrt((J**2).sum(0))
    return np.linalg.inv((J / s).T @ (J / s)) / np.outer(s, s)


def _lnlike(a, P, phi, ec, c_funcs):
    if len(a) == 6:
        # Project out the six fixed columns once per batch, then fit the four
        # Thiele-Innes coefficients at every sampled P, phi and eccentricity.
        t, psi, pf, y, e, template = a
        s, c = np.sin(psi)/e, np.cos(psi)/e
        Q, _ = np.linalg.qr(np.c_[s, t*s, c, t*c, pf/e, template/e])
        r = y/e - Q @ (Q.T @ (y/e))
        E = _kepler(2*pi*t[None]*365.25/P[:, None] - phi[:, None], ec[:, None])
        X, Y = np.cos(E) - ec[:, None], np.sqrt(1 - ec**2)[:, None]*np.sin(E)
        B = np.stack([X*s, Y*s, X*c, Y*c], axis=2)
        B -= Q @ (Q.T @ B)
        BT = B.transpose(0, 2, 1)
        h = np.linalg.solve(BT @ B, (BT @ r)[..., None])
        resid = r - (B @ h)[..., 0]
        return -.5 * np.sum(resid**2, axis=1)
    o = np.empty(len(P))
    v = lambda x: ctypes.c_void_p(x.ctypes.data)
    c_funcs.get_likelihoods_astrometry(ctypes.c_int(len(a[0])), ctypes.c_int(len(P)), *[v(x) for x in a], *[v(x) for x in (P, phi, ec)], v(o))
    return o


def _lnl(a, Z, fl, fu, c_funcs):
    g = (Z[:, 0] > fl) & (Z[:, 0] < fu) & (Z[:, 1] >= 0) & (Z[:, 1] < 1)
    o = np.full(len(Z), -np.inf)
    if g.any():
        o[g] = _lnlike(a, *[np.ascontiguousarray(v) for v in (1 / Z[g, 0], Z[g, 2] % (2 * pi), Z[g, 1])], c_funcs)
    return o


def _tri_inv(L):
    """inverse of a batch of lower-triangular matrices (m, n, n)"""
    n = L.shape[-1]
    o = np.zeros_like(L)
    for j in range(n):
        o[:, j, j] = 1 / L[:, j, j]
        for i in range(j + 1, n):
            o[:, i, j] = -np.einsum('mk,mk->m', L[:, i, j:i], o[:, j:i, j]) / L[:, i, i]
    return o


def _prep(L):
    Li = _tri_inv(L)
    return Li, np.log(np.abs(Li[:, 0, 0] * Li[:, 1, 1] * Li[:, 2, 2]))


def _tkde(Z, cen, Li, ld):
    """mean wrapped Student-t density over the kernels (periodic in phase)"""
    d = Z[:, None] - cen[None]
    z0 = d[..., 0] * Li[:, 0, 0]
    z1 = d[..., 0] * Li[:, 1, 0] + d[..., 1] * Li[:, 1, 1]
    z2_base = d[..., 0] * Li[:, 2, 0] + d[..., 1] * Li[:, 2, 1]
    l22 = Li[:, 2, 2]
    # Center the periodic sum on the conditional mode of phase given (f, e).
    u0 = _wrap(d[..., 2] + z2_base / l22)
    b0 = 1 + (z0 * z0 + z1 * z1) / NU
    step = 2 * pi * l22
    z2 = u0 * l22
    b = b0 + z2 * z2 / NU
    total = 1.0 / (b * b * b * np.sqrt(b))                                  # (nu + 3)/2 = 3.5
    if total.size:
        # Sum +/-2*pi*m images (up to m=32) until every pair converges,
        # accounting for sqrt(b0) phase broadening in the (f, e) tails.
        for m in range(1, 33):
            zm = z2 + m * step
            bm = b0 + zm * zm / NU
            term = 1.0 / (bm * bm * bm * np.sqrt(bm))
            zm = z2 - m * step
            bm = b0 + zm * zm / NU
            term += 1.0 / (bm * bm * bm * np.sqrt(bm))
            total += term
            if np.max(term / total) < 1e-6:
                break
    return (np.exp(_CT + ld) * total).mean(1)


def _weights(ln, q, x20):
    return np.exp(ln - max(-.5 * x20, ln.max())) / np.maximum(q, 1e-300)


def _ess(w):
    return w.sum()**2 / max((w**2).sum(), 1e-300)


def draw(a, P0, phi0, e0, x20, rng, c_funcs):
    """returns the draws (f, e, phi), their weights, the effective sample size, and chi2(best fit) - chi2(best draw) if positive"""
    lo, hi = min(P_RANGE[0], .7 * P0), max(P_RANGE[1], 2.5 * P0)
    V, f0, fl, fu = 1 / lo - 1 / hi, 1 / P0, 1 / hi, 1 / lo
    D, c0, n_loc, n_br = np.array([V, 1., 1.]), np.array([[f0, e0, phi0]]), N_LOC, N_BR
    try:
        cov = nonlinear_covariance(*a[:5], P0, phi0, e0, *a[5:])
        sg = np.sqrt(np.diag(cov))
        k = np.minimum(1, np.array([V / 3, .3, 1.5]) / (1.5 * sg))
        L = np.linalg.cholesky(cov * 2.25 * np.outer(k, k))[None]
        ok = bool(np.isfinite(L).all())
    except np.linalg.LinAlgError:
        ok = False
    if not ok:
        n_br, n_loc = n_br + n_loc, 0
    fh = min(fu, f0 + 4 * sg[0]) if ok else fu
    Z = np.c_[rng.uniform(fl, fh, n_br), rng.uniform(0, 1, n_br), rng.uniform(0, 2 * pi, n_br)]
    comps = []
    if ok:
        Z = np.vstack([Z, c0 + rng.standard_normal((n_loc, 3)) @ L[0].T * np.sqrt(NU / rng.chisquare(NU, n_loc))[:, None]])
        comps.append((c0, *_prep(L), n_loc))
    dens = lambda Y: n_br * (Y[:, 0] < fh) / ((fh - fl) * 2 * pi) + sum(n * _tkde(Y, c, li, ld) for c, li, ld, n in comps)
    q, ln, rounds, j = dens(Z), _lnl(a, Z, fl, fu, c_funcs), list(N_AD), 0
    J0, iu, ju = np.diag([1e-10, 1e-10, 1e-9]), *np.triu_indices(3)
    while j < len(rounds) + MAX_EXTRA:
        if j >= len(rounds) and _ess(_weights(ln, q, x20)) >= ESS_MIN:
            break
        n = rounds[j] if j < len(rounds) else 1000
        j += 1
        w = _weights(ln, q, x20)
        w /= w.sum()
        sub = np.where(w > w.max() * 1e-5)[0]
        Y, wy = Z[sub], w[sub] / w[sub].sum()
        pc = np.angle((wy * np.exp(1j * Y[:, 2])).sum())
        Yc = np.c_[Y[:, 0] / V, Y[:, 1], _wrap(Y[:, 2] - pc)]
        k = np.searchsorted(np.cumsum(wy) / wy.sum(), (rng.random() + np.arange(NCEN)) / NCEN).clip(0, len(sub) - 1)
        m = wy @ Yc
        G = (Yc - m).T @ ((Yc - m) * wy[:, None]) + J0
        U = Yc @ np.linalg.inv(np.linalg.cholesky(G)).T
        lw = wy[None] * np.exp(-((U[None] - U[k][:, None])**2).sum(-1))
        lw /= lw.sum(1)[:, None]
        mm = lw @ Yc
        C2 = lw @ (Yc[:, iu] * Yc[:, ju]) - mm[:, iu] * mm[:, ju]
        C = np.empty((NCEN, 3, 3))
        C[:, iu, ju] = C2
        C[:, ju, iu] = C2
        C = (1.6 * C + .02 * G + J0) * D[None, :, None] * D[None, None, :]
        Lc = np.linalg.cholesky(C)
        Li, ld = _prep(Lc)
        cen, pick = Y[k], rng.integers(0, NCEN, n)
        Zn = cen[pick] + np.einsum('nij,nj->ni', Lc[pick], rng.standard_normal((n, 3)) * np.sqrt(NU / rng.chisquare(NU, n))[:, None])
        q = q + n * _tkde(Z, cen, Li, ld)
        comps.append((cen, Li, ld, n))
        q, Z, ln = np.concatenate([q, dens(Zn)]), np.vstack([Z, Zn]), np.concatenate([ln, _lnl(a, Zn, fl, fu, c_funcs)])
    w = _weights(ln, q, x20)
    return Z, w, _ess(w), max(0., ln.max() + .5 * x20)


def _wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return np.interp(q, (c - .5 * w[o]) / c[-1], x[o])


def summarize(a, Z, w, P0, rng, bias=0., K=K, nlin=NLIN):
    """percentiles from K equal-weight draws; bias = parallax zero point subtracted before computing f_m [mas]"""
    t, psi, pf, y, e = a[:5]
    cw = np.cumsum(w)
    ix, c = np.unique(np.searchsorted(cw / cw[-1], (rng.random() + np.arange(K)) / K).clip(0, len(w) - 1), return_counts=True)
    P, ec = 1 / Z[ix, 0], Z[ix, 1]
    E = _kepler(2 * pi * t[None] * 365.25 / P[:, None] - Z[ix, 2][:, None], ec[:, None])
    X, Yy, s, co, yy = np.cos(E) - ec[:, None], np.sqrt(1 - ec**2)[:, None] * np.sin(E), np.sin(psi) / e, np.cos(psi) / e, y / e
    base = np.c_[s, t * s, co, t * co, pf / e]
    if len(a) == 6:
        base = np.column_stack([base, a[5] / e])
    Q, R = np.linalg.qr(base)
    D4 = np.stack([X * s, Yy * s, X * co, Yy * co], axis=2)
    QD, Qy = np.matmul(Q.T[None], D4), Q.T @ yy
    M = np.matmul(D4.transpose(0, 2, 1), D4) - np.matmul(QD.transpose(0, 2, 1), QD)
    d = np.einsum('mni,n->mi', D4, yy) - np.einsum('mki,k->mi', QD, Qy)
    sc = np.sqrt(np.maximum(np.diagonal(M, axis1=1, axis2=2), 1e-300))
    M = M / sc[:, :, None] / sc[:, None, :] + 1e-12 * np.eye(4)
    Li = _tri_inv(np.linalg.cholesky(M))
    z = np.einsum('mij,mj->mi', Li, d / sc)
    th = np.einsum('mji,mjk->mik', Li, z[:, :, None] + rng.standard_normal((len(ix), 4, nlin))) / sc[:, :, None]
    B, G, A, F = th[:, 0], th[:, 1], th[:, 2], th[:, 3]
    u, v = .5 * (A * A + B * B + F * F + G * G), A * G - B * F
    a0 = np.sqrt(u + np.sqrt(np.maximum(u * u - v * v, 0)))
    Ri = np.linalg.inv(R)
    plx = (Ri @ Qy)[4] - np.einsum('k,mki,mil->ml', Ri[4], QD, th) + np.sqrt((Ri[4]**2).sum()) * rng.standard_normal((len(ix), nlin)) - bias
    W, Pl = np.repeat(c[:, None], nlin, 1).astype(float).ravel(), np.repeat(P[:, None], nlin, 1)
    pos = plx > 0
    fm = np.where(pos, (a0 / np.where(pos, plx, 1))**3 / (Pl / 365.25)**2, 1e30)
    qa, qp, qf = _wquantile(a0.ravel(), W, [.16, .5, .84]), _wquantile(P, c.astype(float), [.025, .16, .5, .84, .975]), _wquantile(fm.ravel(), W, [.16, .5, .84])
    return [qa[1] / (.5 * (qa[2] - qa[0])), *qa, *qp, *qf, c[P > 1.3 * P0].sum() / K]


def sample_orbit(t, psi, pf, y, e, P, phi, ecc, chi2, c_funcs, source_id=0, bias=0., template=None):
    """t [yr], psi [rad], parallax factor, AL position and scaled error [mas]; (P, phi, ecc, chi2) of the best fit. The generator is
    seeded with the source_id, so results are reproducible. Returns a dict with the keys COLUMNS."""
    a = [np.ascontiguousarray(v, float) for v in (t, psi, pf, y, e)]
    if template is not None:
        a.append(np.ascontiguousarray(template, float))
    rng = np.random.default_rng(int(source_id))
    Z, w, ess, db = draw(a, P, phi % (2 * pi), ecc, chi2, rng, c_funcs)
    return dict(zip(COLUMNS, [ess, len(Z), db] + summarize(a, Z, w, P, rng, bias)))
