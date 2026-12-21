"""DR4 v2.4 regression tests with synthetic transits. No network or scanning-law files."""
import numpy as np
import pytest

import gaiamock.dr4 as dr4
from gaiamock.dr4 import catalog


def _epochs(period=241., alpha=-1.2, noise=0.8, color=2.9):
    rng = np.random.default_rng(409)
    visits = np.linspace(-2.64, 2.54, 48) + rng.uniform(-.03, .03, 48)
    t = np.repeat(visits, 2) + np.tile([0., .075 / 365.25], 48)
    psi = np.repeat(rng.uniform(-np.pi, np.pi, 48), 2)
    pf = .6 * np.sin(2*np.pi*t + .3) * np.cos(psi)
    tid = ((np.arange(len(t), dtype=np.int64) + 2**40) << 16) + np.tile([0, 1 << 15], 48)
    tid += (rng.integers(1, 8, size=len(t)) << 12) + rng.integers(1, 2000, size=len(t))
    T = dr4.field_template(t, tid, color)
    err = rng.uniform(.021, .034, size=len(t))
    A, B, F, G = dr4.thiele_innes(1.3, .7, 2., 1.1)
    y = dr4.model_al(t, psi, pf, 5., 3., -4., .1, -.2, period=period, ecc=.31, Tp=40., A=A, B=B, F=F, G=G)
    y += alpha*T + err*noise*rng.normal(size=len(t))
    return (t, psi, pf, y, err), tid, T


def _fit(arr, tid, color=2.9, **kwargs):
    return dr4.fit_catalog_solution(*arr, 12., color, 0., k=1., transit_id=tid, **kwargs)


def test_calibration_coordinates():
    # First knot, halfway to the second, other field, and an across-scan displacement.
    t = np.array([-2.75, -2.725, -2.7375, -2.7375])
    tid = 2**57 + np.array([4 << 12, 4 << 12, (1 << 15) + (4 << 12), 3 << 12]) + 1000
    b = -.039084192845285075
    ref = [b, .5*(b + .023133649279552006), -.03451768341683776, b + .010080472281227621/3.5]
    for color in (None, np.nan, 1.9):
        np.testing.assert_allclose(dr4.field_template(t, tid, color), ref, atol=1e-14)
    assert np.isclose(dr4.field_template(t, tid, 6.)[0], b - .05059675112443165)
    assert np.isclose(dr4.field_template(t, tid, -2.)[0], b + .05059675112443165)
    with pytest.raises(ValueError, match='integer'):
        dr4.field_template(t, tid.astype(float), 2.)


def test_joint_fit():
    arr, tid, T = _epochs()
    t, psi, pf, y, err = arr
    y[17] += 1.5
    r = _fit(arr, tid)
    assert r['template_used'] and r['template_z'] <= -4 and r['in_catalog']
    assert r['n_clipped'] == 1 and not r['keep'][17]
    assert r['chi2_6'] < r['chi2_5'] and r['triage_chi2_dof'] == pytest.approx(dr4.triage(*arr, T)[2])
    assert abs(r['template_alpha'] + 1.2) < 3*r['sigma_template_alpha']
    assert abs(r['period_days'] - 241.) < .2 and abs(r['a0_mas'] - 1.3) < .04
    assert r['parameters'].shape == (12,) and r['covariance'].shape == (12, 12)
    assert r['template_corr_vec'].shape == (12,) and np.all(abs(r['template_corr_vec']) < 1.)
    assert r['reduced_chi2_orbit'] == pytest.approx(r['chi2_orbit'] / (r['n_epochs'] - 13))
    assert r['gap'] == pytest.approx(r['ru_chi2_2'] - r['chi2_orbit'])
    # Independently profile the h=3 scan model, including a free template amplitude.
    m = r['keep']
    s, c = np.sin(psi), np.cos(psi)
    X = np.column_stack([s, c, pf, t*s, t*c, T, np.sin(3*psi), np.cos(3*psi)])
    A, b = X[m] / err[m, None], y[m] / err[m]
    residual = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
    delta = residual @ residual - r['chi2_orbit'] + (8-13)*np.log(m.sum())
    assert r['scan_angle_delta_bic_h3'] == pytest.approx(delta)


def test_long_period():
    arr, tid, _ = _epochs(period=1361., alpha=1.5, color=None)
    r = _fit(arr, tid, color=None)
    assert r['template_z'] > 4 and r['in_catalog'] and r['template_alpha'] > 1.
    assert abs(r['lp_P_50'] - 1361.) < 25 and r['P_long'] >= 1.5*r['period_days']
    assert r['lp_a0_over_error'] > 3 and not r['long_period_flag']


def test_single_star_and_inactive_template():
    arr, tid, T = _epochs()
    t, psi, pf, y, err = arr
    r = _fit((t, psi, pf, 5*pf + T, err), tid)
    assert r['template_used'] and r['chi2_5_dof'] > 1.3 and not r['triage_pass']
    assert np.isnan(dr4.template_score(*(x[:19] for x in arr), T[:19]))
    assert dr4.template_score(*(x[::2] for x in arr), T[::2]) == 0.
    assert dr4.template_score(*arr, np.zeros_like(T)) == 0.
    clean, tid, _ = _epochs(alpha=0.)
    a, b = _fit(clean, tid), _fit(clean, None)
    assert abs(a['template_z']) < 4 and not a['template_used'] and np.isnan(b['template_z'])
    np.testing.assert_array_equal(a['parameters'], b['parameters'])
    assert a['in_catalog'] and a['flag_bits'] == b['flag_bits'] == 0
    missing = dr4.fit_catalog_solution(*arr, np.nan, 2.9, 0., transit_id=tid)
    assert missing['status'] == 'missing_g' and not missing['in_catalog']


@pytest.mark.parametrize('alpha', [0., 1.2])
def test_high_chi2_extension(alpha):
    arr, tid, _ = _epochs(alpha=alpha, noise=1.25)
    r = _fit(arr, tid)
    assert 1.5 <= r['reduced_chi2_orbit'] < 2.
    assert r['in_catalog'] and r['flag_bits'] == 32
    arr, tid, _ = _epochs(alpha=alpha, noise=1.8)
    r = _fit(arr, tid)
    assert r['reduced_chi2_orbit'] > 2. and not r['in_catalog']


def test_omissions_repeat_selection(monkeypatch):
    arr, tid, T = _epochs(alpha=0.)
    # Put the source near threshold, so the choice depends on which visit is omitted.
    y = arr[3]
    z0 = dr4.template_score(*arr, T)
    z1 = dr4.template_score(*arr[:3], T, arr[4], T)
    y += (4. - z0) / z1 * T
    choices = []

    def refit(*args, template, chi2_max, sample_long_period, legacy_jacobian):
        assert legacy_jacobian is True
        assert not sample_long_period and chi2_max == 1.5
        choices.append(template is not None)
        return dict(status='orbital', rule_A=True, period_days=241.)

    monkeypatch.setattr(catalog, 'fit_and_cut', refit)
    assert dr4.jackknife(*arr, 1., 0., 241., candidate=T, legacy_jacobian=True) == (1., 48)
    assert len(choices) == 48 and any(choices) and not all(choices)


def test_fit_source_uses_ids(monkeypatch):
    from gaiamock.dr4 import epochs
    arr, tid, _ = _epochs()
    ep = dict(zip(('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err'), arr), transit_id=tid)
    gs = dict(phot_g_mean_mag=12., bp_rp=2.9, tentative_parallax_bias=0., ipd_frac_multi_peak=0)
    monkeypatch.setattr(epochs, 'query_gaia_source', lambda sid: gs)
    monkeypatch.setattr(epochs, 'download_epoch_astrometry', lambda sid: None)
    monkeypatch.setattr(epochs, 'reduce_epoch_astrometry', lambda table, gate4: ep)
    r, _, _ = dr4.fit_source(1, verbose=False)
    assert r['template_used'] and r['template_z'] < -4. and r['in_catalog']


def test_joint_covariance():
    # Independent numerical derivatives, including the fitted template column.
    arr, tid, T = _epochs()
    t, psi, pf, y, err = arr
    r = _fit(arr, tid)
    assert r['keep'].all()

    def model(x):
        ra, dec, plx, pmra, pmdec, P, ecc, phi, A, B, F, G, alpha = x
        Tp = phi*P/(2*np.pi)
        eta = dr4.model_al(t, psi, pf, plx, pmra, pmdec, ra, dec, P, ecc, Tp, A, B, F, G)
        return (eta + alpha*T) / err

    x = np.r_[r['parameters'], r['template_alpha']]
    h = 1.e-6 * np.maximum(1., np.abs(x))
    J = np.column_stack([(model(x + step) - model(x - step))/(2*hi) for step, hi in zip(np.diag(h), h)])
    dof = 8*len(t) - 13
    factor = (7*len(t) + r['chi2_orbit']) / dof / (1 - 2/(9*dof))**3
    cov = np.linalg.inv(J.T @ J) * factor
    std = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(r['covariance'], cov[:12, :12], atol=1.e-10, rtol=1.e-5)
    np.testing.assert_allclose(r['template_corr_vec'], cov[12, :12]/(std[12]*std[:12]), atol=1.e-7)
    assert r['sigma_template_alpha'] == pytest.approx(std[12])


@pytest.mark.parametrize('alpha, noise, bits', [(0., .8, 0), (1.2, .8, 0), (0., 1.25, 32), (1.2, 1.25, 32)])
def test_openorbit_refits(alpha, noise, bits, monkeypatch):
    arr, tid, T = _epochs(alpha=alpha, noise=noise)
    k, origin = dr4.k_for_fit(12., 2.9)
    stored = float(np.float32(k))
    assert stored != k
    formal = (*arr[:4], arr[4] / k)
    omissions = []

    def check_jackknife(*args, **kwargs):
        omissions.append((args[5], kwargs['chi2_max']))
        return 1., 48

    monkeypatch.setattr(catalog, 'jackknife', check_jackknife)
    r = dr4.fit_catalog_solution(*formal, 12., 2.9, 0., transit_id=tid, run_jackknife=True)
    assert r['in_catalog'] and r['flag_bits'] == bits and r['template_used'] == bool(alpha)
    assert omissions == [(stored, 2. if bits else 1.5)]
    assert r['k_origin'] == origin and r['k'] == (stored if alpha or bits else k)
    assert r['template_z'] == pytest.approx(dr4.template_score(*arr[:4], formal[4]*stored, T), abs=1.e-11)
    # Explicit scales are never rounded, including for bit-32 fits.
    exact = dr4.fit_catalog_solution(*formal, 12., 2.9, 0., transit_id=tid, k=k, run_jackknife=False)
    assert exact['k'] == k
    assert r['chi2_orbit'] == pytest.approx(exact['chi2_orbit'] * (k / r['k'])**2, rel=1.e-9)

    # Reconstruct the marginalized covariance with the public FITS reader's order.
    rho = np.eye(12)
    i, j = np.tril_indices(12, -1)
    rho[i, j] = rho[j, i] = r['corr_vec']
    sig = np.sqrt(np.diag(r['covariance']))
    np.testing.assert_allclose(rho * np.outer(sig, sig), r['covariance'], atol=1.e-12)


def test_extension_screen():
    r = dict(status='orbital', uncertainty_valid=True, search_boundary=False,
             a0_mas=4.99995, sigma_a0_mas=1., parallax_fitted_mas=6., sigma_parallax_mas=1.)
    for chi2 in (1.49999, 1.5, 2., 2.000005):
        assert catalog._extension_candidate(dict(r, reduced_chi2_orbit=chi2))
    for chi2 in (1.49998, 2.00001):
        assert not catalog._extension_candidate(dict(r, reduced_chi2_orbit=chi2))
    assert not catalog._significant_orbit(r)
    assert not catalog._extension_candidate(dict(r, reduced_chi2_orbit=1.6, a0_mas=4.9999))


@pytest.mark.parametrize('chi2, accepted', [(1.499999, False), (1.5, True), (2., False)])
def test_extension_refit_limits(monkeypatch, chi2, accepted):
    arr, tid, _ = _epochs(alpha=0., noise=1.25)
    k, _ = dr4.k_for_fit(12., 2.9)
    formal = (*arr[:4], arr[4] / k)
    original = catalog.fit_orbit
    scales = []

    def near_limit(*args, **kwargs):
        result, keep = original(*args, **kwargs)
        scales.append(args[5])
        # First search just beyond the upper limit, then a refit at the test value.
        result['reduced_chi2_orbit'] = 2.000005 if len(scales) == 1 else chi2
        return result, keep

    monkeypatch.setattr(catalog, 'fit_orbit', near_limit)
    r = dr4.fit_catalog_solution(*formal, 12., 2.9, 0., transit_id=tid, run_jackknife=False)
    assert scales == [k, float(np.float32(k))]
    assert r['in_catalog'] == accepted
    if accepted:
        assert r['flag_bits'] == 32


def test_thresholds(monkeypatch):
    arr, tid, T = _epochs()
    # 20 epochs in 12 visibility periods.
    idx = np.r_[0:16, 16:24:2]
    data = [a[idx] for a in arr]
    monkeypatch.setattr(catalog.al, 'template_score', lambda *args: -4.)
    assert catalog._select(*data, T[idx])[4] is not None
    assert catalog._select(*(a[1:] for a in data), T[idx[1:]])[4] is None
    monkeypatch.setattr(catalog.al, 'template_score', lambda *args: 3.9999)
    assert catalog._select(*data, T[idx])[4] is None


def test_clip_fallback_does_not_reenter(monkeypatch):
    arr, tid, T = _epochs()
    t, psi, pf, y, err = arr
    # Four outliers converge with > 3 clipped before step 4: fallback must keep all transits.
    y4 = y.copy()
    y4[4] += 3.0; y4[24] -= 3.0; y4[50] += 0.16; y4[74] -= 0.16
    seen = []
    orig = catalog.al._search

    def spy(*args):
        seen.append(len(args[1]))
        return orig(*args)

    monkeypatch.setattr(catalog.al, '_search', spy)
    _, _, _, keep4, _, _ = catalog.al._fit_joint(catalog.c_funcs(), t, psi, pf, y4, err, T, 1.0)
    assert keep4.all() and seen[-1] == len(t) and seen.count(len(t)) == 1
    # Control: <= 3 outliers are still clipped normally.
    y2 = y.copy()
    y2[4] += 3.0; y2[24] -= 3.0
    _, _, _, keep2, _, _ = catalog.al._fit_joint(catalog.c_funcs(), t, psi, pf, y2, err, T, 1.0)
    assert (~keep2).sum() == 2 and not keep2[4] and not keep2[24]
