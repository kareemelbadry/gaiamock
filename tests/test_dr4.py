'''Tests of gaiamock.dr4 that need neither network access nor the scanning-law files.'''
import numpy as np
import pytest

import gaiamock
import gaiamock.dr4 as D4
from gaiamock.dr4 import uncertainties as U


def test_k_grid_cell_centers():
    t = U.read_table('k_grid.csv')
    i = np.flatnonzero(t['has_color'] > 0)[::97]
    k = D4.epoch_error_scale(t['g_lo'][i] + 0.05, t['bp_rp_lo'][i] + 0.05)
    np.testing.assert_allclose(k, t['k'][i], rtol=1e-12)
    j = np.flatnonzero(t['has_color'] == 0)[::5]
    np.testing.assert_allclose(D4.epoch_error_scale(t['g_lo'][j] + 0.05, np.nan), t['k'][j], rtol=1e-12)


def test_k_for_fit_fallbacks():
    assert D4.k_for_fit(np.nan, 1.0) == (1.0, U.ORIGIN_UNITY_MISSING_G)
    k, origin = D4.k_for_fit(15.0, 1.0)
    assert origin == U.ORIGIN_GRID and 0.8 < k < 1.5
    assert D4.k_for_fit(15.0, np.nan)[1] == U.ORIGIN_GRID_NO_COLOR


def test_k_for_fit_adaptive():
    t = U.read_table('k_adaptive.csv')
    # G < 6: the adaptive map (calibrated on gate-4 epochs), the value of the cell without interpolation
    for j in np.flatnonzero(t['g_lo'] < 6)[::37]:
        assert D4.k_for_fit(t['g_lo'][j] + 0.05, t['bp_rp_lo'][j] + 0.05) == (t['k'][j], U.ORIGIN_BRIGHT_GATE4)
        assert D4.k_for_fit(t['g_lo'][j] + 0.001, t['bp_rp_lo'][j] + 0.099) == (t['k'][j], U.ORIGIN_BRIGHT_GATE4)
    # G >= 6: the k table where it has a value (its own cells equal the map's unmerged cells), else the adaptive map
    g, c = t['g_lo'] + 0.05, t['bp_rp_lo'] + 0.05
    main = t['g_lo'] >= 6
    table = D4.epoch_error_scale(g, c)
    unmerged = main & (t['level'] == 1)
    np.testing.assert_allclose(table[unmerged], t['k'][unmerged], rtol=1e-12)
    empty = np.flatnonzero(main & ~np.isfinite(table))
    assert len(empty) > 100
    for j in empty[::23]:
        assert D4.k_for_fit(g[j], c[j]) == (t['k'][j], U.ORIGIN_ADAPTIVE)
    np.testing.assert_array_equal(D4.k_adaptive(g[empty], c[empty]), t['k'][empty])
    # outside both: k = 1
    assert D4.k_for_fit(21.5, 1.0) == (1.0, U.ORIGIN_UNITY_OUTSIDE_GRID)
    assert D4.k_for_fit(2.5, 1.0) == (1.0, U.ORIGIN_UNITY_OUTSIDE_GRID)
    assert np.isnan(D4.k_adaptive(5.0, np.nan))


def _transit(y, err, flags=None, used=None, blended=False, multipeak=False):
    n = 10
    return dict(blended=blended, multipeak=multipeak, used_by_agis_al=np.ones(n, bool) if used is None else used,
                ccd_proc_flags=np.zeros(n, int) if flags is None else flags, centroid_pos_al=np.asarray(y, float),
                centroid_pos_error_al=np.full(n, err), obs_time_tcb=np.full(n, 2.5e17) + np.arange(n) * 4.85e9,
                scan_pos_angle=np.full(n, 30.), parallax_factor_al=0.5, obs_time_bary_corr=-1e11)


def test_reduce_transit():
    y = np.full(10, 1.0); y[0] = 100.                 # the sky mapper is never used
    v, reason, n = D4.reduce_transit(**_transit(y, 0.2))
    assert reason == 'accepted' and n == 0 and np.isclose(v[3], 1.0) and np.isclose(v[4], 0.2 / 3)
    y[5] = 5.                                         # a 20 sigma outlier is clipped
    v, reason, n = D4.reduce_transit(**_transit(y, 0.2))
    assert n == 1 and np.isclose(v[3], 1.0) and np.isclose(v[4], 0.2 / np.sqrt(8))
    flags = np.zeros(10, int); flags[2:9] = 0x10      # CCD veto mask 0x50
    assert D4.reduce_transit(**_transit(np.ones(10), 0.2, flags=flags))[1] == 'fewer_than_3_after_validity_cosmetic'
    assert D4.reduce_transit(**_transit(np.ones(10), 0.2, blended=True))[1] == 'blended'
    assert D4.reduce_transit(**_transit(np.ones(10), 0.2, multipeak=None))[1] == 'unknown_epoch_flag'
    v, _, _ = D4.reduce_transit(**_transit(np.ones(10), 0.2))
    assert np.isclose(v[1], np.radians(30.)) and v[2] == 0.5


def test_gate4_rule():
    flags = np.full(10, 832); flags[1] = 9040; gates = np.full(10, 4)      # a typical gate-4 transit
    assert D4.reduce_transit(**_transit(np.ones(10), 0.2, flags=flags))[1] == 'fewer_than_3_after_validity_cosmetic'
    f, n = D4.gate4_flags(flags, gates)
    assert n == 9 and f[0] == 832 and f[1] == 9040 & ~0x50 and all(v == 832 & ~0x50 for v in f[2:])   # not the sky mapper
    assert D4.reduce_transit(**_transit(np.ones(10), 0.2, flags=f))[1] == 'accepted'
    assert D4.gate4_flags(flags | 0x400, gates)[1] == 0                   # other flag values are not changed
    assert D4.gate4_flags(flags, np.full(10, 3))[1] == 0                  # nor other gates
    f, n = D4.gate4_flags(np.full(10, 9024), gates)                       # 9024 and 9040 only in AF1
    assert n == 1 and f[1] == 9024 & ~0x50 and f[2] == 9024
    table = [dict(_transit(np.ones(10) * (1 + 0.01 * i), 0.2, flags=flags), transit_id=100 + i, gates=gates) for i in range(4)]
    ep = D4.reduce_epoch_astrometry(table)
    assert len(ep['t_ast_yr']) == 0 and ep['recipe'] == D4.RECIPE and ep['n_gate4_ccds'] == 0
    ep = D4.reduce_epoch_astrometry(table, gate4=True)
    assert len(ep['t_ast_yr']) == 4 and ep['recipe'] == D4.RECIPE_GATE4 and ep['n_gate4_ccds'] == 36
    np.testing.assert_allclose(ep['ast_obs'], 1 + 0.01 * np.arange(4))


def _exact_al(t, psi, bg, ra, dec, pmra, pmdec, plx, vr):
    """AL position [mas] in the exact model of a source in uniform space motion (DR4 astrometry paper Eq. D.1), the AL
    parallax factor, and the linear-model AL position"""
    mas = 180 / np.pi * 3600e3
    a, d = np.radians(ra), np.radians(dec)
    r0 = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    p0 = np.array([-np.sin(a), np.cos(a), 0.]); q0 = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    mur = vr * plx / 4.740470446 / mas
    u = r0 + t[:, None] * (p0 * pmra / mas + q0 * pmdec / mas + r0 * mur) - plx / mas * bg
    ru = u @ r0
    s, c = np.sin(psi), np.cos(psi)
    fw = -(bg @ p0) * s - (bg @ q0) * c
    exact = ((u @ p0) / ru * s + (u @ q0) / ru * c) * mas
    linear = t * (pmra * s + pmdec * c) + plx * fw
    return exact, fw, linear


def test_absolute_magnitude_cut():
    from gaiamock.dr4 import catalog as CAT
    t, psi, pf = _epochs(40, seed=5)
    y = 300.0 * pf + 0.5 * np.sin(2 * np.pi * t / 0.9) * np.sin(psi) + np.random.default_rng(5).normal(0, 0.05, len(t))
    err = np.full(len(t), 0.05)
    r = D4.fit_catalog_solution(t, psi, pf, y, err, 20.5, 1.0, 0.0, k=1.0, run_jackknife=False)     # 300 mas at G = 20.5: M_G = 22.9
    assert r['status'].startswith('orbital') and np.isclose(r['M_G_fit'], 20.5 + 5 * np.log10(r['parallax_fitted_mas'] / 100))
    assert r['M_G_fit'] > CAT.MG_FIT_MAX and not r['in_catalog']
    r2 = D4.fit_catalog_solution(t, psi, pf, y, err, 15.0, 1.0, 0.0, k=1.0, run_jackknife=False)
    assert r2['M_G_fit'] < CAT.MG_FIT_MAX and r2['in_catalog'] == bool(r2['first_pass'] and r2['rule_A'])


def test_perspective_correction():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(-2.65, 2.62, 120)); psi = rng.uniform(-np.pi, np.pi, 120)
    lam = 2 * np.pi * t + 1.0
    bg = np.column_stack([np.cos(lam), 0.917 * np.sin(lam), 0.398 * np.sin(lam)])     # a circular 1-au orbit in the ecliptic
    star = dict(ra=77.9, dec=-45.0, pmra=6500., pmdec=-5730., plx=254.0)                # Kapteyn-like
    ex, fw, lin = _exact_al(t, psi, bg, vr=245.0, **star)
    ex0, _, _ = _exact_al(t, psi, bg, vr=0.0, **star)
    s = D4.perspective_correction(t, psi, fw, star['plx'], star['pmra'], star['pmdec'], 245.0)
    assert np.max(np.abs(ex - lin)) > 1.0                                                # mas: large for this star
    assert np.max(np.abs((ex - ex0) - s)) < 2e-3                                         # the v_r-dependent terms
    # the catalog rule: correct if the correction is worth more than 1 in chi2 after a five-parameter fit
    err = np.full(len(t), 0.06)
    y = ex + rng.normal(0, 0.06, len(t))
    p = dict(parallax=star['plx'], pmra=star['pmra'], pmdec=star['pmdec'], radial_velocity=245.0)
    r0 = D4.fit_catalog_solution(t, psi, fw, y, err, 12.0, 1.0, 0.0, k=1.0, run_jackknife=False)
    r1 = D4.fit_catalog_solution(t, psi, fw, y, err, 12.0, 1.0, 0.0, k=1.0, run_jackknife=False, perspective=p)
    assert r0['chi2_5_dof'] > 50 and not r0['perspective_corrected']
    assert r1['perspective_corrected'] and r1['perspective_dchi2'] > 1e3 and r1['chi2_5_dof'] < 1.5
    gs = dict(parallax=254.0, pmra=6500., pmdec=-5730., rv_used_in_astrometry=0.0, radial_velocity=-724., radial_velocity_error=16.8)
    assert D4.perspective_inputs(gs) is None                                             # a noisy DR4 RV is not used
    gs['radial_velocity_error'] = 0.2
    assert D4.perspective_inputs(gs)['radial_velocity'] == -724.
    gs['rv_used_in_astrometry'] = 245.0
    assert D4.perspective_inputs(gs)['radial_velocity'] == 245.0                         # the RV AGIS used comes first
    p['radial_velocity'] = 0.5                                                           # too small to matter: not applied
    r2 = D4.fit_catalog_solution(t, psi, fw, y, err, 12.0, 1.0, 0.0, k=1.0, run_jackknife=False, perspective=p)
    assert not r2['perspective_corrected'] and r2['chi2_5_dof'] == r0['chi2_5_dof']


def _epochs(n=90, seed=1):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-2.68, 2.6, n))           # the DR4 span, in years from J2017.5
    psi = rng.uniform(-np.pi, np.pi, n)
    pf = 0.6 * np.sin(2 * np.pi * t + 0.3) * np.cos(psi)
    return t, psi, pf


def test_model_matches_fit_model():
    t, psi, pf = _epochs()
    c = gaiamock.read_in_C_functions()
    A, B, F, G = D4.thiele_innes(1.3, 0.7, 2.0, 1.1)
    P, e, Tp = 300., 0.4, 50.
    eta = D4.model_al(t, psi, pf, 2.0, 3., -4., 0.1, -0.2, period=P, ecc=e, Tp=Tp, A=A, B=B, F=F, G=G, c_funcs=c)
    theta = np.array([0.1, -0.2, 2.0, 3., -4., P, e, (2 * np.pi * Tp / P) % (2 * np.pi), A, B, F, G])
    res = gaiamock.get_astrometric_residuals_12par(t, psi, pf, eta, np.ones(len(t)), theta, c)
    assert np.max(np.abs(res)) < 1e-9


def test_fit_recovers_orbit():
    t, psi, pf = _epochs()
    d = D4.predict_epoch_astrometry(0., 0., 15., 1.0, parallax=3., pmra=5., pmdec=-2., period=250., ecc=0.3, Tp=40., a0_mas=1.5,
                                    inc=1.0, Omega=0.4, omega=2.2, epochs=(t, psi, pf), rng=3)
    r = D4.fit_catalog_solution(d['t_ast_yr'], d['psi'], d['plx_factor'], d['ast_obs'], d['ast_err'], 15., 1.0, -0.03, source_id=1)
    assert r['status'] == 'orbital' and r['in_catalog']
    assert abs(r['period_days'] / 250. - 1) < 0.01 and abs(r['a0_mas'] / 1.5 - 1) < 0.05
    assert abs(r['parallax_fitted_mas'] - 3.) < 0.05 and r['flag_bits'] == 0


def test_single_star_is_not_fit():
    t, psi, pf = _epochs()
    d = D4.predict_epoch_astrometry(0., 0., 15., 1.0, parallax=3., epochs=(t, psi, pf), rng=4)
    r = D4.fit_catalog_solution(d['t_ast_yr'], d['psi'], d['plx_factor'], d['ast_obs'], d['ast_err'], 15., 1.0, -0.03)
    assert not r['triage_pass'] and not r['in_catalog']


def test_flag_bits():
    r = dict(period_days=91.3, mass_function_msun=2., parallax_fitted_mas=1., sigma_parallax_mas=0.5, long_period_flag=False)
    assert D4.flag_bits(r, jack_frac=0.5, ipd_frac_multi_peak=10) == 1 + 2 + 8 + 16
    r = dict(period_days=500., mass_function_msun=0.1, parallax_fitted_mas=10., sigma_parallax_mas=0.1, long_period_flag=True)
    assert D4.flag_bits(r) == 4
    r = dict(period_days=500., mass_function_msun=3., parallax_fitted_mas=10., sigma_parallax_mas=0.1, long_period_flag=False)
    assert D4.flag_bits(r, jack_frac=1.) == 0 and D4.flag_bits(r, jack_frac=1., ipd_frac_multi_peak=np.nan) == 2
    assert D4.flag_bits(r, jack_frac=1., ipd_frac_multi_peak=-1) == 2  # missing integer in a catalog table


def test_parallax_bias_fill():
    assert D4.fill_parallax_bias(-0.02, 15., 1.) == (-0.02, False)
    b, filled = D4.fill_parallax_bias(np.nan, 15., 1.)
    assert filled and -0.2 < b < 0.1
    assert D4.fill_parallax_bias(np.nan, np.nan, np.nan)[1]


def test_thiele_innes_jacobian():
    from gaiamock.dr4.catalog import thiele_innes_jacobian
    x = np.array([1.3, 0.7, 2.0, 1.1]); h = 1e-6
    num = np.array([(np.array(D4.thiele_innes(*(x + h * np.eye(4)[j]))) - np.array(D4.thiele_innes(*(x - h * np.eye(4)[j])))) / (2 * h) for j in range(4)]).T
    np.testing.assert_allclose(thiele_innes_jacobian(*x), num, rtol=1e-6, atol=1e-9)


def test_covariance_and_campbell():
    t, psi, pf = _epochs()
    d = D4.predict_epoch_astrometry(0., 0., 15., 1.0, parallax=3., pmra=5., pmdec=-2., period=250., ecc=0.3, Tp=40., a0_mas=1.5,
                                    inc=1.0, Omega=0.4, omega=2.2, epochs=(t, psi, pf), rng=3)
    r = D4.fit_catalog_solution(d['t_ast_yr'], d['psi'], d['plx_factor'], d['ast_obs'], d['ast_err'], 15., 1.0, -0.03, source_id=1)
    sig = np.sqrt(np.diag(r['covariance']))
    for i in (0, 1, 3, 4):
        assert r['sigma_theta_' + D4.THETA_NAMES[i]] == sig[i]
    assert r['p_min_days'] == 1.
    pub = [r[c] for c in ('sigma_parallax_mas', 'sigma_period_days', 'sigma_eccentricity', 'sigma_phi_peri_rad', 'sigma_A_mas', 'sigma_B_mas',
                          'sigma_F_mas', 'sigma_G_mas')]
    np.testing.assert_allclose(sig[[2, 5, 6, 7, 8, 9, 10, 11]], pub, rtol=1e-10)
    vals, cov = D4.campbell_elements(r['parameters'], r['covariance'])
    A, B, F, G = D4.thiele_innes(vals[8], *np.radians(vals[9:12]))
    np.testing.assert_allclose([A, B, F, G], r['parameters'][8:], rtol=1e-8, atol=1e-10)
    assert abs(vals[9] - r['inclination_deg']) < 1e-6 and abs(np.sqrt(cov[8, 8]) / r['sigma_a0_mas'] - 1) < 1e-6
    assert abs(np.degrees(1.0) - vals[9]) < 5 * np.sqrt(cov[9, 9]) and abs(40. - vals[7]) < 5 * np.sqrt(cov[7, 7])


def test_scan_test_clears_partial_harmonics_on_failure():
    from gaiamock.dr4 import rules, scan_test as sas
    c = gaiamock.read_in_C_functions()
    # Four distinct scan angles: h=3 is identifiable, but h=5 is rank-deficient and fails evaluate().
    t = np.linspace(-2.5, 2.5, 20)
    psi = np.tile([0.1, 0.9, 1.7, 2.5], 5)
    pf = 0.6 * np.sin(2 * np.pi * t + 0.3) * np.cos(psi)
    A, B, F, G = D4.thiele_innes(2.0, 0.8, 0.5, 1.1)
    P = 1500.0
    eta = D4.model_al(t, psi, pf, 4.0, 2.0, -1.0, period=P, ecc=0.3, Tp=P / (2 * np.pi), A=A, B=B, F=F, G=G, c_funcs=c)
    err = np.full(len(t), 0.05)
    y = eta + np.random.default_rng(12).normal(0, 0.05, len(t))
    chi2, mu = gaiamock.get_astrometric_chi2(t, psi, pf, y, err, P, 1.0, 0.3, c)
    theta = np.array([mu[0], mu[2], mu[4], mu[1], mu[3], P, 0.3, 1.0, mu[7], mu[5], mu[8], mu[6]])
    out = sas.evaluate(t, psi, pf, y, err, theta, gaiamock, c, expected_chi2=chi2)
    assert out['scan_angle_status'] == 'failed' and not out['scan_angle_tested']
    assert np.isnan(out['scan_angle_delta_bic']) and np.isnan(out['scan_angle_delta_bic_h3'])
    assert not bool(rules.passes('A', P, out['scan_angle_delta_bic'], out['scan_angle_delta_bic_h3'], 50.0))
    assert not bool(rules.passes('A', 500.0, out['scan_angle_delta_bic'], out['scan_angle_delta_bic_h3'], 50.0))
    # Control: well-sampled scan angles succeed and pass rule A.
    t2, psi2, pf2 = _epochs(60, seed=12)
    eta2 = D4.model_al(t2, psi2, pf2, 4.0, 2.0, -1.0, period=P, ecc=0.3, Tp=P / (2 * np.pi), A=A, B=B, F=F, G=G, c_funcs=c)
    e2 = np.full(len(t2), 0.05)
    y2 = eta2 + np.random.default_rng(12).normal(0, 0.05, len(t2))
    chi2_2, mu2 = gaiamock.get_astrometric_chi2(t2, psi2, pf2, y2, e2, P, 1.0, 0.3, c)
    th2 = np.array([mu2[0], mu2[2], mu2[4], mu2[1], mu2[3], P, 0.3, 1.0, mu2[7], mu2[5], mu2[8], mu2[6]])
    out2 = sas.evaluate(t2, psi2, pf2, y2, e2, th2, gaiamock, c, expected_chi2=chi2_2)
    assert out2['scan_angle_status'] == 'tested' and out2['scan_angle_tested']
    assert np.isfinite(out2['scan_angle_delta_bic']) and np.isfinite(out2['scan_angle_delta_bic_h3'])
    assert bool(rules.passes('A', P, out2['scan_angle_delta_bic'], out2['scan_angle_delta_bic_h3'], 50.0))
