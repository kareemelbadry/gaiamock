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
    pub = [r[c] for c in ('sigma_parallax_mas', 'sigma_period_days', 'sigma_eccentricity', 'sigma_phi_peri_rad', 'sigma_A_mas', 'sigma_B_mas',
                          'sigma_F_mas', 'sigma_G_mas')]
    np.testing.assert_allclose(sig[[2, 5, 6, 7, 8, 9, 10, 11]], pub, rtol=1e-10)
    vals, cov = D4.campbell_elements(r['parameters'], r['covariance'])
    A, B, F, G = D4.thiele_innes(vals[8], *np.radians(vals[9:12]))
    np.testing.assert_allclose([A, B, F, G], r['parameters'][8:], rtol=1e-8, atol=1e-10)
    assert abs(vals[9] - r['inclination_deg']) < 1e-6 and abs(np.sqrt(cov[8, 8]) / r['sigma_a0_mas'] - 1) < 1e-6
    assert abs(np.degrees(1.0) - vals[9]) < 5 * np.sqrt(cov[9, 9]) and abs(40. - vals[7]) < 5 * np.sqrt(cov[7, 7])
