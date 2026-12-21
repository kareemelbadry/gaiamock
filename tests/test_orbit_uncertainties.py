"""Regression tests for the ordinary 12-parameter orbit covariance (issue #18)."""
import numpy as np
import pytest

from gaiamock import dr4, gaiamock as gm


def _orbit(period=6000., pmra=20., pmdec=-10.):
    rng = np.random.default_rng(49)
    t = np.sort(rng.uniform(-2.6, 2.6, 80))
    psi = rng.uniform(-np.pi, np.pi, len(t))
    pf = np.cos(psi)*np.sin(2*np.pi*t) + .6*np.sin(psi)*np.cos(2*np.pi*t)
    A, B, F, G = dr4.thiele_innes(4.5, .9, 2., .7)
    x = np.array([0., 0., 20., pmra, pmdec, period, .35, .7*np.pi, A, B, F, G])
    y = dr4.model_al(t, psi, pf, 20., pmra, pmdec, period=period, ecc=.35,
                     Tp=.35*period, A=A, B=B, F=F, G=G)
    err = np.full(len(t), .025)
    y += err * rng.standard_normal(len(t))
    return (t, psi, pf, y, err), x


def _errors(arr, x, **kwargs):
    return gm.get_uncertainties_at_best_fit_binary_solution(
        *arr, x, dr4.catalog.c_funcs(), return_covariance=True, **kwargs)


@pytest.mark.parametrize('period', [200., 6000., 9000.])
def test_analytic_uncertainties(period):
    arr, x = _orbit(period)
    t, psi, pf, y, err = arr
    err *= np.linspace(.7, 1.3, len(t))
    lib = dr4.catalog.c_funcs()

    # Relative steps resolve the period derivative even for a partial orbit.
    def residual(p):
        return gm.get_astrometric_residuals_12par(*arr, p, lib)

    h = 1.e-6 * np.maximum(1., np.abs(x))
    J = np.column_stack([(residual(x + dx) - residual(x - dx))/(2*step)
                         for dx, step in zip(np.diag(h), h)])
    np.testing.assert_allclose(gm._astrometric_jacobian(t, psi, pf, err, x, lib),
                               J, atol=2.e-6, rtol=1.e-6)
    dof = 8*len(t) - 12
    scale = np.sqrt((7*len(t) + np.sum(residual(x)**2)) / dof / (1 - 2/(9*dof))**3)
    factor = np.linalg.pinv(J) * scale
    # Independently propagate to a0, the largest singular value of the orbit matrix.
    u, axes, vt = np.linalg.svd(x[8:].reshape(2, 2).T)
    gradient = np.outer(u[:, 0], vt[0]).T.ravel()
    std, a0, sa, _, cov = _errors(arr, x)
    np.testing.assert_allclose(a0, axes[0])
    np.testing.assert_allclose(sa, np.linalg.norm(gradient @ factor[8:]), rtol=2.e-4)
    np.testing.assert_allclose(std, np.linalg.norm(factor, axis=1), rtol=2.e-4)
    np.testing.assert_allclose(std**2, np.diag(cov))


def test_proper_motion_does_not_change_errors():
    low = _errors(*_orbit(9000.))
    high = _errors(*_orbit(9000., 2200., -1500.))
    np.testing.assert_allclose(high[0], low[0], rtol=1.e-9)
    np.testing.assert_allclose(high[2], low[2], rtol=1.e-9)


def test_priors_and_outlier():
    arr, x = _orbit(200.)
    arr[3][-1] += 100.
    short = tuple(a[:-1] for a in arr)
    priors = dict(parallax_priors=(20., .01), eccentricity_priors=(2., 3.))
    cov = _errors(arr, x, reject_outlier=True, **priors)[4]
    np.testing.assert_allclose(cov, _errors(short, x, **priors)[4], atol=1.e-14)
    # Both fits have the same goodness-of-fit inflation.
    base = _errors(short, x)[4]
    lib = dr4.catalog.c_funcs()
    J = gm._astrometric_jacobian(*short[:3], short[4], x, lib)
    inflation = (J.T @ J @ base)[0, 0]
    normal = J.T @ J
    normal[2, 2] += .01**-2
    normal[6, 6] += 1/x[6]**2 + 2/(1-x[6])**2
    np.testing.assert_allclose(cov, np.linalg.inv(normal)*inflation, atol=1.e-14)


def test_rank_deficient_orbit():
    arr, x = _orbit()
    x[6] = 0.  # Phase is degenerate with the Thiele-Innes coefficients.
    _, a0, sa, _, cov = _errors(arr, x)
    assert np.isnan(cov).all() and a0/sa < 5.


def test_partial_orbit_catalog_cut():
    arr, _ = _orbit(6000., 2200., -1500.)

    def fit(**kwargs):
        return dr4.fit_catalog_solution(*arr, 12., 1., 0., k=1., source_id=49,
                                        run_jackknife=False, **kwargs)

    current = fit()
    old = fit(legacy_jacobian=True)
    np.testing.assert_array_equal(current['parameters'], old['parameters'])
    assert current['a0_over_error'] < 1 and not current['first_pass'] and not current['in_catalog']
    # The exact fixed-step result is sensitive to the compiler and platform.
    assert old['a0_over_error'] > 5 and old['in_catalog']
    for result in (current, old):
        np.testing.assert_allclose(result['sigma_period_days']**2, result['covariance'][5, 5])
