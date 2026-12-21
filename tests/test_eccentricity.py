"""Regression tests for the prior-enabled astrometric optimizer."""
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

import gaiamock as gm


def orbit_data():
    rng = np.random.default_rng(313)
    t = np.sort(rng.uniform(-2.5, 2.5, 80))
    psi = rng.uniform(0., 2*np.pi, t.size)
    pf = rng.normal(size=t.size)
    err = np.full_like(t, .25)
    y = design(t, psi, pf, [1183., 1.3, .86]) @ [2., 3., 4., 2., 1., .8, 1., .25, -1.]
    return t, psi, pf, y + err*rng.normal(size=t.size), err


def design(t, psi, pf, pars):
    period, phi, e = pars
    mean = 2*np.pi*t*365.25/period - phi
    E = mean + .85*e*np.sign(np.sin(mean))
    for _ in range(15):
        E -= (E - e*np.sin(E) - mean)/(1 - e*np.cos(E))
    x, y = np.cos(E)-e, np.sqrt(1-e*e)*np.sin(E)
    s, c = np.sin(psi), np.cos(psi)
    return np.c_[s, t*s, c, t*c, pf, x*s, y*s, x*c, y*c]


def test_v2_beta_objective():
    args = orbit_data()
    t, psi, pf, y, err = args
    lib = gm.read_in_C_functions()
    fit = gm.fit_orbital_solution_nonlinear_with_eccentricity_prior
    bounds = dict(L=[10., 0., 0.], U=[10000., 2*np.pi, .99])
    flat = gm.fit_orbital_solution_nonlinear(*args, lib)
    np.testing.assert_allclose(fit(*args, lib, ecc_b=1, optimizer='v2', **bounds), flat)
    beta = fit(*args, lib, **bounds)
    assert abs(beta[0]-1183) < 150
    assert .5 < beta[2] < flat[2]
    for a, b in [(1, 3), (2, 6)]:
        def objective(p):
            A = design(t, psi, pf, p)/err[:, None]
            r = y/err - A @ np.linalg.lstsq(A, y/err, rcond=None)[0]
            return r@r - 2*((a-1)*np.log(p[2]) + (b-1)*np.log1p(-p[2]))
        result = fit(*args, lib, ecc_a=a, ecc_b=b, **bounds)
        assert objective(result) < objective(flat)-1.e-4


def test_v2_validation_and_legacy_fallback():
    args = orbit_data()
    fit = gm.fit_orbital_solution_nonlinear_with_eccentricity_prior
    calls = []

    def legacy(*ptr):
        calls.append((ptr[-2].value, ptr[-1].value))
        buf = np.ctypeslib.as_array((ctypes.c_double*3).from_address(ptr[7].value))
        buf[:] = [1000., 1., .5]

    lib = SimpleNamespace(run_astfit_eccentricity_prior=legacy, run_astfit_parallax_prior=legacy)
    np.testing.assert_equal(fit(*args, lib), [1000., 1., .5])
    parallax = gm.fit_orbital_solution_nonlinear_with_parallax_prior
    np.testing.assert_equal(parallax(*args, lib, pi0=.1, sig_pi=.01), [1000., 1., .5])
    assert calls == [(1., 3.), (.1, .01)]
    for kw in [dict(optimizer='bad'), dict(optimizer='v2'), dict(ecc_a=0), dict(ecc_b=np.nan)]:
        with pytest.raises(ValueError):
            fit(*args, lib, **kw)


def test_cascade_beta_covariance_and_data_chi2():
    args = orbit_data()
    lib = gm.read_in_C_functions()
    prior = (1., 3.)
    full = gm.fit_full_astrometric_cascade_with_eccentricity_prior(
        *args, lib, ruwe_min=0, eccentricity_priors=prior)
    result = gm.fit_full_astrometric_cascade(
        *args, lib, ruwe_min=0, skip_acceleration=True, eccentricity_priors=prior)
    np.testing.assert_array_equal(full, result)
    P, phi, e = result[10], result[12], result[14]
    direct = gm.fit_orbital_solution_nonlinear_with_eccentricity_prior(*args, lib, L=(10., 0., 0.))
    np.testing.assert_array_equal([P, phi, e], direct)
    cost, linear = gm.get_astrometric_chi2(*args, P, phi, e, lib)
    ra, pmra, dec, pmdec, plx, B, G, A, F = linear
    theta = np.array([ra, dec, plx, pmra, pmdec, P, e, phi, A, B, F, G])
    std = gm.get_uncertainties_at_best_fit_binary_solution(*args, theta, lib, eccentricity_priors=prior)[0]
    np.testing.assert_allclose([result[11], result[15]], std[[5, 6]])
    n = len(args[0])
    assert result[21] == pytest.approx(gm.predict_F2_unbinned_data(cost / (n - 12), 12, n))


def test_prior_input_validation():
    args = orbit_data()
    lib = gm.read_in_C_functions()
    with pytest.raises(ValueError, match="interior"):
        gm.fit_orbital_solution_nonlinear_with_eccentricity_prior(*args, lib, ecc_a=.5, L=(10, 0, 0))
    with pytest.raises(ValueError, match="length"):
        gm.fit_orbital_solution_nonlinear_with_parallax_prior(*args[:4], args[4][:-1], lib)
    with pytest.raises(ValueError, match="bounds"):
        gm.fit_orbital_solution_nonlinear_with_parallax_prior(*args, lib, L=(0, 0, 0))
    with pytest.raises(ValueError, match="either"):
        gm.fit_full_astrometric_cascade(*args, lib, parallax_priors=(1., .1), eccentricity_priors=(1., 3.))
    with pytest.raises(ValueError, match="sigma"):
        gm.fit_full_astrometric_cascade_with_parallax_prior(*args, lib, parallax_priors=(1., 0.))
