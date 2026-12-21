'''
The orbit fit, cuts and flags of OpenOrbit v2.4 (El-Badry et al.), for one Gaia DR4 source.

fit_catalog_solution() takes the epoch astrometry of a source (gaiamock.dr4.epochs, formal errors) and its G, BP-RP and
tentative_parallax_bias from DR4 gaia_source. The fit proceeds as follows.

  1 coverage and triage: >= 13 epochs in >= 12 visibility periods (gaps > 4 d), and single-star reduced chi2 > 1.30
    with the rescaled errors k(G, BP-RP) x formal. With transit IDs, fit one extra linear parameter in every model
    if there are >= 20 accepted epochs and |Z| >= 4 (template.py). Choose before triage and clipping.
  2 the orbit: periodogram_multistart_v2 with the selected model, outlier clipping of up to
    3 epochs at 4 sigma, and P_min = 1 d if the five-parameter parallax (minus the bias) is > 2 mas with
    parallax/error > 5, else 10 d (the search runs to 10^4 d);
  3 the basic cuts (result key first_pass): a0/sigma_a0 > 5, parallax/sigma > 5, chi2_orbit/(N - 12 - template_used) < 2, valid
    uncertainties, not at the edge of the search (P_orb <= 1.0001 P_min, P_orb >= 9999 d, e >= 0.9899);
  4 the scan-angle test (scan_test.py) and the alternate (runner-up) period search; the catalog rule (rules.py, rule A):
    P <= 1000 d: dBIC >= 10 and dBIC + Delta chi2_alt >= 90; P > 1000 d: dBIC_h3 >= 10; Delta chi2_alt >= 5 when the runner-up
    is a distinct period;
  5 for catalog solutions with P > 1000 d, posterior sampling (long_period.py) and the long-period flag;
  6 the parallax zero point (filled where DR4 gives none), f_M, and the flag bits (flag_bits());
  7 require a finite G magnitude and M_G,fit = G + 5 log10(parallax_fitted / 100 mas) < 22, without extinction.

The result is in_catalog = first_pass and rule_A and the magnitude cuts. Bit 32 marks reduced orbital chi2 >= 1.5.
OpenOrbit v2.4 retains the v2.3 fits and adds those with 1.5 <= reduced orbital chi2 < 2.
fit_source supplies the transit IDs and perspective inputs and applies the gate-4 rule for G < 6.
Ordinary fits now use analytic derivatives for their uncertainties. Pass legacy_jacobian=True for the v2.4 calculation.
'''
import time

import numpy as np

from .. import gaiamock as gm
from . import long_period as LP
from . import rules
from . import template as al
from . import scan_test as sas
from .uncertainties import ORIGIN_BRIGHT_GATE4, k_for_fit, read_table

RUNNER_NAMES = ['ru_P', 'ru_phi', 'ru_e', 'ru_chi2', 'ru_P2', 'ru_phi2', 'ru_e2', 'ru_chi2_2']
CHI2_FLAG = 1.5
CHI2_MAX = 2.0
CHI2NU5_MIN = 1.30                   # triage: fit an orbit if chi2_nu of the selected single-star solution exceeds this
MG_FIT_MAX = 22.0                    # drop solutions whose fitted parallax implies M_G >= 22 (no extinction)
PERSPECTIVE_DCHI2_MIN = 1.0          # correct for perspective acceleration if the correction is worth more than this in chi2
PLX_PMIN1, PLX_SNR_PMIN1 = 1000.0 / 500.0, 5.0      # P_min = 1 d inside 500 pc (five-parameter parallax), else 10 d
                                                    # (catalog v2; catalog v1 used 1000 / 300)
OPTIONS = dict(verbose=False, show_residuals=False, binned=True, ruwe_min=0.0, skip_acceleration=True,
               optimizer='periodogram_multistart_v2', reject_outlier='clip', clip_sigma=4.0, max_clipped=3, return_mask=True)
SCAN_WINDOWS = [(31.2, 31.8), (90.0, 92.7), (95.4, 96.8), (181.2, 184.6)]   # flag bit 8: 63 d/2, 1 yr/4, 1/(3.8/yr), 1 yr/2
JACK_FRAC_MIN, JACK_DLOGP = 0.7, 0.05
RESULT_NAMES = ['parallax_fitted_mas', 'sigma_parallax_mas', 'A_mas', 'sigma_A_mas', 'B_mas', 'sigma_B_mas', 'F_mas', 'sigma_F_mas',
                'G_mas', 'sigma_G_mas', 'period_days', 'sigma_period_days', 'phi_peri_rad', 'sigma_phi_peri_rad', 'eccentricity',
                'sigma_eccentricity', 'inclination_deg', 'a0_mas', 'sigma_a0_mas', 'visibility_periods', 'n_epochs',
                'F2_gaiamock_binned', 'ruwe5_gaiamock_binned']
THETA_NAMES = ['ra_offset_mas', 'dec_offset_mas', 'parallax_fitted_mas', 'pmra_masyr', 'pmdec_masyr', 'period_days', 'eccentricity',
               'phi_peri_rad', 'A_mas', 'B_mas', 'F_mas', 'G_mas']
# Gaia NSS order, by columns of the strict upper triangle: (0,1), (0,2), (1,2), ...
_CORR_J, _CORR_I = np.tril_indices(len(THETA_NAMES), -1)
_C = None


def c_funcs():
    global _C
    if _C is None:
        lib = gm.read_in_C_functions()
        if not hasattr(lib, 'run_astfit_v2_template'):
            raise RuntimeError('the compiled gaiamock library has no template search; rebuild gaiamock from this version')
        al._configure(lib)
        _C = lib
    return _C


def _vp(x):
    import ctypes
    return ctypes.c_void_p(x.ctypes.data)


# ------------------------------------------------------------------------------------------------- small pieces
def visibility_periods(t_ast_yr):
    '''number of groups of epochs separated by gaps of more than 4 d'''
    return int(np.sum(np.diff(t_ast_yr * 365.25) > 4) + 1) if len(t_ast_yr) else 0


def triage(t, psi, pf, y, e, template=None):
    '''(N_ep, visibility periods, chi2_nu of the single-star solution); e are the rescaled errors'''
    n = len(y); vis = visibility_periods(t)
    if n < 13 or vis < 12:
        return n, vis, np.nan
    chi2 = _single_chi2(t, psi, pf, y, e, template)
    return n, vis, chi2 / (n - 5 - int(template is not None))


def _single_chi2(t, psi, pf, y, e, template=None):
    """Single-star chi2 on the supplied epochs, including after orbit clipping."""
    s, c = np.sin(psi), np.cos(psi)
    X = np.column_stack([s, t*s, c, t*c, pf])
    if template is not None:
        X = np.column_stack([X, template])
    X /= e[:, None]
    r = y / e
    r = r - X @ np.linalg.lstsq(X, r, rcond=None)[0]
    return float(r @ r)


def _select(t, psi, pf, y, sigma, candidate, refit_sigma=None):
    """Select before clipping, using only the epochs in this fit."""
    n, vis, c5 = triage(t, psi, pf, y, sigma)
    z = np.nan
    if candidate is not None and n >= al.MIN_TRANSITS and vis >= 12:
        errors = sigma if refit_sigma is None else refit_sigma
        z = al.template_score(t, psi, pf, y, errors, candidate)
        if abs(z) >= al.Z_MIN:
            if refit_sigma is not None:
                c5 = triage(t, psi, pf, y, errors)[2]
            c6 = triage(t, psi, pf, y, errors, candidate)[2]
            return n, vis, c5, z, candidate, c6
    return n, vis, c5, z, None, c5


def perspective_dchi2(t, psi, pf, s, e):
    '''chi2 of the perspective correction s [mas] that a five-parameter fit leaves (e: rescaled errors)'''
    X = np.column_stack([np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), pf]) / e[:, None]; r = s / e
    r = r - X @ np.linalg.lstsq(X, r, rcond=None)[0]
    return float(r @ r)


def five_param(t, psi, pf, y, e):
    '''parallax and its uncertainty from the five-parameter solution (e: rescaled errors)'''
    if len(y) < 6:
        return np.nan, np.nan
    X = np.column_stack([np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), pf]) / e[:, None]
    try:
        C = np.linalg.inv(X.T @ X); mu = C @ (X.T @ (y / e))
        return float(mu[4]), float(np.sqrt(C[4, 4]))
    except np.linalg.LinAlgError:
        return np.nan, np.nan


def mass_function(a0_mas, period_days, parallax_mas):
    '''f_M = (a0 / parallax)^3 / (P / yr)^2 [Msun], NaN for a nonpositive parallax'''
    a, p, plx = np.broadcast_arrays(np.asarray(a0_mas, float), np.asarray(period_days, float), np.asarray(parallax_mas, float))
    valid = np.isfinite(a) & np.isfinite(p) & np.isfinite(plx) & (a >= 0) & (p > 0) & (plx > 0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        out = np.where(valid, (a / plx)**3 / (p / 365.25)**2, np.nan)
    out = np.where(np.isfinite(out), out, np.nan)
    return out.item() if not np.ndim(out) else out


CAMPBELL_NAMES = ['ra_offset_mas', 'dec_offset_mas', 'parallax_fitted_mas', 'pmra_masyr', 'pmdec_masyr', 'period_days', 'eccentricity',
                  't_periastron_days', 'a0_mas', 'inclination_deg', 'pos_ascending_node_deg', 'arg_periastron_deg']


def thiele_innes_jacobian(a0, inc, Omega, omega):
    '''d(A, B, F, G) / d(a0, inc, Omega, omega) [angles in rad], for gaiamock's convention of the Thiele-Innes elements'''
    cw, sw, cO, sO, ci, si = np.cos(omega), np.sin(omega), np.cos(Omega), np.sin(Omega), np.cos(inc), np.sin(inc)
    A, B = cw * cO - sw * sO * ci, cw * sO + sw * cO * ci
    F, G = -(sw * cO + cw * sO * ci), -(sw * sO - cw * cO * ci)
    return np.array([[A, a0 * sw * sO * si, a0 * (-cw * sO - sw * cO * ci), a0 * (-sw * cO - cw * sO * ci)],
                     [B, -a0 * sw * cO * si, a0 * (cw * cO - sw * sO * ci), a0 * (-sw * sO + cw * cO * ci)],
                     [F, a0 * cw * sO * si, -a0 * (-sw * sO + cw * cO * ci), -a0 * (cw * cO - sw * sO * ci)],
                     [G, -a0 * cw * cO * si, -a0 * (sw * cO + cw * sO * ci), -a0 * (cw * sO + sw * cO * ci)]])


def campbell_elements(theta, covariance=None):
    '''
    Campbell elements of a solution theta = (ra_offset, dec_offset, parallax, pmra, pmdec, P, e, phi_p, A, B, F, G), as in the DR4
    nss_two_body_orbit table, and their covariance by linear propagation of the covariance of theta.
    Returns (values, covariance) for CAMPBELL_NAMES: the five single-star parameters, P [d], e, the time of periastron
    t_periastron [d from J2017.5, in 0-P], the photocenter semimajor axis a0 [mas], and the inclination, position angle of the
    ascending node (0-180 deg) and argument of periastron (0-360 deg) [deg].
    At the best fit, the propagated covariance equals that of a final fit in Campbell elements (the model is the same; only the
    parameterization differs). It is ill-conditioned for nearly circular orbits (argument of periastron and t_periastron
    degenerate) and nearly face-on orbits (node and argument of periastron degenerate).
    '''
    theta = np.asarray(theta, float)
    a0, Om, om, inc = gm.get_Campbell_elements(*theta[8:12])
    P, phi = theta[5], theta[7] % (2 * np.pi)
    vals = np.r_[theta[:7], phi * P / (2 * np.pi), a0, np.degrees(inc), np.degrees(Om), np.degrees(om)]
    if covariance is None:
        return vals, None
    M = np.zeros((12, 12)); M[:7, :7] = np.eye(7)
    M[7, 5], M[7, 7] = phi / (2 * np.pi), P / (2 * np.pi)                   # t_periastron = phi_p P / (2 pi)
    D = thiele_innes_jacobian(a0, inc, Om, om)
    try:
        M[8:, 8:] = np.diag([1., 180 / np.pi, 180 / np.pi, 180 / np.pi]) @ np.linalg.inv(D)
    except np.linalg.LinAlgError:
        return vals, np.full((12, 12), np.nan)
    return vals, M @ np.asarray(covariance, float) @ M.T


def runner_up(t, psi, pf, y, e, pmin):
    '''the v2 period search over [pmin, 1e4] d, also returning the best solution at a period more than 5% from the best:
    (P, phi, e, chi2) of the best, then of the runner-up'''
    import ctypes
    a = [np.ascontiguousarray(x, dtype=float) for x in (t, psi, pf, y, e)]
    out = np.full(8, np.nan); Lo = np.array([pmin, 0., 0.]); Up = np.array([1e4, 2 * np.pi, .99])
    c_funcs().run_astfit_periodogram_multistart_v2_runner_up(*map(_vp, a), _vp(Lo), _vp(Up), _vp(out), ctypes.c_int(len(a[0])), ctypes.c_int(0))
    return out


def gap_of(P, chi2, ru_P, ru_chi2, ru_P2, ru_chi2_2):
    '''Delta chi2_alt (chi2 of the best solution at a different period minus that of the adopted one) and its period'''
    best = np.minimum(chi2, ru_chi2); sb = np.abs(np.log(ru_P / P)) <= .05
    return np.where(sb, ru_chi2_2 - best, ru_chi2 - chi2), np.where(sb, ru_P2, ru_P)


def long_search(t, psi, pf, y, e, P, chi2, fmin=1.5, pmax=2e4, template=None):
    '''chi2 of the best orbit with P >= fmin x P_fit minus chi2 of the adopted orbit, and its period (a diagnostic)'''
    import ctypes
    if fmin * P >= pmax:
        return np.nan, np.nan
    if template is not None:
        out = al._search(c_funcs(), t, psi, pf, y, e, template, fmin*P, pmax)
        return out[3] - chi2, out[0]
    a = [np.ascontiguousarray(x, float) for x in (t, psi, pf, y, e)]; out = np.full(8, np.nan)
    L = np.array([fmin * P, 0., 0.]); U = np.array([pmax, 2 * np.pi, .99])
    c_funcs().run_astfit_periodogram_multistart_v2(*map(_vp, a), _vp(L), _vp(U), _vp(out), ctypes.c_int(len(t)), ctypes.c_int(0))
    return out[3] - chi2, out[0]


def fill_parallax_bias(tentative_parallax_bias, phot_g_mean_mag, bp_rp):
    '''
    (bias, filled): the DR4 tentative_parallax_bias, or where DR4 gives none, the value the catalog adopts: the median bias of
    catalog solutions in the same 0.25 x 0.25 mag cell of G and BP-RP (cells with >= 20 solutions), else in the same 0.25 mag
    G bin, else the overall median.
    '''
    b = float(tentative_parallax_bias)
    if np.isfinite(b):
        return b, False
    t = _bias_table()
    G, c = float(phot_g_mean_mag), float(bp_rp)
    gi = int(np.clip(np.floor(((G if np.isfinite(G) else 0.) - 5) / .25), 0, 70))
    ci = int(np.clip(np.floor(((c if np.isfinite(c) else 0.) + .5) / .25), 0, 30))
    if np.isfinite(G) and np.isfinite(c) and (gi, ci) in t['cell']:
        return t['cell'][(gi, ci)], True
    if np.isfinite(G) and gi in t['gbin']:
        return t['gbin'][gi], True
    return t['overall'], True


_BIAS = None


def _bias_table():
    global _BIAS
    if _BIAS is None:
        r = read_table('parallax_bias_fill.csv')
        _BIAS = dict(cell={(int(g), int(c)): v for k, g, c, v in zip(r['kind'], r['gi'], r['ci'], r['median_bias_mas']) if k == 1},
                     gbin={int(g): v for k, g, v in zip(r['kind'], r['gi'], r['median_bias_mas']) if k == 2},
                     overall=float(r['median_bias_mas'][r['kind'] == 3][0]))
    return _BIAS


# ------------------------------------------------------------------------------------------------- the orbit fit
def fit_orbit(t, psi, pf, y, e, k, parallax_bias_mas, pmin, template=None, *, legacy_jacobian=False):
    '''
    The orbit with clipping and an optional, already selected template. e are the formal errors; they are multiplied by k.
    Returns the result dict and the boolean mask of the kept epochs (None unless an orbit was fitted).
    '''
    e = e * k
    out = dict(n_epochs=len(y), visibility_periods=visibility_periods(t), status='failed', parameters=np.full(12, np.nan))
    out.update(sas.defaults())
    for name in RESULT_NAMES + ['chi2_5', 'chi2_orbit', 'reduced_chi2_orbit', 'max_abs_residual_sigma', 'wrms_mas', 'parallax_corrected_mas',
                                'mass_function_msun', 'mass_function_uncorrected_msun']:
        out.setdefault(name, np.nan)
    out.update(search_boundary=False, uncertainty_valid=False, n_clipped=0., clipped_epochs='')
    out.update(covariance=np.full((12, 12), np.nan), covariance_campbell=np.full((12, 12), np.nan), t_periastron_days=np.nan,
               sigma_t_periastron_days=np.nan, sigma_inclination_deg=np.nan, pos_ascending_node_deg=np.nan, sigma_pos_ascending_node_deg=np.nan,
               arg_periastron_deg=np.nan, sigma_arg_periastron_deg=np.nan)
    keep = None
    try:
        assert all(np.isfinite(a).all() for a in (t, psi, pf, y, e)) and np.all(e > 0)
        if not len(y):
            out.update(status='no_accepted_epochs'); return out, None
        if len(y) < 13 or out['visibility_periods'] < 12:
            out.update(status='insufficient_coverage'); return out, None
        C = c_funcs()
        if template is not None:
            template = np.asarray(template, float)
            theta, alpha, joint, keep, sol, residual = al._fit_joint(C, t, psi, pf, y, e, template, pmin)
            cov = joint[:12, :12]
            std = np.sqrt(np.diag(joint))
            chi = residual @ residual
            nk = int(keep.sum())
            raw = triage(t, psi, pf, y, e)[2]
            out.update(template_alpha=alpha, sigma_template_alpha=std[12],
                       template_corr_vec=joint[12, :12] / (std[12]*std[:12]),
                       n_epochs=nk, F2_gaiamock_binned=gm.predict_F2_unbinned_data(chi/(nk-13), 13, nk),
                       ruwe5_gaiamock_binned=np.sqrt(gm.predict_reduced_chi2_unbinned_data(raw, 5, len(t))))
            out.update(dict(zip(RUNNER_NAMES, sol)))
            for i in (2, 5, 6, 7, 8, 9, 10, 11):
                out[THETA_NAMES[i]] = float(theta[i])
                key = 'sigma_parallax_mas' if i == 2 else 'sigma_' + THETA_NAMES[i]
                out[key] = float(std[i])
        else:
            res, keep = gm.fit_full_astrometric_cascade(
                t, psi, pf, y, e, C, P_min=pmin, legacy_jacobian=legacy_jacobian, **OPTIONS)
            res = np.asarray(res, dtype=float); keep = np.asarray(keep, bool)
            assert res.shape == (23,) and keep.shape == y.shape
        out['n_clipped'] = float((~keep).sum())
        out['clipped_epochs'] = ','.join(str(i) for i in np.flatnonzero(~keep))
        t, psi, pf, y, e = (a[keep] for a in (t, psi, pf, y, e))
        out['chi2_5'] = _single_chi2(t, psi, pf, y, e)
        if template is not None:
            out['chi2_6'] = _single_chi2(t, psi, pf, y, e, template[keep])
        else:
            args = dict(t_ast_yr=t, psi=psi, plx_factor=pf, ast_obs=y, ast_err=e, c_funcs=C)
            if res[0] == -1 and res[10] == -1:
                out.update(status='single_star', ruwe5_gaiamock_binned=float(res[1]), parallax_fitted_mas=float(res[2]), sigma_parallax_mas=float(res[3]),
                           parallax_corrected_mas=float(res[2] - parallax_bias_mas))
                return out, keep
            if np.all(res == 0):
                out['status'] = 'insufficient_coverage'; return out, keep
            if not (np.isfinite(res[[0, 2, 4, 6, 8, 10, 12, 14]]).all() and res[10] > 0):
                raise ValueError('nonfinite or unexpected orbital return')
            out.update({name: float(value) for name, value in zip(RESULT_NAMES, res)})
            chi, mu = gm.get_astrometric_chi2(**args, P=res[10], phi_p=res[12], ecc=res[14], reject_outlier=False)
            theta = np.array([mu[0], mu[2], mu[4], mu[1], mu[3], res[10], res[14], res[12], mu[7], mu[5], mu[8], mu[6]])
            np.testing.assert_allclose(theta[[2, 8, 9, 10, 11]], res[[0, 2, 4, 6, 8]], rtol=1e-8, atol=1e-8)
            residual = gm.get_astrometric_residuals_12par(**args, theta_array=theta, reject_outlier=False)
            np.testing.assert_allclose(np.sum(residual ** 2), chi, rtol=1e-7, atol=1e-5)
            a0 = float(gm.get_Campbell_elements(*theta[8:12])[0])
            errors_ok = np.isfinite(res[[1, 3, 5, 7, 9, 11, 13, 15, 18]]).all() and np.all(res[[1, 3, 5, 7, 9, 11, 13, 15, 18]] > 0)
            errors_ok = bool(errors_ok and np.isclose(a0, res[17], rtol=1e-7, atol=1e-9))
            # the covariance behind the uncertainties (the cascade's settings: binned, CCD-level statistics); its diagonal gives res[1::2]
            cov = gm.get_uncertainties_at_best_fit_binary_solution(
                t, psi, pf, y, e, theta, C, binned=OPTIONS['binned'], reject_outlier=False,
                return_covariance=True, legacy_jacobian=legacy_jacobian)[4]
        out['covariance'] = cov
        cvals, ccov = campbell_elements(theta, cov)
        sc = np.sqrt(np.diag(ccov)) if np.all(np.isfinite(ccov)) else np.full(12, np.nan)
        if template is not None:
            a0 = float(cvals[8])
            out.update(sigma_a0_mas=float(sc[8]), inclination_deg=float(cvals[9]))
            errors_ok = bool(np.isfinite(sc[8]) and sc[8] > 0 and np.isfinite(std).all() and np.all(std > 0))
        plx, P, ecc = theta[2], theta[5], theta[6]
        out.update(t_periastron_days=float(cvals[7]), sigma_t_periastron_days=float(sc[7]), sigma_inclination_deg=float(sc[9]),
                   pos_ascending_node_deg=float(cvals[10]), sigma_pos_ascending_node_deg=float(sc[10]),
                   arg_periastron_deg=float(cvals[11]), sigma_arg_periastron_deg=float(sc[11]), covariance_campbell=ccov)
        out.update(status='orbital' if errors_ok else 'orbital_uncertainty_invalid', parameters=theta, a0_mas=a0,
                   chi2_orbit=float(chi), reduced_chi2_orbit=float(chi / (len(y) - 12 - int(template is not None))),
                   max_abs_residual_sigma=float(np.max(np.abs(residual))), wrms_mas=float(np.sqrt(chi / np.sum(1 / e ** 2))),
                   parallax_corrected_mas=float(plx - parallax_bias_mas),
                   mass_function_msun=float(mass_function(a0, P, plx - parallax_bias_mas)),
                   mass_function_uncorrected_msun=float(mass_function(a0, P, plx)),
                   search_boundary=bool(P <= pmin * 1.0001 or P >= 9999 or ecc >= .9899),
                   uncertainty_valid=errors_ok)
        return out, keep
    except Exception as exc:
        out.update(status='failed', error='%s: %s' % (type(exc).__name__, exc))
        return out, None


def _significant_orbit(r, threshold=5.):
    return (r['status'] == 'orbital' and r['uncertainty_valid'] and not r['search_boundary']
            and r['a0_mas'] / r['sigma_a0_mas'] > threshold and r['parallax_fitted_mas'] / r['sigma_parallax_mas'] > threshold)


def _extension_candidate(r):
    # The v2.4 batch screened rounded sector results with small margins. Only
    # the subsequent refit is tested against the exact significance and chi2 cuts.
    return (_significant_orbit(r, threshold=4.9999)
            and 1.49999 <= r['reduced_chi2_orbit'] < 2.00001)


def fit_and_cut(t, psi, pf, y, e, k, parallax_bias_mas, source_id=0, *, template=None, chi2_max=CHI2_MAX,
                sample_long_period=True, legacy_jacobian=False):
    '''
    Steps 2-5 for a source that passed triage with the selected template or None. The orbit, basic cuts, scan-angle test,
    runner-up search, catalog rule and long-period sampling. e are formal errors.
    '''
    plx5, splx5 = five_param(t, psi, pf, y, e * k)
    pmin = 1.0 if (np.isfinite(plx5) and plx5 - parallax_bias_mas > PLX_PMIN1 and plx5 / splx5 > PLX_SNR_PMIN1) else 10.0
    r, keep = fit_orbit(t, psi, pf, y, e, k, parallax_bias_mas, pmin, template=template, legacy_jacobian=legacy_jacobian)
    r.update(parallax_5p_mas=plx5, sigma_parallax_5p_mas=splx5, p_min_days=pmin)
    for name in RUNNER_NAMES:
        r.setdefault(name, np.nan)
    r.update(gap=np.nan, runner_up_period=np.nan, D_long=np.nan, P_long=np.nan, long_period_flag=False, **dict.fromkeys(LP.COLUMNS, np.nan))
    r['first_pass'] = r['rule_A'] = r['rule_B'] = False
    if r['status'] != 'orbital':
        return r
    t, psi, pf, y, e = (a[keep] for a in (t, psi, pf, y, e)) if keep is not None else (t, psi, pf, y, e)
    es = e * k; P = r['period_days']
    r['first_pass'] = bool(_significant_orbit(r) and r['reduced_chi2_orbit'] < chi2_max)
    if not r['first_pass']:
        return r
    if template is not None:
        template = np.asarray(template)[keep]
        r['gap'] = r['ru_chi2_2'] - r['chi2_orbit']
        r['runner_up_period'] = r['ru_P2']
    else:
        r.update(dict(zip(RUNNER_NAMES, runner_up(t, psi, pf, y, es, pmin))))
        g, P2 = gap_of(*[np.array([r[c]], float) for c in ('period_days', 'chi2_orbit', 'ru_P', 'ru_chi2', 'ru_P2', 'ru_chi2_2')])
        r['gap'], r['runner_up_period'] = float(g[0]), float(P2[0])
    r.update(sas.evaluate(t, psi, pf, y, es, r['parameters'], gm, c_funcs(), expected_chi2=r['chi2_orbit'], template=template))
    for lab in 'AB':
        r['rule_' + lab] = bool(rules.passes(lab, *[np.array([r[c]], float) for c in ('period_days', 'scan_angle_delta_bic', 'scan_angle_delta_bic_h3',
                                                                                     'gap', 'runner_up_period', 'sigma_period_days')])[0])
    if sample_long_period and r['rule_A'] and P > LP.P_MIN_SAMPLE:
        r['D_long'], r['P_long'] = long_search(t, psi, pf, y, es, P, r['chi2_orbit'], template=template)
        th = r['parameters']
        try:
            r.update(LP.sample_orbit(t, psi, pf, y, es, P, th[7], th[6], r['chi2_orbit'], c_funcs(),
                                     source_id=int(source_id), bias=parallax_bias_mas, template=template))
        except Exception as exc:
            r['lp_error'] = type(exc).__name__
        r['long_period_flag'] = bool(LP.long_period_flag(P, r['lp_a0_over_error']))
    return r


# ------------------------------------------------------------------------------------------------- flags and jackknife
def jackknife(t, psi, plx_factor, ast_obs, ast_err, k, parallax_bias_mas, period_days, source_id=0,
              *, candidate=None, phot_g_mean_mag=None, chi2_max=CHI2_FLAG, legacy_jacobian=False):
    '''
    Leave-one-visibility-period-out refits (groups of epochs separated by > 4 d) with the full recipe of fit_and_cut.
    Pass the full candidate template, even for an ordinary fit, to repeat model selection for each omission.
    A refit recovers the orbit if it is orbital, passes the basic cuts and the catalog rule, and its period is within
    0.05 dex of period_days. Returns (jack_frac, n_visits). Use chi2_max=2 for the bit-32 extension, 1.5 otherwise.
    '''
    arr = [np.asarray(a, float) for a in (t, psi, plx_factor, ast_obs, ast_err)]
    tt = arr[0]; ts = np.sort(tt)
    gs = np.concatenate([[0], np.cumsum(np.diff(ts * 365.25) > 4)])
    groups = gs[np.argsort(np.argsort(tt, kind='stable'), kind='stable')]
    n = int(groups.max() + 1)
    # v2.3 kept the original fit_and_cut jackknives for ordinary fits if no
    # omission selected the template. All other cases rerun the full selection.
    use = np.zeros(n, dtype=bool)
    full_selection = chi2_max > CHI2_FLAG
    if candidate is not None:
        candidate = np.asarray(candidate, float)
        full_selection |= abs(al.template_score(*arr[:4], arr[4]*k, candidate)) >= al.Z_MIN
        for g in range(n):
            m = groups != g
            z = al.template_score(*(a[m] for a in arr[:4]), arr[4][m]*k, candidate[m])
            use[g] = abs(z) >= al.Z_MIN
        full_selection |= bool(use.any())
    ok = []
    for g in range(n):
        m = groups != g
        sub = [a[m] for a in arr]
        selected = candidate[m] if use[g] else None
        if full_selection and not triage(*sub[:4], sub[4]*k, selected)[2] > CHI2NU5_MIN:
            ok.append(False)
            continue
        x = fit_and_cut(*sub, k, parallax_bias_mas, source_id, template=selected,
                        chi2_max=chi2_max, sample_long_period=False, legacy_jacobian=legacy_jacobian)
        recovered = x['status'] == 'orbital' and x['rule_A'] and abs(np.log10(x['period_days'] / period_days)) < JACK_DLOGP
        if recovered and full_selection and phot_g_mean_mag is not None:
            recovered = phot_g_mean_mag + 5*np.log10(x['parallax_fitted_mas']/100.) < MG_FIT_MAX
        ok.append(bool(recovered))
    return float(np.mean(ok)), n


def flag_bits(r, jack_frac=np.nan, ipd_frac_multi_peak=None):
    '''
    The catalog flag bits of a catalog solution r (a dict with period_days, mass_function_msun, parallax_fitted_mas,
    sigma_parallax_mas, long_period_flag, reduced_chi2_orbit), with the flag names of the catalog paper:
      1  jackknife              f_M > 1 and jackknife fraction < 0.7 (or not computed)
      2  multi-peak             f_M > 1 and ipd_frac_multi_peak >= 5 (or missing, NaN or negative); not set if
                                ipd_frac_multi_peak is None
      4  long-period            long_period_flag
      8  scanning-law           P_orb in a scanning-law window (31.2-31.8, 90.0-92.7, 95.4-96.8, 181.2-184.6 d)
      16 parallax-significance  parallax/sigma <= max(5, 500 (P_orb/d)^(-2/3))
      32 high-chi2              reduced orbital chi2 >= 1.5
    '''
    P, fm = float(r['period_days']), float(r['mass_function_msun'])
    big = fm > 1
    with np.errstate(invalid='ignore', divide='ignore'):
        b1 = big and not (float(jack_frac) >= JACK_FRAC_MIN - 1e-6)
        b2 = big and ipd_frac_multi_peak is not None and not (0 <= float(ipd_frac_multi_peak) < 5)
        b8 = any(lo < P < hi for lo, hi in SCAN_WINDOWS)
        b16 = bool(float(r['parallax_fitted_mas']) / float(r['sigma_parallax_mas']) <= max(5., 500. * P ** (-2. / 3.)))
    b32 = r.get('reduced_chi2_orbit', np.nan) >= CHI2_FLAG
    return int(1 * b1 + 2 * b2 + 4 * bool(r['long_period_flag']) + 8 * b8 + 16 * b16 + 32 * b32)


# ------------------------------------------------------------------------------------------------- one source, end to end
def fit_catalog_solution(t_ast_yr, psi, plx_factor, ast_obs, ast_err, phot_g_mean_mag, bp_rp, tentative_parallax_bias,
                         source_id=0, ipd_frac_multi_peak=None, k=None, run_jackknife='auto', perspective=None, transit_id=None,
                         *, legacy_jacobian=False):
    '''
    Fit one source as for OpenOrbit v2.4 and return the fit and selection diagnostics as a dict.

    t_ast_yr, psi, plx_factor, ast_obs, ast_err: epoch astrometry from gaiamock.dr4.epochs.reduce_epoch_astrometry (ast_err
        are the formal errors; they are multiplied by k here). As in the catalog, reduce sources with G < 6 with gate4=True:
        k at G < 6 is calibrated on such epochs. At G >= 6, the template screen, joint fits, bit-32 refits and
        jackknives use the stored float32 scale. The original ordinary fits use the full-precision scale.
    transit_id: integer transit IDs aligned with the time-sorted epochs. Pass the IDs from reduce_epoch_astrometry
        to apply the catalog template test. Leaving them out selects the ordinary five- and twelve-parameter models.
    phot_g_mean_mag, bp_rp, tentative_parallax_bias: from DR4 gaia_source (NaN if missing). k(G, BP-RP) follows from G and
        BP-RP unless k is given. A supplied k is used unchanged. A missing bias is zero during the period search
        and long-period sampling. The catalog fallback is applied to the reported parallax and mass function.
    source_id: seeds the long-period posterior sampling (the catalog uses the source_id, so pass it to reproduce lp_*).
    ipd_frac_multi_peak: from gaia_source, for flag bit 2 (NaN if missing there, which sets the bit for f_M > 1, as in the
        catalog); None (the default, e.g. for simulated sources) means no image-parameter information: bit 2 is not set.
    run_jackknife: 'auto' runs the jackknife (about 30x the cost of one fit) for catalog solutions with f_M > 1, as the catalog
        does; True or False to force it.
    perspective: None, or dict(parallax, pmra, pmdec, radial_velocity) from gaia_source (gaiamock.dr4.epochs.perspective_inputs:
        the radial velocity AGIS used if nonzero, else a DR4 radial velocity with an error < 5 km/s). The epochs are
        then corrected for perspective acceleration (epochs.perspective_correction) if the correction is worth more than
        PERSPECTIVE_DCHI2_MIN = 1 in chi2 after a five-parameter fit (result keys perspective_dchi2, perspective_corrected).
        Set PERSPECTIVE_DCHI2_MIN = 0 to always correct.

    legacy_jacobian: True reproduces the fixed-step derivatives of ordinary OpenOrbit v2.4 fits, including
        refits and jackknife trials. The default analytic derivatives can change uncertainties, cuts and flags
        for poorly constrained long periods. Template fits always use analytic derivatives.

    Main keys: status, in_catalog (= first_pass and rule_A and finite G and M_G_fit < MG_FIT_MAX), first_pass (passes the basic cuts), rule_A,
    M_G_fit (G + 5 log10(parallax_fitted_mas / 100), before parallax bias correction), period_days,
    eccentricity, a0_mas, a0_over_error, parallax_fitted_mas, parallax_over_error, parallax_bias_mas,
    parallax_corrected_mas, mass_function_msun, flag_bits, flag. The flag keys are present for catalog solutions only.
    Other results include
      template_z           signed Z before clipping, NaN if unevaluated
      template_used        whether the single-star and orbital models include the template
      triage_chi2_dof      reduced chi2 of the selected single-star model before clipping (chi2_5_dof is always 5p)
      chi2_6               single-star chi2 with the template on the retained epochs, NaN for ordinary fits
      template_alpha       signed amplitude of the template in the orbit fit, with sigma_template_alpha
      template_corr_vec    correlations of alpha with the 12 parameters in THETA_NAMES order
      parameters           the 12 fitted parameters THETA_NAMES (ra_offset, dec_offset, parallax, pmra, pmdec, P, e, phi_p, A, B, F, G)
      covariance           their 12 x 12 covariance, marginalized over alpha if fitted. The uncertainties sigma_* use
                           the Gauss-Newton covariance, inflated according to the goodness of fit (gaiamock's NSS-like factor)
      corr_vec             66 correlations packed in OpenOrbit order, by columns of the strict upper triangle.
                           The offset and proper-motion uncertainties are named sigma_theta_* as in the FITS table.
      Campbell elements    t_periastron_days, inclination_deg, pos_ascending_node_deg, arg_periastron_deg and their sigma_*, and
                           covariance_campbell for CAMPBELL_NAMES (angles in degrees); see campbell_elements()
      keep                 the epochs used after clipping
    '''
    start = time.process_time()
    arr = [np.ascontiguousarray(np.asarray(a, float)) for a in (t_ast_yr, psi, plx_factor, ast_obs, ast_err)]
    if any(a.ndim != 1 or a.shape != arr[0].shape for a in arr):
        raise ValueError('Expected aligned one-dimensional epoch arrays')
    if phot_g_mean_mag is None:
        phot_g_mean_mag = np.nan
    if bp_rp is None:
        bp_rp = np.nan
    if k is None:
        k, k_origin = k_for_fit(phot_g_mean_mag, bp_rp)
        # The original survey fits used the interpolated double. The template screen,
        # later refits and visit omissions read k back from the float32 sector files.
        # The separate bright-star batch read its original gate-4 metadata instead.
        refit_k = k if k_origin == ORIGIN_BRIGHT_GATE4 else float(np.float32(k))
    else:
        k, k_origin = float(k), 7
        refit_k = k
    bias, bias_missing = fill_parallax_bias(tentative_parallax_bias, phot_g_mean_mag, bp_rp)
    p_dchi2, p_corr = np.nan, False
    if perspective is not None and len(arr[0]) >= 6:
        from .epochs import perspective_correction
        s = perspective_correction(arr[0], arr[1], arr[2], **perspective)
        if np.all(np.isfinite(s)):
            p_dchi2 = perspective_dchi2(arr[0], arr[1], arr[2], s, arr[4] * k)
            if p_dchi2 > PERSPECTIVE_DCHI2_MIN:
                arr[3] = arr[3] - s; p_corr = True
    has_g = bool(np.isfinite(phot_g_mean_mag))
    candidate = None
    if transit_id is not None and len(arr[0]) >= al.MIN_TRANSITS:
        candidate = al.field_template(arr[0], transit_id, bp_rp)
    refit_sigma = arr[4]*refit_k if candidate is not None and refit_k != k else None
    n, vis, c5, z, selected, reduced = _select(*arr[:4], arr[4]*k, candidate, refit_sigma)
    if selected is not None:
        k = refit_k
    covered = n >= 13 and vis >= 12
    r = dict(source_id=int(source_id), k=k, k_origin=k_origin, bias_missing=bias_missing, chi2_5_dof=c5,
             triage_chi2_dof=reduced, triage_pass=bool(has_g and covered and reduced > CHI2NU5_MIN),
             template_used=selected is not None, template_z=z, template_alpha=np.nan, sigma_template_alpha=np.nan,
             template_corr_vec=np.full(12, np.nan), chi2_6=np.nan, perspective_dchi2=p_dchi2, perspective_corrected=p_corr)
    if not r['triage_pass']:
        status = 'insufficient_coverage' if not covered else 'below_triage'
        r.update(status=status if has_g else 'missing_g', n_epochs=n, visibility_periods=vis, first_pass=False,
                 rule_A=False, in_catalog=False, parameters=np.full(12, np.nan))
        return r
    # the catalog fit uses a zero bias where DR4 gives none (v1) and fills it afterwards (v1.1): mass functions are then updated,
    # the long-period posterior percentiles of f_M (lp_fm_*) are not
    fit_bias = 0. if bias_missing else bias
    # Preserve the original ordinary solutions below 1.5. Only candidates for the
    # extension need a second search. Defer scan tests and sampling until then.
    limit = CHI2_FLAG if k != refit_k else CHI2_MAX
    x = fit_and_cut(*arr, k, fit_bias, source_id, template=selected, chi2_max=limit, legacy_jacobian=legacy_jacobian)
    if k != refit_k and not x['rule_A'] and (p_corr or _extension_candidate(x)):
        # The extension cannot replace an earlier solution or add a new one below 1.5.
        refit = fit_and_cut(*arr, refit_k, fit_bias, source_id, legacy_jacobian=legacy_jacobian)
        if refit.get('reduced_chi2_orbit', np.nan) >= CHI2_FLAG:
            x = refit
            c5 = triage(*arr[:4], arr[4]*refit_k)[2]
            r.update(k=refit_k, chi2_5_dof=c5, triage_chi2_dof=c5, triage_pass=bool(c5 > CHI2NU5_MIN))
    r.update(x)
    with np.errstate(invalid='ignore', divide='ignore'):
        r['M_G_fit'] = float(phot_g_mean_mag) + 5 * np.log10(r['parallax_fitted_mas'] / 100.) if r['status'].startswith('orbital') else np.nan
    r['in_catalog'] = bool(r['triage_pass'] and r['first_pass'] and r['rule_A'] and r['M_G_fit'] < MG_FIT_MAX)
    r['parallax_bias_mas'] = bias
    if r['status'].startswith('orbital'):
        r['parallax_corrected_mas'] = r['parallax_fitted_mas'] - bias
        r['mass_function_msun'] = mass_function(r['a0_mas'], r['period_days'], r['parallax_corrected_mas'])
        with np.errstate(invalid='ignore', divide='ignore'):
            r['a0_over_error'] = r['a0_mas'] / r['sigma_a0_mas']
            r['parallax_over_error'] = r['parallax_fitted_mas'] / r['sigma_parallax_mas']
        cov = r['covariance']
        with np.errstate(invalid='ignore', divide='ignore'):
            std = np.sqrt(np.diag(cov))
            r['corr_vec'] = cov[_CORR_I, _CORR_J] / (std[_CORR_I] * std[_CORR_J])
        for j, name in enumerate(THETA_NAMES[:5]):
            if name != 'parallax_fitted_mas':
                r['theta_' + name] = float(r['parameters'][j])
                r['sigma_theta_' + name] = float(std[j])
    if r['in_catalog']:
        jk = run_jackknife if run_jackknife != 'auto' else bool(r['mass_function_msun'] > 1)
        r['jackknifed'] = bool(jk)
        r['jack_frac'], r['jack_n_visits'] = np.nan, -1
        if jk:
            # The original sample kept its 1.5 limit. Only the extension used 2.0 in omissions.
            limit = CHI2_MAX if r['reduced_chi2_orbit'] >= CHI2_FLAG else CHI2_FLAG
            r['jack_frac'], r['jack_n_visits'] = jackknife(*arr, refit_k, fit_bias, r['period_days'], source_id,
                                                           candidate=candidate, phot_g_mean_mag=phot_g_mean_mag, chi2_max=limit,
                                                           legacy_jacobian=legacy_jacobian)
        r['flag_bits'] = flag_bits(r, r['jack_frac'], ipd_frac_multi_peak)
        r['flag'] = 'suspicious' if r['flag_bits'] > 0 else 'ok'
    keep = np.ones(len(arr[0]), bool)
    if r.get('clipped_epochs'):
        keep[[int(i) for i in r['clipped_epochs'].split(',')]] = False
    r['keep'] = keep
    r['cpu_seconds'] = time.process_time() - start
    return r


def fit_source(source_id, run_jackknife='auto', verbose=True, *, legacy_jacobian=False):
    '''
    Download the DR4 epoch astrometry and gaia_source row of one source from the ESA archive, reduce the epochs (with the
    gate-4 rule if G < 6, as the catalog), and fit them as for the catalog (with the perspective-acceleration rule). Returns (result dict of fit_catalog_solution,
    epochs dict, gaia_source dict). Set legacy_jacobian=True to replay the v2.4 uncertainty calculation.
    '''
    from .epochs import download_epoch_astrometry, query_gaia_source, reduce_epoch_astrometry, perspective_inputs, GATE4_G_MAX
    gs = query_gaia_source(source_id)
    gate4 = bool(np.isfinite(gs['phot_g_mean_mag']) and gs['phot_g_mean_mag'] < GATE4_G_MAX)
    ep = reduce_epoch_astrometry(download_epoch_astrometry(source_id), gate4=gate4)
    if verbose:
        print('%d: %d transits, %d accepted epochs (%s)%s' % (source_id, sum(ep['reasons'].values()), len(ep['t_ast_yr']),
                                                            ', '.join('%s %d' % kv for kv in ep['reasons'].items()),
                                                            '; gate-4 rule: %d CCDs accepted' % ep['n_gate4_ccds'] if gate4 else ''))
    r = fit_catalog_solution(ep['t_ast_yr'], ep['psi'], ep['plx_factor'], ep['ast_obs'], ep['ast_err'], gs['phot_g_mean_mag'], gs['bp_rp'],
                             gs['tentative_parallax_bias'], source_id=source_id, ipd_frac_multi_peak=gs['ipd_frac_multi_peak'],
                             run_jackknife=run_jackknife, perspective=perspective_inputs(gs), transit_id=ep['transit_id'],
                             legacy_jacobian=legacy_jacobian)
    return r, ep, gs
