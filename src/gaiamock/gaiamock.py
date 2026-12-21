import numpy as np
import matplotlib.pyplot as plt
import os 
import ctypes 
from astropy.table import Table
import healpy as hp
import joblib
from .data import data_path

def al_uncertainty_per_ccd_interp(G):
    '''
    This gives the uncertainty *per CCD* (not per FOV transit), taken from Fig 3 of https://arxiv.org/abs/2206.05439
    This is the "EDR3 adjusted" line from that Figure, which is already inflated compared to the formal uncertainties.
    '''
    G_vals =    [ 4,    5,   6,     7,   8.2,  8.4, 10,    11,    12,  13,    14,   15,   16,   17,   18,   19,  20]
    sigma_eta = [0.4, 0.35, 0.15, 0.17, 0.23, 0.13,0.13, 0.135, 0.125, 0.13, 0.15, 0.23, 0.36, 0.63, 1.05, 2.05, 4.1]
    return np.interp(G, G_vals, sigma_eta)


def read_in_C_functions():
    '''
    this function reads in compiled functions from kepler_solve_astrometry.so 
    '''
    script_dir = os.path.dirname(__file__)
    compiled_path = os.path.join(script_dir, 'kepler_solve_astrometry.so')
    multistart_compiled_path = os.path.join(script_dir, 'kepler_solve_astrometry_multistart.so')
    if os.path.exists(compiled_path):
        c_funcs = ctypes.CDLL(compiled_path)
    elif os.path.exists(multistart_compiled_path):
        c_funcs = ctypes.CDLL(multistart_compiled_path)
    else:
        raise ValueError('You need to compile kepler_solve_astrometry.c!')
    if hasattr(c_funcs, 'get_chi2_astrometry_fast'):
        c_funcs.get_chi2_astrometry_fast.restype = ctypes.c_double
    return c_funcs
    
def get_astrometric_chi2(t_ast_yr, psi, plx_factor, ast_obs, ast_err, P, phi_p, ecc, c_funcs, reject_outlier=False, 
    parallax_priors = (None, -1)):
    '''
    Solve the linear astrometric parameters for fixed nonlinear orbital parameters.

    The inputs t_ast_yr, psi, plx_factor, ast_obs, and ast_err are the 1D epoch
    astrometry arrays. P, phi_p, and ecc are the fixed nonlinear orbital
    parameters. c_funcs comes from read_in_C_functions().

    If parallax_priors[0] is not None and reject_outlier is False, a Gaussian
    parallax prior parallax_priors[0] +/- parallax_priors[1] is included in the
    linear solve. If reject_outlier is True, the drop-one C objective is used and
    the parallax prior is not applied.

    Returns:
        chi2: best-fit chi2 for the selected objective.
        mu: nine linear parameters
            (ra_off, pmra, dec_off, pmdec, parallax, B, G, A, F).
    '''
    t_ast_yr_double = t_ast_yr.astype(np.double)
    psi_double = psi.astype(np.double)
    plx_factor_double = plx_factor.astype(np.double)
    ast_obs_double = ast_obs.astype(np.double)
    ast_err_double = ast_err.astype(np.double)
    chi2_array = np.empty(10, dtype = np.double)
    
    if reject_outlier:
        c_funcs.get_chi2_astrometry_reject_outliers(ctypes.c_int(len(t_ast_yr)), ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_double(P), ctypes.c_double(phi_p), ctypes.c_double(ecc), ctypes.c_void_p(chi2_array.ctypes.data))
    else:
        if parallax_priors[0] is None:
            c_funcs.get_chi2_astrometry(ctypes.c_int(len(t_ast_yr)), ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_double(P), ctypes.c_double(phi_p), ctypes.c_double(ecc), ctypes.c_void_p(chi2_array.ctypes.data))
        else:
            c_funcs.get_chi2_astrometry_parallax_prior(ctypes.c_int(len(t_ast_yr)), ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_double(P), ctypes.c_double(phi_p), ctypes.c_double(ecc), ctypes.c_double(parallax_priors[0]), ctypes.c_double(parallax_priors[1]), ctypes.c_void_p(chi2_array.ctypes.data))
            
        
    chi2 = chi2_array[0]
    mu = chi2_array[1:] # ra_off, pmra, dec_off, pmdec, plx, B, G, A, F
    
    return chi2, mu
    

def get_astrometric_residuals_12par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta_array, c_funcs, reject_outlier=False):
    '''
    Calculate normalized residuals for a 12-parameter Thiele-Innes solution.

    This function takes arrays of astrometric data (t_ast_yr, psi, plx_factor,
    ast_obs, ast_err), predicts the epoch astrometry, and returns
    (model - data) / ast_err from the compiled C function in
    kepler_solve_astrometry.so.

    theta_array = (ra_off, dec_off, parallax, pmra, pmdec, period, ecc, phi_p, A, B, F, G); should be a numpy array.
    c_funcs comes from read_in_C_functions()
    if reject_outlier is True, the largest absolute residual is set to zero.
    '''
    t_ast_yr_double = t_ast_yr.astype(np.double)
    psi_double = psi.astype(np.double)
    plx_factor_double = plx_factor.astype(np.double)
    ast_obs_double = ast_obs.astype(np.double)
    ast_err_double = ast_err.astype(np.double)
    theta_array_double = theta_array.astype(np.double)
    
    resid_array = np.zeros(len(t_ast_yr), dtype = np.double)
    
    c_funcs.get_residual_array_12par_solution(ctypes.c_int(len(t_ast_yr)), ctypes.c_void_p(t_ast_yr_double.ctypes.data), 
        ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data),  ctypes.c_void_p(theta_array_double.ctypes.data), ctypes.c_void_p(resid_array.ctypes.data))
        
    if reject_outlier:
        resid_array[np.argmax(np.abs(resid_array))] = 0
    return np.array(resid_array)


def get_astrometric_residuals_12par_campbell(t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta_array, c_funcs, reject_outlier=False):
    '''
    Calculate normalized residuals for a 12-parameter Campbell-element solution.

    This function takes arrays of astrometric data (t_ast_yr, psi, plx_factor,
    ast_obs, ast_err), predicts the epoch astrometry, and returns
    (model - data) / ast_err from the compiled C function in
    kepler_solve_astrometry.so.

    theta_array = (ra_off, dec_off, parallax, pmra, pmdec, period, ecc, phi_p, w, Omega, a0_mas, inc); should be a numpy array. w, Omega, and inc are all in radians. 
    c_funcs comes from read_in_C_functions()
    if reject_outlier is True, the largest absolute residual is set to zero.
    '''
    t_ast_yr_double = t_ast_yr.astype(np.double)
    psi_double = psi.astype(np.double)
    plx_factor_double = plx_factor.astype(np.double)
    ast_obs_double = ast_obs.astype(np.double)
    ast_err_double = ast_err.astype(np.double)
    theta_array_double = theta_array.astype(np.double)
    
    resid_array = np.zeros(len(t_ast_yr), dtype = np.double)
    
    c_funcs.get_residual_array_12par_solution_campbell(ctypes.c_int(len(t_ast_yr)), ctypes.c_void_p(t_ast_yr_double.ctypes.data), 
        ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data),  ctypes.c_void_p(theta_array_double.ctypes.data), ctypes.c_void_p(resid_array.ctypes.data))
        
    if reject_outlier:
        resid_array[np.argmax(np.abs(resid_array))] = 0
    return np.array(resid_array)


def fit_orbital_solution_nonlinear(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, 
    L = np.array([10, 0, 0]), U = np.array([1e4, 2*np.pi, 0.99]), reject_outlier=False,
    optimizer="periodogram_multistart_v2", clip_sigma=6.0, max_clipped=2, return_mask=False):
    '''
    Fit the nonlinear orbital parameters (P, phi_p, e) for epoch astrometry.

    t_ast_yr, psi, plx_factor, ast_obs, ast_err are the epoch astrometry arrays.
    c_funcs is the compiled C library returned by read_in_C_functions().
    L and U give lower and upper bounds for (P, phi_p, e), with P in days and
    angles in radians.

    optimizer:
        "periodogram_multistart_v2" is the default. It uses a periodogram grid
        uniform in frequency, seeds from the deepest periodogram minima (plus
        their neighbouring frequencies, harmonics, and long-period anchors
        down to a quarter of the time baseline), an eccentric grid at each
        seed period (ranked with an approximate chi2 from tabulated Kepler
        solutions, with the best cells rescored exactly), Levenberg-Marquardt
        in (ln P, e cos phi_p, e sin phi_p) from the best starts, and a final
        Nelder-Mead polish. This broader search is more reliable for eccentric
        orbits and periods comparable to the baseline, and is faster than
        "periodogram_multistart".
        "periodogram_multistart_v2_nm" is the same search with Nelder-Mead
        from every start (the v2 behaviour before Levenberg-Marquardt was
        added; slower, kept for reference).
        "periodogram_multistart" uses the previous search: a C linear
        circular-orbit periodogram to choose period starts before the eccentric
        scan and Nelder-Mead polish, with the grid_70pct_nm_loose settings.
        "periodogram_multistart_full" uses the original denser periodogram grid
        and tighter Nelder-Mead tolerances.
        "periodogram_multistart_gsl" is the same search as
        "periodogram_multistart", but with every chi2 evaluated through the
        original GSL normal-equation code (slower; kept for reference).
        "annealing" uses the original adaptive simulated annealing optimizer.
        "multistart" uses the deterministic C grid/multistart optimizer and
        requires a compiled C library with run_astfit_grid_multistart().

    Omitting optimizer, passing None, or using "default" selects
    "periodogram_multistart_v2". No search guarantees the global minimum.

    reject_outlier:
        False (default): every epoch is used.
        True: the optimizer minimizes the drop-one objective: for each
        likelihood call, the largest-residual epoch is ignored. This is a
        different objective from the full chi2, not just post-fit clipping.
        "clip" (periodogram_multistart_v2 only): fit all epochs, then clip
        epochs whose whitened residual exceeds clip_sigma (default 6) times
        max(1, 1.4826 * median absolute residual of the kept epochs), and
        search again on the kept epochs; repeated up to 4 times, and a
        clipped epoch returns if it fits a later orbit. At most max_clipped
        epochs (default 2) are removed: if more would be, the plain fit to
        all epochs is returned. With no outliers, the result is the plain fit.

    Returns
    -------
    numpy.ndarray
        Best-fit nonlinear parameters (P, phi_p, e). If return_mask is True,
        returns (parameters, keep), where keep is a boolean array marking the
        epochs used (all True unless reject_outlier="clip").
    '''

    t_ast_yr_double = t_ast_yr.astype(np.double)
    psi_double = psi.astype(np.double)
    plx_factor_double = plx_factor.astype(np.double)
    ast_obs_double = ast_obs.astype(np.double)
    ast_err_double = ast_err.astype(np.double)
    L_double = L.astype(np.double)
    U_double = U.astype(np.double)
    
    optimizer = "periodogram_multistart_v2" if optimizer is None else optimizer.lower()

    clip = isinstance(reject_outlier, str)
    if clip and reject_outlier.lower() != "clip":
        raise ValueError('reject_outlier must be False, True, or "clip".')
    if clip:
        if optimizer not in ("periodogram_multistart_v2", "v2", "default"):
            raise ValueError('reject_outlier="clip" is only available with optimizer="periodogram_multistart_v2".')
        results_array = np.empty(5, dtype = np.double)
        keep = np.empty(len(t_ast_yr), dtype = np.double)
        c_funcs.run_astfit_periodogram_multistart_v2_clip(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_void_p(keep.ctypes.data), ctypes.c_double(clip_sigma), ctypes.c_int(int(max_clipped)))
        return (results_array[:3], keep > 0.5) if return_mask else results_array[:3]
    if return_mask:
        return fit_orbital_solution_nonlinear(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, L=L, U=U, reject_outlier=reject_outlier, optimizer=optimizer), np.ones(len(t_ast_yr), dtype=bool)

    if optimizer in ("annealing", "simulated_annealing"):
        results_array = np.empty(3, dtype = np.double)
        if reject_outlier:
            c_funcs.run_astfit_reject_outlier(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)))    
        else:
            c_funcs.run_astfit(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)))    
        return results_array

    if optimizer in ("multistart", "grid_multistart", "grid"):
        if not hasattr(c_funcs, "run_astfit_grid_multistart"):
            raise ValueError('optimizer="multistart" requires a compiled C library with run_astfit_grid_multistart().')
        results_array = np.empty(4, dtype = np.double)
        c_funcs.run_astfit_grid_multistart(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_int(1 if reject_outlier else 0))
        return results_array[:3]

    if optimizer in ("periodogram_multistart", "periodogram", "pg_multistart", "fast", "grid_70pct_nm_loose"):
        if not hasattr(c_funcs, "run_astfit_periodogram_multistart"):
            raise ValueError('optimizer="periodogram_multistart" requires a compiled C library with run_astfit_periodogram_multistart().')
        results_array = np.empty(4, dtype = np.double)
        c_funcs.run_astfit_periodogram_multistart(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_int(1 if reject_outlier else 0))
        return results_array[:3]

    if optimizer in ("periodogram_multistart_full", "periodogram_full", "pg_multistart_full", "full"):
        if not hasattr(c_funcs, "run_astfit_periodogram_multistart_full"):
            raise ValueError('optimizer="periodogram_multistart_full" requires a compiled C library with run_astfit_periodogram_multistart_full().')
        results_array = np.empty(4, dtype = np.double)
        c_funcs.run_astfit_periodogram_multistart_full(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_int(1 if reject_outlier else 0))
        return results_array[:3]

    if optimizer in ("periodogram_multistart_v2", "v2", "default"):
        if not hasattr(c_funcs, "run_astfit_periodogram_multistart_v2"):
            raise ValueError('optimizer="periodogram_multistart_v2" requires a compiled C library with run_astfit_periodogram_multistart_v2().')
        results_array = np.empty(4, dtype = np.double)
        c_funcs.run_astfit_periodogram_multistart_v2(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_int(1 if reject_outlier else 0))
        return results_array[:3]

    if optimizer in ("periodogram_multistart_v2_nm", "v2_nm"):
        if not hasattr(c_funcs, "run_astfit_periodogram_multistart_v2_nm"):
            raise ValueError('optimizer="periodogram_multistart_v2_nm" requires a compiled C library with run_astfit_periodogram_multistart_v2_nm().')
        results_array = np.empty(4, dtype = np.double)
        c_funcs.run_astfit_periodogram_multistart_v2_nm(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_int(1 if reject_outlier else 0))
        return results_array[:3]

    if optimizer in ("periodogram_multistart_gsl", "periodogram_gsl"):
        if not hasattr(c_funcs, "run_astfit_periodogram_multistart_gsl"):
            raise ValueError('optimizer="periodogram_multistart_gsl" requires a compiled C library with run_astfit_periodogram_multistart_gsl().')
        results_array = np.empty(4, dtype = np.double)
        c_funcs.run_astfit_periodogram_multistart_gsl(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data),  ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_int(1 if reject_outlier else 0))
        return results_array[:3]

    raise ValueError('optimizer must be "periodogram_multistart", "periodogram_multistart_full", "periodogram_multistart_v2", "periodogram_multistart_v2_nm", "periodogram_multistart_gsl", "annealing", or "multistart".')
    
    
def fit_orbital_solution_nonlinear_with_parallax_prior(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, 
    L = np.array([10, 0, 0]), U = np.array([1e4, 2*np.pi, 0.99]), pi0 = 1, sig_pi = 1e4):
    '''
    Fit nonlinear orbital parameters with a Gaussian parallax prior.

    This is the annealing-only counterpart of fit_orbital_solution_nonlinear().
    The prior is parallax = pi0 +/- sig_pi and is included in the nonlinear
    objective evaluated by the C code. L and U bound (P, phi_p, e).

    Returns
    -------
    numpy.ndarray
        Best-fit nonlinear parameters (P, phi_p, e).
    '''

    t_ast_yr_double = t_ast_yr.astype(np.double)
    psi_double = psi.astype(np.double)
    plx_factor_double = plx_factor.astype(np.double)
    ast_obs_double = ast_obs.astype(np.double)
    ast_err_double = ast_err.astype(np.double)
    L_double = L.astype(np.double)
    U_double = U.astype(np.double)
    results_array = np.empty(3, dtype = np.double)

    c_funcs.run_astfit_parallax_prior(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data), ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_double(pi0), ctypes.c_double(sig_pi))    
    return results_array

def fit_orbital_solution_nonlinear_with_eccentricity_prior(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, 
    L = np.array([10, 0, 1e-6]), U = np.array([1e4, 2*np.pi, 0.99]), ecc_a = 1, ecc_b = 3):
    '''
    Fit nonlinear orbital parameters with a beta prior on eccentricity.

    This is the annealing-only counterpart of fit_orbital_solution_nonlinear().
    The prior is ecc ~ Beta(ecc_a, ecc_b) and is included in the nonlinear
    objective evaluated by the C code. L and U bound (P, phi_p, e).

    Returns
    -------
    numpy.ndarray
        Best-fit nonlinear parameters (P, phi_p, e).
    '''

    t_ast_yr_double = t_ast_yr.astype(np.double)
    psi_double = psi.astype(np.double)
    plx_factor_double = plx_factor.astype(np.double)
    ast_obs_double = ast_obs.astype(np.double)
    ast_err_double = ast_err.astype(np.double)
    L_double = L.astype(np.double)
    U_double = U.astype(np.double)
    results_array = np.empty(3, dtype = np.double)

    c_funcs.run_astfit_eccentricity_prior(ctypes.c_void_p(t_ast_yr_double.ctypes.data), ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(L_double.ctypes.data), ctypes.c_void_p(U_double.ctypes.data), ctypes.c_void_p(results_array.ctypes.data), ctypes.c_int(len(t_ast_yr)), ctypes.c_double(ecc_a), ctypes.c_double(ecc_b))    
    return results_array

    
def mcmc_fit_with_thiele_innes_elements(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, p0, reject_outlier=False,
    nburn = 2500, nstep = 2500, nwalkers=64, parallax_priors = (None, -1), eccentricity_prior = False, ecc_a = 1, ecc_b = 3):
    '''
    Run an emcee MCMC for the 12-parameter Thiele-Innes orbital model.

    p0 is the starting point:
        [ra_off, dec_off, parallax, pmra, pmdec, period, ecc, phi_p, A, B, F, G].

    Bounds are flat and only constrain period > 0, 0 <= ecc <= 1, and
    0 <= phi_p <= 2*pi. If parallax_priors[0] is not None, the posterior
    includes a Gaussian parallax prior parallax_priors[0] +/- parallax_priors[1].
    If eccentricity_prior is True, the posterior includes a beta(ecc_a, ecc_b)
    eccentricity prior.

    If reject_outlier is True, the likelihood ignores the largest absolute
    normalized residual at each step. Returns the emcee EnsembleSampler after
    burn-in has been discarded and nstep production steps have been run.
    '''
    import emcee
    from scipy.special import gammaln
    ln_norm = gammaln(ecc_a + ecc_b) - gammaln(ecc_a) - gammaln(ecc_b)
    
    
    bound_low = [None, None, None, None, None, 0, 0, 0, None, None, None, None]
    bound_high = [None, None, None, None, None, None, 1, 2*np.pi, None, None, None, None]
    bounds = [bound_low, bound_high]
    
    def ln_likelihood(theta):
        '''Return the Gaussian log likelihood for one Thiele-Innes parameter vector.'''
        resids_norm = get_astrometric_residuals_12par(t_ast_yr=t_ast_yr, psi=psi, plx_factor=plx_factor, ast_obs=ast_obs, ast_err=ast_err, theta_array=theta, c_funcs=c_funcs, reject_outlier=reject_outlier)
        return -0.5*np.sum(resids_norm**2)
        
    def ln_posterior(theta):
        '''Return the bounded log posterior, including optional parallax/eccentricity priors.'''
        lnprior = ln_flat_prior(theta = theta, theta_bounds = bounds)
        if parallax_priors[0] is not None:
            lnprior += -0.5*(theta[2]-parallax_priors[0])**2/parallax_priors[1]**2
        if eccentricity_prior:
            if theta[6] <= 0.0 or theta[6] >= 1.0:
                return -np.inf
            else:
                lnprior += ln_norm + (ecc_a - 1.0) * np.log(theta[6]) + (ecc_b - 1.0) * np.log(1.0 - theta[6])
        
        if np.isfinite(lnprior):
            lnlikelihood = ln_likelihood(theta)
        else:
            lnlikelihood = 0 
        if np.isnan(lnlikelihood):
            return -np.inf
        return lnprior + lnlikelihood
        
    p0_ball = get_good_p0_ball(p0 = np.array(p0), theta_bounds = bounds, nwalkers = nwalkers)
    ndim = len(p0)
    print('initialized walkers... burning in...')

    sampler = emcee.EnsembleSampler(nwalkers, ndim, ln_posterior)
    pos, prob, state = sampler.run_mcmc(p0_ball, nburn, progress=True)
    sampler.reset()
    print('completed burn in ...')
    pos, prob, state = sampler.run_mcmc(pos, nstep, progress=True)
    return sampler

def mcmc_fit_with_campbell_elements(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, p0, reject_outlier=False,
    nburn = 2500, nstep = 2500, nwalkers=64):
    '''
    Run an emcee MCMC for the 12-parameter Campbell-element orbital model.

    p0 is the starting point:
        [ra_off, dec_off, parallax, pmra, pmdec, period, ecc, phi_p, w, Omega, a0_mas, inc].

    Bounds are flat and constrain period > 0, 0 <= ecc <= 1,
    0 <= phi_p <= 2*pi, 0 <= w <= 2*pi, 0 <= Omega <= pi, and
    0 <= inc <= pi. w, Omega, and inc are in radians.

    If reject_outlier is True, the likelihood ignores the largest absolute
    normalized residual at each step. Returns the emcee EnsembleSampler after
    burn-in has been discarded and nstep production steps have been run.
    '''
    import emcee
    
    bound_low = [None, None, None, None, None, 0, 0, 0, 0, 0, None, 0]
    bound_high = [None, None, None, None, None, None, 1, 2*np.pi, 2*np.pi, np.pi, None, np.pi]
    bounds = [bound_low, bound_high]
    
    def ln_likelihood(theta):
        '''Return the Gaussian log likelihood for one Campbell-element parameter vector.'''
        resids_norm = get_astrometric_residuals_12par_campbell(t_ast_yr=t_ast_yr, psi=psi, plx_factor=plx_factor, ast_obs=ast_obs, ast_err=ast_err, theta_array=theta, c_funcs=c_funcs, reject_outlier=reject_outlier)
        return -0.5*np.sum(resids_norm**2)
        
    def ln_posterior(theta):
        '''Return the bounded log posterior for one Campbell-element parameter vector.'''
        lnprior = ln_flat_prior(theta = theta, theta_bounds = bounds)
        if np.isfinite(lnprior):
            lnlikelihood = ln_likelihood(theta)
        else:
            lnlikelihood = 0 
        if np.isnan(lnlikelihood):
            return -np.inf
        return lnprior + lnlikelihood
        
    p0_ball = get_good_p0_ball(p0 = np.array(p0), theta_bounds = bounds, nwalkers = nwalkers)
    ndim = len(p0)
    print('initialized walkers... burning in...')

    sampler = emcee.EnsembleSampler(nwalkers, ndim, ln_posterior)
    pos, prob, state = sampler.run_mcmc(p0_ball, nburn, progress=True)
    sampler.reset()
    print('completed burn in ...')
    pos, prob, state = sampler.run_mcmc(pos, nstep, progress=True)
    return sampler


def solve_kepler_eqn_on_array(M, ecc, c_funcs, xtol = 1e-10):
    '''
    numerically solve Kepler's equation for an array of mean anomaly values
    M: array, mean anomaly in radians
    ecc: eccentricity, float
    c_funcs: from read_in_C_functions()
    xtol: tolerance beyond which to stop
    '''
    M_double = M.astype(np.double)
    results_array = np.zeros(len(M), dtype = np.double)    
    c_funcs.solve_Kepler_equation_array(ctypes.c_int(len(M)), ctypes.c_void_p(M_double.ctypes.data), ctypes.c_double(ecc), ctypes.c_double(xtol), ctypes.c_void_p(results_array.ctypes.data))

    return results_array
    
def predict_reduced_chi2_unbinned_data(chi2_red_binned, n_param, N_points, Nbin=8):
    '''
    this function corrects for the fact that reduced chi2 for a poor fit increases when the data is binned. 
    chi2_red_binned: the reduced chi2, i.e. chi^2/(N_data - n_param), calculated from the binned data
    n_param: the number of free parameters in the model
    N_points: the number of points after binning. The number before binning is N_points*Nbin
    Nbin: how many observations are combined to make one data point. For our purposes, the number of CCDs 
    '''
    return (N_points*Nbin - N_points + chi2_red_binned*(N_points - n_param) )/(N_points*Nbin - n_param)
    
def predict_F2_unbinned_data(chi2_red_binned, n_param, N_points, Nbin=8):
    '''
    Predict the Gaia-style F2 goodness-of-fit statistic for unbinned data.

    chi2_red_binned is the reduced chi2 measured from binned epoch data.
    n_param is the number of fitted model parameters.
    N_points is the number of binned points.
    Nbin is the number of CCD-level observations represented by each binned point.

    Returns the F2 statistic after correcting the reduced chi2 to the equivalent
    unbinned number of observations.
    '''
    chi2_red_unbinned = predict_reduced_chi2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = n_param, N_points = N_points, Nbin=Nbin)
    nu_unbinned = N_points*Nbin - n_param # unbinned
    return np.sqrt(9*nu_unbinned/2)*(chi2_red_unbinned**(1/3) + 2/(9*nu_unbinned) -1  )

def use_transit_level_statistics(nss_statistics, binned):
    '''
    Check the nss_statistics option of the non-single-star fits (acceleration and orbital solutions) and return
    True if their goodness of fit and uncertainties should be the transit-level ones.

    nss_statistics = "ccd" (default): the statistics of a fit to the individual CCD observations, as in Gaia DR3.
        With binned data (one measurement per FOV transit, averaging the ~8 CCDs), the reduced chi2 is converted
        to its CCD-level value with predict_reduced_chi2_unbinned_data(). Binning dilutes any excess scatter, so a
        binned reduced chi2 of 3 corresponds to about 1.25 at the CCD level. F2 and the factor that inflates the
        uncertainties are calculated from that value.
    nss_statistics = "transit": the statistics of the fit to the transit-level data themselves. F2 is calculated
        from the binned chi2 with N_transits - n_param degrees of freedom, and the uncertainties are inflated by
        sqrt(reduced chi2) of the binned fit when that is above 1, and left as they are otherwise. This needs
        binned = True.

    ruwe and the 5-parameter solution are not affected by this option.
    '''
    if nss_statistics not in ('ccd', 'transit'):
        raise ValueError('nss_statistics must be "ccd" or "transit".')
    if nss_statistics == 'transit' and not binned:
        raise ValueError('nss_statistics="transit" needs binned=True (one measurement per FOV transit).')
    return nss_statistics == 'transit'

def transit_level_F2_and_error_inflation(chi2_red_binned, nu):
    '''
    F2 and the uncertainty inflation factor for nss_statistics = "transit" (see use_transit_level_statistics()).
    chi2_red_binned: reduced chi2 of the fit to the binned data; nu: its degrees of freedom.
    '''
    F2 = np.sqrt(9*nu/2)*(chi2_red_binned**(1/3) + 2/(9*nu) - 1)
    cc = max(1.0, np.sqrt(chi2_red_binned/((1 - 2/(9*nu))**3)))
    return F2, cc

def check_ruwe(t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned = True):
    '''
    This function takes a set of astrometric data (t_ast_yr, psi, plx_factor, ast_obs, ast_err) and fits a 5-parameter solution. It inflates the uncertainties according to the goodness of fit and returns the 5-parameter UWE, best-fit parameters, and uncertainties. 
    When calculating ruwe and parallax uncertainty inflation factors, we need to account for the fact that we binned
        (averaging 8 ccds per FOV transit), because binning does not conserve reduced chi^2. 
    '''
    Cinv = np.diag(1/ast_err**2)    
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), plx_factor]).T 
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs)  
    Lambda_pred = np.dot(M, mu)
    resids = ast_obs - Lambda_pred
    Nobs, nu, nu_unbinned = len(ast_obs), len(ast_obs) - 5, len(ast_obs)*8 - 5  
    chi2_red_binned = np.sum(resids**2/ast_err**2)/nu
    chi2_red_unbinned = predict_reduced_chi2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 5, N_points = Nobs, Nbin=8)
    
    if binned:
        ruwe = np.sqrt(chi2_red_unbinned)
        cc = np.sqrt(chi2_red_unbinned/((1-2/(9*nu_unbinned))**3 ))
    else:
        ruwe = np.sqrt(chi2_red_binned)
        cc = np.sqrt(chi2_red_binned/((1-2/(9*nu))**3 ))
        
    cov_matrix = np.linalg.inv(M.T @ Cinv @ M)
    sigma_mu = cc*np.sqrt(np.diag(cov_matrix))
    
    return ruwe, mu, sigma_mu
    
        
def get_5par_solution_and_sigma_5d_max(t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned = True):
    '''
    This function takes a set of astrometric data (t_ast_yr, psi, plx_factor, ast_obs, ast_err) and fits a 5-parameter solution. It inflates the uncertainties according to the goodness of fit and returns the 5-parameter UWE, best-fit parameters, and uncertainties. 
    When calculating ruwe and parallax uncertainty inflation factors, we need to account for the fact that we binned
        (averaging 8 ccds per FOV transit), because binning does not conserve reduced chi^2. 
    unlike check_ruwe(), this function then also calculates sigma5d_max
    '''
    Cinv = np.diag(1/ast_err**2)    
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), plx_factor]).T 
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs)  
    Lambda_pred = np.dot(M, mu)
    resids = ast_obs - Lambda_pred
    Nobs, nu, nu_unbinned = len(ast_obs), len(ast_obs) - 5, len(ast_obs)*8 - 5  
    chi2_red_binned = np.sum(resids**2/ast_err**2)/nu
    chi2_red_unbinned = predict_reduced_chi2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 5, N_points = Nobs, Nbin=8)
    
    if binned:
        ruwe = np.sqrt(chi2_red_unbinned)
        cc = np.sqrt(chi2_red_unbinned/((1-2/(9*nu_unbinned))**3 ))
    else:
        ruwe = np.sqrt(chi2_red_binned)
        cc = np.sqrt(chi2_red_binned/((1-2/(9*nu))**3 ))
        
    cov_matrix = np.linalg.inv(M.T @ Cinv @ M)
    sigma_mu = cc*np.sqrt(np.diag(cov_matrix))
    
    xi = np.deg2rad(45)  # Solar aspect angle
    T = 2.76383  # Gaia nominal time coverage in years
    
    S = np.diag([1, 1, np.sin(xi), T/2, T/2])
    scaled_cov_matrix = S @ cov_matrix @ S
    
    # Compute singular values and get the largest one
    singular_values = np.linalg.svd(scaled_cov_matrix, compute_uv=False)
    sigma5d_max = cc*np.sqrt(np.max(singular_values))
    
    return ruwe, mu, sigma_mu, sigma5d_max


def check_7par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned = True, nss_statistics = 'ccd'):
    '''
    Fit a 7-parameter acceleration model to epoch astrometry.

    The fitted parameters are (ra_off, pmra, pmra_dot, dec_off, pmdec,
    pmdec_dot, parallax). Uncertainties are inflated according to the goodness
    of fit, with the binned/unbinned correction controlled by binned and
    nss_statistics (see use_transit_level_statistics()).

    Returns
    -------
    F2, s, mu, sigma_mu
        F2 is the goodness-of-fit statistic. s is the acceleration significance
        from the two acceleration terms. mu and sigma_mu are the fitted
        parameters and their uncertainties.
    '''
    Cinv = np.diag(1/ast_err**2)    
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), 1/2*t_ast_yr**2*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), 1/2*t_ast_yr**2*np.cos(psi), plx_factor]).T 
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs)  # ra, pmra, pmra_dot, dec, pmdec, pmdec_dot, plx
    
    Lambda_pred = np.dot(M, mu)
    resids = ast_obs - Lambda_pred
    Nobs, nu, nu_unbinned = len(ast_obs), len(ast_obs) - 7, len(ast_obs)*8 - 7
    
    chi2_red_binned = np.sum(resids**2/ast_err**2)/nu
    chi2_red_unbinned = predict_reduced_chi2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 7, N_points = Nobs, Nbin=8)
    if use_transit_level_statistics(nss_statistics, binned):
        F2, cc = transit_level_F2_and_error_inflation(chi2_red_binned, nu)
    elif binned:
        F2 = predict_F2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 7, N_points = Nobs, Nbin=8)
        cc = np.sqrt(chi2_red_unbinned/((1-2/(9*nu_unbinned))**3 ))
    else:
        F2 = np.sqrt(9*nu/2)*(chi2_red_binned**(1/3) + 2/(9*nu) -1  )
        cc = np.sqrt(chi2_red_binned/((1-2/(9*nu))**3 ))
    
    cov_matrix = np.linalg.inv(M.T @ Cinv @ M)
    sigma_mu = cc*np.sqrt(np.diag(cov_matrix))
    cov25 = cov_matrix[2][5]*cc**2
    
    p1, p2, sig1, sig2 = mu[2], mu[5], sigma_mu[2], sigma_mu[5]
    rho12 = cov25/(sig1*sig2)
    s = 1/(sig1*sig2)*np.sqrt((p1**2*sig2**2 + p2**2*sig1**2 - 2*p1*p2*rho12*sig1*sig2)/(1-rho12**2))
    return F2, s, mu, sigma_mu
 
def check_9par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned=True, nss_statistics='ccd'):
    '''
    Fit a 9-parameter acceleration/jerk model to epoch astrometry.

    The fitted parameters are (ra_off, pmra, pmra_dot, pmra_ddot, dec_off,
    pmdec, pmdec_dot, pmdec_ddot, parallax). Uncertainties are inflated
    according to the goodness of fit, with the binned/unbinned correction
    controlled by binned and nss_statistics (see use_transit_level_statistics()).

    Returns
    -------
    F2, s, mu, sigma_mu
        F2 is the goodness-of-fit statistic. s is the acceleration significance
        from the two acceleration terms. mu and sigma_mu are the fitted
        parameters and their uncertainties.
    '''
    Cinv = np.diag(1/ast_err**2)    
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), 1/2*t_ast_yr**2*np.sin(psi),  1/6*t_ast_yr**3*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), 1/2*t_ast_yr**2*np.cos(psi), 1/6*t_ast_yr**3*np.cos(psi), plx_factor]).T 
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs)  # ra, pmra, pmra_dot, pmra_ddot, dec, pmdec, pmdec_dot, pmdec_ddot, plx
    
    Lambda_pred = np.dot(M, mu)
    resids = ast_obs - Lambda_pred
    
    Nobs, nu, nu_unbinned = len(ast_obs), len(ast_obs) - 9, len(ast_obs)*8 - 9
    chi2_red_binned = np.sum(resids**2/ast_err**2)/nu
    chi2_red_unbinned = predict_reduced_chi2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 9, N_points = Nobs, Nbin=8)
    
    if use_transit_level_statistics(nss_statistics, binned):
        F2, cc = transit_level_F2_and_error_inflation(chi2_red_binned, nu)
    elif binned:
        F2 = predict_F2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 9, N_points = Nobs, Nbin=8)
        cc = np.sqrt(chi2_red_unbinned/((1-2/(9*nu_unbinned))**3 ))
    else:
        F2 = np.sqrt(9*nu/2)*(chi2_red_binned**(1/3) + 2/(9*nu) -1  )
        cc = np.sqrt(chi2_red_binned/((1-2/(9*nu))**3 ))
 
    cov_matrix = np.linalg.inv(M.T @ Cinv @ M)
    sigma_mu = cc*np.sqrt(np.diag(cov_matrix))
    cov37 = cov_matrix[3][7]*cc**2
    
    p1, p2, sig1, sig2 = mu[3], mu[7], sigma_mu[3], sigma_mu[7]
    rho12 = cov37/(sig1*sig2)
    s = 1/(sig1*sig2)*np.sqrt((p1**2*sig2**2 + p2**2*sig1**2 - 2*p1*p2*rho12*sig1*sig2)/(1-rho12**2))
    return F2, s, mu, sigma_mu


def al_bias_binary(delta_eta, q, f, u = 90):
    '''
    This function predicts the epoch astrometry for a binary assuming that the 1D centroid is at the peak of the combined AL flux profile, following the model from Lindegren+2022
    q = m2/m1 is the flux ratio 
    f = F2/F1 is the light ratio
    u is the effective angular resolution in mas. 
    delta_eta = rho*cos(psi-theta) = (-y*cos(psi) - x*sin(psi)) 
        where rho is the angular separation between the two stars, psi is the scan angle, and theta is position angle.
    '''

    def solve_for_x(ff, xi, tol = 1e-6, niter_max=100):
        '''
        ff is flux ratio, xi is angular separation in units of angular resolution. 
        tol is a tolerance to monitor convergence. 
        niter_max is the maximum number of iterations
        '''
        x = 0.0
        for i in range(niter_max):
            thisx = ff * xi / (ff + np.exp(0.5 * xi**2 - xi * x))
            if abs(thisx - x) < tol:
                break
            x = thisx
        return x

    # the first two cases reduce to the same thing, but it's better to separate them for numerical stability.
    if np.abs(delta_eta/u) <= 0.1:
        deta = (f/(1+f) - q/(1+q))*delta_eta
    elif np.abs(delta_eta/u) > 0.1 and np.abs(delta_eta/u) <= 3-f:
        B = solve_for_x(ff=f, xi=delta_eta/u)
        deta = u*B - q/(1+q)*delta_eta
    elif np.abs(delta_eta/u) > 3-f:
        deta = -q/(1+q)*delta_eta
    return deta
    
def rescale_times_astrometry(jd, data_release):
    '''
    calculating the time in years relative to the reference epoch, which is different for each data release. 
    jd is the time in days
    data_release is dr3, dr4, or dr5
    '''
    if data_release == 'dr3':
        t_ast_day = jd - 2457389.0
    elif data_release == 'dr4':
        t_ast_day = jd - 2457936.875
    elif data_release == 'dr5':
        t_ast_day = jd - 2458818.5
    else: 
        raise ValueError('invalid data_release!')
    t_ast_yr = t_ast_day/365.25
    return t_ast_yr
    
def predict_astrometry_luminous_binary(ra, dec, parallax, pmra, pmdec, m1, m2, period, Tp, ecc, omega, inc, w, phot_g_mean_mag, f, data_release, c_funcs, do_blending_noise = False, reject_10_percent = True, binned = True):
    '''
    this function predicts the epoch-level astrometry for a binary as it would be observed by Gaia. 
    ra and dec (degrees): the coordinates of the source at the reference time (which is different for dr3/dr4/dr5)
    parallax (mas): the true parallax (i.e., 1/d)
    pmra, pmdec: true proper motions in mas/yr
    m1: mass of the star more luminous in the G-band, in Msun
    m2: mass of the other star, in Msun
    period: orbital period in days
    Tp: periastron time in days
    ecc: eccentricity
    omega: "big Omega" in radians
    inc: inclination in radians, defined so that 0 or pi is face-on, and pi/2 is edge-on. 
    w: "little omega" in radians
    phot_g_mean_mag: G-band magnitude 
    f: flux ratio, F2/F1, in the G-band. 
    data_release: 'dr3', 'dr4', or 'dr5'
    c_funcs: from read_in_C_functions()
    binned: if True, predict one measurement per FOV transit (averaging the ~8 CCDs). If False, predict the measurement from each CCD, with
        uncertainties rescaled by the observed median ruwe at this sky position (see get_realistic_epoch_astrometry_errors()). Fit the result with binned = False too.
    '''
    
    t = get_gost_one_position(ra, dec, data_release=data_release, binned=binned)
    
    # reject a random 10%
    if reject_10_percent:
        t = t[np.random.uniform(0, 1, len(t)) > 0.1]
    psi, plx_factor, jds = fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], t)
    t_ast_yr = rescale_times_astrometry(jd = jds, data_release = data_release)
    
    if binned:
        N_ccd_avg = 8
        epoch_err_per_transit = al_uncertainty_per_ccd_interp(G = phot_g_mean_mag)/np.sqrt(N_ccd_avg)
        epoch_err_per_transit_expect = epoch_err_per_transit
    
        if phot_g_mean_mag < 13:
            extra_noise = np.random.uniform(0, 0.04)
        else: 
            extra_noise = 0
    else:
        # the noise is rescaled by sky position, but the returned uncertainties are the expected ones
        epoch_err_per_transit = get_realistic_epoch_astrometry_errors(ra, dec, phot_g_mean_mag)
        epoch_err_per_transit_expect = al_uncertainty_per_ccd_interp(G = phot_g_mean_mag)

    EE = solve_kepler_eqn_on_array(M = 2*np.pi/period * (t_ast_yr*365.25 - Tp), ecc = ecc, c_funcs = c_funcs)
    a_mas = get_a_mas(period, m1, m2, parallax)
    A_pred = a_mas*( np.cos(w)*np.cos(omega) - np.sin(w)*np.sin(omega)*np.cos(inc) )
    B_pred = a_mas*( np.cos(w)*np.sin(omega) + np.sin(w)*np.cos(omega)*np.cos(inc) )
    F_pred = -a_mas*( np.sin(w)*np.cos(omega) + np.cos(w)*np.sin(omega)*np.cos(inc) )
    G_pred = -a_mas*( np.sin(w)*np.sin(omega) - np.cos(w)*np.cos(omega)*np.cos(inc) )
    cpsi, spsi = np.cos(psi), np.sin(psi)
    
    X = np.cos(EE) - ecc
    Y = np.sqrt(1-ecc**2)*np.sin(EE)
    
    x, y = B_pred*X + G_pred*Y, A_pred*X + F_pred*Y   
    delta_eta = (-y*cpsi - x*spsi) 
    bias = np.array([al_bias_binary(delta_eta = delta_eta[i], q=m2/m1, f=f) for i in range(len(psi))])
    Lambda_com = pmra*t_ast_yr*spsi + pmdec*t_ast_yr*cpsi + parallax*plx_factor # barycenter motion
    Lambda_pred = Lambda_com + bias # binary motion

    Lambda_pred += epoch_err_per_transit*np.random.randn(len(psi)) # modeled noise
    if binned:
        Lambda_pred += extra_noise*np.random.randn(len(psi)) # unmodeled noise
    
    # extra noise for partially resolved sources
    if do_blending_noise:
        blending_noise = 0.5*np.random.randn(len(psi))
        blending_noise[np.abs(delta_eta) < 45] = 0 # 0 if \Delta \eta < resolution/2
        Lambda_pred += blending_noise
    
    return t_ast_yr, psi, plx_factor, Lambda_pred, epoch_err_per_transit_expect*np.ones(len(Lambda_pred))


def predict_astrometry_binary_in_terms_of_a0(ra, dec, parallax, pmra, pmdec, period, Tp, ecc, omega, inc, w, a0_mas, phot_g_mean_mag, data_release, c_funcs, binned = True):
    '''
    this function predicts the epoch-level astrometry for a binary as it would be observed by Gaia, in terms of a0 rather than m1 and m2 and f. It is only valid in the limit where the separation of the two stars is less than about 45 mas, so that the photocenter approximation works well. 
    
    ra and dec (degrees): the coordinates of the source at the reference time (which is different for dr3/dr4/dr5)
    parallax (mas): the true parallax (i.e., 1/d)
    pmra, pmdec: true proper motions in mas/yr
    a0_mas: the photocenter semimajor axis 
    period: orbital period in days
    Tp: periastron time in days
    ecc: eccentricity
    omega: "big Omega" in radians
    inc: inclination in radians, defined so that 0 or pi is face-on, and pi/2 is edge-on. 
    w: "little omega" in radians
    phot_g_mean_mag: G-band magnitude 
    data_release: 'dr3', 'dr4', or 'dr5'
    c_funcs: from read_in_C_functions()
    binned: if True, predict one measurement per FOV transit (averaging the ~8 CCDs). If False, predict the measurement from each CCD, with
        uncertainties rescaled by the observed median ruwe at this sky position (see get_realistic_epoch_astrometry_errors()). Fit the result with binned = False too.
    '''
    
    t = get_gost_one_position(ra, dec, data_release=data_release, binned=binned)
    
    # reject a random 10%
    t = t[np.random.uniform(0, 1, len(t)) > 0.1]
    psi, plx_factor, jds = fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], t)
    t_ast_yr = rescale_times_astrometry(jd = jds, data_release = data_release)
    
    if binned:
        N_ccd_avg = 8
        epoch_err_per_transit = al_uncertainty_per_ccd_interp(G = phot_g_mean_mag)/np.sqrt(N_ccd_avg)
        epoch_err_per_transit_expect = epoch_err_per_transit
    
        if phot_g_mean_mag < 13:
            extra_noise = np.random.uniform(0, 0.04)
        else: 
            extra_noise = 0
    else:
        # the noise is rescaled by sky position, but the returned uncertainties are the expected ones
        epoch_err_per_transit = get_realistic_epoch_astrometry_errors(ra, dec, phot_g_mean_mag)
        epoch_err_per_transit_expect = al_uncertainty_per_ccd_interp(G = phot_g_mean_mag)

    EE = solve_kepler_eqn_on_array(M = 2*np.pi/period * (t_ast_yr*365.25 - Tp), ecc = ecc, c_funcs = c_funcs)
 
    A_pred = a0_mas*( np.cos(w)*np.cos(omega) - np.sin(w)*np.sin(omega)*np.cos(inc) )
    B_pred = a0_mas*( np.cos(w)*np.sin(omega) + np.sin(w)*np.cos(omega)*np.cos(inc) )
    F_pred = -a0_mas*( np.sin(w)*np.cos(omega) + np.cos(w)*np.sin(omega)*np.cos(inc) )
    G_pred = -a0_mas*( np.sin(w)*np.sin(omega) - np.cos(w)*np.cos(omega)*np.cos(inc) )
    
    X = np.cos(EE) - ecc
    Y = np.sqrt(1-ecc**2)*np.sin(EE)
    
    x, y = B_pred*X + G_pred*Y, A_pred*X + F_pred*Y   
    delta_eta = (y*np.cos(psi) + x*np.sin(psi)) 
    
    Lambda_com = pmra*t_ast_yr*np.sin(psi) + pmdec*t_ast_yr*np.cos(psi) + parallax*plx_factor # barycenter motion
    Lambda_pred = Lambda_com + delta_eta # binary motion

    Lambda_pred += epoch_err_per_transit*np.random.randn(len(psi)) # modeled noise
    if binned:
        Lambda_pred += extra_noise*np.random.randn(len(psi)) # unmodeled noise
    
    return t_ast_yr, psi, plx_factor, Lambda_pred, epoch_err_per_transit_expect*np.ones(len(Lambda_pred))
 
def get_realistic_epoch_astrometry_errors(ra, dec, phot_g_mean_mag):
    '''
    this function adds a degree of complexity on top of al_uncertainty_per_ccd_interp()
.   It uses empirical trends in ruwe with spatial coordinate to inflate/deflate the actual uncertainties
    '''
    
    hpxs =  hp.ang2pix(16, np.radians(90.0 - np.array(dec)), np.radians(np.array(ra)), nest=False)
   
    tmp = np.load(data_path('healpix_16_med_ruwe.npz'))
    med_ruwe = tmp['med_ruwe']
    tmp.close()
    
    epoch_err_per_transit = al_uncertainty_per_ccd_interp(G = phot_g_mean_mag)
    extranoise = (med_ruwe[hpxs] - 1) * 0.125 # 0.125 is the sky-averaged averaged sigma_eta at G = 12    
    return epoch_err_per_transit + extranoise + 0.01*np.random.randn() 


def get_a_mas(period, m1, m2, parallax):
    '''
    calculate the projected semi-major axis of a binary (not the photocenter)
    period: orbital period in days
    m1: mass of star 1 in Msun
    m2: mass of star 2 in Msun
    parallax: true parallax (i.e., 1/d) in mas. 
    '''
    G, Msun, AU = 6.6743e-11, 1.98840987069805e+30, 1.4959787e+11
    a_au = (((period*86400)**2 * G * (m1*Msun + m2*Msun)/(4*np.pi**2))**(1/3.))/AU
    return a_au*parallax
    
def get_a0_mas(period, m1, m2, parallax, f):
    '''
    calculate the projected photocenter semi-major axis of a binary 
    period: orbital period in days
    m1: mass of star 1 in Msun
    m2: mass of star 2 in Msun
    parallax: true parallax (i.e., 1/d) in mas. 
    f = F2/F1 is flux ratio in G band. 
    
    '''
    G, Msun, AU = 6.6743e-11, 1.98840987069805e+30, 1.4959787e+11
    a_au = (((period*86400)**2 * G * (m1*Msun + m2*Msun)/(4*np.pi**2))**(1/3.))/AU
    a_mas, q = a_au*parallax,  m2/m1
    a0_mas = a_mas*(q/(1+q) - f/(1+f))
    return a0_mas
    
def fetch_table_element(colname, table):
    '''
    retrieve a column or set of columns from an astropy table as an array or set of arrays. Lose the masks or units. 
    '''
    if type(colname) == str:
        if type(table[colname].data.data) == memoryview:
            dat_ = table[colname].data
        else:
            dat_ = table[colname].data.data
    elif type(colname) == list:
        dat_ = []
        for col in colname:
            dat_.append(fetch_table_element(col, table))
    return dat_


def get_gost_one_position(ra, dec, data_release, binned = True):
    '''
    this function finds the scan times and angles for a given sky position and data release by searching for the nearest position in a pre-downloaded set of 49152 sky positions (healpix level 64). For this to work, you need to have downloaded healpix_scans.zip and unzipped it into gaiamock/healpix_scans. 
    ra and dec: coordinates of interest in degrees (floats)
    data_release: 'dr3', 'dr4', or 'dr5'
    binned: if True, return one row per FOV transit (binned over the ~8 CCDs). If False, return one row per CCD, from a coarser set of 3072 sky positions (healpix level 16). This needs individual_ccds.zip (see the README).
    '''
    if binned:
        num =  hp.ang2pix(64, np.radians(90.0 - np.array(dec)), np.radians(np.array(ra)), nest=False)
        tab = Table.read(data_path('healpix_scans', 'healpix_64_%d.fits' % num))
    else:
        num =  hp.ang2pix(16, np.radians(90.0 - np.array(dec)), np.radians(np.array(ra)), nest=False)
        tab = Table.read(data_path('healpix_scans', 'healpix_16_%d.fits' % num))
    jd = fetch_table_element('ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]', tab)
    
    if data_release == 'dr4':
        m = (jd > 2456891.5) & (jd < 2458868.5)
    elif data_release == 'dr3': 
        m = (jd > 2456891.5) & (jd < 2457902)
    elif data_release == 'dr5':
        m = np.ones(len(tab), dtype=bool)
    else:
        raise ValueError('invalid data_release!')
    return tab[m]

def get_residuals_12par_solution(t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta_array, c_funcs):
    '''
    this function takes a set of epoch astrometry (as described by t_ast_yr, psi, plx_factor, ast_obs, and ast_err), and a set of nonlinear parameters theta_array = (Porb, phi_p, ecc), and predicts the epoch astrometry. It returns the predicted astrometry. 
    '''
    Cinv = np.diag(1/ast_err**2)  
    period, Tp, ecc = theta_array[0], theta_array[1]*theta_array[0]/(2*np.pi), theta_array[2]
    EE = solve_kepler_eqn_on_array(M = 2*np.pi/period * (t_ast_yr*365.25 - Tp), ecc = ecc, c_funcs = c_funcs)
    X = np.cos(EE) - ecc
    Y = np.sqrt(1-ecc**2)*np.sin(EE) 
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), plx_factor, X*np.sin(psi), Y*np.sin(psi), X*np.cos(psi), Y*np.cos(psi)]).T  
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs) 
    Lambda_pred = np.dot(M, mu) 
    return Lambda_pred
    
def plot_residuals(t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta_array, c_funcs):
    '''
    Plot residuals for a 5-parameter model and a 12-parameter orbital model.

    theta_array is the nonlinear orbital tuple (P, phi_p, e). The function
    solves for the corresponding best-fit linear orbital parameters internally.
    It prints the 5-parameter and binary chi2 values and creates a matplotlib
    figure. It does not return a value.
    '''
 
    # and also do one without an orbit
    Cinv = np.diag(1/ast_err**2)    
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), plx_factor]).T 
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs) #  ra, pmra, dec, pmdec, parallax
    Lambda_pred = np.dot(M, mu)
    
    nrow, width, height_scale = 2, 6, 1
    xlim = [np.min(t_ast_yr)-0.2, np.max(t_ast_yr)+0.2]
    f, ax = plt.subplots(nrow, 1, figsize = (width, 1+3*nrow*height_scale))
    plt.subplots_adjust(hspace = 0)
    for i in range(nrow):
        ax[i].set_xlim(xlim)
        ax[i].tick_params(labelsize = 18)
        if i != nrow - 1:
            ax[i].set_xticklabels([])
    ax[0].errorbar(t_ast_yr, ast_obs - Lambda_pred, yerr=ast_err, fmt='k.')
    print('single star chi2: %.2f'  % (np.sum( (ast_obs - Lambda_pred)**2 / ast_err**2 )) )
    
    Lambda_pred = get_residuals_12par_solution(t_ast_yr = t_ast_yr, psi=psi, plx_factor=plx_factor, ast_obs=ast_obs, ast_err=ast_err, theta_array=theta_array, c_funcs=c_funcs) 
        
    print('binary star chi2: %.2f'  % (np.sum( (ast_obs - Lambda_pred)**2 / ast_err**2 )) )
    ax[1].errorbar(t_ast_yr, ast_obs - Lambda_pred, yerr=ast_err, fmt='k.')
    ax[1].set_xlabel('time (years)', fontsize=20)
    ax[0].set_ylabel('residual (5 par)', fontsize=20)
    ax[1].set_ylabel('residual (12 par)', fontsize=20)

def plot_residuals_9par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta_array, c_funcs):
    '''
    Plot residuals for a 5-parameter model and a supplied 9-parameter model.

    theta_array is (ra_off, pmra, pmra_dot, pmra_ddot, dec_off, pmdec,
    pmdec_dot, pmdec_ddot, parallax). The function prints the two chi2 values
    and creates a matplotlib figure. It does not return a value.
    '''
    # 5 parameter solution
    Cinv = np.diag(1/ast_err**2)    
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), plx_factor]).T 
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs) #  ra, pmra, dec, pmdec, parallax
    Lambda_pred = np.dot(M, mu)
    
    nrow, width, height_scale = 2, 6, 1
    xlim = [np.min(t_ast_yr)-0.2, np.max(t_ast_yr)+0.2]
    f, ax = plt.subplots(nrow, 1, figsize = (width, 1+3*nrow*height_scale))
    plt.subplots_adjust(hspace = 0)
    for i in range(nrow):
        ax[i].set_xlim(xlim)
        ax[i].tick_params(labelsize = 18)
        if i != nrow - 1:
            ax[i].set_xticklabels([])
    ax[0].errorbar(t_ast_yr, ast_obs - Lambda_pred, yerr=ast_err, fmt='k.')
    print('single star chi2: %.2f'  % (np.sum( (ast_obs - Lambda_pred)**2 / ast_err**2 )) )
    
    # 9 parameter solution
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), 1/2*t_ast_yr**2*np.sin(psi),  1/6*t_ast_yr**3*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), 1/2*t_ast_yr**2*np.cos(psi), 1/6*t_ast_yr**3*np.cos(psi), plx_factor]).T 
    Lambda_pred = np.dot(M, theta_array)
    resids = ast_obs - Lambda_pred
    chi2 = np.sum(resids**2/ast_err**2)
 
    print('9 parameter chi2: %.2f' % chi2 )
    ax[1].errorbar(t_ast_yr, ast_obs - Lambda_pred, yerr=ast_err, fmt='k.')
    ax[1].set_xlabel('time (years)', fontsize=20)
    ax[0].set_ylabel('residual (5 par)', fontsize=20)
    ax[1].set_ylabel('residual (9 par)', fontsize=20)


def plot_residuals_7par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta_array, c_funcs):
    '''
    Plot residuals for a 5-parameter model and a supplied 7-parameter model.

    theta_array is (ra_off, pmra, pmra_dot, dec_off, pmdec, pmdec_dot,
    parallax). The function prints the two chi2 values and creates a matplotlib
    figure. It does not return a value.
    '''
    # 5 parameter solution
    Cinv = np.diag(1/ast_err**2)    
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), plx_factor]).T 
    mu = np.linalg.solve(M.T @ Cinv @ M, M.T @ Cinv @ ast_obs) #  ra, pmra, dec, pmdec, parallax
    Lambda_pred = np.dot(M, mu)
    
    nrow, width, height_scale = 2, 6, 1
    xlim = [np.min(t_ast_yr)-0.2, np.max(t_ast_yr)+0.2]
    f, ax = plt.subplots(nrow, 1, figsize = (width, 1+3*nrow*height_scale))
    plt.subplots_adjust(hspace = 0)
    for i in range(nrow):
        ax[i].set_xlim(xlim)
        ax[i].tick_params(labelsize = 18)
        if i != nrow - 1:
            ax[i].set_xticklabels([])
    ax[0].errorbar(t_ast_yr, ast_obs - Lambda_pred, yerr=ast_err, fmt='k.')
    print('single star chi2: %.2f'  % (np.sum( (ast_obs - Lambda_pred)**2 / ast_err**2 )) )
    
    # 7 parameter solution
    M = np.vstack([np.sin(psi), t_ast_yr*np.sin(psi), 1/2*t_ast_yr**2*np.sin(psi), np.cos(psi), t_ast_yr*np.cos(psi), 1/2*t_ast_yr**2*np.cos(psi), plx_factor]).T 
    Lambda_pred = np.dot(M, theta_array)
    resids = ast_obs - Lambda_pred
    chi2 = np.sum(resids**2/ast_err**2)
 
    print('7-parameter chi2: %.2f' % chi2 )
    ax[1].errorbar(t_ast_yr, ast_obs - Lambda_pred, yerr=ast_err, fmt='k.')
    ax[1].set_xlabel('time (years)', fontsize=20)
    ax[0].set_ylabel('residual (5 par)', fontsize=20)
    ax[1].set_ylabel('residual (7 par)', fontsize=20)

    
def _orbit_derivatives(t, s, c, se, ce, period, ecc, A, B, F, G):
    """Derivatives of the along-scan orbit with respect to period, eccentricity and phase.

    s, c are the sine and cosine of the scan angle, se, ce those of the eccentric anomaly.
    Differentiate E - e sin(E) = 2 pi t / P - phi at fixed Thiele-Innes coefficients.
    """
    u, v = A*c + B*s, F*c + G*s
    b = np.sqrt(1 - ecc**2)
    dM = (-u*se + v*b*ce) / (1 - ecc*ce)
    de = dM*se - u - v*ecc*se/b
    return -2*np.pi*365.25*t/period**2*dM, de, -dM


def _astrometric_jacobian(t, psi, pf, err, theta, c_funcs):
    """Weighted 12-parameter Jacobian in the order of get_astrometric_residuals_12par."""
    period, ecc, phase, A, B, F, G = theta[5:]
    t, psi = np.asarray(t, float), np.asarray(psi, float)
    s, c = np.sin(psi), np.cos(psi)
    E = solve_kepler_eqn_on_array(2*np.pi*365.25*t/period - phase, ecc, c_funcs)
    se, ce = np.sin(E), np.cos(E)
    X, Y = ce - ecc, np.sqrt(1 - ecc**2)*se
    dP, de, dphi = _orbit_derivatives(t, s, c, se, ce, period, ecc, A, B, F, G)
    J = np.column_stack((s, c, pf, t*s, t*c, dP, de, dphi, X*c, X*s, Y*c, Y*s))
    return J / np.asarray(err, float)[:, None]


def _orbit_covariance(J, parallax_precision, ecc_precision, legacy):
    """Uninflated covariance. A singular orbit must fail the cuts, not get zero errors."""
    if legacy:
        normal = J.T @ J
        normal[2, 2] += parallax_precision
        normal[6, 6] += ecc_precision
        return np.linalg.inv(normal)

    # Positive prior curvatures are equivalent to extra weighted observations.
    if parallax_precision or ecc_precision:
        prior = np.zeros((2, J.shape[1]))
        prior[0, 2] = np.sqrt(parallax_precision)
        prior[1, 6] = np.sqrt(ecc_precision)
        J = np.vstack((J, prior))

    # Avoid squaring the condition number of a partial orbit. Column scaling
    # keeps the numerical rank test independent of period and position units.
    scale = np.linalg.norm(J, axis=0)
    if np.any(scale == 0) or J.shape[0] < J.shape[1]:
        raise np.linalg.LinAlgError('Singular orbit')
    _, singular, vt = np.linalg.svd(J / scale, full_matrices=False)
    if singular[-1] <= np.finfo(float).eps * max(J.shape) * singular[0]:
        raise np.linalg.LinAlgError('Rank-deficient orbit')
    factor = (vt.T / singular) / scale[:, None]
    return factor @ factor.T


def get_uncertainties_at_best_fit_binary_solution(
        t_ast_yr, psi, plx_factor, ast_obs, ast_err, p0, c_funcs, binned=True, reject_outlier=False,
        parallax_priors=(None, -1), eccentricity_priors=(None, -1), nss_statistics='ccd', return_covariance=False,
        *, legacy_jacobian=False):
    '''
    Calculate Gauss-Newton uncertainties at the 12-parameter solution p0.
    The default uses analytic derivatives and a column-scaled SVD. Set legacy_jacobian=True
    to reproduce the fixed-step differences used for ordinary fits in OpenOrbit v2.4.
    Those differences can underestimate the uncertainties on long-period orbits.
    p0 = (ra_offset, dec_offset, parallax, pmra, pmdec, period, ecc, phi_p, A, B, F, G)
    t_ast_yr, psi, plx_factor, ast_obs, and ast_err are the epoch astrometry 
    c_funcs is from read_in_C_functions()
    
    returns:
        uncertainties: 12-parameter uncertainties 
        a0, sigma_a0: photocenter ellipse and uncertainty, calculated following Halbwachs+2023
        inc_deg: inclination in degrees, calculated following Halbwachs+2023
    
    if parallax_priors[0] is not None, this will add a Gaussian prior parallax = parallax_priors[0] +/- parallax_priors[1]
    if eccentricity_priors[0] is not None, this will add a prior ecc = beta(eccentricity_priors[0], eccentricity_priors[1]). 

    The uncertainties are inflated according to the goodness of fit. binned and nss_statistics ("ccd" or "transit") set
    how; see use_transit_level_statistics().

    If return_covariance is True, the 12 x 12 covariance matrix of p0 (inflated in the same way, so that the square roots of
    its diagonal are the uncertainties) is returned as a fifth value; it is NaN where the uncertainties cannot be computed.

    '''
    
    def residuals(theta, reject):
        return get_astrometric_residuals_12par(t_ast_yr, psi, plx_factor, ast_obs, ast_err,
                                               np.asarray(theta, float), c_funcs, reject_outlier=reject)

    if legacy_jacobian:
        epsilon = 1e-8
        J = np.empty((len(t_ast_yr), len(p0)))
        for i in range(len(p0)):
            up, down = p0.copy(), p0.copy()
            up[i] += epsilon
            down[i] -= epsilon
            J[:, i] = (residuals(up, reject_outlier) - residuals(down, reject_outlier)) / (2 * epsilon)
        resid = residuals(p0, reject_outlier)
    else:
        J = _astrometric_jacobian(t_ast_yr, psi, plx_factor, ast_err, np.asarray(p0, float), c_funcs)
        resid = residuals(p0, False)
        if reject_outlier:
            # Differentiate the same retained data used for the goodness of fit.
            worst = np.argmax(np.abs(resid))
            J[worst] = 0.
            resid[worst] = 0.

    pi0, sig_pi = parallax_priors
    parallax_precision = 1.0 / sig_pi**2 if pi0 is not None and sig_pi > 0 else 0.
    ecc_a, ecc_b = eccentricity_priors
    ecc_precision = 0.
    if ecc_a is not None and ecc_a >= 1 and ecc_b > 1:
        ecc = np.clip(p0[6], 1e-6, 1.0 - 1e-6)
        ecc_precision = (ecc_a - 1.0) / ecc**2 + (ecc_b - 1.0) / (1 - ecc)**2

    try:
        cov_x = _orbit_covariance(J, parallax_precision, ecc_precision, legacy_jacobian)
    except np.linalg.LinAlgError:
        uncertainties = np.ones(len(p0))*1000
        a0, sigma_a0, inc_deg = 0.01, 100, 0
        if return_covariance:
            return uncertainties, a0, sigma_a0, inc_deg, np.full((len(p0), len(p0)), np.nan)
        return uncertainties, a0, sigma_a0, inc_deg
    

    if not np.sum(~np.isfinite(cov_x)):
        
        if reject_outlier:
            nu, Nobs, nu_unbinned = len(ast_obs)-12-1, len(ast_obs)-1, (len(ast_obs)-1)*8 - 12
        else:
            nu, Nobs, nu_unbinned = len(ast_obs) - 12, len(ast_obs), len(ast_obs)*8 - 12  
        chi2_red_binned = np.sum(resid**2)/nu
        chi2_red_unbinned = predict_reduced_chi2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 12, N_points = Nobs, Nbin=8)
        if use_transit_level_statistics(nss_statistics, binned):
            cc = transit_level_F2_and_error_inflation(chi2_red_binned, nu)[1]
        elif binned:
            cc = np.sqrt(chi2_red_unbinned/((1 - 2/(9*nu_unbinned))**3 ))
        else:
            cc = np.sqrt(chi2_red_binned/((1 - 2/(9*nu))**3 ))
        uncertainties = cc*np.sqrt(np.diag(cov_x))

        ra_off, dec_off, parallax, pmra, pmdec, period, ecc, phi_p, A, B, F, G = p0
        sig_ra_off, sig_dec_off, sig_parallax, sig_pmra, sig_pmdec, sig_period, sig_ecc, sig_phi_p, sig_A, sig_B, sig_F, sig_G = uncertainties
        
        # calculate a0 and errors according to halbwachs
        u = 0.5 * (A**2 + B**2 + F**2 + G**2)
        v = A * G - B * F
        a0 = np.sqrt(u + np.sqrt(u**2 - v**2))
        inc_deg = 180/np.pi*np.arccos(v/(a0*a0))
        
        t_A = A + (A * u - G * v) / np.sqrt(u**2 - v**2)
        t_B = B + (B * u + F * v) / np.sqrt(u**2 - v**2)
        t_F = F + (F * u + B * v) / np.sqrt(u**2 - v**2)
        t_G = G + (G * u - A * v) / np.sqrt(u**2 - v**2)
        
        covAB, covAF, covAG = cov_x[8, 9]*cc**2, cov_x[8,10]*cc**2, cov_x[8, 11]*cc**2
        covBF, covBG, covFG = cov_x[9,10]*cc**2, cov_x[9,11]*cc**2, cov_x[10,11]*cc**2
        
        under_radical = t_A**2 * sig_A**2 + t_B**2 * sig_B**2 + t_F**2 * sig_F**2 + t_G**2 * sig_G**2 + 2 * t_A * t_B * covAB + 2 * t_A * t_F * covAF + 2 * t_A * t_G * covAG + 2 * t_B * t_F * covBF + 2 * t_B * t_G * covBG + 2 * t_F * t_G * covFG 
        
        if under_radical > 0:
            sigma_a0 = 1 / (2 * a0) * np.sqrt(under_radical)
        else:
            sigma_a0 = a0*1000


    else:
        uncertainties = np.ones(len(p0))*1000
        a0, sigma_a0, inc_deg = 0.01, 100, 0
        cc = np.nan

    if return_covariance:
        return uncertainties, a0, sigma_a0, inc_deg, cov_x * cc**2
    return uncertainties, a0, sigma_a0, inc_deg


def fit_5par_solution_only(t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned = True):
    '''
    this function takes 1D astrometry and fits it with a 5-parameter solution 
    t_ast_yr, psi, plx_factor, ast_obs, ast_err: arrays of astrometric measurements and related metadata
    returns  ra_off, pmra, dec_off, pmdec, plx, ra_off_err, pmra_err, dec_off_err, pmdec_err, plx_err, ruwe, sigma5d_max
    '''    
    
    Nret = 12 # number of arguments to return 
    N_visibility_periods = int(np.sum(np.diff(np.sort(t_ast_yr) * 365.25) > 4) + 1)
    if (N_visibility_periods < 5) or (len(ast_obs) < 6): 
        return Nret*[0]
    
    ruwe, mu, sigma_mu, sigma5d_max = get_5par_solution_and_sigma_5d_max(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs=ast_obs, ast_err=ast_err, binned = binned)
    
    return [mu[0], mu[1], mu[2], mu[3], mu[4], sigma_mu[0], sigma_mu[1], sigma_mu[2], sigma_mu[3], sigma_mu[4], ruwe, sigma5d_max]
        

def fit_full_astrometric_cascade(
        t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, verbose=False, show_residuals=False, binned=True,
        ruwe_min=1.4, skip_acceleration=False, reject_outlier=False, P_min=10,
        optimizer="periodogram_multistart_v2", clip_sigma=6.0, max_clipped=2, return_mask=False,
        nss_statistics='ccd', *, legacy_jacobian=False):
    '''
    Fit 1D epoch astrometry with the astrometric cascade.

    The cascade first checks a 5-parameter single-star model, optionally checks
    9- and 7-parameter acceleration models, and finally fits a 12-parameter
    orbital model. t_ast_yr is in years relative to the Gaia reference epoch,
    psi is in radians, ast_obs and ast_err are in mas, and plx_factor is the
    along-scan parallax factor.

    c_funcs is the compiled C library returned by read_in_C_functions().
    If show_residuals is True, residual plots are made only if an orbital model
    is actually fit. If reject_outlier is True, the orbital fit minimizes a
    drop-one objective where the largest-residual epoch is ignored at each
    likelihood call. optimizer defaults to "periodogram_multistart_v2", the
    broader frequency-grid search described in fit_orbital_solution_nonlinear.
    Use optimizer="periodogram_multistart" for the previous search,
    optimizer="periodogram_multistart_full" for its denser periodogram grid
    and tighter Nelder-Mead polish, or optimizer="annealing" for the original
    adaptive simulated annealing optimizer. None and "default" also select v2.

    If reject_outlier is "clip", the orbital fit clips outlying epochs (see
    fit_orbital_solution_nonlinear; clip_sigma sets the threshold and
    max_clipped the most epochs that may be removed) and the
    chi2, uncertainties, F2 and N_obs of the orbital solution use only the
    kept epochs. The 5-parameter and acceleration checks use all epochs. If
    return_mask is True, returns (result, keep), where keep is a boolean array
    marking the epochs used in the orbital solution (all True if there is none).

    nss_statistics sets how F2 and the uncertainties of the acceleration and
    orbital solutions are calculated from binned data: "ccd" (default) converts
    them to what a fit to the individual CCD observations would give, as in
    Gaia DR3; "transit" uses the transit-level fit itself. See
    use_transit_level_statistics(). ruwe is not affected.

    Set legacy_jacobian=True to reproduce the fixed-step orbital uncertainties
    of gaiamock 1.1.0. It does not affect the period search or clipping.

    Returns
    -------
    list
        A 23-element list. For an orbital solution:
        [plx, sig_parallax, A, sig_A, B, sig_B, F, sig_F, G, sig_G,
         period, sig_period, phi_p, sig_phi_p, ecc, sig_ecc, inc_deg,
         a0_mas, sigma_a0_mas, N_visibility_periods, N_obs, F2, ruwe].

        Sentinel returns use the same length:
        all zeros: insufficient visibility periods or observations.
        mostly -1: 5-parameter solution accepted; ruwe, parallax, and
        parallax uncertainty are stored at indices 1, 2, and 3.
        mostly -9: 9-parameter acceleration solution accepted.
        mostly -7: 7-parameter acceleration solution accepted.
    '''    
    Nret = 23 # number of arguments to return 
    N_visibility_periods = int(np.sum(np.diff(np.sort(t_ast_yr) * 365.25) > 4) + 1)
    if (N_visibility_periods < 12) or (len(ast_obs) < 13): 
        if verbose:
            print('not enough visibility periods!')
        return (Nret*[0], np.ones(len(t_ast_yr), dtype=bool)) if return_mask else Nret*[0]
    
    # check 5-parameter solution 
    ruwe, mu, sigma_mu = check_ruwe(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, binned=binned)
    if ruwe < ruwe_min:
        res =  Nret*[-1] # set most return arguments to -1, but save a few parameters for convenience 
        res[1] = ruwe 
        res[2] = mu[-1]
        res[3] = sigma_mu[-1]
        
        if verbose:
            print('UWE < 1.4: returning only 5-parameter solution.')
        return (res, np.ones(len(t_ast_yr), dtype=bool)) if return_mask else res
        
    if c_funcs is None:
        c_funcs = read_in_C_functions()
    
    # mu is  ra, pmra, pmra_dot, pmra_ddot, dec, pmdec, pmdec_dot, pmdec_ddot, plx
    F2_9par, s_9par, mu, sigma_mu = check_9par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned=binned, nss_statistics=nss_statistics)
    plx_over_err9 = mu[-1]/sigma_mu[-1]
    if (F2_9par < 25) and (s_9par > 12) and (plx_over_err9 > 2.1*s_9par**1.05) and (not skip_acceleration):
        res =  Nret*[-9]  # set most return arguments to -9, but save a few parameters for convenience 
        res[1] = s_9par 
        res[2], res[3] = mu[-1], sigma_mu[-1] # parallax
        res[4], res[5] = mu[2], sigma_mu[2] # pmra_dot
        res[6], res[7] = mu[3], sigma_mu[3] # pmra_ddot
        res[8], res[9] = mu[6], sigma_mu[6] # pmdec_dot
        res[10], res[11] = mu[7], sigma_mu[7] # pmdec_ddot
        res[12] = ruwe 
        res[13] = F2_9par 

        if verbose:
            print('9 parameter solution accepted! Not trying anything else.')
            print('s9: %.1f, plx_over_err9: %.1f, F2_9: %.1f' % (s_9par, plx_over_err9, F2_9par))
        if show_residuals:
            plot_residuals_9par(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, theta_array = mu, c_funcs = c_funcs)
        return (res, np.ones(len(t_ast_yr), dtype=bool)) if return_mask else res
    
    # mu is ra, pmra, pmra_dot, dec, pmdec, pmdec_dot, plx
    F2_7par, s_7par, mu, sigma_mu = check_7par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned=binned, nss_statistics=nss_statistics)
    plx_over_err7 = mu[-1]/sigma_mu[-1]
    if (F2_7par < 25) and (s_7par > 12) and (plx_over_err7 > 1.2*s_7par**1.05) and (not skip_acceleration):
        res =  Nret*[-7]
        res[1] = s_7par
        res[2], res[3] = mu[-1], sigma_mu[-1] # parallax
        res[4], res[5] = mu[2], sigma_mu[2] # pmra_dot
        res[6], res[7] = mu[5], sigma_mu[5] # pmdec_dot
        res[8] = ruwe
        res[9] = F2_7par
        
        if verbose:
            print('7 parameter solution accepted! Not trying anything else.')
        if show_residuals:
            plot_residuals_7par(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, theta_array = mu, c_funcs = c_funcs)
        return (res, np.ones(len(t_ast_yr), dtype=bool)) if return_mask else res

    res, keep = fit_orbital_solution_nonlinear(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, c_funcs = c_funcs, L = np.array([P_min, 0, 0]), reject_outlier=reject_outlier, optimizer=optimizer, clip_sigma=clip_sigma, max_clipped=max_clipped, return_mask=True)
    if isinstance(reject_outlier, str):
        # the orbital solution below uses only the kept epochs
        t_ast_yr, psi, plx_factor, ast_obs, ast_err = t_ast_yr[keep], psi[keep], plx_factor[keep], ast_obs[keep], ast_err[keep]
        reject_outlier = False
        
    if verbose:
        print('found best-fit nonlinear parameters:', res)
    
    # get the linear parameters 
    period, phi_p, ecc = res
    chi2, mu_linear = get_astrometric_chi2(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, P = period, phi_p = phi_p, ecc = ecc, c_funcs=c_funcs, reject_outlier=reject_outlier)
    ra_off, pmra, dec_off, pmdec, plx, B, G, A, F = mu_linear
    p0 = [ra_off, dec_off, plx, pmra, pmdec, period, ecc, phi_p, A, B, F, G]
    
    # get some uncertainties 
    errors, a0_mas, sigma_a0_mas, inc_deg = get_uncertainties_at_best_fit_binary_solution(
        t_ast_yr, psi, plx_factor, ast_obs, ast_err, p0, c_funcs,
        binned=binned, reject_outlier=reject_outlier,
        nss_statistics=nss_statistics, legacy_jacobian=legacy_jacobian)
    sig_ra,sig_dec,sig_parallax,sig_pmra,sig_pmdec,sig_period,sig_ecc,sig_phi_p,sig_A,sig_B, sig_F,sig_G = errors
    
    if reject_outlier:
        Nobs, nu, nu_unbinned = len(ast_obs)-1, len(ast_obs)-12-1, (len(ast_obs)-1)*8 - 12
    else:
        Nobs, nu, nu_unbinned = len(ast_obs), len(ast_obs) - 12, len(ast_obs)*8 - 12
    chi2_red_binned = chi2/nu
    
    if use_transit_level_statistics(nss_statistics, binned):
        F2 = transit_level_F2_and_error_inflation(chi2_red_binned, nu)[0]
    elif binned:
        F2 = predict_F2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 12, N_points = Nobs, Nbin=8)
    else:
        F2 = np.sqrt(9*nu/2)*(chi2_red_binned**(1/3) + 2/(9*nu) - 1)
    a0_over_err, parallax_over_error = a0_mas/sigma_a0_mas, plx/sig_parallax
    
    if show_residuals:
        plot_residuals(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, theta_array = res, c_funcs = c_funcs)
    
    if verbose: 
        if F2 < 25:
            print('goodness_of_fit (F2) is low enough to pass DR3 cuts! F2: %.1f' % F2)
        else:
            print('goodness_of_fit (F2) is too high to pass DR3 cuts! F2: %.1f' % F2)

        if (a0_over_err > 158/np.sqrt(period)) and (a0_over_err > 5):
            print('a0_over_err is high enough to pass DR3 cuts! a0_over_err: %.1f' % a0_over_err)
        else:
            print('a0_over_err is NOT high enough to pass DR3 cuts! a0_over_err: %.1f' % a0_over_err)

        if parallax_over_error > 20000/period:
            print('parallax over error is high enough to pass DR3 cuts! parallax_over_error: %.1f' % parallax_over_error)
        else:
            print('parallax over error is NOT high enough to pass DR3 cuts! parallax_over_error: %.1f' % parallax_over_error)
        if (sig_ecc < 0.079*np.log(period)-0.244):
            print('eccentricity error is low enough to pass DR3 cuts! ecc_error: %.2f' % sig_ecc)
        else:
            print('eccentricity error is too high to pass DR3 cuts! ecc_error: %.2f' % sig_ecc)
    
    # lots of stuff that can be useful to return
    return_array = [plx, sig_parallax, A, sig_A, B, sig_B, F, sig_F, G, sig_G, period, sig_period, phi_p, sig_phi_p, ecc, sig_ecc, inc_deg, a0_mas, sigma_a0_mas, N_visibility_periods, len(t_ast_yr), F2, ruwe]
    return (return_array, keep) if return_mask else return_array


def fit_full_astrometric_cascade_with_parallax_prior(
        t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, ruwe_min=1.25, skip_acceleration=True, P_min=100,
        parallax_priors=(0.1, 0.01), nss_statistics='ccd', *, legacy_jacobian=False):
    '''
    Fit the astrometric cascade with a Gaussian parallax prior in the orbital fit.

    This is similar to fit_full_astrometric_cascade(), but the nonlinear orbital
    solution uses parallax = parallax_priors[0] +/- parallax_priors[1]. The
    prior is also included in the uncertainty calculation. This variant uses the
    parallax-prior annealing C optimizer and does not currently expose the
    multistart optimizer.

    Returns the same 23-element list and sentinel values as
    fit_full_astrometric_cascade().
    '''    
    Nret = 23 # number of arguments to return 
    N_visibility_periods = int(np.sum(np.diff(np.sort(t_ast_yr) * 365.25) > 4) + 1)
    if (N_visibility_periods < 12) or (len(ast_obs) < 13): 
        return Nret*[0]
    
    # check 5-parameter solution 
    ruwe, mu, sigma_mu = check_ruwe(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err)
    if ruwe < ruwe_min:
        res =  Nret*[-1] # set most return arguments to -1, but save a few parameters for convenience 
        res[1] = ruwe 
        res[2] = mu[-1]
        res[3] = sigma_mu[-1]
        return res
        
    if c_funcs is None:
        c_funcs = read_in_C_functions()
    
    # mu is  ra, pmra, pmra_dot, pmra_ddot, dec, pmdec, pmdec_dot, pmdec_ddot, plx
    F2_9par, s_9par, mu, sigma_mu = check_9par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, nss_statistics=nss_statistics)
    plx_over_err9 = mu[-1]/sigma_mu[-1]
    if (F2_9par < 25) and (s_9par > 12) and (plx_over_err9 > 2.1*s_9par**1.05) and (not skip_acceleration):
        res =  Nret*[-9]  # set most return arguments to -9, but save a few parameters for convenience 
        res[1] = s_9par 
        res[2], res[3] = mu[-1], sigma_mu[-1] # parallax
        res[4], res[5] = mu[2], sigma_mu[2] # pmra_dot
        res[6], res[7] = mu[3], sigma_mu[3] # pmra_ddot
        res[8], res[9] = mu[6], sigma_mu[6] # pmdec_dot
        res[10], res[11] = mu[7], sigma_mu[7] # pmdec_ddot
        res[12] = ruwe 
        res[13] = F2_9par 
        return res
    
    # mu is ra, pmra, pmra_dot, dec, pmdec, pmdec_dot, plx
    F2_7par, s_7par, mu, sigma_mu = check_7par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, nss_statistics=nss_statistics)
    plx_over_err7 = mu[-1]/sigma_mu[-1]
    if (F2_7par < 25) and (s_7par > 12) and (plx_over_err7 > 1.2*s_7par**1.05) and (not skip_acceleration):
        res =  Nret*[-7]
        res[1] = s_7par
        res[2], res[3] = mu[-1], sigma_mu[-1] # parallax
        res[4], res[5] = mu[2], sigma_mu[2] # pmra_dot
        res[6], res[7] = mu[5], sigma_mu[5] # pmdec_dot
        res[8] = ruwe
        res[9] = F2_7par
        return res

    res = fit_orbital_solution_nonlinear_with_parallax_prior(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, c_funcs = c_funcs, L = np.array([P_min, 0, 0]), pi0 = parallax_priors[0], sig_pi = parallax_priors[1])
    
    # get the linear parameters 
    period, phi_p, ecc = res
    chi2, mu_linear = get_astrometric_chi2(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, P = period, phi_p = phi_p, ecc = ecc, c_funcs=c_funcs, parallax_priors = parallax_priors)
    ra_off, pmra, dec_off, pmdec, plx, B, G, A, F = mu_linear
    p0 = [ra_off, dec_off, plx, pmra, pmdec, period, ecc, phi_p, A, B, F, G]
    
    # get some uncertainties 
    errors, a0_mas, sigma_a0_mas, inc_deg = get_uncertainties_at_best_fit_binary_solution(
        t_ast_yr, psi, plx_factor, ast_obs, ast_err, p0, c_funcs,
        binned=True, reject_outlier=False, parallax_priors=parallax_priors,
        nss_statistics=nss_statistics, legacy_jacobian=legacy_jacobian)
    sig_ra,sig_dec,sig_parallax,sig_pmra,sig_pmdec,sig_period,sig_ecc,sig_phi_p,sig_A,sig_B, sig_F,sig_G = errors
    
    Nobs, nu, nu_unbinned = len(ast_obs), len(ast_obs) - 12, len(ast_obs)*8 - 12
    chi2_red_binned = chi2/nu
    
    if use_transit_level_statistics(nss_statistics, True):
        F2 = transit_level_F2_and_error_inflation(chi2_red_binned, nu)[0]
    else:
        F2 = predict_F2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 12, N_points = Nobs, Nbin=8)
    a0_over_err, parallax_over_error = a0_mas/sigma_a0_mas, plx/sig_parallax
        
    # lots of stuff that can be useful to return
    return_array = [plx, sig_parallax, A, sig_A, B, sig_B, F, sig_F, G, sig_G, period, sig_period, phi_p, sig_phi_p, ecc, sig_ecc, inc_deg, a0_mas, sigma_a0_mas, N_visibility_periods, len(t_ast_yr), F2, ruwe]
    return return_array


def fit_full_astrometric_cascade_with_eccentricity_prior(
        t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, ruwe_min=1.25, skip_acceleration=True, P_min=10,
        eccentricity_priors=(1.0, 3.0), nss_statistics='ccd', *, legacy_jacobian=False):
    '''
    Fit the astrometric cascade with a beta prior on eccentricity.

    This is similar to fit_full_astrometric_cascade(), but the nonlinear orbital
    solution uses ecc ~ Beta(eccentricity_priors[0], eccentricity_priors[1]).
    The prior is also included in the uncertainty calculation. This variant uses
    the eccentricity-prior annealing C optimizer and does not currently expose
    the multistart optimizer.

    Returns the same 23-element list and sentinel values as
    fit_full_astrometric_cascade().
    '''    
    Nret = 23 # number of arguments to return 
    N_visibility_periods = int(np.sum(np.diff(np.sort(t_ast_yr) * 365.25) > 4) + 1)
    if (N_visibility_periods < 12) or (len(ast_obs) < 13): 
        return Nret*[0]
    
    # check 5-parameter solution 
    ruwe, mu, sigma_mu = check_ruwe(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err)
    if ruwe < ruwe_min:
        res =  Nret*[-1] # set most return arguments to -1, but save a few parameters for convenience 
        res[1] = ruwe 
        res[2] = mu[-1]
        res[3] = sigma_mu[-1]
        return res
        
    if c_funcs is None:
        c_funcs = read_in_C_functions()
    
    # mu is  ra, pmra, pmra_dot, pmra_ddot, dec, pmdec, pmdec_dot, pmdec_ddot, plx
    F2_9par, s_9par, mu, sigma_mu = check_9par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, nss_statistics=nss_statistics)
    plx_over_err9 = mu[-1]/sigma_mu[-1]
    if (F2_9par < 25) and (s_9par > 12) and (plx_over_err9 > 2.1*s_9par**1.05) and (not skip_acceleration):
        res =  Nret*[-9]  # set most return arguments to -9, but save a few parameters for convenience 
        res[1] = s_9par 
        res[2], res[3] = mu[-1], sigma_mu[-1] # parallax
        res[4], res[5] = mu[2], sigma_mu[2] # pmra_dot
        res[6], res[7] = mu[3], sigma_mu[3] # pmra_ddot
        res[8], res[9] = mu[6], sigma_mu[6] # pmdec_dot
        res[10], res[11] = mu[7], sigma_mu[7] # pmdec_ddot
        res[12] = ruwe 
        res[13] = F2_9par 
        return res
    
    # mu is ra, pmra, pmra_dot, dec, pmdec, pmdec_dot, plx
    F2_7par, s_7par, mu, sigma_mu = check_7par(t_ast_yr, psi, plx_factor, ast_obs, ast_err, nss_statistics=nss_statistics)
    plx_over_err7 = mu[-1]/sigma_mu[-1]
    if (F2_7par < 25) and (s_7par > 12) and (plx_over_err7 > 1.2*s_7par**1.05) and (not skip_acceleration):
        res =  Nret*[-7]
        res[1] = s_7par
        res[2], res[3] = mu[-1], sigma_mu[-1] # parallax
        res[4], res[5] = mu[2], sigma_mu[2] # pmra_dot
        res[6], res[7] = mu[5], sigma_mu[5] # pmdec_dot
        res[8] = ruwe
        res[9] = F2_7par
        return res

    res = fit_orbital_solution_nonlinear_with_eccentricity_prior(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, c_funcs = c_funcs, L = np.array([P_min, 0, 0]), ecc_a = eccentricity_priors[0], ecc_b = eccentricity_priors[1])
    
    # get the linear parameters 
    period, phi_p, ecc = res
    chi2, mu_linear = get_astrometric_chi2(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, P = period, phi_p = phi_p, ecc = ecc, c_funcs=c_funcs)
    ra_off, pmra, dec_off, pmdec, plx, B, G, A, F = mu_linear
    p0 = [ra_off, dec_off, plx, pmra, pmdec, period, ecc, phi_p, A, B, F, G]
    
    # get some uncertainties 
    errors, a0_mas, sigma_a0_mas, inc_deg = get_uncertainties_at_best_fit_binary_solution(
        t_ast_yr, psi, plx_factor, ast_obs, ast_err, p0, c_funcs,
        binned=True, reject_outlier=False, eccentricity_priors=eccentricity_priors,
        nss_statistics=nss_statistics, legacy_jacobian=legacy_jacobian)
    sig_ra,sig_dec,sig_parallax,sig_pmra,sig_pmdec,sig_period,sig_ecc,sig_phi_p,sig_A,sig_B, sig_F,sig_G = errors
    
    Nobs, nu, nu_unbinned = len(ast_obs), len(ast_obs) - 12, len(ast_obs)*8 - 12
    chi2_red_binned = chi2/nu
    
    if use_transit_level_statistics(nss_statistics, True):
        F2 = transit_level_F2_and_error_inflation(chi2_red_binned, nu)[0]
    else:
        F2 = predict_F2_unbinned_data(chi2_red_binned = chi2_red_binned, n_param = 12, N_points = Nobs, Nbin=8)
    a0_over_err, parallax_over_error = a0_mas/sigma_a0_mas, plx/sig_parallax
        
    # lots of stuff that can be useful to return
    return_array = [plx, sig_parallax, A, sig_A, B, sig_B, F, sig_F, G, sig_G, period, sig_period, phi_p, sig_phi_p, ecc, sig_ecc, inc_deg, a0_mas, sigma_a0_mas, N_visibility_periods, len(t_ast_yr), F2, ruwe]
    return return_array



def run_full_astrometric_cascade(ra, dec, parallax, pmra, pmdec, m1, m2, period, Tp, ecc, omega, inc_deg, w, phot_g_mean_mag, f, data_release, c_funcs, verbose=False, show_residuals=False, ruwe_min = 1.4, skip_acceleration=False, binned = True, nss_statistics = 'ccd'):
    '''
    this function generates the mock 1D astrometry for a binary and then fits it with a cascade of astrometric models.  
    ra, dec: coordinates, in degrees
    parallax: true parallax in mas
    pmra, pmdec, true proper motions in mas/yr
    m1: mass of star 1 in Msun
    m2: mass of star 2 in Msun
    period: orbital period in days
    Tp: periastron time in days
    ecc: eccentricity
    omega: "big Omega" in radians
    inc_deg: inclination in degrees, defined so that 0 or 180 is face-on, and 90 is edge-on. 
    w: "little omega" in radians
    epoch_err_mas: this is the uncertainty in AL displacement per FOV transit (not per CCD)
    f: flux ratio, F2/F1, in the G-band. 
    data_release: 'dr3', 'dr4', or 'dr5'
    c_funcs: from read_in_C_functions()
    verbose: whether to print results of fitting. 
    if show_residuals, plot the residuals of the best-fit 5-parameter solution and the best-fit orbital solution. This will only happen if an orbital solution is actually calculated (i.e., we get to that stage in the cascade.)
    binned: if True, simulate and fit one measurement per FOV transit. If False, simulate and fit the measurement from each CCD (see predict_astrometry_luminous_binary()).
    nss_statistics: "ccd" (default) or "transit"; how F2 and the uncertainties of the acceleration and orbital solutions are calculated from binned data (see use_transit_level_statistics()).
    '''
    if c_funcs is None:
        c_funcs = read_in_C_functions()

    t_ast_yr, psi, plx_factor, ast_obs, ast_err = predict_astrometry_luminous_binary(ra = ra, dec = dec, parallax = parallax, pmra = pmra, pmdec = pmdec, m1 = m1, m2 = m2, period = period, Tp = Tp, ecc = ecc, omega = omega, inc = inc_deg*np.pi/180, w=w, phot_g_mean_mag = phot_g_mean_mag, f=f, data_release=data_release, c_funcs=c_funcs, binned=binned)
    
    Nret = 23 # number of arguments to return 
    N_visibility_periods = int(np.sum(np.diff(np.sort(t_ast_yr) * 365.25) > 4) + 1)
    if (N_visibility_periods < 12) or (len(ast_obs) < 13): 
        if verbose:
            print('not enough visibility periods!')
        return Nret*[0]
        
    res = fit_full_astrometric_cascade(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, c_funcs = c_funcs, verbose = verbose, show_residuals = show_residuals, ruwe_min=ruwe_min,skip_acceleration=skip_acceleration, binned=binned, nss_statistics=nss_statistics) 
    
    # potentially blended, so rerun 
    if (period > 1e4) and (res[-2] < 25) & (res[-6]/res[-5] > 5): 
        t_ast_yr, psi, plx_factor, ast_obs, ast_err = predict_astrometry_luminous_binary(ra = ra, dec = dec, parallax = parallax, pmra = pmra, pmdec = pmdec, m1 = m1, m2 = m2, period = period, Tp = Tp, ecc = ecc, omega = omega, inc = inc_deg*np.pi/180, w=w, phot_g_mean_mag = phot_g_mean_mag, f=f, data_release=data_release, c_funcs=c_funcs, do_blending_noise = True, binned=binned)
        N_visibility_periods = int(np.sum(np.diff(np.sort(t_ast_yr) * 365.25) > 4) + 1)
        if (N_visibility_periods < 12) or (len(ast_obs) < 13): 
            if verbose:
                print('not enough visibility periods!')
            return Nret*[0]
        res = fit_full_astrometric_cascade(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, c_funcs = c_funcs, verbose = verbose, show_residuals = show_residuals, ruwe_min=ruwe_min, skip_acceleration=skip_acceleration, binned=binned, nss_statistics=nss_statistics) 

    return res
    
def run_only_5par_solution(ra, dec, parallax, pmra, pmdec, m1, m2, period, Tp, ecc, omega, inc_deg, w, phot_g_mean_mag, f, data_release, c_funcs, binned = True):
    '''
    this function generates the mock 1D astrometry for a binary and then fits it with a 5-parameter solution.
    ra, dec: coordinates, in degrees
    parallax: true parallax in mas
    pmra, pmdec, true proper motions in mas/yr
    m1: mass of star 1 in Msun
    m2: mass of star 2 in Msun
    period: orbital period in days
    Tp: periastron time in days
    ecc: eccentricity
    omega: "big Omega" in radians
    inc_deg: inclination in degrees, defined so that 0 or 180 is face-on, and 90 is edge-on. 
    w: "little omega" in radians
    epoch_err_mas: this is the uncertainty in AL displacement per FOV transit (not per CCD)
    f: flux ratio, F2/F1, in the G-band. 
    data_release: 'dr3', 'dr4', or 'dr5'
    c_funcs: from read_in_C_functions()
    binned: if True, simulate and fit one measurement per FOV transit. If False, simulate and fit the measurement from each CCD (see predict_astrometry_luminous_binary()).
    '''
    if c_funcs is None:
        c_funcs = read_in_C_functions()

    t_ast_yr, psi, plx_factor, ast_obs, ast_err = predict_astrometry_luminous_binary(ra = ra, dec = dec, parallax = parallax, pmra = pmra, pmdec = pmdec, m1 = m1, m2 = m2, period = period, Tp = Tp, ecc = ecc, omega = omega, inc = inc_deg*np.pi/180, w=w, phot_g_mean_mag = phot_g_mean_mag, f=f, data_release=data_release, c_funcs=c_funcs, binned=binned)

    res = fit_5par_solution_only(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, binned = binned)
    return res

def xyz_to_galactic(x, y, z):
    '''
    This is a helper function to translate x, y, z (in pc) to l and b (in degrees). 
    It is mostly needed because the mwdust packaged expects galactic coordinates.
    We assume the sun is at (0, 0, +20.8), and the x axis points from the position of the Sun projected to the Galactic midplane to the Galactic center.
    '''
    z_sun = 20.8 # Sun's height above the galactic plane in pc
    d_pc = np.sqrt(x**2 + y**2 + (z-z_sun)**2)
    b = np.arcsin((z-z_sun)/d_pc)
    cosl, sinl= x/d_pc/np.cos(b), y/d_pc/np.cos(b)
    l = np.arcsin(sinl)
    l[cosl < 0] = np.pi - l[cosl < 0]
    l[(cosl >= 0)*(sinl < 0)] += 2*np.pi
    return l*180/np.pi, b*180/np.pi

def xyz_to_radec(x, y, z):
    '''
    This is a helper function to translate x, y, z (in pc) to ra and dec (in degrees). 
    We assume the sun is at (0, 0, +20.8), and the x axis points from the position of the Sun projected to the Galactic midplane to the Galactic center.
    '''
    z_sun = 20.8  # Sun's height above the galactic plane in pc
    d_pc = np.sqrt(x**2 + y**2 + (z-z_sun)**2)
    cosb, sinb = np.sqrt(d_pc**2 - (z-z_sun)**2)/d_pc, (z-z_sun)/d_pc, 
    cosl, sinl= x/d_pc/cosb, y/d_pc/cosb
    T = np.array([[-0.05487554,  0.49410945, -0.86766614],
       [-0.8734371 , -0.44482959, -0.19807639],
       [-0.48383499,  0.74698225,  0.45598379]])
    eqXYZ = np.dot(T, np.array([cosb*cosl, cosb*sinl, sinb]))
    dec, ra = np.arcsin(eqXYZ[2]), np.arctan2(eqXYZ[1], eqXYZ[0])
    ra[ra < 0] += 2*np.pi
    return ra*180/np.pi, dec*180/np.pi

def draw_from_exponential_disk(N, hz_pc = 300, hR_pc = 2500):
    '''
    this function draws 3D positions from a disk with exponential z and R density profiles with scale height hz_pc and hR_pc. 
    N: how many samples to draw
    returns 3D positions in a coordinate system with the sun at (0, 0, 20.8)
    '''
    z_sun = 20.8
    phi = np.random.uniform(0, 1, N)*2*np.pi
    z = np.random.exponential(scale = hz_pc, size = N)*np.random.choice([-1, 1], size=N)
    
    xx = np.linspace(0, hR_pc*10, 10000)
    cdf = -np.exp(-xx/hR_pc)*(xx/hR_pc + 1) + 1
    R = np.interp(np.random.uniform(0, 1, N), cdf, xx) # this draws from a r*np.exp(-r/h_R) distribution
    x_gal = np.cos(phi)*R + 8.122e3
    y_gal = np.sin(phi)*R
    return x_gal, y_gal, z

def generate_coordinates_at_a_given_distance_exponential_disk(d_min, d_max, N_stars = 1000, hz_pc = 300, hR_pc=2500):
    '''
    this function generates the coordinates (ra, dec, distance) of a set of N_stars sources with distances ranging from d_min to d_max (in pc)
    If d_max is much smaller than hz, it assumes the stellar density is uniform. If it's larger than hz/10 but smaller than hR/3, plane-parallel, an exponential disk is assumed. Finally, if it's larger than hR/3, a disk with exponential density profile in both z and R is assumed. 
    
    This is a helper function for simulate_many_realizations_of_a_single_binary().
    
    returns:
        ra, dec: coordinates in degrees
        d_pc: distance from the sun in pc
        x, y, z: 3D xyz coordinates 
    '''
    z_sun = 20.8  # Sun's height above the galactic plane in pc
    mult_factor = 10 # how many extra stars to generate (will be increased if not enough)
    
    N_found = 0
    while N_found < N_stars:    
        NN = mult_factor*N_stars
        
        if d_max < hz_pc/10: # uniform
            x, y, z = np.random.uniform(-d_max, d_max, size = NN), np.random.uniform(-d_max, d_max, size = NN), np.random.uniform(-d_max, d_max, size = NN) + z_sun
        elif (d_max > hz_pc/10) and (d_max < hR_pc/3): # plane-parallal disk
            x, y = np.random.uniform(-d_max, d_max, size = NN), np.random.uniform(-d_max, d_max, size = NN)
            z = np.random.exponential(scale = hz_pc, size = NN)*np.random.choice([-1, 1], size=NN)
        elif (d_max > hR_pc/3):
            x, y, z = draw_from_exponential_disk(N = NN, hz_pc = hz_pc, hR_pc = hR_pc)
        else:
            raise ValueError('the combination of hR and hz you provided is not appropriate for any of our approximations!')    
                
        d = np.sqrt(x**2 + y**2 + (z-z_sun)**2)
        ok = (d < d_max) & (d > d_min)
        N_found = np.sum(ok)
        mult_factor *= 2
    
    ra, dec = xyz_to_radec(x[ok], y[ok], z[ok])
    d_pc = d[ok]
    ra, dec, d_pc = ra[:N_stars], dec[:N_stars], d_pc[:N_stars]
    return ra, dec, d_pc, x[ok][:N_stars], y[ok][:N_stars], z[ok][:N_stars]
    
def simulate_many_realizations_of_a_single_binary(d_min, d_max, period, Mg_tot, f, m1, m2, ecc, N_realizations = 100, data_release='dr3', do_dust = True, ruwe_min=1.4, skip_acceleration = False, hz_pc = 300, binned = True, nss_statistics = 'ccd'):
    '''
    Simulate many sky/orientation realizations of one binary population point.

    The orbital period, total absolute G magnitude, flux ratio, component masses,
    and eccentricity are fixed. Sky positions, distances within [d_min, d_max],
    orbital phases, orientations, and arguments of periastron are randomized.
    Each realization is converted to mock epoch astrometry and fit with the
    standard astrometric cascade.

    The printed summary uses the DR3 orbital-publication cuts. The function
    returns:
        ra, dec, d_pc, phot_g_mean_mag, Tp, omega, w, fit_inc_deg, accepted.
    accepted is True for realizations that reached an orbital solution and
    passed the DR3 cuts.
    binned: if True, simulate and fit one measurement per FOV transit. If False, simulate and fit the measurement from each CCD (see predict_astrometry_luminous_binary()).
    nss_statistics: "ccd" (default) or "transit"; how F2 and the uncertainties of the acceleration and orbital solutions are calculated from binned data (see use_transit_level_statistics()).
    '''
    ra, dec, d_pc, x,y,z = generate_coordinates_at_a_given_distance_exponential_disk(d_min = d_min, d_max = d_max, N_stars = N_realizations, hz_pc = hz_pc)
    l_deg, b_deg = xyz_to_galactic(x = x, y = y, z = z) 
    
    if do_dust:
        import mwdust
        combined19_ebv = mwdust.Combined19()
        ebv = combined19_ebv(l_deg, b_deg, d_pc/1000)
        A_G = 2.80*ebv
    else: 
        if d_min > 100:
            print('you are ignoring dust. This is probably not a good idea at this distance. ')
        A_G = np.zeros(N_realizations)
 
    Tp = np.random.uniform(0, 1, N_realizations)*period
    omega =  np.random.uniform(0, 2*np.pi, N_realizations) 
    w = np.random.uniform(0, 2*np.pi, N_realizations)
    inc_deg = np.degrees(np.arccos( np.random.uniform(-1, 1, N_realizations)))
    phot_g_mean_mag = Mg_tot + 5*np.log10(d_pc/10) + A_G
    
    
    def search_mock_binary_worker(i):
        '''Generate and fit one randomized binary realization for joblib parallel execution.'''
        result = run_full_astrometric_cascade(ra = ra[i], dec = dec[i], parallax = 1000/d_pc[i], pmra = 0, pmdec = 0, m1 = m1, m2 = m2, period = period, Tp = Tp[i], ecc = ecc, omega = omega[i], inc_deg = inc_deg[i], w = w[i], phot_g_mean_mag = phot_g_mean_mag[i], f = f, data_release = data_release, c_funcs = None, verbose=False, show_residuals=False, ruwe_min=ruwe_min, skip_acceleration=skip_acceleration, binned=binned, nss_statistics=nss_statistics)
        return result
    
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=joblib.cpu_count())(delayed(search_mock_binary_worker)(x) for x in range(N_realizations))

    plx, sig_parallax, A, sig_A, B, sig_B, F, sig_F, G, sig_G, fit_period, sig_period, phi_p, sig_phi_p, fit_ecc, sig_ecc, fit_inc_deg, a0_mas, sigma_a0_mas, N_visibility_periods, N_obs, F2, ruwe = np.array(res).T

    plx_over_err, a0_over_err = plx/sig_parallax, a0_mas/sigma_a0_mas
    
    accepted, ok = np.zeros(len(plx), dtype=bool), fit_period > 0
    passed_cuts = (a0_over_err[ok] > 5) & (plx_over_err[ok] > 20000/fit_period[ok]) & (a0_over_err[ok] > 158/np.sqrt(fit_period[ok])) & (sig_ecc[ok] < 0.079*np.log(fit_period[ok])-0.244) 
    accepted[ok] = passed_cuts

    print('%d out of %d solutions had insufficient visibility periods' % (np.sum(plx == 0), N_realizations) )    
    print('%d out of %d solutions had ruwe < %.2f' % (np.sum(plx == -1), N_realizations, ruwe_min) )
    print('%d out of %d solutions got taken out of the cascade because a 9-parameter solution was tried' % (np.sum(plx == -9), N_realizations) )
    print('%d of these would actually be published' % (np.sum( (plx == -9) & (sig_parallax > 20) )) )

    print('%d out of %d solutions got taken out of the cascade because a 7-parameter solution was tried' % (np.sum(plx == -7), N_realizations) )
    print('%d of these would actually be published' % (np.sum( (plx == -7) & (sig_parallax > 20) )) )
    print('%d out of %d solutions passed all cuts and got an orbital solution!' % (np.sum(accepted), N_realizations) )
    print('%d out of %d solutions got to orbital solutions but failed at least one cut. ' % (np.sum(~accepted & (plx > 0)), N_realizations) )
        
    return ra, dec, d_pc, phot_g_mean_mag, Tp, omega, w, fit_inc_deg, accepted


def simulate_many_realizations_of_a_single_binary_looser_cuts(d_min, d_max, period, Mg_tot, f, m1, m2, ecc, N_realizations = 100, data_release='dr4', do_dust = True, ruwe_min=1.4, skip_acceleration = True, hz_pc = 300, a0_over_error_min = 15, parallax_over_error_min = 5, binned = True, nss_statistics = 'ccd'):
    '''
    Simulate many realizations and apply user-configurable orbital cuts.

    This is the same setup as simulate_many_realizations_of_a_single_binary(),
    but the acceptance cuts are only a0/sigma_a0 > a0_over_error_min and
    parallax/sigma_parallax > parallax_over_error_min. The defaults
    a0_over_error_min=15 and parallax_over_error_min=5 are intended as plausible
    DR4 cuts; substantially lower values are likely to admit many spurious
    astrometric solutions.

    Returns:
        ra, dec, d_pc, phot_g_mean_mag, Tp, omega, w, fit_inc_deg, accepted.
    binned: if True, simulate and fit one measurement per FOV transit. If False, simulate and fit the measurement from each CCD (see predict_astrometry_luminous_binary()).
    nss_statistics: "ccd" (default) or "transit"; how F2 and the uncertainties of the acceleration and orbital solutions are calculated from binned data (see use_transit_level_statistics()).
    '''
    ra, dec, d_pc, x,y,z = generate_coordinates_at_a_given_distance_exponential_disk(d_min = d_min, d_max = d_max, N_stars = N_realizations, hz_pc = hz_pc)
    l_deg, b_deg = xyz_to_galactic(x = x, y = y, z = z) 
    
    if do_dust:
        import mwdust
        combined19_ebv = mwdust.Combined19()
        ebv = combined19_ebv(l_deg, b_deg, d_pc/1000)
        A_G = 2.80*ebv
    else: 
        if d_min > 100:
            print('you are ignoring dust. This is probably not a good idea at this distance. ')
        A_G = np.zeros(N_realizations)
 
    Tp = np.random.uniform(0, 1, N_realizations)*period
    omega =  np.random.uniform(0, 2*np.pi, N_realizations) 
    w = np.random.uniform(0, 2*np.pi, N_realizations)
    inc_deg = np.degrees(np.arccos( np.random.uniform(-1, 1, N_realizations)))
    phot_g_mean_mag = Mg_tot + 5*np.log10(d_pc/10) + A_G
    
    
    def search_mock_binary_worker(i):
        '''Generate and fit one randomized binary realization for joblib parallel execution.'''
        result = run_full_astrometric_cascade(ra = ra[i], dec = dec[i], parallax = 1000/d_pc[i], pmra = 0, pmdec = 0, m1 = m1, m2 = m2, period = period, Tp = Tp[i], ecc = ecc, omega = omega[i], inc_deg = inc_deg[i], w = w[i], phot_g_mean_mag = phot_g_mean_mag[i], f = f, data_release = data_release, c_funcs = None, verbose=False, show_residuals=False, ruwe_min=ruwe_min, skip_acceleration=skip_acceleration, binned=binned, nss_statistics=nss_statistics)
        return result
    
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=joblib.cpu_count())(delayed(search_mock_binary_worker)(x) for x in range(N_realizations))

    plx, sig_parallax, A, sig_A, B, sig_B, F, sig_F, G, sig_G, fit_period, sig_period, phi_p, sig_phi_p, fit_ecc, sig_ecc, fit_inc_deg, a0_mas, sigma_a0_mas, N_visibility_periods, N_obs, F2, ruwe = np.array(res).T

    plx_over_err, a0_over_err = plx/sig_parallax, a0_mas/sigma_a0_mas
    
    accepted, ok = np.zeros(len(plx), dtype=bool), fit_period > 0
    passed_cuts = (a0_over_err[ok] > a0_over_error_min) & (plx_over_err[ok] > parallax_over_error_min) 
    accepted[ok] = passed_cuts

    print('%d out of %d solutions had insufficient visibility periods' % (np.sum(plx == 0), N_realizations) )    
    print('%d out of %d solutions had ruwe < %.2f' % (np.sum(plx == -1), N_realizations, ruwe_min) )
    print('%d out of %d solutions got taken out of the cascade because a 9-parameter solution was tried' % (np.sum(plx == -9), N_realizations) )
    print('%d of these would actually be published' % (np.sum( (plx == -9) & (sig_parallax > 20) )) )

    print('%d out of %d solutions got taken out of the cascade because a 7-parameter solution was tried' % (np.sum(plx == -7), N_realizations) )
    print('%d of these would actually be published' % (np.sum( (plx == -7) & (sig_parallax > 20) )) )
    print('%d out of %d solutions passed all cuts and got an orbital solution!' % (np.sum(accepted), N_realizations) )
    print('%d out of %d solutions got to orbital solutions but failed at least one cut. ' % (np.sum(~accepted & (plx > 0)), N_realizations) )
        
    return ra, dec, d_pc, phot_g_mean_mag, Tp, omega, w, fit_inc_deg, accepted


def predict_radial_velocities(t_rvs_day, period, Tp, ecc, w, K, gamma, c_funcs):
    '''
    this function predicts radial velocities at times t_rvs_day.
    period: orbital period in days
    Tp: periastron time in days
    ecc: eccentricity
    w: "little omega" in radians
    K: RV semi-amplitude in km/s
    gamma: center of mass RV in km/s
    c_funcs: from read_in_C_functions()
    '''
    t_rvs_double = t_rvs_day.astype(np.double)
    results_array = np.zeros(len(t_rvs_day), dtype = np.double)   
     
    c_funcs.predict_radial_velocties(ctypes.c_int(len(t_rvs_day)), ctypes.c_void_p(t_rvs_double.ctypes.data), ctypes.c_void_p(results_array.ctypes.data), ctypes.c_double(period), ctypes.c_double(2*np.pi*Tp/period), ctypes.c_double(ecc), ctypes.c_double(w), ctypes.c_double(K), ctypes.c_double(gamma))
    return results_array
    
    
def predict_astrometry_and_rvs_simultaneously(t_ast_yr, psi, plx_factor, t_rvs_yr, period, Tp, ecc, m1, m2, f, parallax, pmra, pmdec, omega, w, inc_deg, gamma, c_funcs):
    '''
    This function predicts both astrometry and RV curves for the same binary. They can be sampled at different times. 
    t_ast_year: times at which the RVs are sampled, in years, relative to the reference epoch
    psi:  scan angles of the astrometry, in radians
    plx_factor: parallax factors of the astrometry
    t_rvs_day: times at which RVs are measured, in years, relative to THE SAME reference epoch as t_ast_yr
    period: days
    Tp: periastron time, days
    ecc: eccentricity
    m1: mass of star 1, for which we are predicting the RVs, Msun
    m1: mass of star 2,  Msun
    f: flux ratio, F2/F1
    parallax = 1/distance; the true parallax in mas
    pmra, pmdec = proper motions in mas/yr
    omega: "big omega" in radians
    w: "little omega" in radians
    inc_deg: inclination, in degrees
    gamma: center-of-mass RV, km/s
    c_funcs: from read_in_C_functions()
    '''
    EE = solve_kepler_eqn_on_array(M = 2*np.pi/period * (t_ast_yr*365.25 - Tp), ecc = ecc, c_funcs = c_funcs)
    a_mas = get_a_mas(period, m1, m2, parallax)
    inc = inc_deg*np.pi/180
    A_pred = a_mas*( np.cos(w)*np.cos(omega) - np.sin(w)*np.sin(omega)*np.cos(inc) )
    B_pred = a_mas*( np.cos(w)*np.sin(omega) + np.sin(w)*np.cos(omega)*np.cos(inc) )
    F_pred = -a_mas*( np.sin(w)*np.cos(omega) + np.cos(w)*np.sin(omega)*np.cos(inc) )
    G_pred = -a_mas*( np.sin(w)*np.sin(omega) - np.cos(w)*np.cos(omega)*np.cos(inc) )
    cpsi, spsi = np.cos(psi), np.sin(psi)
    
    X = np.cos(EE) - ecc
    Y = np.sqrt(1-ecc**2)*np.sin(EE)
    
    x, y = B_pred*X + G_pred*Y, A_pred*X + F_pred*Y   
    delta_eta = (-y*cpsi - x*spsi) 
    bias = np.array([al_bias_binary(delta_eta = delta_eta[i], q=m2/m1, f=f) for i in range(len(psi))])
    Lambda_pred = pmra*t_ast_yr*spsi + pmdec*t_ast_yr*cpsi + parallax*plx_factor + bias
    
    
    G, Msun = 6.6743e-11, 1.9884098e+30 # SI units
    K1_kms = 0.001*(2*np.pi*G*(m2*Msun) * (m2/(m1 + m2))**2 / (period*86400 *  (1 - ecc**2)**(3/2)))**(1/3) * np.sin(inc_deg*np.pi/180)
    rv_pred = predict_radial_velocities(t_rvs_day = t_rvs_yr*365.25, period = period, Tp = Tp, ecc = ecc, w = w, K = K1_kms, gamma = gamma, c_funcs = c_funcs)
    
    return Lambda_pred, rv_pred
    
def predict_astrometry_single_source(ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, data_release, c_funcs, binned = True):
    '''
    this function predicts the epoch-level astrometry for single source. 
    ra and dec (degrees): the coordinates of the source at the reference time (which is different for dr3/dr4/dr5)
    parallax (mas): the true parallax (i.e., 1/d)
    pmra, pmdec: true proper motions in mas/yr
    phot_g_mean_mag: G-band magnitude
    f: flux ratio, F2/F1, in the G-band. 
    c_funcs: from read_in_C_functions()
    binned: if True, predict one measurement per FOV transit (averaging the ~8 CCDs). If False, predict the measurement from each CCD, with
        uncertainties rescaled by the observed median ruwe at this sky position (see get_realistic_epoch_astrometry_errors()). Fit the result with binned = False too.
    '''
    
    t = get_gost_one_position(ra, dec, data_release=data_release, binned=binned)
    
    # reject a random 10%
    t = t[np.random.uniform(0, 1, len(t)) > 0.1]
    psi, plx_factor, jds = fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], t)
    
    t_ast_yr = rescale_times_astrometry(jd = jds, data_release = data_release)

    if binned:
        N_ccd_avg = 8
        epoch_err_per_transit = al_uncertainty_per_ccd_interp(G = phot_g_mean_mag)/np.sqrt(N_ccd_avg)
        epoch_err_per_transit_expect = epoch_err_per_transit
    
        if phot_g_mean_mag < 13:
            extra_noise = np.random.uniform(0, 0.04)
        else: 
            extra_noise = 0
    else:
        # the noise is rescaled by sky position, but the returned uncertainties are the expected ones
        epoch_err_per_transit = get_realistic_epoch_astrometry_errors(ra, dec, phot_g_mean_mag)
        epoch_err_per_transit_expect = al_uncertainty_per_ccd_interp(G = phot_g_mean_mag)
    
    Lambda_pred = pmra*t_ast_yr*np.sin(psi) + pmdec*t_ast_yr*np.cos(psi) + parallax*plx_factor 
    Lambda_pred += epoch_err_per_transit*np.random.randn(len(psi)) # modeled noise
    if binned:
        Lambda_pred += extra_noise*np.random.randn(len(psi)) # unmodeled noise

    return t_ast_yr, psi, plx_factor, Lambda_pred, epoch_err_per_transit_expect*np.ones(len(Lambda_pred))

 
def photocenter_orbit_2d_from_thiele_innes(t_ast_yr, parallax, period, ecc, Tp, A, B, F, G,c_funcs):
    '''
    this function calculates the part of a binary's astrometric motion that is due to the orbit, without parallax and proper motion. 
    t_ast_yr: times relative to reference epoch
    parallax: 1/distance; only used to calculate angular size of the orbit
    period: orbital period in days
    ecc: eccentricity 
    A,B,F,G: Thiele-Innnes elements, in mas
    c_funcs: from read_in_C_functions()
    '''
    EE = solve_kepler_eqn_on_array(M = 2*np.pi/period * (t_ast_yr*365.25 - Tp), ecc = ecc, c_funcs = c_funcs)
    X, Y = np.cos(EE) - ecc,  np.sqrt(1-ecc**2)*np.sin(EE)
    x, y = B*X + G*Y, A*X + F*Y       
    return x, y
    
def plot_2d_orbit_and_residuals(t_ast_yr, psi, plx_factor, ast_obs, ast_err, period, ecc, Tp, delta_ra, delta_dec, parallax, pmra, pmdec, A, B, F, G, data_release, c_funcs, ax=None):
    '''
    This function plots the 2D projected orbit of a binary together with the epoch astrometry
    The approach it uses closely follows the pystromety package: https://github.com/Johannes-Sahlmann/pystrometry
    t_ast_year: times at which the astrometric measurements are made, in years, relative to the reference epoch
    psi:  scan angles of the astrometry, in radians
    plx_factor: parallax factors of the astrometry
    ast_obs, ast_err: epoch astrometry measurements in mas
    period: orbital period in days
    ecc: eccentricity 
    Tp: periastron time relative to reference epoch
    delta_ra, delta_dec: position at reference epoch relative to a reference position 
    parallax, pmra, pmdec: in mas and mas/yr
    A, B, F, G: Thiele-Innes coefficients in mas
    data_release: 'dr3' or 'dr4' or 'dr4'
    c_funcs: from read_in_C_functions()
    if ax is not None, incorporate this in another figure 
    '''
    x_periastron, y_periastron = photocenter_orbit_2d_from_thiele_innes(t_ast_yr = np.array([Tp/365.25]), parallax = parallax, period = period, Tp=Tp, ecc = ecc, A=A, B=B, F=F, G=G, c_funcs = c_funcs)
    
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111)
    
    ax.plot([0, x_periastron[0]], [0, y_periastron[0]], marker='.', ls='-', lw=0.5, color='0.5')
    ax.plot(x_periastron, y_periastron, marker='s', color='0.5', mfc='0.5', zorder=10)

    t_grid = np.linspace(np.min(t_ast_yr), np.min(t_ast_yr) + period/365.25, 1000)
    x_curve, y_curve = photocenter_orbit_2d_from_thiele_innes(t_ast_yr = t_grid, parallax = parallax, period = period, Tp=Tp, ecc = ecc, A=A, B=B, F=F, G=G, c_funcs = c_funcs)
    ax.plot(x_curve, y_curve, ls='-', lw=1, color='b')
    

    x_epoch, y_epoch = photocenter_orbit_2d_from_thiele_innes(t_ast_yr = t_ast_yr, parallax = parallax, period = period, Tp=Tp, ecc = ecc, A=A, B=B, F=F, G=G, c_funcs = c_funcs)

    orbit_exact = x_epoch*np.sin(psi) + y_epoch*np.cos(psi)
    Lambda_com = (delta_ra + pmra*t_ast_yr)*np.sin(psi) + (delta_dec + pmdec*t_ast_yr)*np.cos(psi) + parallax*plx_factor
    residuals = ast_obs - (orbit_exact + Lambda_com)
    residual_ra, residual_dec = np.sin(psi)*residuals, np.cos(psi)*residuals
    
    ax.plot(x_epoch + residual_ra, y_epoch + residual_dec, marker='o', color='k', ms=4, mfc='k', mec='k', ls='')
                        
    # plot epoch-level error-bars
    for jj in range(len(residuals)):
        x1 = x_epoch[jj] + np.sin(psi)[jj] * (residuals[jj] + ast_err[jj])
        x2 = x_epoch[jj] + np.sin(psi)[jj] * (residuals[jj] - ast_err[jj])
        y1 = y_epoch[jj] + np.cos(psi)[jj] * (residuals[jj] + ast_err[jj])
        y2 = y_epoch[jj] + np.cos(psi)[jj] * (residuals[jj] - ast_err[jj])
        ax.plot([x1, x2], [y1, y2], 'k-', lw=1)
    ax.set_xlabel(r'$\rm \Delta\alpha\cos\delta \,\,[mas]$', fontsize=20)
    ax.set_ylabel(r'$\rm \Delta\delta\,\,[mas]$', fontsize=20)
    ax.invert_xaxis()
    
def get_Campbell_elements(A, B, F, G):
    '''
    Translate between Campbell elements and Thiele-Innes coefficients. Equations from the appendix of Halbwachs+2023. 
    Equations for uncertainties can also be found there but are more complicated and not implemented here. 
    A, B, F, G are Thiele-Innes elements in mas, provided as scalars or arrays.
    Adapted from NSSTools 
    '''
    # Compute wp - Omega and wm - Omega
    wp_minus_Omega = np.arctan2(B - F, A + G)  # Argument of periapsis + ascending node
    wm_minus_Omega = np.arctan2(-B - F, A - G)  # Argument of periapsis - ascending node

    # Initial estimates for w and Omega
    w = (wp_minus_Omega + wm_minus_Omega) / 2.0  # Argument of periapsis
    Omega = (wp_minus_Omega - wm_minus_Omega) / 2.0  # Longitude of ascending node

    # Ensure Omega is between 0 and pi
    w = np.where(Omega < 0, w + np.pi, w)  # Adjust w accordingly
    Omega = np.where(Omega < 0, Omega + np.pi, Omega)  # Adjust Omega by adding pi

    # Calculate tan^2(i/2) using two formulas
    tan2_i_AG = np.abs((A + G) * np.cos(wm_minus_Omega))
    tan2_i_BF = np.abs((F - B) * np.sin(wm_minus_Omega))

    # Choose the formula with the larger denominator for stability
    use_tan2_i_AG = tan2_i_AG > tan2_i_BF
    inclination = np.where(
        use_tan2_i_AG,
        2.0 * np.arctan2(np.sqrt(np.abs((A - G) * np.cos(wp_minus_Omega))), np.sqrt(tan2_i_AG)),
        2.0 * np.arctan2(np.sqrt(np.abs((B + F) * np.sin(wp_minus_Omega))), np.sqrt(tan2_i_BF))
    )

    # Compute semi-major axis
    u = (A**2 + B**2 + F**2 + G**2) / 2.0
    v = A * G - B * F
    sqrt_u2_minus_v2 = np.sqrt((u + v) * (u - v))
    a0 = np.sqrt(u + sqrt_u2_minus_v2)

    # Ensure w is between 0 and 2*pi
    w = np.where(w > 2 * np.pi, w - 2 * np.pi, w)
    w = np.where(w < 0, w + 2 * np.pi, w)

    # Convert to scalars if inputs are scalars
    if np.isscalar(A) and np.isscalar(B) and np.isscalar(F) and np.isscalar(G):
        return float(a0), float(Omega), float(w), float(inclination)
    return a0, Omega, w, inclination
        
def get_companion_mass_from_mass_function(M1, a0_mas, period, parallax, fluxratio, tol=1e-6, max_iter=1000):
    '''
    This function calculates M2 from M1 and the parameters of the astrometric orbit, assuming a flux ratio. 
    It solves the transcendental equation iteratively using Newton's method.
    M1: assumed mass of component 1 in Msun
    a0_mas: photocenter semimajor axis in mas 
    period: orbital period in days
    parallax: 1/distance, in mas
    fluxratio: F2/F1, with 0 corresponding to a dark companion
    tol: tolerance for convergence
    max_iter: maximum number of iterations. 
    '''
    
    fm = (a0_mas/parallax)**3/(period/365.25)**2
    A = fluxratio / (1 + fluxratio)

    def f(x):
        '''Return the mass-function residual for one trial companion mass x.'''
        return (M1 + x) * (x / (M1 + x) - A)**3 - fm
    def df_dx(x):
        '''Derivative of the mass-function residual with respect to companion mass.'''
        term1 = (x / (M1 + x) - A)**3
        term2 = 3 * (x / (M1 + x) - A)**2 * (1 / (M1 + x) - x / (M1 + x)**2)
        return term1 + (M1 + x) * term2

    x = M1 / 2  # Start with half the mass of the primary as an initial guess
    for _ in range(max_iter):
        f_x, df_x = f(x), df_dx(x)
        if np.abs(f_x) < tol:
            return x
        if df_x == 0:
            raise ValueError("Derivative is zero. Newton's method fails.")
        x -= f_x / df_x

    # If no solution is found within max_iter iterations
    raise ValueError("Solution did not converge")
    
def get_astrometric_likelihoods_worker(t_ast_yr, psi, plx_factor, ast_obs, ast_err, samples):
    '''
    call this function through multiprocessing
    this function calculates the likelihood of a large number of samples (from generate_prior_samples()). It is useful
    for rejection sampling in the low-SNR regime. 
    t_ast_yr, psi, plx_factor, ast_obs, ast_err: arrays of epoch astrometry
    samples: (P, ecc, phi_p) arrays from generate_prior_samples()
    '''
    c_funcs = read_in_C_functions()
    
    P, ecc, phi_p = samples
    t_ast_yr_double = t_ast_yr.astype(np.double)
    psi_double = psi.astype(np.double)
    plx_factor_double = plx_factor.astype(np.double)
    ast_obs_double = ast_obs.astype(np.double)
    ast_err_double = ast_err.astype(np.double)
    P_double = P.astype(np.double)
    phi_p_double = phi_p.astype(np.double)
    ecc_double = ecc.astype(np.double)

    lnL_array = np.empty(len(P), dtype = np.double)
        
    c_funcs.get_likelihoods_astrometry(ctypes.c_int(len(t_ast_yr)), ctypes.c_int(len(P)), ctypes.c_void_p(t_ast_yr_double.ctypes.data),ctypes.c_void_p(psi_double.ctypes.data), ctypes.c_void_p(plx_factor_double.ctypes.data), ctypes.c_void_p(ast_obs_double.ctypes.data), ctypes.c_void_p(ast_err_double.ctypes.data), ctypes.c_void_p(P_double.ctypes.data), ctypes.c_void_p(phi_p_double.ctypes.data), ctypes.c_void_p(ecc_double.ctypes.data),  ctypes.c_void_p(lnL_array.ctypes.data))
    return lnL_array


def generate_prior_samples(N_samps, P_range = [10, 10000]):
    '''
    This function produces samples of (P, ecc, phi_p), for which we can calculate likelihoods for rejection sampling. 
    uniform in frequency (1/P)
    uniform in ecc
    uniform in phi0 = 2*pi*Tp/P
    N_samps: how many samples to generate
    P_range: over what range to generate samples, uniformly spaced in frequency (not in period)
    '''
    P = 1/np.random.uniform(1/P_range[0], 1/P_range[1], N_samps)
    ecc = np.random.uniform(0, 1, N_samps)
    phi_p = np.random.uniform(0, 2*np.pi, N_samps)
    return (P, ecc, phi_p)
    

def get_astrometric_likelihoods(t_ast_yr, psi, plx_factor, ast_obs, ast_err, samples):
    '''
    this function evaluates the likelihood for a set of astrometric measurements characterized by 
        (t_ast_yr, psi, plx_factor, ast_obs, ast_err) on a set of sample (P, e, phi_0)
    
    on a 14-core M4 Pro laptop, this evaluates 10^7 likelihood samples (75 epochs) in about 6 seconds 
    returns L = np.exp(lnL)
    '''
    from joblib import Parallel, delayed 
    edges = np.linspace(0, len(samples[0]), joblib.cpu_count()+1).astype(int)
    
    def run_this_j(j):
        '''Evaluate one chunk of prior samples in a worker process.'''
        these_samples = [samples[i][edges[j]:edges[j+1]] for i in range(3)]
        return get_astrometric_likelihoods_worker(t_ast_yr = t_ast_yr, psi = psi, plx_factor = plx_factor, ast_obs = ast_obs, ast_err = ast_err, samples = these_samples)
        
    res = Parallel(n_jobs=joblib.cpu_count())(delayed(run_this_j)(x) for x in range(joblib.cpu_count()))
    lnL = np.concatenate(res)
    return lnL
 
def get_good_p0_ball(p0, theta_bounds, nwalkers, scatter = 0.001, max_attempts = 100000):
    '''
    this is a helper function for running mcmc. 
    p0 is a point in parameter space that we think might have a high probability. 
    This initializes all nwalkers, making sure that they don't start somewhere withb0 probability. 
    theta_bounds are the region in which the prior is finite
    '''
    num_good_p0 = 0
    ball_of_p0 = []
    attempts = 0
    while num_good_p0 < nwalkers and attempts < max_attempts:
        attempts += 1
        suggested_p0 = p0 + np.array([scatter*j*np.random.randn() for j in p0])
        suggested_p0_prob = ln_flat_prior(suggested_p0, theta_bounds = theta_bounds)
        
        if np.isfinite(suggested_p0_prob):
            ball_of_p0.append(suggested_p0)
            num_good_p0 += 1
    if num_good_p0 < nwalkers:
        raise ValueError('Could not initialize enough MCMC walkers within bounds. Try a smaller scatter, a different p0, or wider theta_bounds.')
    return ball_of_p0

def theta_is_within_bounds(theta, theta_bounds):
    """
    Helper function for running MCMC.
    Parameters:
    - theta: list of floats.
    - theta_bounds: list of two lists:
        - theta_bounds[0]: lower bounds (None for no lower bound)
        - theta_bounds[1]: upper bounds (None for no upper bound)
    Returns:
    - bool: True if all parameters are within bounds, False otherwise.
    """
    bound_low, bound_high = theta_bounds  
    return all(
        (lb if lb is not None else -np.inf) <= param < (ub if ub is not None else np.inf)
        for param, lb, ub in zip(theta, bound_low, bound_high)
    )
    
def ln_flat_prior(theta, theta_bounds):
    '''
    this is a helper function for running mcmc. 
    '''
    if theta_is_within_bounds(theta, theta_bounds):
        return 0
    else: 
        return -np.inf
