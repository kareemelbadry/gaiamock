"""Scan-angle test of the DR4 orbit catalog (Section 3.2 of the catalog paper): is the signal better described by a
function of scan angle alone than by the orbit?

Cheap scan-harmonic BIC screen.

Reuse the fitted orbital period, eccentricity and phase. Fit the nine linear
orbital coefficients by weighted least squares with the epoch errors as given
(the k-scaled errors of the orbit fit, no jitter); compare to five-parameter
astrometry plus odd scan harmonics through 3, 5, 7 or 9. No acceleration or
period search. BIC = chi2 + sum ln(2 pi err^2) + k ln n, and the orbital BIC
counts all 12 fitted astrometric/orbital parameters. When the field template is
selected, both models also fit and count its amplitude.
The design matrix uses the same compiled orbital predictor as the first fit.
Until 2026-12-01 (version linear-scan-bic-20261114-v1) every model also had a
fitted additive jitter, copied from the exoplanet pipeline; dropping it changes
no rejection, see solution_filtering/jitter_test/README.md.
"""
import time
import numpy as np

VERSION = 'linear-scan-bic-nojitter-20261201-v2'
CONFIG = dict(version=VERSION, harmonics=[3, 5, 7, 9], acceleration=False,
              jitter=False, refit_nonlinear_orbit=False,
              rejection='scan_angle_delta_bic < 0',
              delta_bic='minimum scan BIC minus existing-orbit BIC',
              orbital_parameter_count=12)

def defaults():
    d = dict(scan_angle_tested=False, scan_angle_flag=False, scan_angle_pass=False,
             scan_angle_status='not_orbital', scan_angle_error='',
             scan_angle_cpu_seconds=0., scan_angle_wall_seconds=0.)
    for k in ['delta_bic', 'bic_orbit', 'bic_scan', 'best_harmonic', 'formal_chi2']:
        d['scan_angle_'+k] = np.nan
    for h in CONFIG['harmonics']:
        d['scan_angle_delta_bic_h'+str(h)] = np.nan
    return d

def profile(X, y, err, estimated_nonlinear=0):
    w = 1/err
    beta, _, rank, _ = np.linalg.lstsq(X*w[:, None], y*w, rcond=None)
    if rank != X.shape[1]: raise ValueError('Rank-deficient design')
    chi2 = float(np.sum(((y-X@beta)/err)**2))
    k = X.shape[1]+estimated_nonlinear
    bic = float(chi2+np.sum(np.log(2*np.pi*err**2))+k*np.log(len(y)))
    if not np.isfinite(bic): raise ValueError('Nonfinite BIC')
    return dict(bic=bic, formal_chi2=chi2)

def evaluate(t, psi, pf, y, e, theta, gaiamock, c_funcs, expected_chi2, template=None):
    start = time.monotonic(); cpu = time.process_time(); out = defaults()
    try:
        if not all(np.isfinite(v).all() for v in [t, psi, pf, y, e, theta]):
            raise ValueError('Nonfinite orbit/input')
        if len(y) <= 13:
            out['scan_angle_status'] = 'insufficient_epochs'
            return out
        base = np.column_stack([np.sin(psi), np.cos(psi), pf,
                                t*np.sin(psi), t*np.cos(psi)])
        if template is not None:
            base = np.column_stack([base, template])
        orbit_columns = []
        for index in range(8, 12):
            unit = np.zeros(12); unit[5:8] = theta[5:8]; unit[index] = 1.
            orbit_columns.append(gaiamock.get_astrometric_residuals_12par(
                t_ast_yr=t, psi=psi, plx_factor=pf, ast_obs=np.zeros(len(y)),
                ast_err=np.ones(len(y)), theta_array=unit,
                c_funcs=c_funcs, reject_outlier=False))
        orbital = profile(np.column_stack([base]+orbit_columns), y, e, 3)
        np.testing.assert_allclose(orbital['formal_chi2'], expected_chi2, rtol=1e-7, atol=1e-5)
        X = base; models = []
        for h in CONFIG['harmonics']:
            X = np.column_stack([X, np.sin(h*psi), np.cos(h*psi)])
            if len(y) <= X.shape[1]+1: continue
            candidate = profile(X, y, e); candidate['harmonic'] = h; models.append(candidate)
            out['scan_angle_delta_bic_h'+str(h)] = min(x['bic'] for x in models)-orbital['bic']
        if not models: raise ValueError('No identifiable scan model')
        best = min(models, key=lambda x:x['bic']); delta = best['bic']-orbital['bic']
        out.update(scan_angle_tested=True, scan_angle_status='tested',
                   scan_angle_delta_bic=delta, scan_angle_flag=bool(delta<0),
                   scan_angle_pass=bool(delta>=0), scan_angle_bic_orbit=orbital['bic'],
                   scan_angle_bic_scan=best['bic'], scan_angle_best_harmonic=best['harmonic'],
                   scan_angle_formal_chi2=orbital['formal_chi2'])
    except Exception as exc:
        out.update(scan_angle_status='failed', scan_angle_error=type(exc).__name__+': '+str(exc)[:400])
    finally:
        out['scan_angle_cpu_seconds'] = time.process_time()-cpu
        out['scan_angle_wall_seconds'] = time.monotonic()-start
    return out
