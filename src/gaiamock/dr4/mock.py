'''
Simulated Gaia DR4 epoch astrometry, at the level of the epoch-averaged AL positions of gaiamock.dr4.epochs (one per
field-of-view transit). These mock epochs have no transit IDs and no imposed field offsets. To use the template test,
inject a signal into real reduced epochs and pass their transit IDs to gaiamock.dr4.fit_catalog_solution.

* Epochs: the transits predicted by the Gaia scanning law at the source position (gaiamock's healpix_scans tables) within
  the span of the published DR4 epoch astrometry (JD 2456941.6 to 2458869.42), each kept with the probability that a
  predicted transit becomes an accepted epoch for a source of this G (and, optionally, local source density), as measured
  from the DR4 data (data/acceptance_vs_G.csv; about 0.80 at 13 < G < 19 overall).
* Uncertainties: the formal epoch error is the median formal error of DR4 sources with this G and BP-RP
  (data/epoch_error_grid.csv); the actual scatter is k(G, BP-RP) times larger (data/k_grid.csv). The returned ast_err are the
  formal errors, as in the archive, so the fit applies k exactly as for real data.
* Signal: the five-parameter motion plus a Keplerian photocenter orbit, in the model of the orbit fit:
    eta = (dra + pmra t) sin psi + (ddec + pmdec t) cos psi + parallax f_plx + (B X + G Y) sin psi + (A X + F Y) cos psi,
    X = cos E - e, Y = sqrt(1 - e^2) sin E, E - e sin E = 2 pi (t [d] - Tp) / P, t in days from J2017.5.

Not modeled: correlated noise, outliers, the scatter of formal errors between epochs and between sources, and blending.
'''
import numpy as np

from .. import gaiamock as gm
from .epochs import JD_FIRST, JD_LAST, REFERENCE_JD
from .uncertainties import epoch_error_scale, formal_epoch_error, read_table

_ACC = None
_COLS = ['scanAngle[rad]', 'parallaxFactorAlongScan', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]']


def accepted_fraction(phot_g_mean_mag, density_deg2=None):
    '''
    Mean fraction of the scanning-law transits that become accepted DR4 epochs, at this G; for all sources (default) or for
    sources at this local density of gaia_source sources [deg^-2]. Interpolated in G between 0.1 mag bins.
    '''
    global _ACC
    if _ACC is None:
        _ACC = read_table('acceptance_vs_G.csv')
    a = _ACC
    every = (a['density_min_deg2'] == 0) & np.isinf(a['density_max_deg2'])         # rows for all sources
    if density_deg2 is None:
        m = every
    else:
        d = float(density_deg2)
        m = ~every & (a['density_min_deg2'] <= d) & (d < a['density_max_deg2'])
    g, r = a['G_lo'][m] + 0.05, a['ratio_mean'][m]
    o = np.argsort(g)
    return float(np.clip(np.interp(float(phot_g_mean_mag), g[o], r[o]), 0, 1))


def dr4_epochs(ra, dec, phot_g_mean_mag=None, density_deg2=None, thin=True, rng=None):
    '''
    Times [yr from J2017.5], scan angles [rad] and AL parallax factors of the DR4 epochs of a source at (ra, dec) [deg],
    sorted by time. With thin=True (and a G magnitude), each predicted transit is kept with the measured acceptance
    probability (accepted_fraction). Needs gaiamock's scanning-law files (healpix_scans; see the README).
    '''
    rng = np.random.default_rng(rng)
    tab = gm.get_gost_one_position(ra, dec, data_release='dr5', binned=True)
    psi, pf, jd = [np.asarray(x, float) for x in gm.fetch_table_element(_COLS, tab)]
    m = (jd >= JD_FIRST) & (jd <= JD_LAST)
    if thin and phot_g_mean_mag is not None:
        m &= rng.uniform(size=len(jd)) < accepted_fraction(phot_g_mean_mag, density_deg2)
    o = np.argsort(jd[m])
    return (jd[m][o] - REFERENCE_JD) / 365.25, psi[m][o], pf[m][o]


def thiele_innes(a0_mas, inc, Omega, omega):
    '''Thiele-Innes elements (A, B, F, G) [mas] from the photocenter semimajor axis and the angles [rad], in gaiamock's
    convention (inc = 0 or pi face-on, pi/2 edge-on; Omega the longitude of the ascending node, omega the argument of
    periastron)'''
    A = a0_mas * (np.cos(omega) * np.cos(Omega) - np.sin(omega) * np.sin(Omega) * np.cos(inc))
    B = a0_mas * (np.cos(omega) * np.sin(Omega) + np.sin(omega) * np.cos(Omega) * np.cos(inc))
    F = -a0_mas * (np.sin(omega) * np.cos(Omega) + np.cos(omega) * np.sin(Omega) * np.cos(inc))
    G = -a0_mas * (np.sin(omega) * np.sin(Omega) - np.cos(omega) * np.cos(Omega) * np.cos(inc))
    return A, B, F, G


def model_al(t_ast_yr, psi, plx_factor, parallax, pmra=0., pmdec=0., ra_offset=0., dec_offset=0., period=None, ecc=0., Tp=0.,
             A=0., B=0., F=0., G=0., c_funcs=None):
    '''AL position [mas] of the five-parameter motion plus a photocenter orbit (period [d], Tp [d from J2017.5]; Thiele-Innes
    elements [mas]), in the model of the orbit fit'''
    t, psi = np.asarray(t_ast_yr, float), np.asarray(psi, float)
    s, c = np.sin(psi), np.cos(psi)
    eta = (ra_offset + pmra * t) * s + (dec_offset + pmdec * t) * c + parallax * np.asarray(plx_factor, float)
    if period is not None:
        c_funcs = c_funcs if c_funcs is not None else gm.read_in_C_functions()
        E = gm.solve_kepler_eqn_on_array(M=2 * np.pi / period * (t * 365.25 - Tp), ecc=ecc, c_funcs=c_funcs)
        X, Y = np.cos(E) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(E)
        eta = eta + (B * X + G * Y) * s + (A * X + F * Y) * c
    return eta


def predict_epoch_astrometry(ra, dec, phot_g_mean_mag, bp_rp=np.nan, parallax=1.0, pmra=0., pmdec=0., period=None, ecc=0., Tp=0.,
                             a0_mas=0., inc=0., Omega=0., omega=0., density_deg2=None, epochs=None, rng=None, c_funcs=None):
    '''
    Simulated DR4 epoch astrometry of a source at (ra, dec) [deg] with G = phot_g_mean_mag and BP-RP = bp_rp (NaN: G only).
    parallax [mas], pmra, pmdec [mas/yr]; optional photocenter orbit: period [d], ecc, Tp (periastron time, d from J2017.5),
    a0_mas (photocenter semimajor axis; e.g. gaiamock.get_a0_mas(period, m1, m2, parallax, f)), inc, Omega, omega [rad].
    epochs: (t_ast_yr, psi, plx_factor) to use instead of dr4_epochs(ra, dec, G).
    Returns a dict with t_ast_yr, psi, plx_factor, ast_obs, ast_err (formal errors, as in the archive), sigma (the actual
    scatter, k x formal) and k. Fit it with gaiamock.dr4.fit_catalog_solution(..., phot_g_mean_mag, bp_rp, bias).
    '''
    rng = np.random.default_rng(rng)
    t, psi, pf = epochs if epochs is not None else dr4_epochs(ra, dec, phot_g_mean_mag, density_deg2=density_deg2, rng=rng)
    A, B, F, G = thiele_innes(a0_mas, inc, Omega, omega) if period is not None else (0., 0., 0., 0.)
    eta = model_al(t, psi, pf, parallax, pmra, pmdec, period=period, ecc=ecc, Tp=Tp, A=A, B=B, F=F, G=G, c_funcs=c_funcs)
    err = float(formal_epoch_error(phot_g_mean_mag, bp_rp))
    if not np.isfinite(err):
        raise ValueError('no DR4 epoch uncertainty at G = %s, BP-RP = %s' % (phot_g_mean_mag, bp_rp))
    k = float(epoch_error_scale(phot_g_mean_mag, bp_rp))
    k = k if np.isfinite(k) else 1.0
    n = len(t)
    return dict(t_ast_yr=np.asarray(t, float), psi=np.asarray(psi, float), plx_factor=np.asarray(pf, float),
                ast_obs=eta + rng.normal(0., k * err, n), ast_err=np.full(n, err), sigma=np.full(n, k * err), k=k)
