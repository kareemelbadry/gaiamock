'''
Gaia DR4 epoch astrometry: from the CCD-level archive product (DataLink retrieval type EPOCH_ASTROMETRY) to one along-scan
(AL) position per field-of-view transit, as used for OpenOrbit v2.4 (recipe epoch-cuts-20261117-0x50).

For each transit:
  1. reject the transit if it is flagged blended or multipeak (or if either flag is missing);
  2. use only the AF CCDs (not the sky mapper) that AGIS used along scan (used_by_agis_al); at least 3 are required;
  3. drop CCDs with invalid values or with ccd_proc_flags & 0x50 (bits 4 and 6) set; at least 3 must remain;
     with gate4=True (the catalog does this for sources with G < GATE4_G_MAX = 6.0), bits 4 and 6 are first cleared for gate-4
     AF CCDs whose ccd_proc_flags are exactly 832 (AF2-AF9) or 9024 or 9040 (AF1), the values the DPAC NSS supplementary run
     accepts for gate 4 (Gaia DR4 documentation, Sect. 11.1.3.1). Stars brighter than G ~ 6 are observed with gate 4, and
     almost all of their AF CCDs carry these values, so without this rule every transit of a star with G < 5.5 is rejected;
  4. drop CCDs whose centroid is more than 5 sigma (their own formal error) from the median of the transit; at least 3 must
     remain;
  5. average the rest with inverse-variance weights: the AL position, its formal error 1 / sqrt(sum 1/sigma^2), the scan
     angle (circular mean) and the barycentric observation time; the AL parallax factor is the transit's.
Perspective acceleration: the epoch astrometry gives positions relative to a fixed reference point, so the motion of nearby
stars with large radial velocities curves away from the linear model of the fit. perspective_correction() gives the part
that depends on the radial velocity; OpenOrbit subtracts it where it matters (see catalog.fit_catalog_solution).

Duplicate transit IDs are skipped before reduction. Accepted transits are sorted by time. Times are in years from J2017.5 (JD 2457936.875, TCB),
the reference epoch of DR4. The formal errors returned here must be multiplied by k(G, BP-RP) (gaiamock.dr4.uncertainties)
before fitting; gaiamock.dr4.fit_catalog_solution does this.
'''
import collections
import math
import time

import numpy as np

RECIPE = 'epoch-cuts-20261117-0x50'
REFERENCE_JD = 2457936.875          # J2017.5 (TCB): the DR4 reference epoch; t_ast_yr = 0 here
TIME_ORIGIN_JD = 2455197.5          # zero point of obs_time_tcb (2010-01-01T00:00:00 TCB)
NS_PER_DAY = 86400e9
CCD_VETO_MASK = 0x50
JD_FIRST, JD_LAST = 2456941.6, 2458869.42   # first and last accepted epoch of the published DR4 epoch astrometry
N_CCD = 10                                   # SM + AF1..AF9 per transit
SCIENCE_KEYS = ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err')
RECIPE_GATE4 = RECIPE + '+gate4'    # the recipe with the gate-4 rule (catalog v2.1, sources with G < GATE4_G_MAX)
GATE4_G_MAX = 6.0                   # the catalog applies the gate-4 rule to sources with G < 6.0, and only to them
GATE4_FLAGS_AF1 = (9024, 9040)      # ccd_proc_flags of gate-4 AF1 CCDs accepted by the gate-4 rule
GATE4_FLAGS_AF = (832,)             # ... and of gate-4 AF2-AF9 CCDs (bits 6, 8, 9: cosmetic, saturation removed, window cut)


def reduce_transit(blended, multipeak, used_by_agis_al, ccd_proc_flags, centroid_pos_al, centroid_pos_error_al,
                   obs_time_tcb, scan_pos_angle, parallax_factor_al, obs_time_bary_corr):
    '''
    Reduce one transit to one AL position. Per-CCD arguments are length-10 arrays (SM, AF1-AF9), with NaN (or None) for
    missing values; blended and multipeak are booleans or None if missing. Units are those of the DR4 archive: positions
    and errors in mas, times in ns, scan angles in degrees.
    Returns (values, reason, n_clipped): values = (t_ast_yr, psi [rad], plx_factor, ast_obs [mas], ast_err [mas]) or None
    if the transit is rejected, reason = 'accepted' or the reason for rejection, n_clipped = CCDs dropped by the 5 sigma clip.
    '''
    if blended is True or multipeak is True:
        return None, ('blended_and_multipeak' if blended and multipeak else ('blended' if blended else 'multipeak')), 0
    used = _ccd(used_by_agis_al, object)
    good = np.array([u is True or (isinstance(u, (bool, np.bool_)) and bool(u)) for u in used])
    good[0] = False                                        # the sky-mapper CCD is never used
    if good.sum() < 3:
        return None, 'fewer_than_3_agis_af', 0
    if blended is None or multipeak is None:
        return None, 'unknown_epoch_flag', 0
    flags = np.array([-1 if (f is None or (isinstance(f, float) and not np.isfinite(f))) else int(f) & 0xffff for f in _ccd(ccd_proc_flags, object)])
    y, error, t, angle = [_ccd(v, float) for v in (centroid_pos_al, centroid_pos_error_al, obs_time_tcb, scan_pos_angle)]
    pf, bary = _scalar(parallax_factor_al), _scalar(obs_time_bary_corr)
    if not np.isfinite(pf) or not np.isfinite(bary):
        return None, 'invalid_epoch_geometry', 0
    good &= np.isfinite(y) & np.isfinite(error) & (error > 0) & np.isfinite(t) & np.isfinite(angle)
    good &= (flags >= 0) & ((flags & CCD_VETO_MASK) == 0)
    if good.sum() < 3:
        return None, 'fewer_than_3_after_validity_cosmetic', 0
    med = np.median(y[good])
    rejected = good & (np.abs(y - med) > 5 * error)
    clipped = int(rejected.sum()); good &= ~rejected
    if good.sum() < 3:
        return None, 'fewer_than_3_after_clip', clipped
    y, error, t, angle = y[good], error[good], t[good], np.deg2rad(angle[good])
    emin = error.min(); weights = (emin / error)**2; weights /= weights.sum()      # scaled weights avoid overflow
    mean = float(weights @ y)
    epoch_error = float(emin / np.sqrt(np.sum((emin / error)**2)))
    psi = float(np.arctan2(weights @ np.sin(angle), weights @ np.cos(angle)))
    time_year = float(weights @ ((t / NS_PER_DAY + (TIME_ORIGIN_JD - REFERENCE_JD) + bary / NS_PER_DAY) / 365.25))
    values = (time_year, psi, float(pf), mean, epoch_error)
    if not all(math.isfinite(v) for v in values) or epoch_error <= 0:
        raise ValueError('nonfinite reduced astrometry')
    return values, 'accepted', clipped


def _ccd(v, dtype):
    '''a per-CCD value as a length-10 array; masked or missing entries become NaN (floats) or None (objects)'''
    if v is None:
        return np.full(N_CCD, np.nan) if dtype is float else np.full(N_CCD, None, dtype=object)
    m = np.ma.getmaskarray(v) if np.ma.isMaskedArray(v) else np.zeros(np.shape(v), bool)
    a = np.ma.getdata(v)
    if len(a) != N_CCD:
        raise ValueError('expected %d CCD values (SM + AF1-AF9), got %d' % (N_CCD, len(a)))
    if dtype is float:
        out = _as_float64(a)
        out[m] = np.nan
        return out
    out = np.empty(N_CCD, dtype=object)
    for i in range(N_CCD):
        out[i] = None if m[i] else a[i].item() if hasattr(a[i], 'item') else a[i]
    return out


def _as_float64(a):
    """float64 values of an archive column (float32 columns are converted exactly, as in the catalog reduction)"""
    return np.asarray(a, float)


def _scalar(v):
    if v is None or np.ma.is_masked(v):
        return np.nan
    a = np.asarray(np.ma.getdata(v))
    return float(_as_float64(a.reshape(1))[0])


def _flag(v):
    if v is None or np.ma.is_masked(v):
        return None
    return bool(v)


MAS_PER_RAD = 180 / np.pi * 3600e3
AU_KMS_YR = 4.740470446             # km/s per au/yr


def perspective_correction(t_ast_yr, psi, plx_factor, parallax, pmra, pmdec, radial_velocity):
    '''
    AL displacement [mas] caused by the radial motion of a source, which the linear model of the fit does not include. To
    second order in the small quantities, the exact local-plane coordinates of a source in uniform space motion (Gaia DR4
    astrometric solution paper, Eq. D.1) are those of the linear model divided by 1 + tau mu_r, where mu_r = v_r parallax / A_u
    is the radial proper motion and tau the time from J2017.5, so
        delta_AL = -tau mu_r [tau (pmra sin psi + pmdec cos psi) + parallax plx_factor].
    The first term is the perspective acceleration (-tau^2 mu mu_r), the second the change of the parallax with distance.
    Subtract delta_AL from ast_obs. Second-order terms that do not depend on v_r are omitted: they are below 0.03 mas even for
    Kapteyn's star (chi2 < 0.4 over DR4).
    parallax [mas], pmra, pmdec [mas/yr]: gaia_source; radial_velocity [km/s]: see perspective_inputs.
    '''
    t, psi = np.asarray(t_ast_yr, float), np.asarray(psi, float)
    mu_r = float(radial_velocity) * float(parallax) / AU_KMS_YR / MAS_PER_RAD          # 1/yr
    return -t * mu_r * (t * (float(pmra) * np.sin(psi) + float(pmdec) * np.cos(psi)) + float(parallax) * np.asarray(plx_factor, float))


def gate4_flags(ccd_proc_flags, gates):
    '''
    The gate-4 rule: ccd_proc_flags of one transit (length 10: SM, AF1-AF9) with bits 4 and 6 cleared for the AF CCDs observed
    with gate 4 whose flags are exactly GATE4_FLAGS_AF1 (AF1) or GATE4_FLAGS_AF (AF2-AF9); every other CCD is unchanged.
    Returns (flags, number of CCDs changed).
    '''
    f = _ccd(ccd_proc_flags, object); g = _ccd(gates, object)
    out = f.copy(); n = 0
    for j in range(1, N_CCD):
        if f[j] is None or g[j] is None or int(g[j]) != 4:
            continue
        v = int(f[j])
        if (j == 1 and v in GATE4_FLAGS_AF1) or (j > 1 and v in GATE4_FLAGS_AF):
            out[j] = v & ~CCD_VETO_MASK; n += 1
    return out, n


def reduce_epoch_astrometry(table, gate4=False):
    '''
    Reduce the CCD-level DR4 epoch astrometry of one source (an astropy Table from download_epoch_astrometry: one row per
    transit, DATAMODEL_STANDARD column names) to epoch-level AL astrometry.
    gate4: apply the gate-4 rule (gate4_flags) before the CCD veto. The catalog does this for sources with G < GATE4_G_MAX
        (recipe RECIPE_GATE4) and not for fainter ones (RECIPE); fit_source chooses accordingly.
    Returns a dict with arrays t_ast_yr [yr from J2017.5], psi [rad], plx_factor, ast_obs [mas], ast_err [mas, formal], and
    transit_id, sorted by time, plus 'reasons' (a Counter of the outcome of every unique transit), 'n_clipped_ccds', 'recipe'
    and 'n_gate4_ccds' (CCDs accepted by the gate-4 rule).
    '''
    seen, rows, reasons, clipped, n4 = {}, [], collections.Counter(), 0, 0
    for r in table:
        tid = int(r['transit_id'])
        if tid in seen:
            continue                                        # duplicate rows of the same transit
        seen[tid] = True
        flags = r['ccd_proc_flags']
        if gate4:
            flags, n = gate4_flags(flags, r['gates'])
            n4 += n
        values, reason, n = reduce_transit(_flag(r['blended']), _flag(r['multipeak']), r['used_by_agis_al'], flags,
                                           r['centroid_pos_al'], r['centroid_pos_error_al'], r['obs_time_tcb'],
                                           r['scan_pos_angle'], r['parallax_factor_al'], r['obs_time_bary_corr'])
        reasons[reason] += 1; clipped += n
        if values is not None:
            rows.append((values, tid))
    rows.sort(key=lambda x: (x[0][0], x[1]))              # by time, then transit_id
    out = {k: np.array([v[0][i] for v in rows], float) for i, k in enumerate(SCIENCE_KEYS)}
    out['transit_id'] = np.array([v[1] for v in rows], np.int64)
    out['reasons'] = reasons; out['n_clipped_ccds'] = clipped
    out['recipe'] = RECIPE_GATE4 if gate4 else RECIPE; out['n_gate4_ccds'] = n4
    return out


def download_epoch_astrometry(source_id, retries=4, wait=20, verbose=False):
    '''
    The CCD-level DR4 epoch astrometry of one source from the ESA Gaia archive (anonymous DataLink, retrieval type
    EPOCH_ASTROMETRY, DATAMODEL_STANDARD), as an astropy Table with one row per transit. Needs astroquery.
    '''
    from astroquery.gaia import GaiaClass
    err = None
    for attempt in range(retries):
        try:
            d = GaiaClass().load_data(ids=[int(source_id)], data_release='Gaia DR4', retrieval_type='EPOCH_ASTROMETRY',
                                      data_structure='DATAMODEL_STANDARD', format='votable', avoid_datatype_check=True,
                                      verbose=verbose, dump_to_file=False)
            tabs = [v[0].to_table() for v in d.values()]
            if len(tabs) != 1:
                raise ValueError('expected one table for source %d, got %d' % (source_id, len(tabs)))
            return tabs[0]
        except Exception as exc:                             # the archive drops connections now and then
            err = exc
            if attempt < retries - 1:
                time.sleep(wait)
    raise RuntimeError('download of the epoch astrometry of %d failed: %s' % (source_id, err))


GAIA_SOURCE_COLUMNS = ('source_id', 'ra', 'dec', 'phot_g_mean_mag', 'bp_rp', 'parallax', 'parallax_error', 'tentative_parallax_bias',
                       'pmra', 'pmdec', 'radial_velocity', 'radial_velocity_error', 'rv_used_in_astrometry',
                       'ruwe', 'ipd_frac_multi_peak', 'ipd_frac_odd_win', 'ipd_gof_harmonic_amplitude', 'visibility_periods_used')


RV_ERROR_MAX = 5.0                  # km/s: DR4 radial velocities used for the perspective correction when AGIS used none


def perspective_inputs(gs):
    '''the perspective argument of fit_catalog_solution from a gaia_source row (dict), as in the catalog: parallax, pmra, pmdec and
    the radial velocity, rv_used_in_astrometry (the value AGIS used) if nonzero, else radial_velocity if radial_velocity_error <
    RV_ERROR_MAX (this excludes, e.g., spurious RVS velocities of white dwarfs); None if any of them is missing'''
    rv = gs.get('rv_used_in_astrometry', np.nan)
    if not (np.isfinite(rv) and rv != 0):
        rv = gs.get('radial_velocity', np.nan) if gs.get('radial_velocity_error', np.inf) < RV_ERROR_MAX else np.nan
    out = dict(parallax=gs.get('parallax', np.nan), pmra=gs.get('pmra', np.nan), pmdec=gs.get('pmdec', np.nan), radial_velocity=rv)
    return out if all(np.isfinite(v) for v in out.values()) else None


def query_gaia_source(source_id, columns=GAIA_SOURCE_COLUMNS):
    '''
    The DR4 gaia_source columns the catalog fit needs (G, BP-RP, tentative_parallax_bias, ipd_frac_multi_peak) and a few
    others, from the ESA Gaia archive, as a dict. Missing values are NaN. Needs astroquery.
    '''
    from astroquery.gaia import Gaia
    job = Gaia.launch_job('SELECT %s FROM gaiadr4.gaia_source WHERE source_id = %d' % (', '.join(columns), int(source_id)))
    t = job.get_results()
    if len(t) != 1:
        raise ValueError('source %d not found in gaiadr4.gaia_source' % source_id)
    t.rename_columns(t.colnames, [c.lower() for c in t.colnames])
    out = {}
    for c in columns:
        v = t[c][0]
        out[c] = int(v) if c == 'source_id' else (np.nan if np.ma.is_masked(v) else float(v))
    return out
