'''
gaiamock.dr4: Gaia DR4 epoch astrometry as used for the DR4 astrometric orbit catalog (El-Badry et al., in prep.).

Reduce and fit real data
    epochs.download_epoch_astrometry(source_id)     CCD-level epoch astrometry from the ESA archive (needs astroquery)
    epochs.query_gaia_source(source_id)             G, BP-RP, tentative_parallax_bias, ... from gaiadr4.gaia_source
    epochs.reduce_epoch_astrometry(table, gate4)    CCD level -> one AL position per transit (the catalog's filters; the
                                                    catalog sets gate4 = G < 6, which accepts the flags of gate-4 CCDs)
    fit_catalog_solution(t, psi, f_plx, y, err, G, bp_rp, bias, source_id, transit_id=ep['transit_id'])
                                                    the catalog fit, cuts and flags for one source
    epochs.perspective_correction(...)              AL displacement from perspective acceleration (applied where it matters)
    fit_source(source_id)                           all of the above for one source

Uncertainties
    epoch_error_scale(G, bp_rp)                     k(G, BP-RP): rescaling of the formal epoch uncertainties
    k_adaptive(G, bp_rp), k_for_fit(G, bp_rp)       the adaptive k map, and k as used for the catalog fits (v2.1)
    formal_epoch_error(G, bp_rp), epoch_error(G, bp_rp)   typical formal and actual epoch uncertainties [mas]

Simulate DR4 epoch astrometry
    dr4_epochs(ra, dec, G)                          epochs, scan angles and parallax factors over the DR4 time span
    predict_epoch_astrometry(ra, dec, G, bp_rp, parallax, ..., period, ecc, Tp, a0_mas, inc, Omega, omega)
'''
from .epochs import (RECIPE, RECIPE_GATE4, GATE4_G_MAX, REFERENCE_JD, JD_FIRST, JD_LAST, reduce_transit,  # noqa: F401
                     reduce_epoch_astrometry, gate4_flags, perspective_correction, perspective_inputs,
                     download_epoch_astrometry, query_gaia_source)
from .uncertainties import epoch_error_scale, k_adaptive, k_for_fit, formal_epoch_error, epoch_error  # noqa: F401
from .template import field_template, template_score  # noqa: F401
from .catalog import (fit_catalog_solution, fit_source, fit_and_cut, fit_orbit, triage, jackknife, flag_bits,  # noqa: F401
                      fill_parallax_bias, mass_function, CHI2NU5_MIN, SCAN_WINDOWS,
                      campbell_elements, CAMPBELL_NAMES, THETA_NAMES)
from .mock import dr4_epochs, predict_epoch_astrometry, accepted_fraction, thiele_innes, model_al  # noqa: F401
