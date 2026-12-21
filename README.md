# gaiamock

gaiamock simulates Gaia epoch astrometry and fits binary orbits. Version 1.1.0 adds Gaia DR4 epoch astrometry and the [OpenOrbit v2.4](#openorbit-v24) orbit fits.

Install or upgrade from PyPI with

```sh
python -m pip install --upgrade gaiamock
```

For Gaia archive downloads, use `python -m pip install --upgrade "gaiamock[dr4]"` instead.

Binary wheels include GSL and are available for Linux (Intel/AMD and ARM64) and macOS 15 or later (Intel and Apple Silicon). Simulations need the scanning-law data in step (3). Fitting real DR4 data does not. If pip needs to build from source, or you want to install the development version, follow steps (1) and (2).

(1) If you don't already have it installed, install [GSL](https://www.gnu.org/software/gsl/), which is needed to compile gaiamock's C code. For example:

| | |
|---|---|
| macOS (Homebrew) | `brew install gsl` |
| Debian/Ubuntu | `sudo apt install libgsl-dev` |
| conda | `conda install -c conda-forge gsl` |
| HPC clusters | `module load gsl` (before running pip below) |

(2) Install gaiamock with pip:
```
pip install git+https://github.com/kareemelbadry/gaiamock.git
```
or, if you want to edit the code, clone this repository and install it in editable mode:
```
git clone https://github.com/kareemelbadry/gaiamock.git
cd gaiamock
pip install -e .
```
This installs the required packages (numpy, matplotlib, astropy, healpy, and joblib) and compiles kepler_solve_astrometry.c. GSL is found automatically if `gsl-config` is on your PATH or GSL is in a standard location (Homebrew, conda, /usr/local, /usr). If yours is somewhere else, point pip at it with `GSL_DIR=/path/to/gsl pip install ...`, where /path/to/gsl is the directory containing include/gsl/.

**Faster builds (optional).** When you build from source, extra compiler flags can be passed with `GAIAMOCK_CFLAGS`. They make orbit fitting about 35% faster on x86-64 and about 20% faster on Apple silicon:

```
GAIAMOCK_CFLAGS="-O3 -march=x86-64-v3" pip install -e .                       # x86-64 (AVX2 and FMA)
GAIAMOCK_CFLAGS="-O3 -ffast-math -fno-finite-math-only" pip install -e .      # Apple silicon
```

On x86-64 the gain comes from the newer instruction set, so the library only runs on CPUs that have it (Intel Haswell / AMD Excavator or newer for `x86-64-v3`); `-march=native` targets the machine you build on, which is not safe on a cluster with mixed nodes. If you use `-ffast-math`, keep `-fno-finite-math-only`: the code relies on NaN and infinity checks. These flags change floating-point rounding, so results can differ in the last digits. The default build and the wheels on PyPI do not use them.

Some optional features need extra packages, which pip can install for you with e.g. `pip install -e ".[all]"`:
`[mcmc]` (emcee and scipy) for the MCMC fitting functions, `[dr4]` (astroquery) for Gaia archive downloads, and `[dust]` ([mwdust](https://github.com/jobovy/mwdust)) to simulate sources distributed throughout the Galaxy with dust.

(3) Download the precomputed Gaia scanning law (healpix_scans.zip: 49152 fits files, 984 MB after unzipping) by running
```
gaiamock-download
```
in a terminal. By default this puts the data in ~/.gaiamock. To keep it somewhere else, set the environment variable `GAIAMOCK_DATA_DIR` to that directory, both when downloading and when using gaiamock. `gaiamock-download --where` prints where gaiamock looks for the data.

If the download doesn't work, download healpix_scans.zip in a browser from [this](https://caltech.box.com/s/4f7q6qdh0bku881bzvzxc4cm5u0902cf) link and then run `gaiamock-download path/to/healpix_scans.zip` to unpack it into the right place.

If you already downloaded the data for an older version of gaiamock, you don't need to download it again:
- if you installed from your existing clone with `pip install -e .`, the healpix_scans/ directory (and healpix_16_med_ruwe.npz) at the top of the clone, where older versions of these instructions put them, is still found automatically.
- otherwise, set `GAIAMOCK_DATA_DIR=/path/to/old/gaiamock` (the directory containing healpix_scans/), or move healpix_scans/ into ~/.gaiamock.

(4) You are ready to go! Some basic functionality is demonstrated in the [demo notebook](https://github.com/kareemelbadry/gaiamock/blob/main/docs/demo.ipynb). The [orbit-fitting tutorial](https://github.com/kareemelbadry/gaiamock/blob/main/docs/orbit_fitting_tutorial.ipynb) walks through fitting mock epoch astrometry and comparing optimizers. Orbit fitting defaults to `periodogram_multistart_v2`; pass `optimizer="periodogram_multistart"` to use the previous search. To fit real Gaia DR4 epoch astrometry, or to simulate it, see [the DR4 section](#openorbit-v24), the [DR4 example notebook](https://github.com/kareemelbadry/gaiamock/blob/main/docs/dr4_catalog_example.ipynb) and the [DR4 simulation demo](https://github.com/kareemelbadry/gaiamock/blob/main/docs/dr4_simulation_demo.ipynb). You can check that everything works with `pip install -e ".[test]"` and then `pytest`.

This code is regularly updated and includes functionality beyond what is shown in the demo. If you have questions, or if you spot a bug, please contact me at kelbadry@caltech.edu. 

The release distribution is licensed under GPL-3.0-or-later because it links to GNU GSL. The original MIT notice for gaiamock-authored source is retained. Each official wheel includes the complete corresponding source for gaiamock and its bundled GSL in `gaiamock/_sources/`. See [THIRD_PARTY_NOTICES](https://github.com/kareemelbadry/gaiamock/blob/main/THIRD_PARTY_NOTICES) for license details and rebuild instructions.

## Fitting an orbit with a prior

The development version uses the v2 multistart search for both prior fitters. The [orbit-fitting tutorial](docs/orbit_fitting_tutorial.ipynb) compares three fits to the same mock epochs. To try either prior, install the checkout with `python -m pip install -e .` and use the same epoch arrays as in the tutorial.

```python
import gaiamock as gm

epochs = (t_ast_yr, psi, plx_factor, ast_obs, ast_err)
lib = gm.read_in_C_functions()
options = dict(ruwe_min=0, skip_acceleration=True, P_min=10)
beta = gm.fit_full_astrometric_cascade(
    *epochs, lib, eccentricity_priors=(1., 3.), **options)
cluster = gm.fit_full_astrometric_cascade(
    *epochs, lib, parallax_priors=(0.56, 0.02), **options)
```

Choose one prior per fit. A Beta(1, 3) prior adds `-4 log(1 - e)` to the objective and favors lower eccentricities. For an independent distance constraint, supply a **Gaussian parallax mean and standard deviation in mas**, on the same zero point as the epoch astrometry. The example assumes a cluster parallax of 0.56 ± 0.02 mas. A Gaussian in distance generally gives an asymmetric distribution in parallax.

The prior applies at the orbital stage. The earlier single-star and acceleration checks remain unconstrained. F2 and uncertainty inflation use only the astrometric residuals. With a parallax prior, `reject_outlier="clip"` clips epochs while keeping the prior in every refit. For a Beta prior, supply the retained epochs directly.

The existing `fit_full_astrometric_cascade_with_eccentricity_prior` and `fit_full_astrometric_cascade_with_parallax_prior` functions keep their original defaults for the period bounds and screening. Pass `optimizer="annealing"` to repeat the older search. At fixed period, phase and eccentricity, `get_astrometric_chi2` and `get_astrometric_likelihoods` accept `parallax_priors=(mean, sigma)` and include the Gaussian penalty.

## OpenOrbit v2.4

The `gaiamock.dr4` module implements the per-source reduction, orbit search, cuts and flags used for the **OpenOrbit** catalog of Gaia DR4 astrometric binaries (El-Badry et al. 2026). The release contains 4,141,690 solutions, including 3,670,350 with `flag_bits == 0`. The [catalog notebook](https://github.com/kareemelbadry/gaiamock/blob/main/docs/dr4_catalog_example.ipynb) compares five refits with `OpenOrbit_v2.4.fits`. The [simulation notebook](https://github.com/kareemelbadry/gaiamock/blob/main/docs/dr4_simulation_demo.ipynb) demonstrates the cuts and flags on mock data.

**Orbit uncertainties in the development version.** For new fits, the GitHub version uses analytic derivatives for ordinary 12-parameter orbits. The fixed step of `1e-8` in 1.1.0 can underestimate the uncertainties in period and semimajor axis, especially when the observations cover only part of an orbit. The orbit search is unchanged, but corrected uncertainties can change selection and flags. The 13-parameter template fits already used analytic derivatives.

To reproduce the v2.4 calculation from a development checkout, pass `legacy_jacobian=True` to `dr4.fit_source` or `dr4.fit_catalog_solution`. This includes high-χ² refits and jackknife trials. The pinned 1.1.0 release below uses the historical calculation without this keyword.

### Fit a Gaia DR4 source

To run the examples with the OpenOrbit v2.4 fitting code and the Gaia archive client, install the matching release from PyPI.

```sh
python -m pip install "gaiamock[dr4]==1.1.0"
```

```python
import gaiamock.dr4 as dr4

source_id = 4373465352415301632  # Gaia BH1, keep Gaia IDs as integers
result, ep, gs = dr4.fit_source(source_id)
print(result["status"], result["in_catalog"])
if result["in_catalog"]:
    print(result["period_days"], result["template_used"], result["flag_bits"])
```

For Gaia BH1 the search starts at 1 d and returns a period of about 185.441 d with no flags. `fit_source` downloads the CCD astrometry and `gaia_source` row, reduces each transit, and calls `fit_catalog_solution`. To repeat the fit with the returned inputs, use

```python
result = dr4.fit_catalog_solution(
    ep["t_ast_yr"], ep["psi"], ep["plx_factor"], ep["ast_obs"], ep["ast_err"],
    gs["phot_g_mean_mag"], gs["bp_rp"], gs["tentative_parallax_bias"],
    source_id=source_id, transit_id=ep["transit_id"],
    perspective=dr4.perspective_inputs(gs), ipd_frac_multi_peak=gs["ipd_frac_multi_peak"],
)
```

Supply **formal** epoch errors in mas, times in years from J2017.5 (TCB), scan angles in radians and integer transit IDs aligned with the time-sorted observations. Pass the original `tentative_parallax_bias`, using `NaN` if missing. The search and long-period sampler use zero for a missing bias. The reported corrected parallax and mass function use the [fallback table](https://github.com/kareemelbadry/gaiamock/blob/main/src/gaiamock/dr4/data/parallax_bias_fill.csv).

### From transits to an orbit

1. **Reduction and calibration.** `reduce_epoch_astrometry` rejects blended and multipeak transits, applies the AGIS, CCD flag and 5σ filters, and averages at least three surviving AF measurements with inverse-variance weights. At G < 6 use `gate4=True`. The fitter multiplies the formal errors by `k` from `k_for_fit(G, bp_rp)`. It uses the [adaptive map](https://github.com/kareemelbadry/gaiamock/blob/main/src/gaiamock/dr4/data/k_adaptive.csv) for gate 4 and as a fallback for sparse cells in the [standard grid](https://github.com/kareemelbadry/gaiamock/blob/main/src/gaiamock/dr4/data/k_grid.csv). It subtracts perspective acceleration when the correction leaves Δχ² > 1 after a five-parameter fit.
2. **Model choice and triage.** Require at least 13 transits in at least 12 visibility periods (gaps > 4 d). With at least 20 transits, the fitter uses their IDs and the [field calibration](https://github.com/kareemelbadry/gaiamock/blob/main/src/gaiamock/dr4/data/field-template.csv) to measure a signed within-group contrast, `template_z`. Groups split at gaps > 0.3 d. The template uses BP−RP clipped to [−0.7, 4.5], or 1.9 for missing color. At |Z| ≥ 4, all models fit the full template with a free signed amplitude. Omitting IDs disables this test. The selected five- or six-parameter fit must have `triage_chi2_dof > 1.30`.
3. **Search and cuts.** The ordinary five-parameter parallax sets the lower period limit to 1 d if the bias-subtracted parallax exceeds 2 mas and the fitted parallax significance exceeds 5. Otherwise the limit is 10 d. The upper limit is 10,000 d. The search clips up to three epochs. The basic cuts require valid uncertainties, a solution away from the search boundaries, semimajor axis and fitted parallax each above 5σ, and reduced orbital χ² < 2. The denominator is `n_epochs - 12 - int(template_used)` after clipping. Membership also requires [rule A](https://github.com/kareemelbadry/gaiamock/blob/main/src/gaiamock/dr4/rules.py) for scan-angle and competing-period tests, finite G, and `G + 5 log10(parallax_fitted_mas / 100) < 22` before bias correction.
4. **Diagnostics.** For periods above 1,000 d, use the `lp_*` posterior summaries alongside the best fit. The source ID seeds the sampler. For corrected mass functions above one solar mass, `run_jackknife="auto"` omits each visibility period in turn and repeats model selection. The refits use a reduced χ² ceiling of 1.5 for the original sample and 2 for the extension. Use `run_jackknife=True` to reproduce diagnostics for the 46 rows with a final mass function ≤ 1 solar mass that retained a jackknife from an earlier selection.

### Reading an OpenOrbit fit

`in_catalog` records whether this fit passed selection. A new fit can differ from the published v2.4 row. Only selected solutions have `flag_bits`. Warnings can overlap.

| Bit value | Warning |
|---:|---|
| 1 | Mass function > 1 solar mass and jackknife recovery below 70% or unavailable |
| 2 | Mass function > 1 solar mass and `ipd_frac_multi_peak` ≥ 5% or missing in Gaia |
| 4 | Period > 1,000 d and sampled semimajor-axis significance below 3 or unavailable |
| 8 | Period inside a [scanning-law window](https://github.com/kareemelbadry/gaiamock/blob/main/src/gaiamock/dr4/catalog.py) |
| 16 | Fitted parallax significance ≤ `max(5, 500 * P**(-2/3))`, with P in days |
| 32 | Reduced orbital χ² ≥ 1.5 and < 2 |

Use `flag_bits == 0` for the unflagged sample and `(flag_bits & 32) == 0` to recover v2.3 from the v2.4 table. For real sources pass `NaN` for missing image diagnostics. The default `None` skips bit 2 for simulations.

`parameters` and `covariance` follow `dr4.THETA_NAMES`. The 12 × 12 covariance marginalizes over the template amplitude when fitted. `corr_vec` packs the 66 correlations by columns of the upper triangle, in FITS order. `template_alpha`, `sigma_template_alpha` and `template_corr_vec` describe the extra parameter. The fit also returns the Campbell elements and `covariance_campbell`.

**Numerical reproducibility.** The production build used x86-64 Linux and `GAIAMOCK_CFLAGS="-O3 -march=x86-64-v3"`. Results can vary with the compiler, platform and numerical libraries. Even when the best period agrees, the runner-up period, uncertainties and long-period posterior summaries can differ. The original fits used full-precision error scales. The standard-sector template screen, template refits and high-χ² extension reused stored float32 scales. The extension rechecks candidates near the stored significance and χ² thresholds, then applies the exact cuts to each refit. Leave `k` unset to follow these conventions. Some FITS columns are rounded, so use the published flags for exact membership.

### Simulations

After step (3), `dr4.predict_epoch_astrometry` samples the scanning law over JD 2456941.6–2458869.42, thins transits by the measured acceptance fraction and adds Gaussian noise to the along-scan orbit. The simulations use the typical formal error and standard-grid scale. They omit field offsets, correlated noise, blending and outliers. To test the field correction, inject the orbit into real reduced epochs and supply their transit IDs when refitting.

# A modified version to predict RUWE more reliably for small orbits and single stars

The default version of gaiamock does a pretty good job of predicting RUWE for binaries with "large" photocenter orbits -- see e.g. Figure 1 of [this](https://arxiv.org/abs/2504.11528) paper. However, it doesn't accurately predict the RUWE distribution of single stars or binaries with barely-detectable orbital motion: it predicts a RUWE distribution that is narrower than observed. There are at least two reason for this: 

(a) The default gaiamock bins (i.e. averages) the 8-9 measurements from individual CCDs during a single FOV transit for computational speed. This reduces the variance in the predicted RUWE due to shot noise.

(b) The observed Gaia data (at least in DR3) displays systematic trends in the median RUWE with sky position, likely in part due to crowding (e.g. the median RUWE for bright stars is lowest near the Galactic center). The origin of these trends is not well understood.

An unbinned mode of gaiamock is available to improve the reliability of RUWE predictions. It does away with binning (and therefore is slower by a factor of a few, but still fast enough for most applications), and implements an empirical position-dependent rescaling of the epoch-level astrometric uncertainties. This is probably not the optimal way to model RUWE, but it is significantly more reliable than the default version of the code. 

To use it, do the following: 

(1) From [this](https://caltech.box.com/s/lnszhrytqjt4f28l6eoyghsxrs7vg25n) link, download the individual_ccds.zip and healpix_16_med_ruwe.npz files, and install them with
```
gaiamock-download individual_ccds.zip healpix_16_med_ruwe.npz
```
This unzips individual_ccds.zip into the same healpix_scans/ directory as the default scans (you can leave the other files that are already there).

(2) Pass `binned=False` to the functions that predict epoch astrometry (`predict_astrometry_luminous_binary`, `predict_astrometry_binary_in_terms_of_a0`, `predict_astrometry_single_source`) and to the functions you fit it with (e.g. `fit_full_astrometric_cascade`, `check_ruwe`). The functions that do both (`run_full_astrometric_cascade`, `run_only_5par_solution`, and `simulate_many_realizations_of_a_single_binary`) take `binned=False` too, e.g.
```
res = gaiamock.run_full_astrometric_cascade(..., binned=False)
```
This replaces the separate gaiamock_mod.py file used by older versions of gaiamock.
