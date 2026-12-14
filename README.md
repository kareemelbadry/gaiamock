# gaiamock

This is a package for simulating Gaia astrometry at the epoch level. Install it from PyPI with:

```
pip install gaiamock
```

Binary wheels include GSL and are available for Linux (Intel/AMD and ARM64) and macOS 15 or later (Intel and Apple Silicon). After installation, download the scanning-law data as described in step (3) below. If pip needs to build from source, or you want to install the development version, follow steps (1) and (2).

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
`[mcmc]` (emcee and scipy) for the MCMC fitting functions, and `[dust]` ([mwdust](https://github.com/jobovy/mwdust)) to simulate sources distributed throughout the Galaxy with dust.

(3) Download the precomputed Gaia scanning law (healpix_scans.zip: 49152 fits files, 984 MB after unzipping) by running
```
gaiamock-download
```
in a terminal. By default this puts the data in ~/.gaiamock. To keep it somewhere else, set the environment variable `GAIAMOCK_DATA_DIR` to that directory, both when downloading and when using gaiamock. `gaiamock-download --where` prints where gaiamock looks for the data.

If the download doesn't work, download healpix_scans.zip in a browser from [this](https://caltech.box.com/s/4f7q6qdh0bku881bzvzxc4cm5u0902cf) link and then run `gaiamock-download path/to/healpix_scans.zip` to unpack it into the right place.

If you already downloaded the data for an older version of gaiamock, you don't need to download it again:
- if you installed from your existing clone with `pip install -e .`, the healpix_scans/ directory (and healpix_16_med_ruwe.npz) at the top of the clone, where older versions of these instructions put them, is still found automatically.
- otherwise, set `GAIAMOCK_DATA_DIR=/path/to/old/gaiamock` (the directory containing healpix_scans/), or move healpix_scans/ into ~/.gaiamock.

(4) You are ready to go! Some basic functionality is demonstrated in the [demo notebook](docs/demo.ipynb). The [orbit-fitting tutorial](docs/orbit_fitting_tutorial.ipynb) walks through fitting mock epoch astrometry and comparing optimizers. Orbit fitting defaults to `periodogram_multistart_v2`; pass `optimizer="periodogram_multistart"` to use the previous search. To fit real Gaia DR4 epoch astrometry, or to simulate it, see [the DR4 section](#gaia-dr4-epoch-astrometry-and-the-astrometric-orbit-catalog), the [DR4 example notebook](docs/dr4_catalog_example.ipynb) and the [DR4 simulation demo](docs/dr4_simulation_demo.ipynb). You can check that everything works with `pip install -e ".[test]"` and then `pytest`.

This code is regularly updated and includes functionality beyond what is shown in the demo. If you have questions, or if you spot a bug, please contact me at kelbadry@caltech.edu. 

The release distribution is licensed under GPL-3.0-or-later because it links to GNU GSL. The original MIT notice for gaiamock-authored source is retained. Each official wheel includes the complete corresponding source for gaiamock and its bundled GSL in `gaiamock/_sources/`. See [THIRD_PARTY_NOTICES](https://github.com/kareemelbadry/gaiamock/blob/main/THIRD_PARTY_NOTICES) for license details and rebuild instructions.

# Gaia DR4: epoch astrometry and the astrometric orbit catalog

The `gaiamock.dr4` subpackage is the code that produced the Gaia DR4 astrometric orbit catalog (El-Badry et al., in prep.). Install it with `pip install "gaiamock[dr4]"` (this adds astroquery, for the downloads). It can:

- **reduce real data** (`gaiamock.dr4.epochs`): download the CCD-level DR4 epoch astrometry of a source from the ESA archive, and reduce it to one along-scan position per field-of-view transit with the catalog's filters. Blended and multipeak transits are rejected. Only the AF CCDs used by AGIS are kept, minus those with `ccd_proc_flags & 0x50` and those more than 5 sigma from the transit median. The rest are averaged with inverse-variance weights. Stars brighter than G ≈ 6 are observed with gate 4, and almost all of their CCDs carry flags that this veto rejects; for sources with G < 6 the catalog (v2.1) therefore accepts the gate-4 flag values that the DPAC NSS pipeline accepts (`reduce_epoch_astrometry(table, gate4=True)`).
- **rescale the uncertainties** (`gaiamock.dr4.uncertainties`): `epoch_error_scale(G, bp_rp)` gives the factor k by which the formal epoch uncertainties must be multiplied, measured from DR4 as the square root of the 41st percentile of the five-parameter reduced chi2 in 0.1 x 0.1 mag cells of G and BP-RP. `formal_epoch_error(G, bp_rp)` gives the typical formal epoch uncertainty of DR4 sources. `k_adaptive(G, bp_rp)` is the version of the k map in which sparse cells are merged into larger blocks, calibrated on gate-4 epochs at G < 6. `k_for_fit(G, bp_rp)` gives k as used for the catalog fits: the adaptive map at G < 6 and where the 0.1-mag table has no value, the table elsewhere.
- **fit like the catalog** with `gaiamock.dr4.fit_catalog_solution`. The convenience function `fit_source(source_id)` downloads and reduces the epochs, passes their transit IDs and supplies the inputs for perspective acceleration. The fit uses the selected single-star model for triage, the ordinary five-parameter parallax to set the minimum period, and the same error scale k for both models. It includes outlier clipping, scan-angle and alternate-period tests, long-period posterior sampling, jackknife checks and the catalog flags.
- **simulate DR4 epoch astrometry** (`gaiamock.dr4.predict_epoch_astrometry`, `dr4_epochs`):
  - epochs from the scanning law, within the span of the published DR4 epoch astrometry (JD 2456941.6 to 2458869.42), thinned by the measured fraction of predicted transits that become accepted epochs;
  - G- and color-dependent formal uncertainties, with noise k(G, BP-RP) times larger;
  - output in the same form as real data, so that simulated sources can be fit with `fit_catalog_solution`.

### Reproducing catalog v2.4

```python
import gaiamock.dr4 as dr4

result, ep, gs = dr4.fit_source(source_id)
print(result["in_catalog"], result["template_used"], result["template_z"])
```

If you already have reduced epochs, pass `transit_id=ep["transit_id"]` to `fit_catalog_solution` alongside the time-sorted epoch arrays. Keep the IDs as integers. Their low bits encode the field of view, CCD row and across-scan position. `dr4.field_template(ep["t_ast_yr"], ep["transit_id"], gs["bp_rp"])` evaluates the [published calibration](src/gaiamock/dr4/data/field-template.csv) in mas. It uses BP−RP clipped to [−0.7, 4.5] and 1.9 for missing color.

For at least 20 accepted transits, `dr4.template_score` measures the signed correlation of the single-star residuals with template differences within groups of transits separated by at most 0.3 days. At |Z| ≥ 4 the fit includes the **full** template as an extra linear column in the single-star fit, every trial orbit, competing scan-angle models and the long-period posterior. The choice is fixed before clipping and repeated for each jackknife omission. `template_alpha` is the signed amplitude in the orbit fit. Its uncertainty and correlations are in `sigma_template_alpha` and `template_corr_vec`. The 12 × 12 `covariance` already accounts for fitting this amplitude.

Omitting transit IDs runs the ordinary fit and leaves `template_z` as NaN. Scanning-law simulations have no measured transit IDs or field offsets. For injection tests that include selection by Z, inject the orbit into real epochs and supply their IDs when refitting.

The catalog requires finite G and `G + 5 log10(parallax_fitted_mas / 100) < 22`. Reduced orbital χ² uses the number of retained epochs minus 13 parameters with the template or 12 otherwise. The catalog excludes χ²ν ≥ 2 and sets bit 32 for 1.5 ≤ χ²ν < 2. Among catalog rows, `(flag_bits & 32) == 0` selects the v2.3 sample and `flag_bits == 0` selects unflagged solutions.

The [DR4 example notebook](docs/dr4_catalog_example.ipynb) downloads the epoch astrometry of Gaia BH1, fits it, compares the result with its row in the catalog, and fits simulated data for the same source. The [DR4 simulation demo](docs/dr4_simulation_demo.ipynb) shows the DR4 epoch uncertainties, simulates and fits sources, and goes through the catalog's cuts and flags one at a time. It ends with a detection probability against distance.

**Reproducing the catalog exactly.** The catalog was computed on x86-64 Linux with the library built with `GAIAMOCK_CFLAGS="-O3 -march=x86-64-v3"` (see "Faster builds" above). With that build, this code reproduces the catalog fits of 423 test sources exactly, apart from the float32 storage of some catalog columns. Floating-point rounding depends on the platform and compiler flags, and the orbit search and the posterior sampling propagate it. On other builds (we tested Apple silicon with the default flags), catalog membership, cuts, flags and jackknife fractions are identical for all 423 sources. Best-fit values agree to about 1e-7, and Hessian uncertainties and long-period posterior percentiles to about 1%.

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
