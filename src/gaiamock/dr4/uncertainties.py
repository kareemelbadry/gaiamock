'''
Uncertainties of Gaia DR4 epoch astrometry, at the level of the epoch-averaged along-scan (AL) positions made by
gaiamock.dr4.epochs (one position per field-of-view transit).

* epoch_error_scale(G, bp_rp): the factor k by which the formal epoch uncertainties must be multiplied. It was measured
  from the DR4 epoch astrometry itself: k = sqrt(41st percentile of the reduced chi2 of five-parameter fits) in 0.1 x 0.1
  mag cells of G and BP-RP, using up to 100 random sources per cell (cells with >= 20), interpolated between cells.
* k_adaptive(G, bp_rp): the adaptive k map of catalog v2.1, the value of the 0.1 x 0.1 mag cell, where sparse cells are
  merged into larger blocks (up to 1.6 mag) so that they have a value too. At G < 6 it is calibrated on epochs reduced with
  the gate-4 rule (gaiamock.dr4.epochs.gate4_flags), which the catalog uses for these stars.
* k_for_fit(G, bp_rp): k and its origin code exactly as used for the catalog fits (v2.1): the adaptive map at G < 6;
  epoch_error_scale at G >= 6, with the G-only row of the table for sources without BP-RP; the adaptive map where that has no
  value; and k = 1 where neither has one.
* formal_epoch_error(G, bp_rp): the median formal epoch uncertainty of DR4 sources in the same cells, for simulations.
  The actual scatter of the epochs is k times this.

The interpolation is deterministic (no triangulation), so that every platform gives the same k as the catalog fits.
'''
import os
from functools import lru_cache

import numpy as np

from .epochs import GATE4_G_MAX

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
K_GRID_VERSION = 'epoch-k-grid-20261203-p41-n100'
G0, C0, STEP = 3.6, -1.0, 0.1          # lower edges of the first cell, and the cell size, in G and BP-RP
NG, NC = 174, 90                       # number of cells: G 3.6-21.0, BP-RP -1.0-8.0
N_MIN = 20                             # cells with fewer sources are not used

# origin codes of k, as in the catalog column k_origin
ORIGIN_GRID = 8                        # k from G and BP-RP
ORIGIN_GRID_NO_COLOR = 9               # k from the G-only row (no BP-RP)
ORIGIN_UNITY_MISSING_COLOR = 3         # k = 1: no BP-RP and no value in the G-only row
ORIGIN_UNITY_OUTSIDE_GRID = 4          # k = 1: no value in the table at this G and BP-RP
ORIGIN_UNITY_MISSING_G = 5             # k = 1: no G
ORIGIN_BRIGHT_GATE4 = 10               # G < 6: adaptive map, calibrated on gate-4 epochs (catalog v2.1)
ORIGIN_ADAPTIVE = 11                   # G >= 6, no value in the k table: adaptive map (catalog v2.1)
K_ADAPTIVE_VERSION = 'adaptive-k-20261211'
GA0, NGA = 3.0, 180                    # the adaptive map: cells from G = 3.0 to 21.0 (BP-RP as above)


def read_table(name):
    '''a CSV file of the data directory as {column: float array}; lines starting with # are comments'''
    with open(os.path.join(DATA, name)) as f:
        lines = [l for l in f if l.strip() and not l.startswith('#')]
    names = lines[0].strip().split(',')
    vals = np.array([[float(x) if x not in ('', 'nan') else np.nan for x in l.strip().split(',')] for l in lines[1:]], float)
    return {c: vals[:, i] for i, c in enumerate(names)}


def _read(name, cols):
    t = read_table(name)
    return {c: t[c] for c in cols}


def _cell_arrays(tab, value):
    '''2D (G, BP-RP) and 1D (G-only row) arrays of a per-cell value; NaN where the table has no cell'''
    grid, row = np.full((NG, NC), np.nan), np.full(NG, np.nan)
    gi = np.rint((tab['g_lo'] - G0) / STEP).astype(int)
    col = tab['has_color'] > 0
    ci = np.rint((np.where(col, tab['bp_rp_lo'], C0) - C0) / STEP).astype(int)
    grid[gi[col], ci[col]] = value[col]
    row[gi[~col]] = value[~col]
    return grid, row


@lru_cache(maxsize=None)
def _k_grid():
    t = _read('k_grid.csv', ('g_lo', 'bp_rp_lo', 'has_color', 'n_sel', 'k'))
    ok = (t['n_sel'] >= N_MIN) & np.isfinite(t['k']) & (t['k'] > 0)
    t = {c: v[ok] for c, v in t.items()}
    return _cell_arrays(t, np.log(t['k']))


@lru_cache(maxsize=None)
def _err_grid(which):
    t = _read('epoch_error_grid.csv', ('g_lo', 'bp_rp_lo', 'has_color', 'n', 'sigma_formal_p16_mas', 'sigma_formal_p50_mas',
                                       'sigma_formal_p84_mas'))
    return _cell_arrays(t, np.log(t['sigma_formal_%s_mas' % which]))


def _bilinear(logv, x, y):
    '''x, y: positions in units of cells, with cell i centered at i. Weights of cells without a value are dropped and the
    rest renormalized; NaN where none of the four nearest cells has a value.'''
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    num = np.zeros(len(x)); den = np.zeros(len(x))
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            i, j = x0 + dx, y0 + dy
            inside = (i >= 0) & (i < logv.shape[0]) & (j >= 0) & (j < logv.shape[1])
            v = np.full(len(x), np.nan); v[inside] = logv[i[inside], j[inside]]
            w = wx * wy * np.isfinite(v)
            num += np.where(np.isfinite(v), v, 0.) * w; den += w
    out = np.full(len(x), np.nan); good = den > 0
    out[good] = num[good] / den[good]
    return out


def _linear(logv1, x):
    x0 = np.floor(x).astype(int); f = x - x0
    num = np.zeros(len(x)); den = np.zeros(len(x))
    for d, w in ((0, 1 - f), (1, f)):
        i = x0 + d; inside = (i >= 0) & (i < len(logv1))
        v = np.full(len(x), np.nan); v[inside] = logv1[i[inside]]
        ww = w * np.isfinite(v); num += np.where(np.isfinite(v), v, 0.) * ww; den += ww
    out = np.full(len(x), np.nan); good = den > 0
    out[good] = num[good] / den[good]
    return out


def _interpolate(grids, g, bp_rp, no_color=True):
    '''exp of the bilinear (G, BP-RP) interpolation of log values, or of the linear one along the G-only row where BP-RP is
    missing; also returns the origin code (ORIGIN_GRID, ORIGIN_GRID_NO_COLOR, or 0 where the result is NaN)'''
    logv, logv1 = grids
    g, c = np.broadcast_arrays(np.asarray(g, float), np.asarray(bp_rp, float))
    shape = g.shape; g = g.ravel(); c = c.ravel()
    out = np.full(len(g), np.nan); origin = np.zeros(len(g), np.uint8)
    in_g = np.isfinite(g) & (g >= G0) & (g <= G0 + NG * STEP)
    m = in_g & np.isfinite(c) & (c >= C0) & (c <= C0 + NC * STEP)
    if m.any():
        out[m] = np.exp(_bilinear(logv, (g[m] - G0) / STEP - 0.5, (c[m] - C0) / STEP - 0.5))
    origin[m & np.isfinite(out)] = ORIGIN_GRID
    if no_color:
        m1 = in_g & ~np.isfinite(c)
        if m1.any():
            out[m1] = np.exp(_linear(logv1, (g[m1] - G0) / STEP - 0.5))
        origin[m1 & np.isfinite(out)] = ORIGIN_GRID_NO_COLOR
    return out.reshape(shape), origin.reshape(shape)


def epoch_error_scale(phot_g_mean_mag, bp_rp, no_color=True):
    '''
    k(G, BP-RP), the factor by which the formal DR4 epoch uncertainties must be multiplied; NaN where the table has no value.
    phot_g_mean_mag, bp_rp: DR4 gaia_source values (scalars or arrays). With no_color=True (the catalog setting), sources
    without BP-RP (NaN) use the G-only row of the table. This is the table of epochs reduced without the gate-4 rule, which
    goes with formal_epoch_error(). The catalog fits use k_for_fit(), which differs at G < 6 and where this is NaN.
    '''
    k, _ = _interpolate(_k_grid(), phot_g_mean_mag, bp_rp, no_color=no_color)
    return k.item() if not np.ndim(k) else k


@lru_cache(maxsize=None)
def _k_adaptive_map():
    t = _read('k_adaptive.csv', ('g_lo', 'bp_rp_lo', 'k'))
    m = np.full((NGA, NC), np.nan)
    gi = np.rint(t['g_lo'] * 10).astype(int) - int(round(GA0 * 10)); ci = np.rint((t['bp_rp_lo'] - C0) * 10).astype(int)
    m[gi, ci] = t['k']
    return m


def k_adaptive(phot_g_mean_mag, bp_rp):
    '''
    k of the adaptive map (catalog v2.1) at this G and BP-RP: the value of the 0.1 x 0.1 mag cell (no interpolation), where
    sparse cells take the value of a larger block. NaN without BP-RP and outside the map (G 3.0-21.0, BP-RP -1.0-8.0).
    At G < 6 the map is calibrated on epochs reduced with the gate-4 rule.
    '''
    g, c = np.broadcast_arrays(np.asarray(phot_g_mean_mag, float), np.asarray(bp_rp, float))
    out = np.full(g.shape, np.nan)
    ok = np.isfinite(g) & np.isfinite(c)
    # the cell of the catalog lookup: floor(10 G + 1e-9) and floor(10 (BP-RP + 1) + 1e-9)
    gi = np.zeros(g.shape, int); ci = np.zeros(g.shape, int)
    gi[ok] = np.floor(g[ok] * 10 + 1e-9).astype(int) - int(round(GA0 * 10))
    ci[ok] = np.floor((c[ok] - C0) * 10 + 1e-9).astype(int)
    ok &= (gi >= 0) & (gi < NGA) & (ci >= 0) & (ci < NC)
    out[ok] = _k_adaptive_map()[gi[ok], ci[ok]]
    return out.item() if not np.ndim(out) else out


def k_for_fit(phot_g_mean_mag, bp_rp):
    '''
    (k, k_origin) exactly as used for the catalog fits (v2.1), with the origin codes of the catalog column k_origin (ORIGIN_*
    in this module):
      G < 6 (GATE4_G_MAX; epochs reduced with the gate-4 rule): the adaptive map, k_origin 10;
      otherwise k(G, BP-RP) from the table (epoch_error_scale; the G-only row without BP-RP), k_origin 8 or 9;
      at G >= 6 where the table has no value: the adaptive map, k_origin 11;
      k = 1 where none of these has a value (k_origin 3, 4, 5). The catalog has no orbits with k = 1 at G < 21.
    Catalog v2 (before the bright stars and the adaptive map) used only the table and k = 1, with the same codes 3-9.
    '''
    g, c = float(phot_g_mean_mag), float(bp_rp)
    if np.isfinite(g) and g < GATE4_G_MAX:
        ka = k_adaptive(g, c)
        if np.isfinite(ka):
            return float(ka), ORIGIN_BRIGHT_GATE4
    k, origin = _interpolate(_k_grid(), g, c, no_color=True)
    k, origin = float(k), int(origin)
    if np.isfinite(k):
        return k, origin
    ka = k_adaptive(g, c) if np.isfinite(g) and g >= GATE4_G_MAX else np.nan
    if np.isfinite(ka):
        return float(ka), ORIGIN_ADAPTIVE
    if not np.isfinite(g):
        return 1.0, ORIGIN_UNITY_MISSING_G
    return 1.0, (ORIGIN_UNITY_MISSING_COLOR if not np.isfinite(c) else ORIGIN_UNITY_OUTSIDE_GRID)


def formal_epoch_error(phot_g_mean_mag, bp_rp=np.nan, percentile=50):
    '''
    Typical formal uncertainty [mas] of one DR4 epoch (epoch-averaged AL position) for a source with this G and BP-RP: the
    16th, 50th or 84th percentile (over sources) of the median formal epoch error, interpolated between 0.1 x 0.1 mag cells.
    Without BP-RP (NaN), the G-only row is used. NaN outside the populated grid (G 3.6-21).
    '''
    v, _ = _interpolate(_err_grid('p%d' % int(percentile)), phot_g_mean_mag, bp_rp, no_color=True)
    return v.item() if not np.ndim(v) else v


def epoch_error(phot_g_mean_mag, bp_rp=np.nan, percentile=50):
    '''
    Typical actual scatter [mas] of one DR4 epoch: k(G, BP-RP) times formal_epoch_error(G, BP-RP). Where k has no value, k = 1.
    '''
    sig = formal_epoch_error(phot_g_mean_mag, bp_rp, percentile)
    k = epoch_error_scale(phot_g_mean_mag, bp_rp)
    k = np.where(np.isfinite(k), k, 1.0)
    out = np.asarray(sig) * k
    return out.item() if not np.ndim(out) else out
