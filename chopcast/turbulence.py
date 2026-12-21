"""Clear-air turbulence from GFS pressure-level fields.

Chopcast does not use NOAA's operational GTG product (it is not in the public GFS bucket). Instead it
computes a small ensemble of textbook CAT diagnostics from GFS winds, temperature and height, maps each
one onto an eddy-dissipation-rate (EDR) scale, and averages them. This is the same family of method
GTG uses (Sharman et al. 2006; Sharman & Pearson 2017), but simplified and uncalibrated against
aircraft reports, so treat it as an indicative product, not an operational one.

Diagnostics (all on the layer between two adjacent pressure levels):
  VWS   vertical wind shear |dV/dz|
  TI1   Ellrod index 1 = VWS * DEF  (DEF = horizontal deformation)
  TI2   Ellrod index 2 = VWS * (DEF + CVG)  (CVG = -divergence)
  iRi   inverse Richardson number  VWS^2 / N^2
  HTG   horizontal potential-temperature gradient |grad theta|
  BRN   Brown-style |V| * DEF

EDR mapping ("log-normal remap"): for each diagnostic D, ln D over the globe is assumed log-normal,
and is rescaled so its distribution matches a log-normal EDR climatology with
mean(ln EDR) = -2.572 and sd(ln EDR) = 0.5 (Sharman & Pearson 2017). Only the upper tail matters,
so statistics are taken over the points above the field median.
"""
from __future__ import annotations

import numpy as np

R_EARTH = 6_371_000.0
G = 9.80665
LN_EDR_MEAN = -2.572
LN_EDR_SD = 0.5
EPS = 1e-12


def _ddx_ddy(f: np.ndarray, lat: np.ndarray, dlon_deg: float, dlat_deg: float):
    """Centered horizontal derivatives on a regular lat/lon grid (lat ascending, lon periodic)."""
    coslat = np.cos(np.deg2rad(lat))[:, None]
    dx = R_EARTH * np.deg2rad(dlon_deg) * np.maximum(coslat, 0.05)
    dy = R_EARTH * np.deg2rad(dlat_deg)
    dfdx = (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1)) / (2 * dx)
    dfdy = np.gradient(f, axis=-2) / dy
    return dfdx, dfdy


def diagnostics(u, v, t, z, p_hpa, lat, dlon, dlat):
    """u, v, t, z: arrays [level, lat, lon] on pressure levels p_hpa (ascending pressure = descending height).

    Returns dict of diagnostic arrays on the same levels (layer values averaged back onto levels).
    """
    nlev = len(p_hpa)
    theta = t * (1000.0 / p_hpa[:, None, None]) ** 0.2857
    speed = np.hypot(u, v)

    dudx, dudy = _ddx_ddy(u, lat, dlon, dlat)
    dvdx, dvdy = _ddx_ddy(v, lat, dlon, dlat)
    dtdx, dtdy = _ddx_ddy(theta, lat, dlon, dlat)
    dst = dudx - dvdy
    dsh = dvdx + dudy
    defo = np.sqrt(dst**2 + dsh**2)
    div = dudx + dvdy
    htg = np.hypot(dtdx, dtdy)

    # layer quantities between level k and k+1, then averaged to levels
    dz = z[:-1] - z[1:]  # level k is higher (lower pressure) than k+1
    dz = np.where(np.abs(dz) < 50, 50, dz)
    vws_l = np.hypot(u[:-1] - u[1:], v[:-1] - v[1:]) / np.abs(dz)
    n2_l = G / (0.5 * (theta[:-1] + theta[1:])) * (theta[:-1] - theta[1:]) / dz
    n2_l = np.maximum(n2_l, 1e-6)

    def to_levels(layer):
        out = np.empty((nlev,) + layer.shape[1:], dtype=layer.dtype)
        out[0] = layer[0]
        out[-1] = layer[-1]
        out[1:-1] = 0.5 * (layer[:-1] + layer[1:])
        return out

    vws = to_levels(vws_l)
    n2 = to_levels(n2_l)
    return {
        "VWS": vws,
        "TI1": vws * defo,
        "TI2": vws * np.maximum(defo - div, 0.0),
        "iRi": vws**2 / n2,
        "HTG": htg,
        "BRN": speed * defo,
    }


def remap_to_edr(d: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Log-normal remap of one diagnostic (per level) onto EDR. Polar rows (|lat|>80) are excluded
    from the statistics because centred differences are unreliable there."""
    out = np.empty_like(d, dtype=np.float32)
    mask = (np.abs(lat) <= 80)[:, None]
    for k in range(d.shape[0]):
        x = np.log(np.maximum(d[k], EPS))
        sample = x[np.broadcast_to(mask, x.shape)]
        med = np.median(sample)
        tail = sample[sample > med]
        # fit the upper half: its mean/sd correspond to the upper half of the target normal
        # (half-normal mean = mu + 0.798 sd, sd = 0.603 sd)
        if tail.size > 10 and tail.std() > 1e-9:
            a = tail.std() / 0.603
            mu = tail.mean() - 0.798 * a
        else:  # (near-)constant field: no signal, map everything to the climatological median
            a, mu = 1e9, med
        z = (x - mu) / max(a, 1e-6)
        out[k] = np.exp(LN_EDR_MEAN + LN_EDR_SD * z)
    return out


WEIGHTS = {"VWS": 1.0, "TI1": 1.3, "TI2": 1.3, "iRi": 1.0, "HTG": 0.6, "BRN": 0.8}

# Calibration of the blend against NOAA's operational GTG (WAFS) EDR forecast:
# ln(EDR_gtg) = CAL_A + CAL_B * ln(EDR_blend), fitted by quantile matching on two matched global grids
# (2026-12-20, FL150-FL390, |lat| <= 70). Pattern correlation with GTG at those times: 0.78-0.88 FL200-FL390.
# Re-fit with scripts/calibrate.py when the diagnostics or weights change.
CAL_A, CAL_B = 0.495, 1.096

# Levels below the GTG fit (pressure > LOW_HPA, i.e. 600/650/700 hPa, ~FL140-FL100). No free GTG grids
# exist there (WAFS on NOMADS and AWC's GTG files are not public), so they are set from two other sources:
# - in-situ EDR climatology (Sharman & Pearson 2017): 10-20 kft has median EDR 0.076 vs 0.052 at 20-45 kft,
#   so mid levels are not calmer than cruise and the per-level median stays as it is; the spread of
#   ln EDR is narrower there (sd 0.557 vs 0.602, ratio 0.93);
# - pilot reports (1,332 US PIREPs, 2026-12-20/21 vs GFS f003-f009): at 600-700 hPa the diagnostics have
#   little skill (rank correlation 0.04 vs 0.36 at FL200+) and over-forecast moderate by ~20% relative to
#   cruise (64% forecast vs 53% reported at the report sites, while aloft the two agree within 2%);
#   a spread of 0.9 gives 54%.
# So ln EDR at these levels is pulled towards the level median by LOW_SPREAD. Check with
# `scripts/calibrate.py --pireps` when more reports are at hand.
LOW_HPA, LOW_SPREAD = 575.0, 0.9


def edr(u, v, t, z, p_hpa, lat, dlon, dlat) -> np.ndarray:
    """Weighted mean of remapped diagnostics -> EDR (m^(2/3) s^-1), shape [level, lat, lon]."""
    ds = diagnostics(u, v, t, z, p_hpa, lat, dlon, dlat)
    acc = None
    wsum = 0.0
    for name, w in WEIGHTS.items():
        e = remap_to_edr(ds[name], lat)
        acc = e * w if acc is None else acc + e * w
        wsum += w
    ln = CAL_A + CAL_B * np.log(np.maximum(acc / wsum, 1e-4))
    mask = np.broadcast_to((np.abs(lat) <= 80)[:, None], ln.shape[1:])
    for k, p in enumerate(p_hpa):
        if p > LOW_HPA:
            med = np.median(ln[k][mask])
            ln[k] = med + LOW_SPREAD * (ln[k] - med)
    out = np.exp(ln)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def storm_index(cape: np.ndarray, cprat_mm_h: np.ndarray) -> np.ndarray:
    """0 none, 1 small, 2 medium, 3 large thunderstorm likelihood from CAPE and convective rain rate."""
    s = np.zeros(cape.shape, dtype=np.uint8)
    s[(cape > 300) & (cprat_mm_h > 0.5)] = 1
    s[(cape > 800) & (cprat_mm_h > 2.0)] = 2
    s[(cape > 1500) & (cprat_mm_h > 5.0)] = 3
    return s
