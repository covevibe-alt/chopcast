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


def edr(u, v, t, z, p_hpa, lat, dlon, dlat, terrain=None) -> np.ndarray:
    """Weighted mean of remapped diagnostics -> EDR (m^(2/3) s^-1), shape [level, lat, lon].
    With `terrain` (surface height, m, same lat/lon grid) mountain-wave turbulence is added: the result
    is the larger of the clear-air and the mountain-wave EDR at each point (see mountain_wave_edr)."""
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
    if terrain is not None:
        # GTG combines its CAT and MWT ensembles with a max (Sharman & Pearson 2017): the two come from
        # different sources, and the MWT part already leans on shear/stability, so adding them would count
        # the same breaking twice. (Adding dissipation rates, (e1^3 + e2^3)^(1/3), is at most 26% above max.)
        out = np.maximum(out, mountain_wave_edr(u, v, t, z, p_hpa, lat, dlon, dlat, terrain, ds["iRi"]))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# Mountain-wave turbulence (MWT). GFS at 0.5 deg resolves the terrain but hardly the waves, so, like GTG's
# MWT diagnostics (Sharman, Trier, Lane & Doyle 2012; Sharman & Pearson 2017), the waves are inferred from
# what drives them: rough terrain, strong flow across it near mountain-top height, and a stable layer that
# lets them propagate. Each factor runs 0..1:
#   terrain   T = (max - min surface height within +-1 deg - MW_RNG0) / (MW_RNG1 - MW_RNG0)
#   flow      W = (cross-barrier 700-500 hPa wind - MW_U0) / (MW_U1 - MW_U0); the cross-barrier part is the
#               wind along the slope of the terrain (averaged over +-1 deg), its strongest value within +-1 deg
#   stability S = (N at 700-500 hPa - MW_N0) / (MW_N1 - MW_N0)
# The waves are strongest up to ~MW_ROTOR above the terrain (rotors, low-level breaking). Higher up they
# keep MW_ALOFT of that strength and regain the rest where they are likely to break: where the
# Richardson number is low (shear against stability, Ri < 1 .. 0.25) or the wind across the ridge drops
# to a critical level (wind at the level, in the low-level direction, <= half the low-level speed).
#   EDR_mwt = MW_EDR * T * W * S * vertical factor
# Calibration: MW_EDR is set so the strongest cases (Rockies/Sierra/Alps/Andes with >= 25 m/s across the
# ridge) reach the top of moderate (0.34) where the waves break and the bottom of moderate (0.22) where
# they don't; flat land and oceans have T = 0 and keep the clear-air value exactly.
MW_RNG0, MW_RNG1 = 500.0, 2000.0  # m
MW_U0, MW_U1 = 12.0, 25.0  # m/s
MW_N0, MW_N1 = 0.004, 0.010  # 1/s
MW_ROTOR = 3000.0  # m
MW_ALOFT = 0.65
MW_EDR = 0.34
MW_LOW_HPA = (500, 550, 600, 650, 700)


def _box(a: np.ndarray, r: int, op) -> np.ndarray:
    """Fold `op` (np.maximum, np.minimum or np.add) over a (2r+1)^2 neighbourhood; longitude wraps,
    latitude clamps."""
    p = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)], 0)
    p = np.concatenate([p[:, p.shape[1] - r:], p, p[:, :r]], 1)
    h, w = a.shape
    out = p[:h, :w].copy()
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            if dy or dx:
                op(out, p[dy:dy + h, dx:dx + w], out=out)
    return out


def mountain_wave_edr(u, v, t, z, p_hpa, lat, dlon, dlat, terrain, iri=None) -> np.ndarray:
    """Mountain-wave EDR [level, lat, lon] (0 where there are no mountains or no strong flow across them)."""
    p_hpa = np.asarray(p_hpa, float)
    r = max(1, int(round(1.0 / dlat)))  # +-1 deg
    hs = np.maximum(np.asarray(terrain, float), 0.0)
    rough = _box(hs, r, np.maximum) - _box(hs, r, np.minimum)
    gx, gy = _ddx_ddy(_box(hs, r, np.add) / (2 * r + 1) ** 2, lat, dlon, dlat)
    gm = np.hypot(gx, gy)
    nx, ny = gx / np.maximum(gm, EPS), gy / np.maximum(gm, EPS)  # unit vector up the slope

    lo = [i for i, p in enumerate(p_hpa) if p in MW_LOW_HPA] or [len(p_hpa) - 1]
    ul, vl = u[lo].mean(0), v[lo].mean(0)
    # the strongest cross-slope wind within +-1 deg: crests and valley floors have no slope of their own
    cross = _box(np.abs(ul * nx + vl * ny), r, np.maximum)
    theta = t * (1000.0 / p_hpa[:, None, None]) ** 0.2857
    top, bot = min(lo), max(lo)
    dz = np.maximum(z[top] - z[bot], 100.0)
    n2 = G / (0.5 * (theta[top] + theta[bot])) * (theta[top] - theta[bot]) / dz
    nbv = np.sqrt(np.maximum(n2, 0.0))

    ramp = lambda x, a, b: np.clip((x - a) / (b - a), 0.0, 1.0)
    base = ramp(rough, MW_RNG0, MW_RNG1) * ramp(cross, MW_U0, MW_U1) * ramp(nbv, MW_N0, MW_N1)
    out = np.zeros(u.shape, np.float32)
    if not base.any():
        return out
    if iri is None:
        iri = diagnostics(u, v, t, z, p_hpa, lat, dlon, dlat)["iRi"]
    spd_l = np.maximum(np.hypot(ul, vl), EPS)
    for k in range(len(p_hpa)):
        above = z[k] - hs
        # wind at this level in the direction of the low-level flow; a critical level where it fades out
        along = (u[k] * ul + v[k] * vl) / spd_l
        crit = np.clip(1.0 - along / (0.5 * spd_l), 0.0, 1.0)  # 0 at half the low-level speed, 1 at zero
        brk = np.maximum(ramp(iri[k], 1.0, 4.0), crit)
        aloft = MW_ALOFT + (1 - MW_ALOFT) * brk
        vert = np.where(above <= MW_ROTOR, 1.0, aloft)
        out[k] = MW_EDR * base * vert
    return out


def storm_index(cape: np.ndarray, cprat_mm_h: np.ndarray) -> np.ndarray:
    """0 none, 1 small, 2 medium, 3 large thunderstorm likelihood from CAPE and convective rain rate."""
    s = np.zeros(cape.shape, dtype=np.uint8)
    s[(cape > 300) & (cprat_mm_h > 0.5)] = 1
    s[(cape > 800) & (cprat_mm_h > 2.0)] = 2
    s[(cape > 1500) & (cprat_mm_h > 5.0)] = 3
    return s
