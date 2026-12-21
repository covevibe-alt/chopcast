"""Download the latest GFS run from NOAA's open-data bucket and turn it into Chopcast grid files.

Only the needed GRIB messages are fetched, using the .idx files and HTTP range requests
(~12 MB per forecast hour instead of 150 MB).

Output (in --out, default ./web/data):
  manifest.json            run time, hours, levels, grid, quantisation
  h{FFF}.png               per forecast hour: an 8-bit grayscale PNG, 360 px wide, whose bytes are
                           uint8/int8 planes in this order:
                             edr[L]  (uint8, EDR = value / 250)
                             u[L], v[L]  (int8, m/s)
                             u10, v10 (int8, m/s), storm (uint8 0..3)
  L levels = PRESSURE_LEVELS, grid = 1 deg, lat -90..90 (181), lon -180..179 (360)

Usage: python -m chopcast.ingest [--out web/data] [--hours 0-48:3] [--run 2026122000]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np

from .turbulence import edr as compute_edr, storm_index

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
PRESSURE_LEVELS = [150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700]
UPPER_VARS = ["UGRD", "VGRD", "TMP", "HGT"]
SURFACE = [("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"), ("CAPE", "surface"), ("CPRAT", "surface")]
EDR_SCALE = 250.0  # uint8 -> EDR


def _get(url: str, rng: tuple[int, int] | None = None, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "chopcast-ingest/1.0"})
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:  # network hiccups: back off and retry
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def _exists(url: str) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "chopcast-ingest/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except Exception:
        return False


def file_url(run: dt.datetime, fh: int) -> str:
    return f"{BUCKET}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p50.f{fh:03d}"


def latest_run(last_hour: int, now: dt.datetime | None = None) -> dt.datetime:
    """Newest cycle whose last needed forecast hour is already published."""
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    t = now.replace(minute=0, second=0, microsecond=0)
    t -= dt.timedelta(hours=t.hour % 6)
    for _ in range(8):
        if _exists(file_url(t, last_hour) + ".idx"):
            return t
        t -= dt.timedelta(hours=6)
    raise RuntimeError("no complete GFS run found in the last 48 h")


def parse_idx(text: str) -> list[tuple[int, int, str, str, str]]:
    """GRIB .idx -> [(start_byte, end_byte (-1 = to EOF), var, level, forecast_desc)]"""
    rows = []
    for line in text.strip().splitlines():
        parts = line.split(":")
        rows.append([int(parts[1]), -1, parts[3], parts[4], parts[5]])
    for i in range(len(rows) - 1):
        rows[i][1] = rows[i + 1][0] - 1
    return [tuple(r) for r in rows]


def decode(msg: bytes) -> np.ndarray:
    import eccodes

    h = eccodes.codes_new_from_message(msg)
    try:
        ni = eccodes.codes_get(h, "Ni")
        nj = eccodes.codes_get(h, "Nj")
        vals = eccodes.codes_get_values(h).reshape(nj, ni)
        first_lat = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
    finally:
        eccodes.codes_release(h)
    if first_lat > 0:  # GFS is north-to-south; flip to south-to-north
        vals = vals[::-1]
    return vals


def fetch_hour(run: dt.datetime, fh: int) -> dict[str, np.ndarray]:
    url = file_url(run, fh)
    idx = parse_idx(_get(url + ".idx").decode())
    want = {}
    for start, end, var, lev, fc in idx:
        m = re.match(r"(\d+) mb$", lev)
        if var in UPPER_VARS and m and int(m.group(1)) in PRESSURE_LEVELS:
            want[f"{var}:{m.group(1)}"] = (start, end)
        for v, l in SURFACE:
            # instantaneous field only (skip "x-y hour ave" variants)
            if var == v and lev == l and "ave" not in fc and f"{v}:{l}" not in want:
                want[f"{v}:{l}"] = (start, end)
    missing = [f"{v}:{p}" for v in UPPER_VARS for p in PRESSURE_LEVELS if f"{v}:{p}" not in want]
    if missing:
        raise RuntimeError(f"f{fh:03d} missing {missing[:4]}")
    with cf.ThreadPoolExecutor(8) as ex:
        blobs = dict(zip(want, ex.map(lambda k: _get(url, want[k]), want)))
    return {k: decode(b) for k, b in blobs.items()}


def regrid_1deg(a: np.ndarray) -> np.ndarray:
    """0.5 deg (..., 361, 720; lon 0..359.5) -> 1 deg (..., 181, 360; lon -180..179). Leading axes (levels) untouched."""
    a = a[..., ::2, ::2]
    return np.roll(a, 180, axis=-1)


def regrid_1deg_max(a: np.ndarray) -> np.ndarray:
    """Like regrid_1deg, but each 1 deg point takes the maximum of the 0.5 deg points within +-0.5 deg
    (a 3x3 window centred on it, so nothing shifts), for fields where a small strong cell must survive
    thinning. Rows past the poles are clamped; longitude wraps around."""
    p = np.concatenate([a[..., :1, :], a, a[..., -1:, :]], axis=-2)  # clamp at the poles
    p = np.concatenate([p[..., -1:], p, p[..., :1]], axis=-1)  # wrap longitude
    m = p[..., 0:-2, :]
    m = np.maximum(np.maximum(m, p[..., 1:-1, :]), p[..., 2:, :])  # 3 rows
    m = np.maximum(np.maximum(m[..., 0:-2], m[..., 1:-1]), m[..., 2:])  # 3 columns
    return regrid_1deg(m)


def process_hour(run: dt.datetime, fh: int) -> bytes:
    f = fetch_hour(run, fh)
    p = np.array(PRESSURE_LEVELS, dtype=float)
    u = np.stack([f[f"UGRD:{x}"] for x in PRESSURE_LEVELS])
    v = np.stack([f[f"VGRD:{x}"] for x in PRESSURE_LEVELS])
    t = np.stack([f[f"TMP:{x}"] for x in PRESSURE_LEVELS])
    z = np.stack([f[f"HGT:{x}"] for x in PRESSURE_LEVELS])
    lat = np.linspace(-90, 90, u.shape[1])
    e = compute_edr(u, v, t, z, p, lat, 0.5, 0.5)
    # smooth a little before thinning to 1 deg so isolated spikes don't alias
    e = 0.5 * e + 0.125 * (np.roll(e, 1, -1) + np.roll(e, -1, -1) + np.roll(e, 1, -2) + np.roll(e, -1, -2))

    cape = f["CAPE:surface"]
    # the analysis (f000) carries no precipitation rate; treat it as dry
    cprat = f["CPRAT:surface"] * 3600.0 if "CPRAT:surface" in f else np.zeros_like(cape)  # kg m-2 s-1 -> mm/h
    storm = storm_index(cape, cprat)

    q8 = lambda x: np.clip(np.round(x), -127, 127).astype(np.int8)
    planes = [
        np.clip(np.round(regrid_1deg(e) * EDR_SCALE), 0, 255).astype(np.uint8),
        q8(regrid_1deg(u)), q8(regrid_1deg(v)),
        q8(regrid_1deg(f["UGRD:10 m above ground"]))[None], q8(regrid_1deg(f["VGRD:10 m above ground"]))[None],
        # storm cells can be a single 0.5 deg point: keep the strongest one instead of dropping 3 in 4 points
        regrid_1deg_max(storm.astype(np.uint8))[None],
    ]
    buf = io.BytesIO()
    for pl in planes:
        buf.write(np.ascontiguousarray(pl).tobytes())
    return buf.getvalue()


def png_gray(data: bytes, width: int = 360) -> bytes:
    """Pack raw bytes as a lossless 8-bit grayscale PNG (one byte per pixel, `width` per row).
    Static hosts serve PNG everywhere, it deflates well, and browsers decode it natively."""
    import struct, zlib

    if len(data) % width:
        raise ValueError("data length must be a multiple of width")
    h = len(data) // width
    raw = b"".join(b"\x00" + data[r * width:(r + 1) * width] for r in range(h))  # filter 0 per row
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def parse_hours(s: str) -> list[int]:
    a, b = s.split("-")
    b, step = (b.split(":") + ["3"])[:2]
    return list(range(int(a), int(b) + 1, int(step)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--hours", default="0-48:3")
    ap.add_argument("--run", help="YYYYMMDDHH; default = latest complete run")
    ap.add_argument("--if-newer", action="store_true", help="do nothing when --out already holds this run or a newer one")
    a = ap.parse_args(argv)
    hours = parse_hours(a.hours)
    run = dt.datetime.strptime(a.run, "%Y%m%d%H") if a.run else latest_run(hours[-1])
    if a.if_newer:
        try:
            with open(os.path.join(a.out, "manifest.json")) as fh:
                have = dt.datetime.strptime(json.load(fh)["run"], "%Y-%m-%dT%H:%M:%SZ")
        except (OSError, KeyError, ValueError):
            have = None
        if have and have >= run:
            print(f"GFS run {run:%Y-%m-%d %HZ} is already in {a.out}", file=sys.stderr)
            return 3
    os.makedirs(a.out, exist_ok=True)
    print(f"GFS run {run:%Y-%m-%d %HZ}, hours {hours}", file=sys.stderr)
    for fh in hours:
        t0 = time.time()
        data = process_hour(run, fh)
        png = png_gray(data)
        tmp = os.path.join(a.out, f"h{fh:03d}.png.tmp")
        with open(tmp, "wb") as fp:
            fp.write(png)
        os.replace(tmp, os.path.join(a.out, f"h{fh:03d}.png"))
        print(f"  f{fh:03d}: {len(png)/1e6:.1f} MB in {time.time()-t0:.0f}s", file=sys.stderr)
    manifest = {
        "run": run.strftime("%Y-%m-%dT%H:00:00Z"),
        "hours": hours,
        "levels_hpa": PRESSURE_LEVELS,
        "grid": {"lat0": -90, "lon0": -180, "dlat": 1, "dlon": 1, "nlat": 181, "nlon": 360},
        "format": "png-gray8, 360 bytes per row",
        "planes": ["edr*L uint8 /%g" % EDR_SCALE, "u*L int8 m/s", "v*L int8 m/s", "u10 int8", "v10 int8", "storm uint8"],
        "edr_scale": EDR_SCALE,
        "source": "NOAA GFS 0.5 deg via NOAA Open Data Dissemination (AWS)",
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as fp:
        json.dump(manifest, fp, indent=1)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
