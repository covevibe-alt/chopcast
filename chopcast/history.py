"""Turbulence history: the last N days of GFS analyses, boiled down to what a route needs.

  python -m chopcast.history [--out web/data] [--days 30] [--cache .cache/history]

For each day, the 00Z and 12Z analyses (f000) go through the same turbulence
diagnostics as the forecast. We keep the cruise band only (250 hPa, 200 hPa and 300 hPa,
about FL340, FL390 and FL300) and take the roughest of the three at each point, since a
flight at any of those levels can meet it, then the average of the two cycles.

Outputs:
  history.png   one 2-degree plane per day (91 x 180, EDR*250), oldest first
  history.json  dates, grid, a ranking of well-known routes by how rough they were

Each cycle is cached as a small .npy file, so the scheduled job only fetches the
new day's two analyses.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np

from .ingest import EDR_SCALE, PRESSURE_LEVELS, _exists, file_url, png_gray, process_hour

BAND_HPA = (200, 250, 300)
CYCLES = (0, 12)
NLAT, NLON = 181, 360

# Busy and well-known routes, a mix of long-haul and short-haul, every continent.
ROUTES = [
    ("JFK", "LHR"), ("LAX", "JFK"), ("LHR", "SIN"), ("SYD", "LAX"), ("DXB", "LHR"), ("NRT", "LAX"),
    ("FRA", "ORD"), ("AMS", "JFK"), ("CDG", "JFK"), ("HKG", "SFO"), ("SFO", "ICN"), ("DEN", "LAX"),
    ("ATL", "LAX"), ("ORD", "DEN"), ("DFW", "JFK"), ("SEA", "ORD"), ("MIA", "JFK"), ("ATL", "BOS"),
    ("LHR", "MAD"), ("FRA", "IST"), ("MUC", "BCN"), ("AMS", "ATH"), ("LHR", "JNB"), ("CDG", "DXB"),
    ("DOH", "SYD"), ("DEL", "LHR"), ("BOM", "DXB"), ("SIN", "SYD"), ("HND", "CTS"), ("PEK", "SHA"),
    ("ICN", "NRT"), ("HKG", "TPE"), ("SYD", "MEL"), ("AKL", "SYD"), ("GRU", "EZE"), ("GRU", "LIS"),
    ("BOG", "MIA"), ("SCL", "LIM"), ("MEX", "LAX"), ("YYZ", "YVR"), ("JNB", "CPT"), ("CAI", "JED"),
    ("ANC", "SEA"), ("HNL", "LAX"), ("IST", "DOH"), ("MAD", "MEX"), ("YVR", "HKG"), ("SVO", "LED"),
]


def band_plane(run: dt.datetime) -> np.ndarray:
    """Roughest EDR in the cruise band at 1 deg, float32 (181, 360)."""
    raw = process_hour(run, 0)  # 1 deg planes
    n = len(PRESSURE_LEVELS) * NLAT * NLON
    edr = np.frombuffer(raw[:n], dtype=np.uint8).reshape(len(PRESSURE_LEVELS), NLAT, NLON) / EDR_SCALE
    idx = [PRESSURE_LEVELS.index(p) for p in BAND_HPA]
    return edr[idx].max(axis=0).astype(np.float32)


def great_circle(a, b, n=64):
    (la1, lo1), (la2, lo2) = [(math.radians(x), math.radians(y)) for x, y in (a, b)]
    d = 2 * math.asin(math.sqrt(math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2))
    pts = []
    for i in range(n + 1):
        f = i / n
        A, B = math.sin((1 - f) * d) / math.sin(d), math.sin(f * d) / math.sin(d)
        x = A * math.cos(la1) * math.cos(lo1) + B * math.cos(la2) * math.cos(lo2)
        y = A * math.cos(la1) * math.sin(lo1) + B * math.cos(la2) * math.sin(lo2)
        z = A * math.sin(la1) + B * math.sin(la2)
        pts.append((math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x))))
    # skip the first and last 8% (climb and descent happen below the cruise band)
    k = max(1, round(n * 0.08))
    return pts[k:-k]


def route_stats(plane2: np.ndarray, pts) -> tuple[float, float]:
    """Mean EDR along the route and the share of it at moderate or worse, on the 2-degree grid."""
    vals = []
    for lat, lon in pts:
        i = min(90, max(0, round((lat + 90) / 2)))
        j = round((lon + 180) / 2) % 180
        vals.append(plane2[i, j])
    v = np.array(vals)
    return float(v.mean()), float((v >= 0.22).mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--cache", default=".cache/history")
    ap.add_argument("--airports", default="web/data/airports.json")
    a = ap.parse_args(argv)
    os.makedirs(a.cache, exist_ok=True)

    today = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    # the latest day counts only once both of its analyses are out
    last = today if _exists(file_url(today.replace(hour=12), 0) + ".idx") else today - dt.timedelta(days=1)
    days = [last - dt.timedelta(days=k) for k in range(a.days - 1, -1, -1)]

    planes, dates = [], []
    for d in days:
        cyc = []
        for c in CYCLES:
            run = d.replace(hour=c)
            path = os.path.join(a.cache, f"{run:%Y%m%d%H}.npy")
            if not os.path.exists(path):
                t0 = time.time()
                try:
                    p = band_plane(run)
                except Exception as e:  # a missing cycle just thins that day out
                    print(f"  {run:%Y-%m-%d %HZ}: skipped ({e})", file=sys.stderr)
                    continue
                np.save(path, np.round(p * EDR_SCALE).astype(np.uint8))
                print(f"  {run:%Y-%m-%d %HZ}: {time.time() - t0:.0f}s", file=sys.stderr)
            cyc.append(np.load(path).astype(np.float32) / EDR_SCALE)
        if cyc:
            planes.append(np.mean(cyc, axis=0))
            dates.append(f"{d:%Y-%m-%d}")
    # drop cache entries that fell out of the window
    keep = {f"{d.replace(hour=c):%Y%m%d%H}.npy" for d in days for c in CYCLES}
    for f in os.listdir(a.cache):
        if f.endswith(".npy") and f not in keep:
            os.remove(os.path.join(a.cache, f))

    stack2 = np.stack([p[::2, ::2] for p in planes])  # (D, 91, 180), lon -180..178
    q = np.clip(np.round(stack2 * EDR_SCALE), 0, 255).astype(np.uint8)
    with open(os.path.join(a.out, "history.png"), "wb") as fp:
        fp.write(png_gray(q.tobytes(), width=180))

    airports = {x["i"]: x for x in json.load(open(a.airports))} if os.path.exists(a.airports) else {}
    ranked = []
    for f, t in ROUTES:
        if f not in airports or t not in airports:
            continue
        A, B = airports[f], airports[t]
        pts = great_circle((A["la"], A["lo"]), (B["la"], B["lo"]))
        series = [route_stats(p, pts) for p in stack2]
        ranked.append({
            "from": f, "to": t,
            "mean": round(float(np.mean([s[0] for s in series])), 4),
            "rough": round(float(np.mean([s[1] for s in series])), 4),
            "series": [round(s[0], 3) for s in series],
        })
    ranked.sort(key=lambda r: -(r["rough"] * 2 + r["mean"]))
    meta = {
        "dates": dates,
        "grid": {"lat0": -90, "lon0": -180, "dlat": 2, "dlon": 2, "nlat": 91, "nlon": 180},
        "file": "history.png", "edr_scale": EDR_SCALE,
        "band_hpa": list(BAND_HPA), "cycles_utc": list(CYCLES),
        "about": "roughest of FL300/FL340/FL390, average of the 00Z and 12Z analyses each day",
        "routes": ranked,
        "source": "NOAA GFS analyses via NOAA Open Data Dissemination (AWS)",
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(os.path.join(a.out, "history.json"), "w") as fp:
        json.dump(meta, fp, separators=(",", ":"))
    print(f"history: {len(dates)} days, {len(ranked)} routes", file=sys.stderr)


if __name__ == "__main__":
    main()
