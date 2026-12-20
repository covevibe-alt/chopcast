"""Pull live aviation observations from NOAA's Aviation Weather Center and write web/data/obs.json.

Run every 15 minutes (the GFS ingest only needs every 6 hours):
  python -m chopcast.obs [--out web/data] [--airports web/data/airports.json]

Contents (compact keys, all times unix seconds):
  sigmets: [{h: hazard (TURB|TS|ICE|MTW|VA|TC), q: qualifier, b/t: base/top ft (null = surface/unknown),
             f/u: valid from/until, n: area name, p: [[lon,lat], ...]}]
  pireps:  [{la, lo, fl: flight level (100s ft), i: 0..4 (smooth..extreme), a: aircraft type, t: obs time, r: raw}]
  metars:  {ICAO: [obs time, wind dir (deg, null = variable), wind kt, gust kt|null, flight category, raw]}
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import io
import json
import os
import sys
import urllib.request

API = "https://aviationweather.gov/api/data"
METAR_CACHE = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"
UA = {"User-Agent": "chopcast-obs/1.0"}

# PIREP turbulence intensity words -> Chopcast level (0 smooth .. 4 extreme)
TB_LEVEL = {"NEG": 0, "SMTH": 0, "SMTH-LGT": 1, "LGT": 1, "LGT-MOD": 2, "MOD": 2, "MOD-SEV": 3, "SEV": 3,
            "SEV-EXTM": 4, "EXTM": 4}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def _ts(v) -> int | None:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return int(v)
    return int(dt.datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp())


def sigmets() -> list[dict]:
    out = []
    for s in json.loads(get(f"{API}/isigmet?format=json")):  # international
        if not s.get("coords") or len(s["coords"]) < 3:
            continue
        out.append({"h": s.get("hazard"), "q": s.get("qualifier") or "", "b": s.get("base") or None, "t": s.get("top") or None,
                    "f": _ts(s.get("validTimeFrom")), "u": _ts(s.get("validTimeTo")), "n": s.get("firName") or s.get("firId") or "",
                    "p": [[round(c["lon"], 3), round(c["lat"], 3)] for c in s["coords"]]})
    for s in json.loads(get(f"{API}/airsigmet?format=json")):  # US domestic
        coords = s.get("coords") or []
        if len(coords) < 3 or s.get("airSigmetType") != "SIGMET":
            continue
        lo = s.get("altitudeLow1") or s.get("altitudeLow2")
        hi = s.get("altitudeHi2") or s.get("altitudeHi1")
        out.append({"h": "TS" if s.get("hazard") == "CONVECTIVE" else s.get("hazard"), "q": "",
                    "b": lo, "t": hi, "f": _ts(s.get("validTimeFrom")), "u": _ts(s.get("validTimeTo")), "n": "United States",
                    "p": [[round(float(c["lon"]), 3), round(float(c["lat"]), 3)] for c in coords]})
    return out


PIREP_CACHE = "https://aviationweather.gov/data/cache/aircraftreports.cache.csv.gz"


def pireps(previous: list[dict] | None = None, hours: int = 6) -> list[dict]:
    """Turbulence reports (incl. 'smooth') from pilots. The bulk cache only spans ~90 minutes,
    so reports from earlier runs are carried over until they're `hours` old."""
    out = {}
    text = gzip.decompress(get(PIREP_CACHE)).decode("utf-8", "replace")
    rows = csv.reader(io.StringIO(text))
    head = next(rows)
    ix = {k: head.index(k) for k in ("observation_time", "aircraft_ref", "latitude", "longitude", "altitude_ft_msl",
                                     "turbulence_intensity", "raw_text")}
    for r in rows:
        if len(r) <= max(ix.values()):
            continue
        lvl = TB_LEVEL.get(r[ix["turbulence_intensity"]].upper().strip())
        if lvl is None or not r[ix["latitude"]]:
            continue
        alt = r[ix["altitude_ft_msl"]]
        raw = r[ix["raw_text"]][:200]
        out[raw] = {"la": round(float(r[ix["latitude"]]), 3), "lo": round(float(r[ix["longitude"]]), 3),
                    "fl": round(float(alt) / 100) if alt else None, "i": lvl, "a": r[ix["aircraft_ref"]],
                    "t": _ts(r[ix["observation_time"]]), "r": raw}
    cutoff = dt.datetime.now(dt.timezone.utc).timestamp() - hours * 3600
    for p in previous or []:
        if p.get("t") and p["t"] >= cutoff:
            out.setdefault(p["r"], p)
    return sorted(out.values(), key=lambda p: p["t"] or 0)


def metars(wanted: set[str]) -> dict[str, list]:
    text = gzip.decompress(get(METAR_CACHE)).decode("utf-8", "replace")
    rows = csv.reader(io.StringIO(text))
    head = next(rows)
    ix = {k: head.index(k) for k in ("raw_text", "station_id", "observation_time", "wind_dir_degrees", "wind_speed_kt",
                                     "wind_gust_kt", "flight_category")}
    out = {}
    for r in rows:
        if len(r) <= max(ix.values()) or r[ix["station_id"]] not in wanted:
            continue
        num = lambda k: int(float(r[ix[k]])) if r[ix[k]] not in ("", "VRB") else None
        out[r[ix["station_id"]]] = [_ts(r[ix["observation_time"]]), num("wind_dir_degrees"), num("wind_speed_kt") or 0,
                                    num("wind_gust_kt"), r[ix["flight_category"]], r[ix["raw_text"]]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--airports", default=None, help="airports.json, to keep only METARs for listed airports")
    a = ap.parse_args(argv)
    ap_file = a.airports or os.path.join(a.out, "airports.json")
    wanted = {x["c"] for x in json.load(open(ap_file)) if x.get("c")}
    result = {"generated": int(dt.datetime.now(dt.timezone.utc).timestamp())}
    prev_path = os.path.join(a.out, "obs.json")
    try:
        previous = json.load(open(prev_path)).get("pireps", [])
    except Exception:
        previous = []
    for name, fn in (("sigmets", sigmets), ("pireps", lambda: pireps(previous)), ("metars", lambda: metars(wanted))):
        try:
            result[name] = fn()
        except Exception as e:  # one feed being down shouldn't blank the others
            print(f"{name}: {e}", file=sys.stderr)
            result[name] = [] if name != "metars" else {}
        print(f"{name}: {len(result[name])}", file=sys.stderr)
    tmp = os.path.join(a.out, "obs.json.tmp")
    with open(tmp, "w") as fp:
        json.dump(result, fp, separators=(",", ":"))
    os.replace(tmp, os.path.join(a.out, "obs.json"))


if __name__ == "__main__":
    main()
