"""Build web/data/airports.json and web/data/land.json from OurAirports + Natural Earth.

python scripts/build_reference.py --airports airports.csv --runways runways.csv --land ne_50m_land.geojson
(Download: https://github.com/davidmegginson/ourairports-data , https://github.com/nvkelso/natural-earth-vector)
"""
import argparse
import csv
import json
from collections import defaultdict

from timezonefinder import TimezoneFinder


def build_airports(ap_csv, rw_csv):
    rws = defaultdict(list)
    for r in csv.DictReader(open(rw_csv, encoding="utf-8")):
        if r["closed"] == "1":
            continue
        for end in ("le", "he"):
            h = r[f"{end}_heading_degT"]
            if h:
                try:
                    rws[r["airport_ident"]].append((r[f"{end}_ident"], round(float(h))))
                except ValueError:
                    pass
            elif r[f"{end}_ident"][:2].isdigit():  # fall back to the runway number
                rws[r["airport_ident"]].append((r[f"{end}_ident"], int(r[f"{end}_ident"][:2]) * 10))
    tf = TimezoneFinder()
    out = []
    for a in csv.DictReader(open(ap_csv, encoding="utf-8")):
        if a["type"] not in ("large_airport", "medium_airport") or a["scheduled_service"] != "yes" or not a["iata_code"]:
            continue
        lat, lon = float(a["latitude_deg"]), float(a["longitude_deg"])
        out.append({
            "i": a["iata_code"], "c": a["icao_code"] or a["gps_code"], "n": a["name"], "m": a["municipality"],
            "k": a["iso_country"], "la": round(lat, 4), "lo": round(lon, 4),
            "e": int(float(a["elevation_ft"] or 0)), "z": tf.timezone_at(lat=lat, lng=lon) or "UTC",
            "r": sorted(set(rws.get(a["ident"], []))), "L": a["type"] == "large_airport",
        })
    out.sort(key=lambda x: (not x["L"], x["i"]))
    return out


def simplify_land(geo, step=0.15):
    """Keep polygons as [[lon,lat],...] rings, dropping points closer than `step` degrees."""
    rings = []
    for f in geo["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = poly[0]
            keep = [ring[0]]
            for p in ring[1:]:
                if abs(p[0] - keep[-1][0]) + abs(p[1] - keep[-1][1]) >= step:
                    keep.append(p)
            if len(keep) >= 4:
                rings.append([[round(x, 2), round(y, 2)] for x, y in keep])
    return rings


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--airports", required=True)
    ap.add_argument("--runways", required=True)
    ap.add_argument("--land", required=True)
    ap.add_argument("--out", default="web/data")
    a = ap.parse_args()
    airports = build_airports(a.airports, a.runways)
    json.dump(airports, open(f"{a.out}/airports.json", "w"), separators=(",", ":"))
    land = simplify_land(json.load(open(a.land)))
    json.dump(land, open(f"{a.out}/land.json", "w"), separators=(",", ":"))
    print(len(airports), "airports,", sum(1 for x in airports if x["r"]), "with runways;", len(land), "land rings")
