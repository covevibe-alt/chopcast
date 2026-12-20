"""Latest US weather radar, storm tops and lightning from NOAA MRMS (open data on AWS).

Run with the observations job (every 15 min):
  python -m chopcast.radar [--out web/data]

Writes:
  radar.png      composite reflectivity, 0.05 deg, north row first, 8-bit gray: value = dBZ * 3 (0 = below 5 dBZ)
  echotop.png    18 dBZ echo top, 0.25 deg, north row first, value = top in units of 500 ft (FL = value * 5)
  radar.json     {time, lat0, lat1, lon0, lon1, files, lightning: [[lat, lon, flashes/km2/min * 1000], ...]}
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import re
import sys
import urllib.request

import numpy as np

from .ingest import png_gray

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com"
UA = {"User-Agent": "chopcast-radar/1.0"}
REFL = "MergedReflectivityQCComposite_00.50"
ECHO = "EchoTop_18_00.50"
LTG = "NLDN_CG_015min_AvgDensity_00.00"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def latest_key(product: str, now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    for day in (now, now - dt.timedelta(days=1)):
        prefix = f"CONUS/{product}/{day:%Y%m%d}/"
        keys, token = [], None
        while True:  # a day holds ~720 files: page through the listing
            q = f"{BUCKET}/?list-type=2&prefix={prefix}&max-keys=1000" + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
            xml = _get(q).decode()
            keys += re.findall(r"<Key>([^<]+)</Key>", xml)
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
            if not m:
                break
            token = m.group(1)
        if keys:
            return sorted(keys)[-1]
    raise RuntimeError(f"no {product} files in the last two days")


def load(product: str):
    import eccodes

    key = latest_key(product)
    msg = gzip.decompress(_get(f"{BUCKET}/{key}"))
    h = eccodes.codes_new_from_message(msg)
    try:
        nj, ni = eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni")
        vals = eccodes.codes_get_values(h).reshape(nj, ni)
        meta = {k: eccodes.codes_get(h, k) for k in ("latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
                                                     "latitudeOfLastGridPointInDegrees", "longitudeOfLastGridPointInDegrees")}
    finally:
        eccodes.codes_release(h)
    stamp = re.search(r"_(\d{8}-\d{6})\.grib2", key).group(1)
    t = dt.datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc)
    return vals, meta, t


def maxpool(a: np.ndarray, k: int) -> np.ndarray:
    nj, ni = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:nj, :ni].reshape(nj // k, k, ni // k, k).max(axis=(1, 3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="web/data")
    a = ap.parse_args(argv)

    refl, meta, t = load(REFL)  # 3500 x 7000, north row first, 0.01 deg
    r = maxpool(np.where(refl < 5, 0, refl), 5)  # 0.05 deg, keep the strongest echo
    r8 = np.clip(np.round(r * 3), 0, 255).astype(np.uint8)
    w = r8.shape[1]
    with open(os.path.join(a.out, "radar.png.tmp"), "wb") as fp:
        fp.write(png_gray(r8.tobytes(), w))

    files = {"radar": {"file": "radar.png", "res": 0.05, "width": w, "height": r8.shape[0], "scale": "dBZ*3"}}
    try:
        top, _, _ = load(ECHO)  # km
        tp = maxpool(np.where(top > 0, top, 0), 25)  # 0.25 deg
        t8 = np.clip(np.round(tp * 1000 / 0.3048 / 500), 0, 255).astype(np.uint8)  # units of 500 ft
        with open(os.path.join(a.out, "echotop.png.tmp"), "wb") as fp:
            fp.write(png_gray(t8.tobytes(), t8.shape[1]))
        files["echotop"] = {"file": "echotop.png", "res": 0.25, "width": t8.shape[1], "height": t8.shape[0], "scale": "500ft"}
    except Exception as e:  # tops are a bonus; the radar picture is what matters
        print(f"echo tops: {e}", file=sys.stderr)

    lightning = []
    try:
        ltg, _, _ = load(LTG)
        l = maxpool(np.where(ltg > 0, ltg, 0), 10)  # 0.1 deg
        for j, i in zip(*np.nonzero(l)):
            lightning.append([round(meta["latitudeOfFirstGridPointInDegrees"] - (j + 0.5) * 0.1, 2),
                              round(meta["longitudeOfFirstGridPointInDegrees"] - 360 + (i + 0.5) * 0.1, 2), int(l[j, i] * 1000)])
    except Exception as e:
        print(f"lightning: {e}", file=sys.stderr)

    info = {
        "time": int(t.timestamp()),
        # cell edges of the 0.01 deg source grid; coarser files share the same outer box
        "lat1": round(meta["latitudeOfFirstGridPointInDegrees"] + 0.005, 3), "lat0": round(meta["latitudeOfLastGridPointInDegrees"] - 0.005, 3),
        "lon0": round(meta["longitudeOfFirstGridPointInDegrees"] - 360 - 0.005, 3), "lon1": round(meta["longitudeOfLastGridPointInDegrees"] - 360 + 0.005, 3),
        "files": files, "lightning": lightning, "source": "NOAA MRMS via AWS Open Data",
    }
    for f in [v["file"] for v in files.values()]:
        os.replace(os.path.join(a.out, f + ".tmp"), os.path.join(a.out, f))
    with open(os.path.join(a.out, "radar.json.tmp"), "w") as fp:
        json.dump(info, fp, separators=(",", ":"))
    os.replace(os.path.join(a.out, "radar.json.tmp"), os.path.join(a.out, "radar.json"))
    print(f"radar {t:%H:%M}Z, {int((r8 > 0).sum())} echo cells, {len(lightning)} lightning cells", file=sys.stderr)


if __name__ == "__main__":
    main()
