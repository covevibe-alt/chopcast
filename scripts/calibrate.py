"""Fit the GTG calibration constants in chopcast/turbulence.py.

Needs reference EDR grids from NOAA's operational GTG product, same valid time as one of our
forecast hours, as JSON {"cat_<h>_<ft>": [[...360 lons...] x 181 lats, south first], ...} with EDR x 100
(the format of turbli.com's map endpoint, which republishes NOAA WAFS GTG).

  python scripts/calibrate.py web/data REF.json:OUR_HOUR [REF2.json:OUR_HOUR ...]

Run it with CAL_A, CAL_B = 0, 1 data (i.e. uncalibrated), then paste the printed constants.

Below the GTG fit (600-700 hPa) there is no free GTG to compare with, so check those levels against
pilot reports instead (obs.json from chopcast.obs, collected while the forecast was current):

  python scripts/calibrate.py --pireps web/data OBS.json [OBS2.json ...]

It prints, per layer, the share of reports that were moderate or worse next to the share our forecast
calls moderate at the same places, and the turbulence.LOW_SPREAD that would give 600-700 hPa the same
forecast/report ratio as FL200 and up.
"""
import json
import sys

import numpy as np
from PIL import Image


def p_of(ft):
    h = ft * 0.3048
    return 1013.25 * (1 - 2.25577e-5 * h) ** 5.25588 if h <= 11000 else 226.32 * np.exp(-(h - 11000) / 6341.62)


def main(data, pairs):
    man = json.load(open(f"{data}/manifest.json"))
    lev, n, scale = man["levels_hpa"], 181 * 360, man["edr_scale"]
    lps = np.log(lev)
    mask = np.abs(np.linspace(-90, 90, 181)) <= 70
    O, G = [], []
    for pair in pairs:
        ref, hour = pair.split(":")
        b = np.array(Image.open(f"{data}/h{int(hour):03d}.png")).tobytes()
        e = np.frombuffer(b[: n * len(lev)], np.uint8).reshape(len(lev), 181, 360) / scale
        g = json.load(open(ref))
        for k, v in g.items():
            if not k.startswith("cat_"):
                continue
            ft = int(k.split("_")[-1])
            lp = np.log(p_of(ft))
            i = int(np.clip(np.searchsorted(lps, lp) - 1, 0, len(lev) - 2))
            w = (lp - lps[i]) / (lps[i + 1] - lps[i])
            o = ((1 - w) * e[i] + w * e[i + 1])[mask].ravel()
            t = np.array(v, float)[mask].ravel() / 100
            ok = np.isfinite(t)
            print(f"{ref} FL{ft // 100}: r = {np.corrcoef(o[ok], t[ok])[0, 1]:.2f}")
            O.append(o[ok]); G.append(t[ok])
    O, G = np.concatenate(O), np.concatenate(G)
    qq = np.linspace(0.3, 0.999, 60)
    b, a = np.polyfit(np.log(np.maximum(np.quantile(O, qq), 1e-3)), np.log(np.quantile(G, qq)), 1)
    print(f"CAL_A, CAL_B = {a:.3f}, {b:.3f}")


def pirep_check(data, obs_files):
    import datetime as dt
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from chopcast.turbulence import LOW_HPA, LOW_SPREAD

    man = json.load(open(f"{data}/manifest.json"))
    lev, n, scale = np.array(man["levels_hpa"], float), 181 * 360, man["edr_scale"]
    run = dt.datetime.strptime(man["run"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    grids = {}
    reps = {p["r"]: p for f in obs_files for p in json.load(open(f)).get("pireps", []) if p.get("fl") and p.get("t")}
    polar = np.abs(np.linspace(-90, 90, 181)) <= 80
    rows = []  # pressure, reported level, forecast EDR, level median EDR
    for p in reps.values():
        h = min(man["hours"], key=lambda x: abs(run + x * 3600 - p["t"]))
        if abs(run + h * 3600 - p["t"]) > 5400 or not 60 <= p["fl"] <= 450:
            continue
        if h not in grids:
            b = np.array(Image.open(f"{data}/h{h:03d}.png")).tobytes()
            g = np.frombuffer(b[: n * len(lev)], np.uint8).reshape(len(lev), 181, 360) / scale
            grids[h] = g, np.log(np.maximum(np.median(g[:, polar], axis=1), 1e-3))
        pr = p_of(p["fl"] * 100)
        k = int(np.clip(np.searchsorted(lev, pr) - 1, 0, len(lev) - 2))
        w = np.clip(np.log(pr / lev[k]) / np.log(lev[k + 1] / lev[k]), 0, 1)
        g, med = grids[h]
        col = np.log(np.maximum(g[:, int(round(p["la"])) + 90, (int(round(p["lo"])) + 180) % 360], 1e-3))
        rows.append((pr, p["i"], np.exp((1 - w) * col[k] + w * col[k + 1]), (1 - w) * med[k] + w * med[k + 1]))
    if not rows:
        sys.exit("no reports fall within 90 minutes of a forecast hour")
    a = np.array(rows)
    rank = lambda x: np.argsort(np.argsort(x))
    up, low = a[a[:, 0] <= 465], a[(a[:, 0] > LOW_HPA) & (a[:, 0] <= 725)]
    for name, x in (("FL200 and up", up), ("500-575 hPa", a[(a[:, 0] > 465) & (a[:, 0] <= LOW_HPA)]), ("600-700 hPa", low)):
        if len(x) > 5:
            print(f"{name}: {len(x)} reports, {np.mean(x[:, 1] >= 2):.0%} moderate+ reported, "
                  f"{np.mean(x[:, 2] >= 0.22):.0%} forecast, rank corr {np.corrcoef(rank(x[:, 1]), rank(x[:, 2]))[0, 1]:.2f}")
    if len(up) > 20 and len(low) > 20:
        target = np.mean(low[:, 1] >= 2) * np.mean(up[:, 2] >= 0.22) / max(np.mean(up[:, 1] >= 2), 1e-6)
        med = low[:, 3]
        raw = med + (np.log(low[:, 2]) - med) / LOW_SPREAD  # undo the current spread
        ss = np.linspace(0.5, 1.2, 71)
        best = ss[np.argmin([abs(np.mean(np.exp(med + s * (raw - med)) >= 0.22) - target) for s in ss])]
        print(f"LOW_SPREAD now {LOW_SPREAD}, these reports suggest {best:.2f} (small samples are noisy: change it in steps)")


if __name__ == "__main__":
    if sys.argv[1] == "--pireps":
        pirep_check(sys.argv[2], sys.argv[3:])
    else:
        main(sys.argv[1], sys.argv[2:])
