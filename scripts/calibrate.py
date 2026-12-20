"""Fit the GTG calibration constants in chopcast/turbulence.py.

Needs reference EDR grids from NOAA's operational GTG product, same valid time as one of our
forecast hours, as JSON {"cat_<h>_<ft>": [[...360 lons...] x 181 lats, south first], ...} with EDR x 100
(the format of turbli.com's map endpoint, which republishes NOAA WAFS GTG).

  python scripts/calibrate.py web/data REF.json:OUR_HOUR [REF2.json:OUR_HOUR ...]

Run it with CAL_A, CAL_B = 0, 1 data (i.e. uncalibrated), then paste the printed constants.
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


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
