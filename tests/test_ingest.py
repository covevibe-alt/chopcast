import numpy as np

from chopcast.ingest import parse_hours, parse_idx, png_gray, regrid_1deg, regrid_1deg_max
from chopcast.turbulence import edr, storm_index
from chopcast.obs import TB_LEVEL, _ts


def test_regrid_keeps_levels_and_thins_lat_lon():
    a = np.zeros((12, 361, 720))
    a[3, 10, 4] = 1  # level 3, lat index 10 (-85), lon 2.0 deg east
    b = regrid_1deg(a)
    assert b.shape == (12, 181, 360)
    # lon 2E -> column 182 once longitudes run -180..179
    assert np.argwhere(b == 1).tolist() == [[3, 5, 182]]


def test_regrid_2d():
    a = np.arange(361 * 720, dtype=float).reshape(361, 720)
    b = regrid_1deg(a)
    assert b.shape == (181, 360)
    assert b[0, 180] == a[0, 0]  # lon 0 sits at column 180


def test_regrid_max_keeps_lone_storm_cells():
    a = np.zeros((361, 720), np.uint8)
    a[101, 3] = 3  # lat -39.5, lon 1.5E: an odd point that plain thinning drops
    a[200, 719] = 2  # lon 359.5E, lat 10N: shared by 359E and (across the wrap) 0E
    a[360, 719] = 1  # north pole row, last column
    b = regrid_1deg_max(a)
    assert b.shape == (181, 360) and regrid_1deg(a).max() == 0
    assert b.max() == 3
    # the cell lands on the 1 deg points within 0.5 deg of it (-40/-39, 1E/2E), not shifted further
    assert sorted(map(tuple, np.argwhere(b == 3).tolist())) == [(50, 181), (50, 182), (51, 181), (51, 182)]
    assert b[100, 179] == 2 and b[100, 180] == 2 and b[100, 181] == 0 and b[99, 180] == 0
    assert b[180, 179] == 1 and b[180, 180] == 1 and b[179, 180] == 0  # the pole row clamps
    assert np.array_equal(regrid_1deg_max(np.stack([a, a])), np.stack([b, b]))


def test_parse_idx_byte_ranges():
    text = "1:0:d=2026122000:UGRD:250 mb:12 hour fcst:\n2:500:d=2026122000:VGRD:250 mb:12 hour fcst:\n3:900:d=2026122000:TMP:250 mb:12 hour fcst:\n"
    rows = parse_idx(text)
    assert rows[0] == (0, 499, "UGRD", "250 mb", "12 hour fcst")
    assert rows[1][:2] == (500, 899)
    assert rows[2][1] == -1


def test_parse_hours():
    assert parse_hours("0-12:3") == [0, 3, 6, 9, 12]
    assert parse_hours("6-12") == [6, 9, 12]


def _jet(nlat=61, nlon=120):
    """Idealised jet: westerly peaking at 45N and at 250 hPa, standard-atmosphere-ish thermodynamics."""
    p = np.array([150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700], float)
    lat = np.linspace(20, 70, nlat)
    shape = (len(p), nlat, nlon)
    prof = np.exp(-((np.log(p) - np.log(250)) / 0.35) ** 2)
    u = 60 * prof[:, None, None] * np.exp(-((lat - 45) / 6) ** 2)[None, :, None] * np.ones(shape)
    v = np.zeros(shape)
    t = (288.15 * (p / 1013.25) ** 0.19)[:, None, None] * np.ones(shape)
    t = np.maximum(t, 216.65)
    z = (44330.8 * (1 - (p / 1013.25) ** 0.1903))[:, None, None] * np.ones(shape)
    return u, v, t, z, p, lat


def test_edr_is_bounded_and_peaks_near_the_jet():
    u, v, t, z, p, lat = _jet()
    e = edr(u, v, t, z, p, lat, 3.0, 50 / 60)
    assert e.shape == u.shape and e.dtype == np.float32
    assert np.all((e >= 0) & (e <= 1))
    k = list(p).index(250)
    flank = e[k, np.argmin(abs(lat - 39))].mean()  # strong shear on the jet's flank
    far = e[k, np.argmin(abs(lat - 65))].mean()  # quiet air far from it
    assert flank > far


def test_low_levels_keep_their_median_with_less_spread():
    from chopcast import turbulence
    u, v, t, z, p, lat = _jet()
    e = edr(u, v, t, z, p, lat, 3.0, 50 / 60)
    old = turbulence.LOW_SPREAD
    try:
        turbulence.LOW_SPREAD = 1.0
        e1 = edr(u, v, t, z, p, lat, 3.0, 50 / 60)
    finally:
        turbulence.LOW_SPREAD = old
    lo = list(p).index(700)
    hi = list(p).index(250)
    assert np.allclose(e[hi], e1[hi])  # GTG-fitted levels untouched
    sd = lambda x: np.log(np.maximum(x, 1e-4)).std()
    assert abs(np.median(np.log(e[lo])) - np.median(np.log(e1[lo]))) < 1e-3
    assert abs(sd(e[lo]) / sd(e1[lo]) - old) < 0.02


def test_storm_index_levels():
    cape = np.array([0, 400, 1000, 2000.0])
    rate = np.array([10, 1, 3, 6.0])
    assert storm_index(cape, rate).tolist() == [0, 1, 2, 3]


def test_pirep_words_and_time():
    assert TB_LEVEL["NEG"] == 0 and TB_LEVEL["MOD"] == 2 and TB_LEVEL["SEV"] == 3
    assert _ts("2026-12-20T09:25:00.000Z") == 1797758700
    assert _ts(1797758700) == 1797758700 and _ts("") is None


def test_png_roundtrip_is_lossless():
    import io, os, struct, zlib
    data = os.urandom(360 * 7)
    png = png_gray(data)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (360, 7)
    idat = png[png.index(b"IDAT") + 4:png.index(b"IEND") - 8]
    raw = zlib.decompress(idat)
    rows = [raw[r * 361 + 1:(r + 1) * 361] for r in range(h)]
    assert b"".join(rows) == data


def test_history_route_stats():
    import numpy as np
    from chopcast.history import great_circle, route_stats
    pts = great_circle((52.3, 4.8), (40.6, -73.8))
    assert 50 < len(pts) < 60 and all(-80 < lon < 0 for _, lon in pts)
    plane = np.full((91, 180), 0.1, dtype=np.float32)
    m, r = route_stats(plane, pts)
    assert abs(m - 0.1) < 1e-6 and r == 0.0
    plane[:] = 0.3
    assert route_stats(plane, pts)[1] == 1.0


def _ridge(low_wind, nlat=41, nlon=120):
    """0.5 deg box at 30-50N with a north-south ridge (3 km) in the middle, westerly `low_wind` m/s at
    500-700 hPa and 40 m/s aloft, standard-atmosphere stability."""
    u, v, t, z, p, _ = _jet(nlat, nlon)
    lat = np.linspace(30, 50, nlat)
    x = np.arange(nlon)
    terrain = 3000 * np.exp(-((x - nlon / 2) / 2) ** 2)[None, :] * np.ones((nlat, 1))
    u = np.where(p[:, None, None] >= 500, low_wind, 40.0) * np.ones_like(u)
    return u, v, t, z, p, lat, terrain


def test_mountain_waves_need_mountains_and_strong_flow_across_them():
    from chopcast.turbulence import mountain_wave_edr
    u, v, t, z, p, lat, terrain = _ridge(30.0)
    mw = mountain_wave_edr(u, v, t, z, p, lat, 0.5, 0.5, terrain)
    k370 = list(p).index(250)
    ridge = mw[k370, 20, 55:66].max()
    assert 0.22 <= ridge <= 0.34  # strong cross-ridge flow: moderate aloft
    assert mw[list(p).index(700), 20, 55:66].max() > ridge  # strongest near the terrain
    assert mw[:, :, :40].max() == 0  # flat ground upstream: nothing
    assert mountain_wave_edr(u, v, t, z, p, lat, 0.5, 0.5, terrain * 0).max() == 0
    weak = _ridge(8.0)
    assert mountain_wave_edr(*weak[:6], 0.5, 0.5, weak[6]).max() == 0  # light wind across the ridge: nothing
    along = _ridge(30.0)
    along[1][:] = along[0]  # same speed but blowing along the ridge (southerly)
    along[0][:] = 0
    assert mountain_wave_edr(*along[:6], 0.5, 0.5, along[6]).max() < 0.05


def test_mountain_waves_leave_flat_terrain_exactly_unchanged():
    u, v, t, z, p, lat, terrain = _ridge(30.0)
    e0 = edr(u, v, t, z, p, lat, 0.5, 0.5)
    e1 = edr(u, v, t, z, p, lat, 0.5, 0.5, terrain=terrain)
    assert np.array_equal(e0[:, :, :40], e1[:, :, :40])
    assert np.all(e1 >= e0) and e1[:, :, 60].max() > e0[:, :, 60].max()
    assert np.array_equal(e0, edr(u, v, t, z, p, lat, 0.5, 0.5, terrain=np.zeros_like(terrain)))


def test_half_degree_grid_layout_matches_the_1deg_one():
    from chopcast.ingest import pack_planes, to_lon180
    a = np.zeros((361, 720))
    a[10, 4] = 1  # lat -85, lon 2E
    b = to_lon180(a)
    assert np.argwhere(b == 1).tolist() == [[10, 364]]  # column 0 = 180W, so 2E is column 364
    assert to_lon180(a)[::2, ::2].tolist() == regrid_1deg(a).tolist()  # 1 deg = every other 0.5 deg point
    L = 12
    e = np.full((L, 361, 720), 0.2)
    w = np.zeros((L, 361, 720))
    raw = pack_planes(e, w, w, w[0], w[0], np.zeros((361, 720), np.uint8), to_lon180, to_lon180)
    assert len(raw) == (3 * L + 3) * 361 * 720 and raw[0] == 50


def _png_rows(png):
    import struct, zlib
    w, h = struct.unpack(">II", png[16:24])
    raw = zlib.decompress(png[png.index(b"IDAT") + 4:png.index(b"IEND") - 8])
    rows = []
    for r in range(h):
        f, line = raw[r * (w + 1)], bytearray(raw[r * (w + 1) + 1:(r + 1) * (w + 1)])
        if f == 1:
            for i in range(1, w):
                line[i] = (line[i] + line[i - 1]) & 255
        rows.append(bytes(line))
    return w, h, b"".join(rows)


def test_png_sub_filter_is_lossless():
    import os
    data = os.urandom(720 * 5)
    png = png_gray(data, 720, sub=True)
    assert _png_rows(png) == (720, 5, data)
    assert _png_rows(png_gray(data, 720)) == (720, 5, data)


def test_rebuild_when_the_code_changes(tmp_path):
    import datetime as dt, json
    from chopcast.ingest import code_version, is_current
    run = dt.datetime(2026, 12, 21, 6)
    code = code_version()
    assert len(code) == 12
    assert not is_current(str(tmp_path), run, code)  # nothing there yet
    (tmp_path / "manifest.json").write_text(json.dumps({"run": "2026-12-21T06:00:00Z", "code": code}))
    assert is_current(str(tmp_path), run, code)
    assert not is_current(str(tmp_path), run + dt.timedelta(hours=6), code)  # newer cycle
    assert not is_current(str(tmp_path), run, "0123456789ab")  # same cycle, other code
    (tmp_path / "manifest.json").write_text(json.dumps({"run": "2026-12-21T06:00:00Z"}))
    assert not is_current(str(tmp_path), run, code)  # built before the stamp existed
