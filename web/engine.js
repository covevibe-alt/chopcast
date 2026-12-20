// Chopcast forecast engine. Pure functions, no DOM: runs in the browser and in Node tests.
import { rideFactor } from './aircraft.js';

const R_KM = 6371.0088;
const D2R = Math.PI / 180;
const FT = 0.3048;

// ── ride categories (EDR-like, m^(2/3)/s, already scaled for the aircraft) ─────────
export const LEVELS = [
  // NOAA GTG-style EDR bands (medium aircraft)
  { key: 'smooth', label: 'Smooth', max: 0.13 },
  { key: 'light', label: 'Light', max: 0.22 },
  { key: 'moderate', label: 'Moderate', max: 0.34 },
  { key: 'severe', label: 'Severe', max: 0.46 },
  { key: 'extreme', label: 'Extreme', max: Infinity },
];
export const levelIndex = (edr) => LEVELS.findIndex((l) => edr < l.max);

// ── atmosphere ─────────────────────────────────────────────────────────────────────
/** ISA pressure (hPa) at a pressure altitude in feet. */
export function pressureAt(ft) {
  const h = ft * FT;
  if (h <= 11000) return 1013.25 * Math.pow(1 - 2.25577e-5 * h, 5.25588);
  return 226.32 * Math.exp(-(h - 11000) / 6341.62);
}

// ── geometry ───────────────────────────────────────────────────────────────────────
export function distanceKm(a, b) {
  const p1 = a.lat * D2R, p2 = b.lat * D2R;
  const dp = p2 - p1, dl = (b.lon - a.lon) * D2R;
  const h = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * R_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

/** Point at fraction f along the great circle a→b, plus the local course (deg true). */
export function alongGreatCircle(a, b, f) {
  const p1 = a.lat * D2R, l1 = a.lon * D2R, p2 = b.lat * D2R, l2 = b.lon * D2R;
  const d = distanceKm(a, b) / R_KM;
  let lat, lon;
  if (d < 1e-9) { lat = p1; lon = l1; }
  else {
    const A = Math.sin((1 - f) * d) / Math.sin(d), B = Math.sin(f * d) / Math.sin(d);
    const x = A * Math.cos(p1) * Math.cos(l1) + B * Math.cos(p2) * Math.cos(l2);
    const y = A * Math.cos(p1) * Math.sin(l1) + B * Math.cos(p2) * Math.sin(l2);
    const z = A * Math.sin(p1) + B * Math.sin(p2);
    lat = Math.atan2(z, Math.hypot(x, y)); lon = Math.atan2(y, x);
  }
  // course from here to destination
  const dl = l2 - lon;
  const crs = Math.atan2(Math.sin(dl) * Math.cos(p2), Math.cos(lat) * Math.sin(p2) - Math.sin(lat) * Math.cos(p2) * Math.cos(dl));
  return { lat: lat / D2R, lon: lon / D2R, course: ((crs / D2R) + 360) % 360 };
}

// ── gridded forecast ───────────────────────────────────────────────────────────────
export class ForecastHour {
  /** @param {ArrayBuffer} buf  @param {object} manifest */
  constructor(buf, manifest) {
    const g = manifest.grid;
    this.nlat = g.nlat; this.nlon = g.nlon; this.lat0 = g.lat0; this.lon0 = g.lon0; this.d = g.dlat;
    this.levels = manifest.levels_hpa;
    this.logp = this.levels.map(Math.log);
    this.scale = manifest.edr_scale;
    const n = this.nlat * this.nlon, L = this.levels.length;
    if (buf.byteLength !== n * (3 * L + 3)) throw new Error(`grid size ${buf.byteLength} != ${n * (3 * L + 3)}`);
    this.edrP = new Uint8Array(buf, 0, n * L);
    this.uP = new Int8Array(buf, n * L, n * L);
    this.vP = new Int8Array(buf, 2 * n * L, n * L);
    this.u10 = new Int8Array(buf, 3 * n * L, n);
    this.v10 = new Int8Array(buf, 3 * n * L + n, n);
    this.storm = new Uint8Array(buf, 3 * n * L + 2 * n, n);
    this.n = n;
  }

  /** bilinear weights for (lat, lon) */
  _cell(lat, lon) {
    const y = Math.max(0, Math.min(this.nlat - 1.0001, (lat - this.lat0) / this.d));
    let x = ((lon - this.lon0) / this.d) % this.nlon; if (x < 0) x += this.nlon;
    const j = Math.floor(y), i = Math.floor(x), fy = y - j, fx = x - i;
    const i1 = (i + 1) % this.nlon, r0 = j * this.nlon, r1 = (j + 1) * this.nlon;
    return [r0 + i, r0 + i1, r1 + i, r1 + i1, (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy];
  }
  _bil(arr, off, c) { return arr[off + c[0]] * c[4] + arr[off + c[1]] * c[5] + arr[off + c[2]] * c[6] + arr[off + c[3]] * c[7]; }

  /** vertical interpolation (log-p) between stored pressure levels, clamped at the ends */
  _vert(p) {
    const lp = Math.log(p), L = this.levels.length;
    if (lp <= this.logp[0]) return [0, 0, 1];
    if (lp >= this.logp[L - 1]) return [L - 1, L - 1, 1];
    let k = 0; while (this.logp[k + 1] < lp) k++;
    const w = (lp - this.logp[k]) / (this.logp[k + 1] - this.logp[k]);
    return [k, k + 1, 1 - w];
  }

  /** turbulence (EDR) and wind (m/s) at a point and pressure altitude in feet */
  sample(lat, lon, ft) {
    const c = this._cell(lat, lon), [k0, k1, w] = this._vert(pressureAt(ft)), n = this.n;
    const at = (arr, k) => this._bil(arr, k * n, c);
    const mix = (arr) => w * at(arr, k0) + (1 - w) * at(arr, k1);
    return { edr: mix(this.edrP) / this.scale, u: mix(this.uP), v: mix(this.vP) };
  }

  surfaceWind(lat, lon) { const c = this._cell(lat, lon); return { u: this._bil(this.u10, 0, c), v: this._bil(this.v10, 0, c) }; }

  /** strongest storm index (0..3) within ~radiusKm */
  stormNear(lat, lon, radiusKm = 60) {
    const r = Math.max(1, Math.round(radiusKm / 111 / this.d));
    const cl = Math.max(0.2, Math.cos(lat * D2R));
    let best = 0;
    const j0 = Math.round((lat - this.lat0) / this.d), i0 = Math.round((lon - this.lon0) / this.d);
    for (let dj = -r; dj <= r; dj++) {
      const j = j0 + dj; if (j < 0 || j >= this.nlat) continue;
      const ri = Math.ceil(r / cl);
      for (let di = -ri; di <= ri; di++) {
        const i = ((i0 + di) % this.nlon + this.nlon) % this.nlon;
        best = Math.max(best, this.storm[j * this.nlon + i]);
      }
    }
    return best;
  }

  /** whole EDR plane at a pressure altitude (for map shading), Float32Array nlat*nlon, row 0 = south */
  edrPlane(ft) {
    const [k0, k1, w] = this._vert(pressureAt(ft)), n = this.n, out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = (w * this.edrP[k0 * n + i] + (1 - w) * this.edrP[k1 * n + i]) / this.scale;
    return out;
  }

  /** wind speed (m/s) plane at a pressure altitude */
  windPlane(ft) {
    const [k0, k1, w] = this._vert(pressureAt(ft)), n = this.n, out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const u = w * this.uP[k0 * n + i] + (1 - w) * this.uP[k1 * n + i], v = w * this.vP[k0 * n + i] + (1 - w) * this.vP[k1 * n + i];
      out[i] = Math.hypot(u, v);
    }
    return out;
  }
}

/** Sample a time series of grids at a given UTC time (linear in time between neighbours). */
export class Forecast {
  /** @param {object} manifest  @param {Map<number, ForecastHour>} hours  (forecast hour -> grid) */
  constructor(manifest, hours) {
    this.manifest = manifest;
    this.run = Date.parse(manifest.run);
    this.hours = [...hours.keys()].sort((a, b) => a - b);
    this.grids = hours;
  }
  get start() { return this.run + this.hours[0] * 3600e3; }
  get end() { return this.run + this.hours[this.hours.length - 1] * 3600e3; }
  /** neighbouring grids and weight for time t (ms) */
  bracket(t) {
    const h = (t - this.run) / 3600e3, H = this.hours;
    if (h <= H[0]) return [this.grids.get(H[0]), this.grids.get(H[0]), 1];
    if (h >= H[H.length - 1]) { const g = this.grids.get(H[H.length - 1]); return [g, g, 1]; }
    let k = 0; while (H[k + 1] < h) k++;
    const w = (h - H[k]) / (H[k + 1] - H[k]);
    return [this.grids.get(H[k]), this.grids.get(H[k + 1]), 1 - w];
  }
  sample(t, lat, lon, ft) {
    const [a, b, w] = this.bracket(t);
    const x = a.sample(lat, lon, ft); if (a === b) return x;
    const y = b.sample(lat, lon, ft);
    return { edr: w * x.edr + (1 - w) * y.edr, u: w * x.u + (1 - w) * y.u, v: w * x.v + (1 - w) * y.v };
  }
  surfaceWind(t, lat, lon) {
    const [a, b, w] = this.bracket(t);
    const x = a.surfaceWind(lat, lon), y = b.surfaceWind(lat, lon);
    return { u: w * x.u + (1 - w) * y.u, v: w * x.v + (1 - w) * y.v };
  }
  stormNear(t, lat, lon) { const [a, b, w] = this.bracket(t); return (w >= 0.5 ? a : b).stormNear(lat, lon); }
}

// ── flight profile ─────────────────────────────────────────────────────────────────
const CLIMB_FPM = 2000, DESCENT_FPM = 1700;

/** Typical cruise level for a trip: short hops stay lower, everything respects the type's ceiling. */
export function cruiseLevel(distKm, ac) {
  let ft = distKm < 350 ? 24000 : distKm < 700 ? 31000 : distKm < 1500 ? 35000 : 37000;
  if (distKm > 6000) ft = 39000;
  ft = Math.min(ft, ac.ceiling - 2000);
  return Math.round(ft / 1000) * 1000;
}

/** speed (km/h true) for a given altitude: slower low down, cruise speed up high */
const tasAt = (ac, ft, cruiseFt) => ac.tas * (0.42 + 0.58 * Math.min(1, ft / cruiseFt));

/**
 * Fly the route minute by minute.
 * @returns {{points: Array, summary: object}}
 */
export function planFlight({ from, to, departUtc, aircraft, forecast, cruiseFt }) {
  const dist = distanceKm(from, to);
  const cruise = cruiseFt || cruiseLevel(dist, aircraft);
  const factor = rideFactor(aircraft);
  const startFt = (from.elev || 0), endFt = (to.elev || 0);
  // still-air distance needed for the descent, to know when to start down
  const descMin = (cruise - endFt) / DESCENT_FPM;
  let descKm = 0; for (let m = 0; m < descMin; m++) descKm += tasAt(aircraft, cruise - m * DESCENT_FPM, cruise) / 60;

  const pts = [];
  let s = 0, ft = startFt, phase = 'climb', t = departUtc;
  for (let minute = 0; minute < 24 * 60; minute++) {
    const f = Math.min(1, s / dist);
    const pos = alongGreatCircle(from, to, f);
    const remaining = dist - s;
    if (phase !== 'descent' && remaining <= descKm * Math.min(1, (ft - endFt) / Math.max(1, cruise - endFt))) phase = 'descent';
    if (phase === 'climb' && ft >= cruise) phase = 'cruise';

    const wx = forecast.sample(t, pos.lat, pos.lon, Math.max(ft, 1000));
    const crs = pos.course * D2R;
    const along = wx.u * Math.sin(crs) + wx.v * Math.cos(crs); // + = tailwind, m/s
    const tas = tasAt(aircraft, ft, cruise);
    const gs = Math.max(150, tas + along * 3.6);
    const storm = forecast.stormNear(t, pos.lat, pos.lon);
    // low down the gridded field says little (it's built from upper-air diagnostics), so fade it in
    // (height above the nearer airport, so high-elevation fields like Denver aren't treated as "up high")
    const agl = ft - (s < dist / 2 ? startFt : endFt);
    const fade = Math.min(1, Math.max(0.35, (agl - 2000) / 9000));
    const ride = wx.edr * factor * fade;
    pts.push({ minute, t, lat: pos.lat, lon: pos.lon, ft: Math.round(ft), phase, edr: ride, rawEdr: wx.edr,
      level: levelIndex(ride), wind: along, tas, windSpeed: Math.hypot(wx.u, wx.v), gs, storm, s });

    if (remaining <= 0.5) break;
    s = Math.min(dist, s + gs / 60);
    t += 60e3;
    if (phase === 'climb') ft = Math.min(cruise, ft + CLIMB_FPM);
    else if (phase === 'descent') {
      // aim to reach the field elevation right at touchdown
      const minsLeft = Math.max(1, (dist - s) / (gs / 60));
      ft = Math.max(endFt, ft - Math.max(500, Math.min(2500, (ft - endFt) / minsLeft)));
    }
  }

  const last = pts[pts.length - 1];
  const totals = LEVELS.map(() => 0);
  pts.forEach((p) => totals[p.level]++);
  const worst = pts.reduce((a, p) => (p.edr > a.edr ? p : a), pts[0]);
  const avgWind = pts.filter((p) => p.phase === 'cruise').reduce((a, p, _, arr) => a + p.wind / arr.length, 0);
  return {
    points: pts,
    summary: {
      distanceKm: dist, cruiseFt: cruise, factor, minutes: pts.length - 1,
      arrivalUtc: last.t, minutesByLevel: totals, worst, avgCruiseWind: avgWind,
      stormMinutes: pts.filter((p) => p.storm >= 2 && p.ft > 5000).length,
      outOfRange: last.t > forecast.end || departUtc < forecast.start,
      // minutes the wind added (+) or saved (−) compared with still air at the same airspeeds
      windEffectMin: Math.round(pts.length - 1 - pts.slice(0, -1).reduce((a, p) => a + p.gs / p.tas, 0)),
    },
  };
}

// ── runways ────────────────────────────────────────────────────────────────────────
/**
 * Best runway for a surface wind. Runway list items: [ident, heading°true].
 * Wind u/v in m/s (towards east/north). Returns knots.
 */
export function runwayWind(runways, u, v) {
  const speed = Math.hypot(u, v) * 1.94384;
  const from = ((Math.atan2(-u, -v) / D2R) + 360) % 360; // direction the wind blows FROM
  if (!runways || !runways.length) return { from, speed, runway: null, head: 0, cross: 0 };
  let best = null;
  for (const [id, hdg] of runways) {
    const a = (from - hdg) * D2R;
    const r = { runway: id, head: speed * Math.cos(a), cross: Math.abs(speed * Math.sin(a)) };
    if (!best || r.head > best.head) best = r;
  }
  return { from, speed, ...best };
}

// ── time zones ─────────────────────────────────────────────────────────────────────
/** offset (minutes, local − UTC) of an IANA zone at instant t */
export function tzOffset(tz, t) {
  const parts = new Intl.DateTimeFormat('en-US', { timeZone: tz, hourCycle: 'h23', year: 'numeric', month: '2-digit',
    day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit' }).formatToParts(new Date(t));
  const g = (k) => +parts.find((p) => p.type === k).value;
  return Math.round((Date.UTC(g('year'), g('month') - 1, g('day'), g('hour'), g('minute'), g('second')) - t) / 60e3);
}

/** local wall-clock time ("2026-12-21", "14:30") in zone tz → UTC ms */
export function localToUtc(dateStr, timeStr, tz) {
  const [y, mo, d] = dateStr.split('-').map(Number), [h, mi] = timeStr.split(':').map(Number);
  const guess = Date.UTC(y, mo - 1, d, h, mi);
  let t = guess - tzOffset(tz, guess) * 60e3;
  t = guess - tzOffset(tz, t) * 60e3; // second pass settles DST edges
  return t;
}

export function formatLocal(t, tz, opts = {}) {
  return new Intl.DateTimeFormat('en-GB', { timeZone: tz, hour: '2-digit', minute: '2-digit', ...opts }).format(new Date(t));
}

// ── route extras ───────────────────────────────────────────────────────────────────
/**
 * Vertical cross-section along the flight: EDR (aircraft-scaled) at each flight level
 * for each sampled minute. Returns {fls: [100..450], cols: [{minute, values: Float32Array}]}.
 */
export function curtain(res, forecast, { step = 1, fls } = {}) {
  fls = fls || Array.from({ length: 36 }, (_, k) => 100 + k * 10);
  const f = res.summary.factor, cols = [];
  const P = res.points, every = Math.max(1, Math.round(P.length / 240)) * step;
  for (let i = 0; i < P.length; i += every) {
    const p = P[i], values = new Float32Array(fls.length);
    fls.forEach((fl, k) => { values[k] = forecast.sample(p.t, p.lat, p.lon, fl * 100).edr * f; });
    cols.push({ minute: p.minute, values });
  }
  return { fls, cols };
}

/** Mean ride at each cruise level over the cruise part of the route (for "what if we flew higher"). */
export function levelComparison(res, forecast, fls = [300, 320, 340, 360, 380, 400, 420]) {
  const P = res.points.filter((p) => p.phase === 'cruise');
  const use = P.length ? P : res.points;
  return fls.map((fl) => {
    let sum = 0, worst = 0, rough = 0;
    for (const p of use) {
      const e = forecast.sample(p.t, p.lat, p.lon, fl * 100).edr * res.summary.factor;
      sum += e; worst = Math.max(worst, e); if (e >= LEVELS[1].max) rough++;
    }
    return { fl, mean: sum / use.length, worst, rough };
  });
}

/** Thunderstorm size in each tenth of the flight: 0 none, 1 small, 2 medium, 3 large. */
export function stormSegments(points, n = 10) {
  const out = new Array(n).fill(0), N = points.length;
  points.forEach((p, i) => { const k = Math.min(n - 1, Math.floor((i / N) * n)); if (p.ft > 5000 || p.phase === 'cruise') out[k] = Math.max(out[k], p.storm); });
  return out;
}

export function pointInPolygon(lon, lat, poly) {
  // poly: [[lon,lat],...]; handles polygons drawn across the antimeridian by unwrapping around the test point
  let inside = false;
  const un = (x) => x + 360 * Math.round((lon - x) / 360);
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = un(poly[i][0]), yi = poly[i][1], xj = un(poly[j][0]), yj = poly[j][1];
    if ((yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** SIGMETs the flight passes through, in space, altitude and time. */
export function routeAdvisories(points, sigmets) {
  const hits = [];
  for (const s of sigmets || []) {
    const base = s.b || 0, top = s.t || 60000;
    let first = null, last = null;
    for (const p of points) {
      const ts = p.t / 1000;
      if ((s.f && ts < s.f - 1800) || (s.u && ts > s.u + 1800)) continue; // half-hour grace either side
      if (p.ft < base - 1000 || p.ft > top + 1000) continue;
      if (!pointInPolygon(p.lon, p.lat, s.p)) continue;
      if (!first) first = p; last = p;
    }
    if (first) hits.push({ sigmet: s, first, last });
  }
  return hits.sort((a, b) => a.first.minute - b.first.minute);
}

/** Pilot reports close to the flight path (horizontal km, vertical ft). */
export function pirepsNear(points, pireps, km = 150, ft = 5000) {
  const out = [];
  for (const r of pireps || []) {
    let best = null;
    for (let i = 0; i < points.length; i += 2) {
      const p = points[i];
      if (Math.abs(p.lat - r.la) > 2) continue;
      const d = distanceKm(p, { lat: r.la, lon: r.lo });
      if (d < km && (r.fl == null || Math.abs(p.ft - r.fl * 100) < ft) && (!best || d < best.d)) best = { d, p };
    }
    if (best) out.push({ report: r, km: best.d, at: best.p });
  }
  return out;
}

/** Wind from a METAR row [time, dir, kt, gust, cat, raw] as u/v in m/s (dir null = variable → calm-ish). */
export function metarWind(m) {
  if (!m || m[1] == null) return null;
  const sp = m[2] / 1.94384, a = m[1] * D2R;
  return { u: -sp * Math.sin(a), v: -sp * Math.cos(a), gust: m[3] };
}

// ── radar (US) ─────────────────────────────────────────────────────────────────────
/** value of a north-first raster covering radar's box at (lat, lon); null outside */
export function rasterAt(radar, layer, lat, lon) {
  const r = radar?.[layer]; if (!r) return null;
  if (lat < radar.lat0 || lat >= radar.lat1 || lon < radar.lon0 || lon >= radar.lon1) return null;
  const j = Math.floor((radar.lat1 - lat) / r.res), i = Math.floor((lon - radar.lon0) / r.res);
  return r.data[j * r.width + i];
}

/** strongest radar echo (dBZ) and highest storm top (ft) within ~radiusKm of each route point that's inside the radar box */
export function radarAlong(points, radar, radiusKm = 30) {
  if (!radar?.refl) return null;
  let best = null, n = 0;
  const d = radiusKm / 111;
  for (const p of points) {
    if (p.lat < radar.lat0 || p.lat >= radar.lat1 || p.lon < radar.lon0 || p.lon >= radar.lon1) continue;
    n++;
    let dbz = 0, top = 0;
    for (let dy = -d; dy <= d; dy += radar.refl.res) {
      for (let dx = -d; dx <= d; dx += radar.refl.res) {
        const v = rasterAt(radar, 'refl', p.lat + dy, p.lon + dx / Math.max(0.3, Math.cos(p.lat * D2R)));
        if (v) dbz = Math.max(dbz, v / 3);
      }
    }
    if (dbz >= 40) {
      for (let dy = -d; dy <= d; dy += 0.25) for (let dx = -d; dx <= d; dx += 0.25) {
        const v = rasterAt(radar, 'top', p.lat + dy, p.lon + dx); if (v) top = Math.max(top, v * 500);
      }
    }
    if (!best || dbz > best.dbz) best = { dbz, top, point: p };
  }
  return n ? { covered: n, ...best } : null;
}

// ── history: how rough this route has been ─────────────────────────────────────────
/** The cruise band the history file stores: roughest of these pressure levels (hPa). */
export const BAND_HPA = [200, 250, 300];

/** Route points the history index is computed on: the great circle, minus 8% at each end (climb and descent). */
export function bandRoute(a, b, n = 64) {
  const k = Math.max(1, Math.round(n * 0.08)), out = [];
  for (let i = k; i <= n - k; i++) out.push(alongGreatCircle(a, b, i / n));
  return out;
}

/** {mean, rough} for one band plane: mean EDR along the route and share of it at moderate or worse */
function bandStats(pts, valueAt) {
  let s = 0, r = 0;
  for (const p of pts) { const v = valueAt(p.lat, p.lon); s += v; if (v >= LEVELS[1].max) r++; }
  return { mean: s / pts.length, rough: r / pts.length };
}

/** Daily cruise-band roughness along a→b from the history file. hist = {dates, grid, edr_scale, data: Uint8Array (D*nlat*nlon)} */
export function historyAlong(hist, a, b) {
  const g = hist.grid, n = g.nlat * g.nlon, pts = bandRoute(a, b);
  return hist.dates.map((date, d) => ({
    date,
    ...bandStats(pts, (lat, lon) => {
      const j = Math.min(g.nlat - 1, Math.max(0, Math.round((lat - g.lat0) / g.dlat)));
      const i = ((Math.round((lon - g.lon0) / g.dlon) % g.nlon) + g.nlon) % g.nlon;
      return hist.data[d * n + j * g.nlon + i] / hist.edr_scale;
    }),
  }));
}

/** The same index from a forecast grid (nearest grid point, like the history). */
export function bandToday(grid, a, b) {
  const ks = BAND_HPA.map((p) => grid.levels.indexOf(p)).filter((k) => k >= 0);
  return bandStats(bandRoute(a, b), (lat, lon) => {
    const j = Math.min(grid.nlat - 1, Math.max(0, Math.round((lat - grid.lat0) / grid.d)));
    const i = ((Math.round((lon - grid.lon0) / grid.d) % grid.nlon) + grid.nlon) % grid.nlon;
    let v = 0; for (const k of ks) v = Math.max(v, grid.edrP[k * grid.n + j * grid.nlon + i]);
    return v / grid.scale;
  });
}

/** Where today sits among the past days: share of past days that were calmer, and a plain-words label. */
export function compareUsual(today, series) {
  const score = (x) => x.rough * 2 + x.mean;
  const t = score(today), past = series.map(score).sort((x, y) => x - y);
  if (!past.length) return null;
  const calmer = past.filter((x) => x < t).length / past.length;
  const median = past[Math.floor(past.length / 2)];
  const label = calmer >= 0.8 && t > median * 1.15 ? 'rougher' : calmer <= 0.2 && t < median * 0.85 ? 'calmer' : 'usual';
  return { calmer, label, score: t, median };
}
