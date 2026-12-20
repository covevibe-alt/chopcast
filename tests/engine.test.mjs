// node --test tests/
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  pressureAt, distanceKm, alongGreatCircle, ForecastHour, Forecast, planFlight, runwayWind, localToUtc,
  levelIndex, pointInPolygon, routeAdvisories, stormSegments, metarWind, cruiseLevel,
} from '../web/engine.js';
import { AIRCRAFT, rideFactor } from '../web/aircraft.js';

const LEVELS_HPA = [150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700];
const manifest = (hours = [0, 3, 6]) => ({
  run: '2026-12-20T00:00:00Z', hours, levels_hpa: LEVELS_HPA, edr_scale: 250,
  grid: { lat0: -90, lon0: -180, dlat: 1, dlon: 1, nlat: 181, nlon: 360 },
});

/** synthetic grid: constant EDR and wind everywhere, with options per level */
function grid({ edr = 0.05, u = 0, v = 0, storm = 0, edrAt = null } = {}) {
  const n = 181 * 360, L = LEVELS_HPA.length, buf = new ArrayBuffer(n * (3 * L + 3));
  const e = new Uint8Array(buf, 0, n * L), uu = new Int8Array(buf, n * L, n * L), vv = new Int8Array(buf, 2 * n * L, n * L);
  for (let k = 0; k < L; k++) for (let i = 0; i < n; i++) {
    e[k * n + i] = Math.round((edrAt ? edrAt(LEVELS_HPA[k]) : edr) * 250); uu[k * n + i] = u; vv[k * n + i] = v;
  }
  new Uint8Array(buf, 3 * n * L + 2 * n, n).fill(storm);
  return new ForecastHour(buf, manifest());
}
const fc = (g, hours = [0, 3, 6]) => new Forecast(manifest(hours), new Map(hours.map((h) => [h, g])));
const AMS = { lat: 52.31, lon: 4.76, elev: -11 }, JFK = { lat: 40.64, lon: -73.78, elev: 13 };
const A320 = AIRCRAFT.find((a) => a.code === 'A320');

test('ISA pressure', () => {
  assert.ok(Math.abs(pressureAt(0) - 1013.25) < 0.01);
  assert.ok(Math.abs(pressureAt(36089) - 226.3) < 0.5); // tropopause
  assert.ok(Math.abs(pressureAt(18000) - 506) < 2);
});

test('great circle', () => {
  assert.ok(Math.abs(distanceKm(AMS, JFK) - 5850) < 20);
  const mid = alongGreatCircle(AMS, JFK, 0.5);
  assert.ok(mid.lat > 52, 'great circle bulges north'); // well north of both ends
  const end = alongGreatCircle(AMS, JFK, 1);
  assert.ok(Math.abs(end.lat - JFK.lat) < 1e-6 && Math.abs(end.lon - JFK.lon) < 1e-6);
});

test('grid sampling: vertical interpolation in log-p and clamping', () => {
  const g = grid({ edrAt: (p) => (p === 250 ? 0.4 : p === 300 ? 0.2 : 0.1) });
  assert.ok(Math.abs(g.sample(50, 0, 34000).edr - 0.4) < 0.01); // 250 hPa ~ FL340
  const mid = g.sample(50, 0, 32000).edr; // between 250 and 300 hPa
  assert.ok(mid > 0.2 && mid < 0.4);
  assert.equal(g.sample(50, 0, 60000).edr, g.sample(50, 0, 45000).edr); // clamps above 150 hPa
});

test('grid sampling wraps across the antimeridian', () => {
  const g = grid();
  assert.doesNotThrow(() => g.sample(10, 179.7, 35000));
  assert.doesNotThrow(() => g.sample(10, -180, 35000));
});

test('flight: still air, smooth, sensible duration and profile', () => {
  const r = planFlight({ from: AMS, to: JFK, departUtc: Date.parse('2026-12-20T01:00:00Z'), aircraft: A320, forecast: fc(grid()) });
  const s = r.summary;
  assert.equal(s.cruiseFt, 37000);
  assert.ok(s.minutes > 400 && s.minutes < 470, `minutes ${s.minutes}`);
  assert.ok(Math.abs(s.windEffectMin) <= 1);
  assert.equal(s.minutesByLevel[0], r.points.length);
  assert.ok(r.points.some((p) => p.phase === 'cruise' && p.ft === 37000));
  assert.ok(r.points.at(-1).ft <= 2000, 'lands low');
});

test('flight: headwind makes it longer, tailwind shorter', () => {
  const dep = Date.parse('2026-12-20T01:00:00Z');
  const westerly = planFlight({ from: AMS, to: JFK, departUtc: dep, aircraft: A320, forecast: fc(grid({ u: 40 })) });
  const easterly = planFlight({ from: AMS, to: JFK, departUtc: dep, aircraft: A320, forecast: fc(grid({ u: -40 })) });
  assert.ok(westerly.summary.minutes > easterly.summary.minutes + 60);
  assert.ok(westerly.summary.windEffectMin > 30 && easterly.summary.windEffectMin < -30);
});

test('flight: rough air is classified and scaled by aircraft', () => {
  const rough = fc(grid({ edr: 0.3 }));
  const dep = Date.parse('2026-12-20T01:00:00Z');
  const a = planFlight({ from: AMS, to: JFK, departUtc: dep, aircraft: A320, forecast: rough });
  assert.equal(a.summary.worst.level, levelIndex(0.3 * rideFactor(A320)));
  const big = AIRCRAFT.find((x) => x.code === 'A388'), small = AIRCRAFT.find((x) => x.code === 'E175');
  assert.ok(rideFactor(big) < rideFactor(small));
});

test('flight: storms and forced cruise level', () => {
  const r = planFlight({ from: AMS, to: JFK, departUtc: Date.parse('2026-12-20T01:00:00Z'), aircraft: A320, forecast: fc(grid({ storm: 3 })), cruiseFt: 31000 });
  assert.equal(r.summary.cruiseFt, 31000);
  assert.ok(r.summary.stormMinutes > 300);
  assert.deepEqual(stormSegments(r.points), new Array(10).fill(3));
});

test('cruise level respects ceiling and distance', () => {
  assert.equal(cruiseLevel(300, A320), 24000);
  assert.ok(cruiseLevel(9000, AIRCRAFT.find((a) => a.code === 'AT76')) <= 23000);
});

test('runway wind picks the most headwind', () => {
  const w = metarWind([0, 270, 20, 30]); // from the west, 20 kt
  const r = runwayWind([['09', 90], ['27', 270], ['36', 0]], w.u, w.v);
  assert.equal(r.runway, '27');
  assert.ok(Math.abs(r.head - 20) < 0.1 && r.cross < 0.1);
  const x = runwayWind([['36', 0], ['18', 180]], w.u, w.v);
  assert.ok(Math.abs(x.cross - 20) < 0.1);
});

test('local time to UTC across DST', () => {
  assert.equal(localToUtc('2026-12-20', '14:30', 'America/New_York'), Date.parse('2026-12-20T19:30:00Z'));
  assert.equal(localToUtc('2026-07-01', '14:30', 'Europe/Amsterdam'), Date.parse('2026-07-01T12:30:00Z'));
  assert.equal(localToUtc('2026-12-21', '06:00', 'Asia/Tokyo'), Date.parse('2026-12-20T21:00:00Z'));
});

test('SIGMET matching by area, altitude and time', () => {
  const r = planFlight({ from: AMS, to: JFK, departUtc: Date.parse('2026-12-20T01:00:00Z'), aircraft: A320, forecast: fc(grid()) });
  const box = [[-40, 45], [-20, 45], [-20, 60], [-40, 60], [-40, 45]];
  const t0 = Date.parse('2026-12-20T00:00:00Z') / 1000;
  const hit = { h: 'TURB', b: 30000, t: 40000, f: t0, u: t0 + 86400, p: box };
  const low = { ...hit, b: 0, t: 20000 };
  const old = { ...hit, f: t0 - 7200, u: t0 - 3600 };
  const res = routeAdvisories(r.points, [hit, low, old]);
  assert.equal(res.length, 1);
  assert.equal(res[0].sigmet, hit);
  assert.ok(pointInPolygon(-30, 50, box) && !pointInPolygon(0, 50, box));
});

test('history index: route series, today, comparison', async () => {
  const { historyAlong, compareUsual, bandRoute } = await import('../web/engine.js');
  const grid = { lat0: -90, lon0: -180, dlat: 2, dlon: 2, nlat: 91, nlon: 180 }, n = 91 * 180;
  const data = new Uint8Array(3 * n);
  data.fill(20, 0, n); data.fill(30, n, 2 * n); data.fill(80, 2 * n, 3 * n); // EDR 0.08, 0.12, 0.32
  const s = historyAlong({ dates: ['a', 'b', 'c'], grid, edr_scale: 250, data }, { lat: 52, lon: 4 }, { lat: 40, lon: -74 });
  assert.equal(s.length, 3);
  assert.ok(Math.abs(s[2].mean - 0.32) < 1e-9 && s[2].rough === 1 && s[0].rough === 0);
  assert.ok(bandRoute({ lat: 0, lon: 0 }, { lat: 0, lon: 10 }).every((p) => p.lon > 0.5 && p.lon < 9.5));
  const past = Array.from({ length: 20 }, (_, i) => ({ mean: 0.1 + i * 0.002, rough: 0 }));
  assert.equal(compareUsual({ mean: 0.3, rough: 0.5 }, past).label, 'rougher');
  assert.equal(compareUsual({ mean: 0.05, rough: 0 }, past).label, 'calmer');
  assert.equal(compareUsual({ mean: 0.118, rough: 0 }, past).label, 'usual');
});
