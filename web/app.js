import { AIRCRAFT } from './aircraft.js';
import {
  ForecastHour, Forecast, planFlight, runwayWind, localToUtc, tzOffset, formatLocal, distanceKm, LEVELS, levelIndex,
  curtain, levelComparison, stormSegments, routeAdvisories, pirepsNear, metarWind, cruiseLevel, radarAlong, historyAlong, bandToday, compareUsual,
} from './engine.js';
import { MapView, SHADE_MIN } from './map.js';

const $ = (s) => document.querySelector(s);
const DATA = 'data/';
const state = {
  manifest: null, airports: [], byIata: new Map(), land: [], obs: { sigmets: [], pireps: [], metars: {} },
  grids: new Map(), from: null, to: null, result: null, cursor: null, routeMap: null, globalMap: null, radar: null,
};

// ── theme ────────────────────────────────────────────────────────────────────────
const root = document.documentElement;
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode / sandbox */ } },
};
root.dataset.theme = store.get('chopcast-theme', null) || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
$('#theme').addEventListener('click', () => {
  root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light';
  store.set('chopcast-theme', root.dataset.theme);
  if (state.result) render(state.result);
  if (!$('#view-map').hidden) drawGlobal();
});
const css = (v) => getComputedStyle(root).getPropertyValue(v).trim();
const levelColor = (i) => css(`--l${i}`);

// ── helpers ──────────────────────────────────────────────────────────────────────
const pad = (n) => String(n).padStart(2, '0');
const dur = (min) => (min < 60 ? `${Math.round(min)}m` : `${Math.floor(min / 60)}h ${pad(Math.round(min % 60))}m`);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const kt = (ms) => ms * 1.94384;
const airportPoint = (a) => ({ lat: a.la, lon: a.lo, elev: a.e || 0 });
const cityOf = (a) => (a.m || a.n).replace(/\s*\(.*\)$/, '');
const localDateKey = (t, tz) => { const d = new Date(t + tzOffset(tz, t) * 60e3); return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`; };
const svgEl = (w, h, body) => `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img">${body}</svg>`;
const utc = (t, o = {}) => new Date(t).toLocaleString('en-GB', { hour: '2-digit', minute: '2-digit', timeZone: 'UTC', ...o });
const runMs = () => Date.parse(state.manifest.run);
const hourMs = (h) => runMs() + h * 3600e3;
function rgbOf(c) {
  const ctx = rgbOf.ctx || (rgbOf.ctx = document.createElement('canvas').getContext('2d'));
  ctx.fillStyle = '#000'; ctx.fillStyle = c; const v = ctx.fillStyle;
  return v.startsWith('#') ? [1, 3, 5].map((k) => parseInt(v.slice(k, k + 2), 16)) : v.match(/[\d.]+/g).slice(0, 3).map(Number);
}
const HAZ = { TURB: ['Turbulence', 3], MTW: ['Mountain waves', 3], TS: ['Thunderstorms', 4], ICE: ['Icing', 1], VA: ['Volcanic ash', 2], TC: ['Tropical cyclone', 4] };

async function getJSON(name, optional) {
  try {
    const r = await fetch(DATA + name);
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    return await r.json();
  } catch (e) { if (optional) return null; throw e; }
}

/** Grid files are 8-bit grayscale PNGs holding raw bytes; read them back exactly (no colour management). */
async function pngBytes(blob) {
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' });
  ctx.drawImage(bmp, 0, 0); bmp.close?.();
  const px = ctx.getImageData(0, 0, c.width, c.height).data, out = new Uint8Array(px.length / 4);
  for (let i = 0, j = 0; j < out.length; i += 4, j++) out[j] = px[i];
  return out.buffer;
}

/** US radar, storm tops and lightning (optional file; quietly absent outside deployments that run chopcast.radar) */
let radarPromise;
function loadRadar() {
  radarPromise ||= (async () => {
    const meta = await getJSON('radar.json', true);
    if (!meta?.files?.radar) return null;
    const get = async (f) => (f ? new Uint8Array(await pngBytes(await (await fetch(DATA + f.file)).blob())) : null);
    const [refl, top] = await Promise.all([get(meta.files.radar), get(meta.files.echotop).catch(() => null)]);
    state.radar = { ...meta, refl: { ...meta.files.radar, data: refl }, top: top && { ...meta.files.echotop, data: top } };
    return state.radar;
  })().catch((e) => { console.warn('radar', e); return null; });
  return radarPromise;
}

/** 30-day cruise-band history (optional file) */
let historyPromise;
function loadHistory() {
  historyPromise ||= (async () => {
    const meta = await getJSON('history.json', true);
    if (!meta?.dates?.length) return null;
    const data = new Uint8Array(await pngBytes(await (await fetch(DATA + meta.file)).blob()));
    if (data.length !== meta.dates.length * meta.grid.nlat * meta.grid.nlon) throw new Error('history size');
    return (state.history = { ...meta, data });
  })().catch((e) => { console.warn('history', e); return null; });
  return historyPromise;
}

function loadHour(h) {
  if (!state.grids.has(h)) {
    const p = (async () => {
      const r = await fetch(`${DATA}h${String(h).padStart(3, '0')}.png`);
      if (!r.ok) throw new Error(`forecast hour ${h}: HTTP ${r.status}`);
      const g = new ForecastHour(await pngBytes(await r.blob()), state.manifest); g.__h = h; return g;
    })();
    p.catch(() => state.grids.delete(h));
    state.grids.set(h, p);
  }
  return state.grids.get(h);
}

function layerBoxes(el, defs, onChange) {
  el.innerHTML = defs.map(([k, label, on]) => `<label><input type="checkbox" data-k="${k}" ${on ? 'checked' : ''}>${label}</label>`).join('');
  const read = () => Object.fromEntries([...el.querySelectorAll('input')].map((i) => [i.dataset.k, i.checked]));
  el.addEventListener('change', () => onChange(read()));
  return read;
}

// ── airport search ───────────────────────────────────────────────────────────────
function searchAirports(q) {
  q = q.trim().toLowerCase().replace(/\s*\(([a-z0-9]{3})\)$/, ' $1').trim();
  if (!q) return [];
  const out = [];
  for (const a of state.airports) {
    let s = 0;
    const city = (a.m || '').toLowerCase(), name = a.n.toLowerCase();
    if (a.i.toLowerCase() === q) s = 100;
    else if (a.c && a.c.toLowerCase() === q) s = 90;
    else if (city === q) s = 70;
    else if (city.startsWith(q)) s = 60;
    else if (name.startsWith(q)) s = 50;
    else if (q.length >= 3 && (city.includes(q) || name.includes(q))) s = 30;
    else if (q.length <= 3 && a.i.toLowerCase().startsWith(q)) s = 20;
    if (s) out.push([s + (a.L ? 5 : 0), a]);
  }
  return out.sort((x, y) => y[0] - x[0]).slice(0, 8).map((x) => x[1]);
}

function airportBox(inputId, onPick) {
  const input = $('#' + inputId), list = $(`#${inputId}-list`);
  let items = [], sel = -1;
  const close = () => { list.innerHTML = ''; input.setAttribute('aria-expanded', 'false'); sel = -1; };
  const draw = () => {
    list.innerHTML = items.map((a, k) => `<li role="option" id="${inputId}-o${k}" aria-selected="${k === sel}" data-k="${k}">
      <span class="code">${esc(a.i)}</span><span class="nm">${esc(cityOf(a))}</span><span class="sub">${esc(a.n)} · ${esc(a.k)}</span></li>`).join('');
    input.setAttribute('aria-expanded', items.length ? 'true' : 'false');
    if (sel >= 0) input.setAttribute('aria-activedescendant', `${inputId}-o${sel}`); else input.removeAttribute('aria-activedescendant');
  };
  const pick = (a) => { input.value = `${cityOf(a)} (${a.i})`; close(); onPick(a); };
  input.addEventListener('input', () => { items = searchAirports(input.value); sel = items.length ? 0 : -1; draw(); onPick(null, true); });
  input.addEventListener('focus', () => input.select());
  input.addEventListener('keydown', (e) => {
    if (!items.length || input.getAttribute('aria-expanded') !== 'true') return;
    if (e.key === 'ArrowDown') { sel = (sel + 1) % items.length; draw(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { sel = (sel - 1 + items.length) % items.length; draw(); e.preventDefault(); }
    else if (e.key === 'Enter' && sel >= 0) { pick(items[sel]); e.preventDefault(); }
    else if (e.key === 'Escape') close();
  });
  input.addEventListener('blur', () => setTimeout(() => {
    if (items.length && input.getAttribute('aria-expanded') === 'true' && sel >= 0 && input.value.trim()) pick(items[sel]); else close();
  }, 150));
  list.addEventListener('mousedown', (e) => { const li = e.target.closest('li'); if (li) { e.preventDefault(); pick(items[+li.dataset.k]); } });
  return { set: (a) => { input.value = a ? `${cityOf(a)} (${a.i})` : ''; } };
}

// ── form ─────────────────────────────────────────────────────────────────────────
let fromBox, toBox;
function windowBounds() { const m = state.manifest; return [hourMs(m.hours[0]), hourMs(m.hours[m.hours.length - 1])]; }

function fillDates(keep) {
  const tz = state.from?.z || Intl.DateTimeFormat().resolvedOptions().timeZone;
  const [start, end] = windowBounds();
  const today = localDateKey(Date.now(), tz);
  const keys = [];
  for (let t = start; t <= end; t += 3600e3) { const k = localDateKey(t, tz); if (!keys.includes(k)) keys.push(k); }
  const sel = $('#date'), prev = keep || sel.value;
  sel.innerHTML = keys.map((k) => {
    const d = new Date(k + 'T12:00:00Z');
    const lab = d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
    const diff = Math.round((Date.parse(k) - Date.parse(today)) / 864e5);
    const rel = diff === 0 ? 'Today, ' : diff === 1 ? 'Tomorrow, ' : diff === -1 ? 'Yesterday, ' : '';
    return `<option value="${k}">${rel}${lab}</option>`;
  }).join('');
  sel.value = keys.includes(prev) ? prev : (keys.includes(today) ? today : keys[0]);
}

function defaultTime() {
  const tz = state.from?.z || 'UTC';
  const [start, end] = windowBounds();
  let t = Math.min(Math.max(Date.now() + 3600e3, start), end - 3 * 3600e3);
  t = Math.ceil(t / 900e3) * 900e3;
  const d = new Date(t + tzOffset(tz, t) * 60e3);
  $('#date').value = localDateKey(t, tz);
  $('#time').value = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}

function message(text, err) { const el = $('#formmsg'); el.textContent = text || ''; el.classList.toggle('err', !!err); }

const flightKey = () => `${state.from.i}-${state.to.i}-${$('#aircraft').value}-${$('#date').value.replaceAll('-', '')}-${$('#time').value.replace(':', '')}`;
function setHash(h) { try { history.replaceState(null, '', h); } catch { /* sandboxed frames may refuse */ } }

function parseFlightKey(s) {
  // AMS-JFK-B789-20261220-1145 (date and time optional)
  const m = /^([A-Z0-9]{3})-([A-Z0-9]{3})-([A-Z0-9]{2,4})(?:-(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d))?$/.exec(s || '');
  if (!m) return null;
  return { from: state.byIata.get(m[1]), to: state.byIata.get(m[2]), ac: m[3], date: m[4] && `${m[4]}-${m[5]}-${m[6]}`, time: m[7] && `${m[7]}:${m[8]}` };
}

function applyFlight(f) {
  if (!f?.from || !f?.to) return false;
  state.from = f.from; state.to = f.to; fromBox.set(f.from); toBox.set(f.to);
  fillDates();
  if (f.ac && AIRCRAFT.some((a) => a.code === f.ac)) $('#aircraft').value = f.ac;
  if (f.date && [...$('#date').options].some((o) => o.value === f.date)) { $('#date').value = f.date; $('#time').value = f.time; } else defaultTime();
  return true;
}

// ── saved flights ────────────────────────────────────────────────────────────────
function drawSaved() {
  const list = store.get('chopcast-saved', []);
  $('#saved').innerHTML = list.map((k, n) => {
    const f = parseFlightKey(k); if (!f?.from || !f?.to) return '';
    const day = f.date ? new Date(f.date + 'T12:00:00Z').toLocaleDateString('en-GB', { weekday: 'short', timeZone: 'UTC' }) : '';
    return `<span class="chip"><button type="button" data-open="${n}">${esc(f.from.i)} → ${esc(f.to.i)} · ${day} ${esc(f.time || '')}</button><button type="button" class="x" data-del="${n}" aria-label="Remove saved flight">×</button></span>`;
  }).join('');
}
$('#saved').addEventListener('click', (e) => {
  const list = store.get('chopcast-saved', []), b = e.target.closest('button'); if (!b) return;
  if (b.dataset.del != null) { list.splice(+b.dataset.del, 1); store.set('chopcast-saved', list); drawSaved(); return; }
  if (applyFlight(parseFlightKey(list[+b.dataset.open]))) run();
});

// ── run a forecast ───────────────────────────────────────────────────────────────
async function run(cruiseFt) {
  if (!state.from || !state.to) return message('Pick both airports from the list.', true);
  if (state.from.i === state.to.i) return message('From and To are the same airport.', true);
  const ac = AIRCRAFT.find((a) => a.code === $('#aircraft').value);
  const m = state.manifest;
  const departUtc = localToUtc($('#date').value, $('#time').value, state.from.z);
  const dist = distanceKm(airportPoint(state.from), airportPoint(state.to));
  const range = ac.tas < 700 ? 2000 : ac.mtow < 100 ? 6500 : 16000; // rough nonstop range, km
  message('');

  // fetch only the forecast hours this flight can touch
  const guessMin = dist / (ac.tas * 0.8) * 60 + 40;
  const h0 = (departUtc - runMs()) / 3600e3 - 3, h1 = h0 + guessMin / 60 + 9;
  let need = m.hours.filter((h) => h >= h0 && h <= h1);
  if (!need.length) need = [h0 < m.hours[0] ? m.hours[0] : m.hours[m.hours.length - 1]];
  const btn = $('#go'); btn.disabled = true; btn.textContent = 'Loading…';
  try {
    const grids = await Promise.all(need.map(loadHour));
    const fc = new Forecast(m, new Map(need.map((h, k) => [h, grids[k]])));
    const res = planFlight({ from: airportPoint(state.from), to: airportPoint(state.to), departUtc, aircraft: ac, forecast: fc, cruiseFt });
    const [start, end] = windowBounds();
    res.summary.outOfRange = departUtc < start || res.summary.arrivalUtc > end;
    res.summary.tooFar = dist > range;
    res.autoCruise = cruiseLevel(dist, ac);
    Object.assign(res, { from: state.from, to: state.to, ac, fc, departUtc, key: flightKey() });
    res.advisories = routeAdvisories(res.points, state.obs.sigmets);
    res.reports = pirepsNear(res.points, state.obs.pireps);
    state.result = res; state.cursor = null;
    fillLevelSelect(res);
    $('#results').hidden = false;
    render(res, true);
    setHash('#' + res.key);
  } catch (e) {
    console.error(e); message(`Couldn't load the forecast: ${e.message}`, true);
  } finally { btn.disabled = false; btn.textContent = 'Forecast'; }
}

function fillLevelSelect(res) {
  const cr = res.summary.cruiseFt;
  $('#mapfl').innerHTML = [10000, 18000, 24000, 30000, 34000, 37000, 39000, 41000, cr]
    .filter((v, i, a) => a.indexOf(v) === i).sort((a, b) => a - b)
    .map((f) => `<option value="${f}">FL${f / 100}${f === cr ? ' (cruise)' : ''}</option>`).join('');
  $('#mapfl').value = cr;
  const top = Math.floor((res.ac.ceiling - 1000) / 1000) * 1000, opts = [];
  for (let f = Math.min(24000, top); f <= top; f += 1000) opts.push(f);
  $('#cruise').innerHTML = `<option value="">Auto (FL${res.autoCruise / 100})</option>` + opts.map((f) => `<option value="${f}">FL${f / 100}</option>`).join('');
  $('#cruise').value = cr === res.autoCruise ? '' : cr;
}

// ── rendering ────────────────────────────────────────────────────────────────────
const VERDICT = ['Smooth all the way', 'A few light bumps', 'Expect some moderate bumps', 'Rough patches likely', 'Very rough air forecast'];

function nearPlace(lat, lon) {
  let best = null, bd = Infinity;
  for (const a of state.airports) {
    if (Math.abs(a.la - lat) > 6) continue;
    const d = distanceKm({ lat, lon }, { lat: a.la, lon: a.lo });
    if (d < bd) { bd = d; best = a; }
  }
  if (best && bd < 120) return `near ${cityOf(best)}`;
  const land = onLand(lat, lon);
  if (best && bd < 450 && land) return `about ${Math.round(bd / 10) * 10} km from ${cityOf(best)}`;
  return land ? 'over a remote area' : 'over open water';
}

function onLand(lat, lon) {
  for (const ring of state.land) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i], [xj, yj] = ring[j];
      if ((yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
    }
    if (inside) return true;
  }
  return false;
}

function render(res, fresh) {
  renderVerdict(res);
  $('#legend').innerHTML = legendHTML(true);
  renderRide(res);
  renderRouteMap(res, fresh);
  renderCurtain(res);
  renderWind(res);
  renderRunways(res);
  renderStorms(res);
  renderAdvisories(res);
  renderHistory(res);
}

function legendHTML(alt) {
  return LEVELS.map((l, i) => `<span><i style="background:${levelColor(i)}"></i>${l.label}</span>`).join('')
    + (alt ? '<span><i style="background:none;border-top:1.5px dashed var(--muted);border-radius:0;height:0;width:12px"></i>Altitude</span>' : '');
}

function renderVerdict(res) {
  const s = res.summary, P = res.points, n = P.length;
  const worstLevel = s.worst.level;
  const bumpy = P.filter((p) => p.level >= 1).length;
  let headline = VERDICT[worstLevel];
  if (worstLevel === 1 && bumpy / n > 0.3) headline = 'Light chop on and off';

  const tzA = res.from.z, tzB = res.to.z;
  const where = nearPlace(s.worst.lat, s.worst.lon);
  const phase = { climb: 'during the climb', descent: 'on the way down', cruise: `at FL${Math.round(s.worst.ft / 100)}` }[s.worst.phase];
  let say;
  if (worstLevel === 0) say = `Nothing in the forecast stands out. Calm air is expected for the whole <b>${dur(s.minutes)}</b>.`;
  else {
    say = `The bumpiest stretch is <b>${LEVELS[worstLevel].label.toLowerCase()}</b>, about <b>${dur(s.worst.minute)}</b> after take-off (${formatLocal(s.worst.t, tzA)} ${esc(res.from.i)} time), ${phase}, ${esc(where)}.`;
    const mod = s.minutesByLevel.slice(2).reduce((a, b) => a + b, 0);
    if (mod) say += ` Around <b>${mod} min</b> of the flight is moderate or worse.`;
    else say += ` Light chop adds up to about <b>${s.minutesByLevel[1]} min</b>; the rest is smooth.`;
  }
  const turbAdv = res.advisories.filter((a) => a.sigmet.h === 'TURB' || a.sigmet.h === 'MTW');
  if (turbAdv.length) say += ` Forecasters have also issued <b>${turbAdv.length} turbulence warning${turbAdv.length > 1 ? 's' : ''}</b> on the route.`;
  const arrDay = localDateKey(s.arrivalUtc, tzB) !== $('#date').value ? `<small> ${new Date(s.arrivalUtc).toLocaleDateString('en-GB', { weekday: 'short', timeZone: tzB })}</small>` : '';
  const fpct = Math.round((s.factor - 1) * 100);
  const feel = fpct === 0 ? 'Same as an A320' : fpct < 0 ? `${-fpct}% softer than an A320` : `${fpct}% firmer than an A320`;
  const windTxt = s.windEffectMin === 0 ? 'None' : s.windEffectMin > 0 ? `+${s.windEffectMin} min` : `−${-s.windEffectMin} min`;
  const windSub = s.avgCruiseWind > 3 ? 'tailwind' : s.avgCruiseWind < -3 ? 'headwind' : 'light winds';
  const warns = [];
  if (s.outOfRange) warns.push('Part of this flight falls outside the current forecast window, so those minutes use the nearest forecast hour.');
  if (s.tooFar) warns.push(`That's further than a ${esc(res.ac.name)} usually flies nonstop; the forecast assumes it does anyway.`);
  if (s.cruiseFt < 26000 && s.distanceKm > 700) warns.push('This aircraft cruises low, where the model sees less of the weather that matters.');
  const saved = store.get('chopcast-saved', []).includes(res.key);

  $('#verdict').innerHTML = `
    <div>
      <div class="route">${esc(res.from.i)} → ${esc(res.to.i)} · ${esc(res.ac.name)} · FL${s.cruiseFt / 100}</div>
      <div class="big">${headline}</div>
      <p class="say">${say}</p>
      <div class="vbtns"><button type="button" class="btn2" id="savebtn">${saved ? '★ Saved' : '☆ Save flight'}</button><button type="button" class="btn2" id="copybtn">Copy link</button></div>
    </div>
    <div class="facts">
      <div class="fact"><div class="k">Flight time</div><div class="v">${dur(s.minutes)}</div></div>
      <div class="fact"><div class="k">Lands (${esc(res.to.i)} time)</div><div class="v">${formatLocal(s.arrivalUtc, tzB)}${arrDay}</div></div>
      <div class="fact"><div class="k">Wind effect</div><div class="v">${windTxt} <small>${windSub}</small></div></div>
      <div class="fact"><div class="k">This aircraft rides</div><div class="v" style="font-size:15px">${feel}</div></div>
    </div>
    <div class="mix">
      <div class="mixbar" aria-label="Share of flight time by ride level">${s.minutesByLevel.map((m, i) => m ? `<span style="width:${(m / n) * 100}%;background:${levelColor(i)}" title="${LEVELS[i].label}: ${m} min"></span>` : '').join('')}</div>
      <div class="mixkey">${s.minutesByLevel.map((m, i) => m ? `<span><i style="background:${levelColor(i)}"></i>${LEVELS[i].label} ${dur(m)}</span>` : '').join('')}</div>
    </div>
    ${warns.map((w) => `<p class="warn">${w}</p>`).join('')}`;
  $('#savebtn').onclick = () => {
    const list = store.get('chopcast-saved', []), k = res.key, i = list.indexOf(k);
    if (i >= 0) list.splice(i, 1); else list.unshift(k);
    store.set('chopcast-saved', list.slice(0, 12)); drawSaved();
    $('#savebtn').textContent = i >= 0 ? '☆ Save flight' : '★ Saved';
  };
  $('#copybtn').onclick = async () => {
    const url = location.href.split('#')[0] + '#' + res.key;
    try { await navigator.clipboard.writeText(url); $('#copybtn').textContent = 'Link copied'; } catch { $('#copybtn').textContent = 'Copy failed'; }
    setTimeout(() => { const b = $('#copybtn'); if (b) b.textContent = 'Copy link'; }, 1600);
  };
}

// generic time-series chart; the cursor is shared across charts and the map
const CHARTS = ['ridechart', 'curtain', 'windchart'];
function chartFrame(el, res, height, draw, tipFn) {
  const W = Math.max(300, el.clientWidth || 600), H = height;
  const m = { l: 38, r: 44, t: 10, b: 24 };
  const N = res.points.length - 1;
  const x = (i) => m.l + (i / Math.max(1, N)) * (W - m.l - m.r);
  const step = N > 600 ? 120 : N > 240 ? 60 : N > 90 ? 30 : 15;
  let ticks = '';
  for (let i = 0; i <= N; i += step) ticks += `<line class="grid" x1="${x(i)}" x2="${x(i)}" y1="${m.t}" y2="${H - m.b}" stroke-opacity=".5"/><text x="${x(i)}" y="${H - 6}" text-anchor="middle">${i % 60 ? dur(i) : `${i / 60}h`}</text>`;
  el.innerHTML = svgEl(W, H, draw({ W, H, m, x, N }) + ticks + `<line class="cursor" id="${el.id}-cur" y1="${m.t}" y2="${H - m.b}" x1="-10" x2="-10"/>`) + `<div class="tip" id="${el.id}-tip" hidden></div>`;
  const svg = el.querySelector('svg');
  const move = (e) => {
    const r = svg.getBoundingClientRect();
    const i = Math.round((((e.clientX - r.left) / r.width) * W - m.l) / (W - m.l - m.r) * N);
    setCursor(Math.max(0, Math.min(N, i)), el.id);
  };
  svg.addEventListener('pointermove', move);
  svg.addEventListener('pointerdown', move);
  svg.addEventListener('pointerleave', () => setCursor(null));
  el._x = x; el._W = W; el._tip = tipFn;
}

function setCursor(i, from) {
  state.cursor = i;
  const res = state.result; if (!res) return;
  for (const id of CHARTS) {
    const el = $('#' + id), cur = $(`#${id}-cur`), tip = $(`#${id}-tip`);
    if (!cur) continue;
    if (i == null) { cur.setAttribute('x1', -10); cur.setAttribute('x2', -10); tip.hidden = true; continue; }
    const X = el._x(i);
    cur.setAttribute('x1', X); cur.setAttribute('x2', X);
    if (id === from && el._tip) {
      tip.hidden = false; tip.innerHTML = el._tip(res.points[i], i);
      tip.style.left = `clamp(100px, ${(X / el._W) * 100}%, calc(100% - 100px))`;
    } else tip.hidden = true;
  }
  drawRouteOverlay(res);
}

function rideTip(res) {
  return (p, i) => `<b>${dur(i)}</b> · ${formatLocal(p.t, res.from.z)} ${esc(res.from.i)} · ${utc(p.t)} UTC<br>
    <span style="color:${levelColor(p.level)}">●</span> ${LEVELS[p.level].label} <span class="num">(EDR ${p.edr.toFixed(2)})</span><br>
    ${p.ft < 1000 ? 'On the ground' : `FL${Math.round(p.ft / 100)} · ${p.phase}`} · ${Math.round(kt(p.gs / 3.6))} kt over ground${p.storm >= 2 && p.ft > 5000 ? '<br>⚡ storms nearby' : ''}`;
}

function renderRide(res) {
  const el = $('#ridechart'), P = res.points;
  const top = Math.max(0.5, Math.min(0.8, res.summary.worst.edr * 1.15));
  chartFrame(el, res, 230, ({ W, H, m, x, N }) => {
    const y = (e) => H - m.b - (Math.min(e, top) / top) * (H - m.t - m.b);
    const ya = (ft) => H - m.b - (ft / 45000) * (H - m.t - m.b);
    let g = '', lo = 0;
    LEVELS.forEach((l, i) => {
      if (lo >= top) return;
      const hi = Math.min(top, l.max);
      g += `<rect x="${m.l}" width="${W - m.l - m.r}" y="${y(hi)}" height="${y(lo) - y(hi)}" fill="${levelColor(i)}" fill-opacity=".07"/>`;
      g += `<text x="${m.l - 6}" y="${(y(hi) + y(lo)) / 2 + 4}" text-anchor="end" style="fill:${levelColor(i)}">${l.label.slice(0, 3)}</text>`;
      lo = l.max;
    });
    const bw = Math.max(1, (W - m.l - m.r) / Math.max(1, N) + 0.6);
    P.forEach((p, i) => { g += `<rect x="${(x(i) - bw / 2).toFixed(1)}" y="${y(p.edr).toFixed(1)}" width="${bw.toFixed(2)}" height="${(H - m.b - y(p.edr)).toFixed(1)}" fill="${levelColor(p.level)}"/>`; });
    g += `<path class="alt" d="${P.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${ya(p.ft).toFixed(1)}`).join('')}"/>`;
    for (const f of [10000, 20000, 30000, 40000]) g += `<text x="${W - m.r + 6}" y="${ya(f) + 4}">FL${f / 100}</text>`;
    P.forEach((p, i) => { if (p.storm >= 2 && p.ft > 5000 && i % 3 === 0) g += `<text x="${x(i)}" y="${m.t + 10}" text-anchor="middle" style="fill:${levelColor(4)};font-size:12px">⚡</text>`; });
    // SIGMET spans
    for (const a of res.advisories) {
      const c = levelColor((HAZ[a.sigmet.h] || ['', 2])[1]);
      g += `<rect x="${x(a.first.minute)}" width="${Math.max(2, x(a.last.minute) - x(a.first.minute))}" y="${H - m.b - 4}" height="4" fill="${c}"/>`;
    }
    return g;
  }, rideTip(res));
}

function renderCurtain(res) {
  const el = $('#curtain'), C = curtain(res, res.fc), F = C.fls;
  const bg = rgbOf(css('--card')), lc = LEVELS.map((_, i) => rgbOf(levelColor(i)));
  const blend = (i, a) => `rgb(${lc[i].map((c, k) => Math.round(c * a + bg[k] * (1 - a))).join(',')})`;
  chartFrame(el, res, 210, ({ W, H, m, x, N }) => {
    const y = (fl) => H - m.b - ((fl - 95) / (455 - 95)) * (H - m.t - m.b);
    const rh = (H - m.t - m.b) / F.length + 0.5;
    let g = '';
    C.cols.forEach((c, k) => {
      const x0 = x(c.minute), x1 = k + 1 < C.cols.length ? x(C.cols[k + 1].minute) : x(N);
      c.values.forEach((e, j) => {
        if (e < SHADE_MIN) return;
        const a = Math.min(0.9, 0.18 + (e - SHADE_MIN) * 3.2);
        g += `<rect x="${x0.toFixed(1)}" y="${(y(F[j]) - rh / 2).toFixed(1)}" width="${(x1 - x0 + 0.8).toFixed(1)}" height="${(rh + 0.5).toFixed(1)}" fill="${blend(levelIndex(e), a)}" shape-rendering="crispEdges"/>`;
      });
    });
    for (const fl of [100, 200, 300, 400]) g += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${y(fl)}" y2="${y(fl)}" stroke-opacity=".4"/><text x="${m.l - 6}" y="${y(fl) + 4}" text-anchor="end">FL${fl}</text>`;
    g += `<path d="${res.points.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(Math.max(95, p.ft / 100)).toFixed(1)}`).join('')}" fill="none" stroke="${css('--text')}" stroke-width="2"/>`;
    return g;
  }, (p, i) => {
    const col = C.cols.reduce((a, c) => (Math.abs(c.minute - i) < Math.abs(a.minute - i) ? c : a), C.cols[0]);
    let best = 0; col.values.forEach((e, j) => { if (F[j] >= 280 && e < col.values[best] || F[best] < 280) best = j; });
    return `<b>${dur(i)}</b> · you're at FL${Math.round(p.ft / 100)}<br>Smoothest level here: FL${F[best]} (${LEVELS[levelIndex(col.values[best])].label.toLowerCase()})`;
  });

  // compare cruise levels
  const cmp = levelComparison(res, res.fc, [300, 320, 340, 360, 380, 400, 410].filter((f) => f * 100 <= res.ac.ceiling));
  const best = cmp.reduce((a, c) => (c.rough * 10 + c.mean < a.rough * 10 + a.mean ? c : a), cmp[0]);
  const maxMean = Math.max(...cmp.map((c) => c.mean), 0.12);
  $('#levelcmp').innerHTML = cmp.map((c) => {
    const lv = levelIndex(c.mean);
    return `<button type="button" class="lv${c.fl * 100 === res.summary.cruiseFt ? ' on' : ''}" data-fl="${c.fl * 100}">
      <div class="n">FL${c.fl}${c === best ? ' · smoothest' : ''}</div>
      <div class="bar"><span style="width:${Math.min(100, (c.mean / maxMean) * 100)}%;background:${levelColor(lv)}"></span></div>
      <div class="d">${c.rough ? `${c.rough} min moderate+` : `mostly ${LEVELS[lv].label.toLowerCase()}`}</div></button>`;
  }).join('');
  $('#levelcmp').onclick = (e) => { const b = e.target.closest('.lv'); if (b) { $('#cruise').value = b.dataset.fl; run(+b.dataset.fl); } };
}

function renderWind(res) {
  const el = $('#windchart'), P = res.points;
  const maxW = Math.max(20, ...P.map((p) => Math.abs(kt(p.wind))));
  chartFrame(el, res, 150, ({ W, H, m, x }) => {
    const y = (w) => m.t + (H - m.t - m.b) / 2 - (w / maxW) * ((H - m.t - m.b) / 2);
    const line = P.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(kt(p.wind)).toFixed(1)}`).join('');
    const area = `${line}L${x(P.length - 1)},${y(0)}L${x(0)},${y(0)}Z`;
    const c0 = css('--accent'), c1 = levelColor(3);
    return `<defs><clipPath id="wpos"><rect x="0" y="0" width="${W}" height="${y(0)}"/></clipPath><clipPath id="wneg"><rect x="0" y="${y(0)}" width="${W}" height="${H}"/></clipPath></defs>
      <path d="${area}" fill="${c0}" fill-opacity=".28" clip-path="url(#wpos)"/><path d="${area}" fill="${c1}" fill-opacity=".28" clip-path="url(#wneg)"/>
      <path d="${line}" fill="none" stroke="${css('--text')}" stroke-opacity=".7" stroke-width="1.3"/>
      <line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}"/>
      <text x="${m.l - 6}" y="${m.t + 10}" text-anchor="end">+${Math.round(maxW)}</text><text x="${m.l - 6}" y="${H - m.b}" text-anchor="end">−${Math.round(maxW)}</text>
      <text x="${W - m.r + 6}" y="${m.t + 14}" style="fill:${c0}">tail</text><text x="${W - m.r + 6}" y="${H - m.b - 4}" style="fill:${c1}">head</text>`;
  }, (p, i) => `<b>${dur(i)}</b> · ${Math.round(Math.abs(kt(p.wind)))} kt ${p.wind >= 0 ? 'tailwind' : 'headwind'}<br>wind speed ${Math.round(kt(p.windSpeed))} kt at FL${Math.round(p.ft / 100)}`);
  const s = res.summary, w = Math.round(kt(s.avgCruiseWind));
  $('#windnote').textContent = `Knots along your track. In cruise the average is a ${Math.abs(w)} kt ${w >= 0 ? 'tailwind' : 'headwind'}, which ${s.windEffectMin >= 0 ? 'adds' : 'saves'} about ${Math.abs(s.windEffectMin)} min.`;
}

function compass(rw, hdg) {
  const c = 37, r = 30;
  const rot = (deg, len) => { const a = (deg - 90) * Math.PI / 180; return [c + Math.cos(a) * len, c + Math.sin(a) * len]; };
  let g = `<circle cx="${c}" cy="${c}" r="${r}" fill="none" stroke="${css('--line')}"/><text x="${c}" y="10" text-anchor="middle" font-size="8" fill="${css('--muted')}">N</text>`;
  if (hdg != null) {
    const [x1, y1] = rot(hdg, 22), [x2, y2] = rot(hdg + 180, 22);
    g += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${css('--muted')}" stroke-width="7" stroke-linecap="round"/>`;
  }
  if (rw.speed > 1) {
    const [x1, y1] = rot(rw.from, r + 2), [x2, y2] = rot(rw.from, 9);
    const back = (deg) => { const b = (rw.from - 90 + deg) * Math.PI / 180; return `${x2 + Math.cos(b) * 8},${y2 + Math.sin(b) * 8}`; };
    g += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${css('--accent')}" stroke-width="2.5"/><polygon points="${x2},${y2} ${back(-28)} ${back(28)}" fill="${css('--accent')}"/>`;
  }
  return `<svg viewBox="0 0 74 74" aria-hidden="true">${g}</svg>`;
}

function renderRunways(res) {
  const now = Date.now();
  const rows = [[res.from, res.departUtc, 'Take-off'], [res.to, res.summary.arrivalUtc, 'Landing']].map(([a, t, what]) => {
    const met = state.obs.metars?.[a.c];
    // within two hours of now, the latest observation beats the model
    const useObs = met && Math.abs(t - now) < 2 * 3600e3 && metarWind(met);
    const w = useObs || res.fc.surfaceWind(t, a.la, a.lo);
    const rw = runwayWind(a.r, w.u, w.v);
    const hdg = a.r?.find((x) => x[0] === rw.runway)?.[1];
    const gust = useObs && met[3] ? met[3] : null;
    const cross = Math.round(rw.cross), spd = Math.round(rw.speed);
    const crossG = gust ? Math.round(rw.cross * gust / Math.max(1, rw.speed)) : null;
    const worstX = crossG ?? cross;
    const [lab, col] = worstX < 10 ? ['easy', 0] : worstX < 20 ? ['noticeable', 2] : worstX < 30 ? ['firm', 3] : ['very gusty', 4];
    const detail = rw.runway ? `Likely runway <b>${esc(rw.runway)}</b> · crosswind <b>${cross}${crossG ? `–${crossG}` : ''} kt</b><span class="pill" style="background:color-mix(in srgb, ${levelColor(col)} 20%, transparent);color:${levelColor(col)}">${lab}</span>` : 'No runway data';
    const src = useObs ? `observed ${utc(met[0] * 1000)} UTC` : 'forecast';
    const windTxt = spd < 2 ? 'calm' : `from ${String(Math.round(rw.from / 10) * 10 % 360 || 360).padStart(3, '0')}° at <b>${spd} kt</b>${gust ? `, gusts <b>${gust}</b>` : ''}`;
    return `<div class="rw">${compass(rw, hdg)}<div><div class="t">${what} · ${esc(cityOf(a))} (${esc(a.i)}) <span class="s">${formatLocal(t, a.z)}</span></div>
      <div class="s">Wind ${windTxt} <span class="s">(${src})</span></div><div class="s">${detail}</div></div>
      ${met ? `<div class="raw" title="Latest airport weather report">${esc(met[5])}</div>` : ''}</div>`;
  });
  $('#runways').innerHTML = rows.join('') + '<p class="hint">Model wind is a 10 m average; the latest airport report (shown underneath) is used when the time is close to now.</p>';
}

function radarLine(res) {
  const r = state.radar && radarAlong(res.points, state.radar);
  if (!r) return '';
  const age = Math.round((Date.now() / 1000 - state.radar.time) / 60);
  const when = `US radar ${age < 90 ? `${age} min ago` : utc(state.radar.time * 1000) + ' UTC'}`;
  const soon = Math.abs(res.departUtc - Date.now()) < 3 * 3600e3;
  if (r.dbz < 30) return `<p class="hint">${when}: no significant echoes near the US part of the route.</p>`;
  const sev = r.dbz >= 48 ? 'strong storm cells' : r.dbz >= 40 ? 'heavy showers or storms' : 'moderate rain';
  return `<p class="hint">${when}: ${sev} (${Math.round(r.dbz)} dBZ) ${esc(nearPlace(r.point.lat, r.point.lon))}${r.top ? `, tops near <b>FL${Math.round(r.top / 100)}</b>` : ''}.${soon ? '' : ' That is now, not at your flight time.'}</p>`;
}

function renderStorms(res) {
  const segs = stormSegments(res.points), P = res.points.filter((p) => p.storm >= 2 && p.ft > 5000);
  const names = ['none', 'small', 'medium', 'large'], cols = [null, 2, 3, 4];
  const strip = `<div class="segs">${segs.map((s, k) => `<span title="${k * 10}–${k * 10 + 10}% of the flight: ${names[s]}" style="${s ? `background:${levelColor(cols[s])}` : ''}">${s ? '⚡' : ''}</span>`).join('')}</div>
    <div class="segkey"><span>${esc(res.from.i)}</span><span>Each block is a tenth of the flight</span><span>${esc(res.to.i)}</span></div>`;
  const el = $('#storms');
  const tsAdv = res.advisories.filter((a) => a.sigmet.h === 'TS');
  if (!P.length && !tsAdv.length) {
    el.innerHTML = `<h2>Thunderstorms</h2>${strip}<p>None expected near the route. Storm cells are the kind of rough air crews can see on radar and steer around.</p>${radarLine(res)}`;
    return;
  }
  const first = P[0] || tsAdv[0].first, size = names[Math.max(...segs)] || 'small';
  el.innerHTML = `<h2>Thunderstorms</h2>${strip}<p>${P.length ? `${size[0].toUpperCase() + size.slice(1)} storm areas are forecast close to about <b>${P.length} min</b> of the route` : 'A thunderstorm warning covers part of the route'}, starting roughly ${dur(first.minute)} in, ${esc(nearPlace(first.lat, first.lon))}. Crews route around cells on weather radar, which can mean a detour or a few bumpy minutes at the edge.</p>${radarLine(res)}`;
}

function renderAdvisories(res) {
  const el = $('#advisories');
  const adv = res.advisories.map((a) => {
    const [name, col] = HAZ[a.sigmet.h] || [a.sigmet.h, 2], s = a.sigmet;
    const alt = s.b || s.t ? `${s.b ? `FL${Math.round(s.b / 100)}` : 'surface'}–${s.t ? `FL${Math.round(s.t / 100)}` : '?'}` : 'all levels';
    return `<div class="adv"><span class="tag" style="background:color-mix(in srgb, ${levelColor(col)} 22%, transparent);color:${levelColor(col)}">${esc(name)}${s.q ? ` · ${esc(s.q)}` : ''}</span>
      ${esc(s.n)} <div class="s">${alt}, valid until ${s.u ? utc(s.u * 1000) + ' UTC' : '?'} · you're inside it from ${dur(a.first.minute)} to ${dur(a.last.minute)} into the flight</div></div>`;
  });
  const reps = res.reports.sort((a, b) => b.report.i - a.report.i).slice(0, 6).map(({ report: r, km, at }) => {
    const age = Math.round((Date.now() / 1000 - r.t) / 60);
    return `<div class="adv"><span class="tag" style="background:color-mix(in srgb, ${levelColor(r.i)} 22%, transparent);color:${levelColor(r.i)}">${LEVELS[r.i].label}</span>
      ${esc(r.a || 'Aircraft')} at ${r.fl ? `FL${r.fl}` : '?'}, ${Math.round(km)} km from your track (${dur(at.minute)} in)<div class="s">${age < 120 ? `${age} min ago` : `${Math.round(age / 60)} h ago`}</div><div class="raw">${esc(r.r)}</div></div>`;
  });
  el.innerHTML = `<h2>Warnings and pilot reports</h2>
    ${adv.length ? adv.join('') : '<p class="hint">No SIGMET warnings in force along your route and altitude right now.</p>'}
    ${reps.length ? `<h2 style="margin-top:14px">What pilots felt nearby</h2>${reps.join('')}` : '<p class="hint">No recent pilot turbulence reports near your track and altitude. Reports are sparse outside North America and the North Atlantic.</p>'}`;
}

// ── route map ────────────────────────────────────────────────────────────────────
let routeLayers;
function renderRouteMap(res, fresh) {
  const canvas = $('#map'), wrap = canvas.parentElement;
  if (!state.routeMap) {
    state.routeMap = new MapView(canvas, { land: state.land, interactive: true });
    routeLayers = layerBoxes($('#routelayers'), [['wind', 'Wind', false], ['storms', 'Storms', true], ['radar', 'Radar (US)', true], ['sigmets', 'SIGMETs', true], ['pireps', 'Pilot reports', true]], () => drawRouteOverlay(state.result));
    wrap.querySelector('.zoom').addEventListener('click', (e) => { const z = e.target.dataset.z; if (z) state.routeMap.zoom(+z); });
  }
  const W = Math.round(wrap.clientWidth), H = Math.round(Math.max(260, Math.min(480, W * 0.52)));
  const mv = state.routeMap;
  if (fresh || mv.W !== W) { mv.size(W, H); mv.fitPoints(res.points); }
  drawRouteOverlay(res);
}

function drawRouteOverlay(res) {
  const mv = state.routeMap; if (!mv || !res) return;
  const P = res.points;
  const i = state.cursor ?? res.summary.worst.minute;
  const [ga, gb, w] = res.fc.bracket(P[i].t);
  const grid = w >= 0.5 ? ga : gb;
  const ft = +$('#mapfl').value || res.summary.cruiseFt;
  mv.render({
    grid, ft, factor: res.summary.factor, mode: 'turb', layers: routeLayers(), obs: state.obs, time: P[i].t, radar: state.radar,
    draw: (ctx) => {
      const pts = P.map((p) => mv.proj(p.lat, p.lon));
      // keep the line continuous when it crosses the map's wrap
      for (let k = 1; k < pts.length; k++) { const span = 360 * mv.view.k / mv.view.s; while (pts[k][0] - pts[k - 1][0] > span / 2) pts[k][0] -= span; while (pts[k - 1][0] - pts[k][0] > span / 2) pts[k][0] += span; }
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.strokeStyle = root.dataset.theme === 'light' ? 'rgba(20,32,47,.55)' : 'rgba(0,0,0,.6)'; ctx.lineWidth = 6;
      ctx.beginPath(); pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
      ctx.lineWidth = 3.2;
      for (let k = 1; k < pts.length; k++) { ctx.strokeStyle = levelColor(P[k].level); ctx.beginPath(); ctx.moveTo(...pts[k - 1]); ctx.lineTo(...pts[k]); ctx.stroke(); }
      ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif';
      for (const [a, [x, y]] of [[res.from, pts[0]], [res.to, pts[pts.length - 1]]]) {
        ctx.fillStyle = css('--card'); ctx.strokeStyle = css('--text'); ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fill(); ctx.stroke();
        const tw = ctx.measureText(a.i).width;
        ctx.globalAlpha = 0.9; ctx.fillRect(x + 8, y - 9, tw + 8, 18); ctx.globalAlpha = 1;
        ctx.fillStyle = css('--text'); ctx.fillText(a.i, x + 12, y + 4);
      }
      const [x, y] = pts[i], nx = pts[Math.min(pts.length - 1, i + 1)], pv = pts[Math.max(0, i - 1)];
      ctx.save(); ctx.translate(x, y); ctx.rotate(Math.atan2(nx[1] - pv[1], nx[0] - pv[0]));
      ctx.fillStyle = css('--text'); ctx.strokeStyle = css('--card'); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(10, 0); ctx.lineTo(-7, -7); ctx.lineTo(-3, 0); ctx.lineTo(-7, 7); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.restore();
    },
  });
  $('#maptag').textContent = `FL${ft / 100} · ${utc(hourMs(grid.__h), { weekday: 'short' })} UTC · ${state.cursor == null ? 'at the roughest point' : `${dur(i)} into the flight`}`;
}

// ── history ──────────────────────────────────────────────────────────────────────
const USUAL = { rougher: 'Rougher than usual', usual: 'About usual', calmer: 'Calmer than usual' };
const shortDate = (d) => new Date(d + 'T12:00:00Z').toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' });

/** the band index for this flight: forecast grid nearest the middle of the flight */
function flightBand(res) {
  const mid = res.points[Math.floor(res.points.length / 2)].t;
  const [g1, g2, w] = res.fc.bracket(mid);
  return bandToday(w >= 0.5 ? g1 : g2, airportPoint(res.from), airportPoint(res.to));
}

function historyBars(series, today, W, H) {
  const all = today ? [...series, today] : series;
  const top = Math.max(0.3, ...all.map((x) => x.mean)) * 1.08;
  const bw = W / all.length, y = (v) => H - 16 - (v / top) * (H - 26);
  let body = '';
  // the light/moderate thresholds as faint guides
  for (const k of [1, 2]) { const yy = y(LEVELS[k].max); if (yy > 8) body += `<line x1="0" x2="${W}" y1="${yy}" y2="${yy}" stroke="var(--line)" stroke-dasharray="3 3"/><text x="2" y="${yy - 3}" font-size="10" fill="var(--muted)">${LEVELS[k + 1].label.toLowerCase()}</text>`; }
  all.forEach((x, i) => {
    const isToday = today && i === all.length - 1, lv = levelIndex(x.mean);
    const tip = isToday ? `Your flight: ${Math.round(x.rough * 100)}% of the route moderate+` : `${shortDate(x.date)}: ${Math.round(x.rough * 100)}% of the route moderate+`;
    body += `<rect x="${i * bw + 1}" y="${y(x.mean)}" width="${Math.max(1, bw - 2)}" height="${H - 16 - y(x.mean)}" rx="2" fill="${levelColor(lv)}" ${isToday ? 'stroke="var(--text)" stroke-width="1.5"' : 'opacity=".75"'}><title>${tip}</title></rect>`;
  });
  body += `<text x="0" y="${H - 3}" font-size="10" fill="var(--muted)">${shortDate(series[0].date)}</text>`;
  body += `<text x="${(series.length - 1) * bw}" y="${H - 3}" font-size="10" fill="var(--muted)" text-anchor="end">${shortDate(series[series.length - 1].date)}</text>`;
  if (today) body += `<text x="${W}" y="${H - 3}" font-size="10" font-weight="600" fill="var(--text)" text-anchor="end">you</text>`;
  return svgEl(W, H, body);
}

function usualPhrase(cmp, n) {
  if (cmp.label === 'usual') return 'in line with a typical day';
  const share = cmp.label === 'rougher' ? cmp.calmer : 1 - cmp.calmer;
  if (share >= 0.99) return `${cmp.label === 'rougher' ? 'rougher' : 'calmer'} than any of the last ${n} days`;
  return `${cmp.label} than ${Math.round(share * n)} of the last ${n} days`;
}

function renderHistory(res) {
  const el = $('#history'), hist = state.history;
  if (!hist) { el.hidden = true; return; }
  const series = historyAlong(hist, airportPoint(res.from), airportPoint(res.to));
  const today = flightBand(res), cmp = compareUsual(today, series);
  res.usual = cmp?.label;
  const pct = (x) => `${Math.round(x * 100)}%`;
  const avgRough = series.reduce((s, x) => s + x.rough, 0) / series.length;
  const roughDays = series.filter((x) => x.rough >= 0.25).length;
  el.hidden = false;
  const W = Math.max(280, (el.clientWidth || 680) - 40);
  el.innerHTML = `<div class="cardhead"><h2>Compared with the last ${series.length} days</h2><span class="pill ${cmp.label}">${USUAL[cmp.label]}</span></div>
    <p class="say2">At cruise height this route has averaged <b>${pct(avgRough)}</b> of its length in moderate or worse air, and <b>${roughDays} of the last ${series.length} days</b> had a properly bumpy stretch (a quarter of the route or more). Your flight's forecast: <b>${pct(today.rough)}</b>, ${usualPhrase(cmp, series.length)}.</p>
    <div class="chart">${historyBars(series, today, W, 120)}</div>
    <p class="hint">Each bar is a day: the average roughness along the route between FL300 and FL390, from NOAA's analysis of what actually happened. The outlined bar is your flight's forecast.</p>`;
  // a word in the verdict too
  const say = $('#verdict .say');
  if (say && cmp.label !== 'usual' && !say.dataset.usual) { say.dataset.usual = 1; say.insertAdjacentHTML('beforeend', ` That's <b>${cmp.label} than usual</b> for this route.`); }
}

async function renderRanking() {
  const el = $('#ranking'), hist = state.history;
  if (!hist?.routes?.length) { el.hidden = true; return; }
  const m = state.manifest, nowH = m.hours.reduce((b, h) => (Math.abs(hourMs(h) - Date.now()) < Math.abs(hourMs(b) - Date.now()) ? h : b), m.hours[0]);
  const grid = await loadHour(nowH).catch(() => null);
  const rows = hist.routes.map((r) => {
    const A = state.byIata.get(r.from), B = state.byIata.get(r.to);
    if (!A || !B) return null;
    const series = r.series.map((mean, d) => ({ mean, rough: 0, date: hist.dates[d] }));
    const now = grid ? bandToday(grid, airportPoint(A), airportPoint(B)) : null;
    return { r, A, B, series, now };
  }).filter(Boolean);
  const spark = (s) => { const W = 120, H = 26, top = Math.max(0.3, ...s.map((x) => x.mean)); return svgEl(W, H, s.map((x, i) => { const h = Math.max(1, (x.mean / top) * (H - 2)); return `<rect x="${i * W / s.length}" y="${H - h}" width="${Math.max(1, W / s.length - 1)}" height="${h}" fill="${levelColor(levelIndex(x.mean))}"/>`; }).join('')); };
  const ac = $('#aircraft').value || 'B789';
  const tr = (x, i) => {
    const today = x.now ? `<span class="${x.now.rough > x.r.rough * 1.4 + 0.05 ? 'up' : x.now.rough < x.r.rough * 0.6 - 0.03 ? 'down' : ''}">${Math.round(x.now.rough * 100)}%</span>` : '–';
    return `<tr><td class="num">${i + 1}</td><td><a href="#${x.A.i}-${x.B.i}-${ac}" data-go>${esc(x.A.i)} → ${esc(x.B.i)}</a><small>${esc(cityOf(x.A))} to ${esc(cityOf(x.B))}</small></td><td class="num">${Math.round(x.r.rough * 100)}%</td><td class="spark">${spark(x.series)}</td><td class="num">${today}</td></tr>`;
  };
  el.hidden = false;
  el.innerHTML = `<div class="cardhead"><h2>Bumpiest routes, last ${hist.dates.length} days</h2><span class="hint">${shortDate(hist.dates[0])} to ${shortDate(hist.dates[hist.dates.length - 1])}</span></div>
    <div class="tablewrap"><table class="rank"><thead><tr><th>#</th><th>Route</th><th title="Average share of the route in moderate or worse air at cruise height">Moderate+</th><th>Daily, oldest → newest</th><th title="From the current forecast">Now</th></tr></thead>
    <tbody>${rows.slice(0, 15).map(tr).join('')}</tbody></table></div>
    <details class="more"><summary>Smoothest routes</summary><div class="tablewrap"><table class="rank"><tbody>${rows.slice(-10).reverse().map((x, i) => tr(x, rows.length - 1 - i)).join('')}</tbody></table></div></details>
    <p class="hint">Share of each route between FL300 and FL390 that was moderate or worse, averaged over the days, from NOAA's analyses. Click a route for its forecast.</p>`;
  el.querySelectorAll('[data-go]').forEach((a) => a.addEventListener('click', (e) => {
    e.preventDefault(); const f = parseFlightKey(a.getAttribute('href').slice(1)); if (!f) return;
    applyFlight(f); showView('flight'); run(); window.scrollTo({ top: 0, behavior: 'smooth' });
  }));
}

// ── global map ───────────────────────────────────────────────────────────────────
let globalLayers, gmode = 'turb', gToken = 0;
function setupGlobal() {
  const m = state.manifest, canvas = $('#gmap');
  const mv = state.globalMap = new MapView(canvas, { land: state.land, interactive: true, onHover: globalHover });
  globalLayers = layerBoxes($('#globallayers'), [['wind', 'Wind arrows', false], ['storms', 'Storms', true], ['radar', 'Radar (US)', true], ['sigmets', 'SIGMETs', true], ['pireps', 'Pilot reports', true]], drawGlobal);
  $('#ghr').max = m.hours.length - 1;
  // start at the forecast hour nearest to now
  const nowH = (Date.now() - runMs()) / 3600e3;
  $('#ghr').value = m.hours.reduce((b, h, k) => (Math.abs(h - nowH) < Math.abs(m.hours[b] - nowH) ? k : b), 0);
  $('#ghr').addEventListener('input', drawGlobal);
  $('#gfl').addEventListener('input', drawGlobal);
  document.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => {
    gmode = b.dataset.mode; document.querySelectorAll('[data-mode]').forEach((x) => x.setAttribute('aria-pressed', x === b)); drawGlobal();
  }));
  canvas.parentElement.querySelector('.zoom').addEventListener('click', (e) => { const z = e.target.dataset.z; if (z) mv.zoom(+z); });
  sizeGlobal(true);
}

function sizeGlobal(fit) {
  const wrap = $('#gmap').parentElement, W = Math.round(wrap.clientWidth);
  const H = Math.round(Math.max(300, Math.min(window.innerHeight * 0.72, W * 0.5)));
  state.globalMap.size(W, H);
  if (fit) state.globalMap.fitWorld();
}

async function drawGlobal() {
  const mv = state.globalMap; if (!mv) return;
  const m = state.manifest, h = m.hours[+$('#ghr').value], fl = +$('#gfl').value, t = hourMs(h);
  $('#gflv').textContent = `FL${fl}`;
  const now = Date.now(), rel = Math.round((t - now) / 3600e3);
  $('#ghrv').textContent = `${utc(t, { weekday: 'short' })} UTC (${rel === 0 ? 'now' : rel > 0 ? `in ${rel} h` : `${-rel} h ago`})`;
  $('#glegend').innerHTML = gmode === 'turb' ? legendHTML(false) + ' <span>▲ pilot report</span>'
    : `<span><i style="background:var(--accent);opacity:.35"></i>40–80 kt</span><span><i style="background:var(--accent)"></i>140 kt+</span>`;
  $('#gnote').textContent = gmode === 'turb' ? 'Shown for an A320-sized aircraft.' : 'Jet stream speed at this level.';
  const token = ++gToken;
  const grid = await loadHour(h);
  if (token !== gToken) return;
  mv.render({ grid, ft: fl * 100, factor: 1, mode: gmode, layers: globalLayers(), obs: state.obs, time: t, radar: state.radar });
}

function globalHover(p) {
  const tip = $('#gtip'), mv = state.globalMap;
  if (!p || !mv?.state?.grid) { tip.hidden = true; return; }
  const s = mv.state.grid.sample(p.lat, p.lon, mv.state.ft);
  const lv = levelIndex(s.edr);
  tip.hidden = false;
  tip.innerHTML = `<span style="color:${levelColor(lv)}">●</span> ${LEVELS[lv].label} <span class="num">(EDR ${s.edr.toFixed(2)})</span><br>Wind ${Math.round(kt(Math.hypot(s.u, s.v)))} kt · ${Math.abs(p.lat).toFixed(1)}°${p.lat >= 0 ? 'N' : 'S'} ${Math.abs(p.lon).toFixed(1)}°${p.lon >= 0 ? 'E' : 'W'}`;
  const W = mv.W;
  tip.style.left = `${Math.min(W - 200, p.x + 14)}px`; tip.style.top = `${Math.max(4, p.y - 50)}px`;
}

// ── views ────────────────────────────────────────────────────────────────────────
function showView(v) {
  $('#view-flight').hidden = v !== 'flight'; $('#view-map').hidden = v !== 'map';
  document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.view === v));
  if (v === 'map') {
    if (!state.globalMap) setupGlobal(); else sizeGlobal(false);
    drawGlobal(); setHash('#map'); loadHistory().then(renderRanking);
  } else if (state.result) { setHash('#' + state.result.key); render(state.result); }
}

// ── boot ─────────────────────────────────────────────────────────────────────────
async function boot() {
  $('#aircraft').innerHTML = AIRCRAFT.map((a) => `<option value="${a.code}">${esc(a.name)}</option>`).join('');
  $('#aircraft').value = 'B789';
  try {
    [state.manifest, state.airports, state.land] = await Promise.all([getJSON('manifest.json'), getJSON('airports.json'), getJSON('land.json')]);
  } catch (e) {
    $('#runinfo').textContent = 'Forecast data is unavailable right now.';
    message(`Couldn't load forecast data (${e.message}).`, true);
    return;
  }
  state.obs = (await getJSON('obs.json', true)) || state.obs;
  state.byIata = new Map(state.airports.map((a) => [a.i, a]));
  const m = state.manifest, [, end] = windowBounds();
  $('#runinfo').textContent = `Model run ${utc(runMs(), { day: 'numeric', month: 'short' })} UTC · forecast to ${utc(end, { weekday: 'short' })} UTC`
    + (state.obs.generated ? ` · reports from ${utc(state.obs.generated * 1000)} UTC` : '');

  fromBox = airportBox('from', (a, typing) => { if (typing) { state.from = null; return; } state.from = a; fillDates(); });
  toBox = airportBox('to', (a, typing) => { state.to = typing ? null : a; });
  $('#swap').addEventListener('click', () => { [state.from, state.to] = [state.to, state.from]; fromBox.set(state.from); toBox.set(state.to); if (state.from) fillDates(); });
  $('#form').addEventListener('submit', (e) => { e.preventDefault(); run(); });
  $('#mapfl').addEventListener('change', () => drawRouteOverlay(state.result));
  $('#cruise').addEventListener('change', () => run($('#cruise').value ? +$('#cruise').value : undefined));
  document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => showView(b.dataset.view)));
  $('#home').addEventListener('click', (e) => { e.preventDefault(); showView('flight'); });
  let rt; addEventListener('resize', () => {
    clearTimeout(rt);
    rt = setTimeout(() => { if (!$('#view-map').hidden) { sizeGlobal(false); drawGlobal(); } else if (state.result) render(state.result); }, 150);
  });
  drawSaved();

  const hash = location.hash.slice(1);
  if (!applyFlight(parseFlightKey(hash))) applyFlight({ from: state.byIata.get('AMS'), to: state.byIata.get('JFK'), ac: 'B789' });
  await run();
  if (hash === 'map') showView('map');
  loadHistory().then((h) => { if (!h) return; if (state.result) renderHistory(state.result); if (!$('#view-map').hidden) renderRanking(); });
  loadRadar().then((r) => { if (!r) return; if (state.result) { renderStorms(state.result); drawRouteOverlay(state.result); } if (!$('#view-map').hidden) drawGlobal(); });
  addEventListener('hashchange', () => {
    const h2 = location.hash.slice(1);
    if (h2 === 'map') { if ($('#view-map').hidden) showView('map'); return; }
    if (state.result && h2 === state.result.key) return;
    if (applyFlight(parseFlightKey(h2))) { if ($('#view-flight').hidden) showView('flight'); run(); }
  });
}
boot();
