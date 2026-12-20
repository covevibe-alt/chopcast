// Canvas map: equirectangular (x scaled by cos of the centre latitude), land from Natural Earth,
// turbulence or wind shading from a ForecastHour, optional overlays. No tiles, no network.
import { LEVELS, levelIndex } from './engine.js';

/** below this EDR the map stays clear, so smooth air reads as empty */
export const SHADE_MIN = 0.11;

const root = document.documentElement;
const css = (v) => getComputedStyle(root).getPropertyValue(v).trim();
const HAZARD = { TURB: '--l3', MTW: '--l3', TS: '--l4', ICE: '--accent', VA: '--muted', TC: '--l4' };

function rgb(c) {
  const ctx = rgb.ctx || (rgb.ctx = document.createElement('canvas').getContext('2d'));
  ctx.fillStyle = '#000'; ctx.fillStyle = c; const v = ctx.fillStyle;
  if (v.startsWith('#')) return [1, 3, 5].map((k) => parseInt(v.slice(k, k + 2), 16));
  return v.match(/[\d.]+/g).slice(0, 3).map(Number);
}

export class MapView {
  constructor(canvas, { land, interactive = false, onHover } = {}) {
    this.canvas = canvas; this.land = land; this.onHover = onHover;
    this.view = { lonC: 0, latC: 20, s: 0.3, k: 1 };
    this.base = null; this.baseKey = '';
    this.state = {};
    if (interactive) this._interact();
    else canvas.addEventListener('pointermove', (e) => this._hover(e));
  }

  size(W, H) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.W = W; this.H = H; this.dpr = dpr;
    this.canvas.width = Math.round(W * dpr); this.canvas.height = Math.round(H * dpr); this.canvas.style.height = H + 'px';
    this.baseKey = '';
  }

  fitWorld() { this.view = { lonC: 10, latC: 15, k: 1, s: Math.max(360 / this.W, 150 / this.H) }; this.baseKey = ''; }

  fitPoints(pts) {
    const un = (lon, ref) => lon + 360 * Math.round((ref - lon) / 360);
    let prev = pts[0].lon; const lons = pts.map((p) => (prev = un(p.lon, prev))), lats = pts.map((p) => p.lat);
    const la0 = Math.min(...lats), la1 = Math.max(...lats), lo0 = Math.min(...lons), lo1 = Math.max(...lons);
    const latC = (la0 + la1) / 2, k = Math.max(0.35, Math.cos(latC * Math.PI / 180));
    const spanX = Math.max(30, (lo1 - lo0) * 1.3 + 8) * k, spanY = Math.max(16, (la1 - la0) * 1.3 + 8);
    this.view = { lonC: (lo0 + lo1) / 2, latC, k, s: Math.max(spanX / this.W, spanY / this.H) };
    this.baseKey = '';
  }

  proj(lat, lon) {
    const v = this.view, l = lon + 360 * Math.round((v.lonC - lon) / 360);
    return [this.W / 2 + (l - v.lonC) * v.k / v.s, this.H / 2 - (lat - v.latC) / v.s];
  }

  inv(x, y) { const v = this.view; return [v.latC + (this.H / 2 - y) * v.s, v.lonC + (x - this.W / 2) * v.s / v.k]; }

  /**
   * @param {object} o  grid (ForecastHour|null), ft, factor, mode ('turb'|'wind'),
   *                    layers {wind, storms, sigmets, pireps}, obs, time (ms), draw(ctx, map) for extra overlays
   */
  render(o) {
    this.state = o;
    const key = [o.grid?.__h, o.ft, o.factor, o.mode, o.layers?.storms, o.layers?.wind, o.layers?.radar && !!o.radar, root.dataset.theme,
      this.W, this.H, ...Object.values(this.view).map((x) => x.toFixed(5))].join('|');
    if (key !== this.baseKey) { this.base = this._base(o); this.baseKey = key; }
    const ctx = this.canvas.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(this.base, 0, 0);
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    if (o.layers?.sigmets && o.obs) this._sigmets(ctx, o);
    if (o.layers?.pireps && o.obs) this._pireps(ctx, o);
    if (o.layers?.radar && o.radar?.lightning?.length) this._lightning(ctx, o.radar.lightning);
    if (o.draw) o.draw(ctx, this);
  }

  _base(o) {
    const { W, H, dpr, view } = this;
    const off = document.createElement('canvas'); off.width = this.canvas.width; off.height = this.canvas.height;
    const g = off.getContext('2d'); g.scale(dpr, dpr);
    g.fillStyle = css('--sea'); g.fillRect(0, 0, W, H);
    g.fillStyle = css('--land'); g.strokeStyle = css('--coast'); g.lineWidth = 0.7;
    const span = (W * view.s) / view.k;
    for (let shift = -360 * Math.ceil(span / 720 + 1); shift <= 360 * Math.ceil(span / 720 + 1); shift += 360) {
      // skip copies entirely off-screen
      if (Math.abs(view.lonC - shift) > span / 2 + 200) continue;
      g.beginPath();
      for (const ring of this.land) {
        ring.forEach(([lon, lat], i) => {
          const x = W / 2 + (lon + shift - view.lonC) * view.k / view.s, y = H / 2 - (lat - view.latC) / view.s;
          i ? g.lineTo(x, y) : g.moveTo(x, y);
        });
        g.closePath();
      }
      g.fill(); g.stroke();
    }
    if (o.grid) this._shade(g, o);
    if (o.grid && o.layers?.storms) this._storms(g, o);
    if (o.layers?.radar && o.radar) this._radar(g, o.radar);
    // graticule
    g.strokeStyle = css('--coast'); g.globalAlpha = 0.35; g.lineWidth = 0.5; g.setLineDash([2, 4]);
    const step = view.s > 0.25 ? 30 : 10;
    for (let lat = -90 + step; lat < 90; lat += step) { const y = H / 2 - (lat - view.latC) / view.s; g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke(); }
    const l0 = Math.floor((view.lonC - span) / step) * step;
    for (let lon = l0; lon <= view.lonC + span; lon += step) { const x = W / 2 + (lon - view.lonC) * view.k / view.s; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
    g.setLineDash([]); g.globalAlpha = 1;
    if (o.grid && o.layers?.wind) this._windArrows(g, o);
    return off;
  }

  _shade(g, o) {
    const { W, H } = this, B = 4, w = Math.ceil(W / B), h = Math.ceil(H / B);
    const tiny = document.createElement('canvas'); tiny.width = w; tiny.height = h;
    const tc = tiny.getContext('2d'), img = tc.createImageData(w, h);
    const grid = o.grid, mode = o.mode || 'turb';
    let plane, wspd;
    if (mode === 'turb') plane = grid.edrPlane(o.ft);
    else wspd = grid.windPlane(o.ft);
    const cols = LEVELS.map((_, i) => rgb(css(`--l${i}`))), acc = rgb(css('--accent'));
    const n = grid.nlon;
    for (let py = 0; py < h; py++) {
      for (let px = 0; px < w; px++) {
        const [lat, lon] = this.inv(px * B + B / 2, py * B + B / 2);
        if (lat < -90 || lat > 90) continue;
        const y = lat + 90, yj = Math.min(179, Math.floor(y)), fy = y - yj;
        const xx = ((lon + 180) % 360 + 360) % 360, xi = Math.floor(xx) % n, fx = xx - Math.floor(xx), xi1 = (xi + 1) % n;
        const A = mode === 'turb' ? plane : wspd;
        const v = (A[yj * n + xi] * (1 - fx) + A[yj * n + xi1] * fx) * (1 - fy) + (A[(yj + 1) * n + xi] * (1 - fx) + A[(yj + 1) * n + xi1] * fx) * fy;
        const o4 = (py * w + px) * 4;
        if (mode === 'turb') {
          const e = v * (o.factor || 1); if (e < SHADE_MIN) continue;
          const c = cols[Math.min(4, levelIndex(e))];
          img.data[o4] = c[0]; img.data[o4 + 1] = c[1]; img.data[o4 + 2] = c[2]; img.data[o4 + 3] = Math.min(0.85, 0.12 + (e - SHADE_MIN) * 3.2) * 255;
        } else {
          const kt = v * 1.94384; if (kt < 40) continue;
          img.data[o4] = acc[0]; img.data[o4 + 1] = acc[1]; img.data[o4 + 2] = acc[2]; img.data[o4 + 3] = Math.min(0.8, (kt - 40) / 160) * 255;
        }
      }
    }
    tc.putImageData(img, 0, 0);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.drawImage(tiny, 0, 0, w * B, h * B);
  }

  _radar(g, rad) {
    // NWS-like reflectivity ramp, drawn at 2 px so cells stay crisp
    const { W, H } = this, B = 2, w = Math.ceil(W / B), h = Math.ceil(H / B);
    const [, lonA] = this.inv(0, 0), [, lonB] = this.inv(W, 0);
    if (lonB < rad.lon0 - 360 || lonA > rad.lon1 + 360) return;
    const tiny = document.createElement('canvas'); tiny.width = w; tiny.height = h;
    const tc = tiny.getContext('2d'), img = tc.createImageData(w, h), R = rad.refl;
    const ramp = [[5, [64, 200, 120]], [20, [24, 160, 70]], [30, [240, 220, 50]], [40, [250, 150, 30]], [48, [230, 40, 40]], [55, [200, 40, 200]]];
    let any = false;
    for (let py = 0; py < h; py++) {
      const lat = this.inv(0, py * B + B / 2)[0];
      if (lat < rad.lat0 || lat >= rad.lat1) continue;
      const row = Math.floor((rad.lat1 - lat) / R.res) * R.width;
      for (let px = 0; px < w; px++) {
        let lon = this.inv(px * B + B / 2, 0)[1]; lon = ((lon + 540) % 360) - 180;
        if (lon < rad.lon0 || lon >= rad.lon1) continue;
        const v = R.data[row + Math.floor((lon - rad.lon0) / R.res)]; if (!v) continue;
        const dbz = v / 3; let c = ramp[0][1];
        for (const [t, col] of ramp) if (dbz >= t) c = col;
        const o4 = (py * w + px) * 4;
        img.data[o4] = c[0]; img.data[o4 + 1] = c[1]; img.data[o4 + 2] = c[2]; img.data[o4 + 3] = dbz < 20 ? 110 : 210; any = true;
      }
    }
    if (!any) return;
    tc.putImageData(img, 0, 0);
    g.imageSmoothingEnabled = false; g.drawImage(tiny, 0, 0, w * B, h * B); g.imageSmoothingEnabled = true;
  }

  _storms(g, o) {
    const grid = o.grid, col = css('--l4');
    const d = Math.max(2, 1 / this.view.s * 0.45);
    g.fillStyle = col;
    for (let j = 0; j < grid.nlat; j++) for (let i = 0; i < grid.nlon; i++) {
      const s = grid.storm[j * grid.nlon + i]; if (s < 2) continue;
      const [x, y] = this.proj(j - 90, i - 180); if (x < -5 || y < -5 || x > this.W + 5 || y > this.H + 5) continue;
      g.globalAlpha = s === 3 ? 0.55 : 0.3; g.beginPath(); g.arc(x, y, Math.min(6, Math.max(2.5, d * 0.7)), 0, 7); g.fill();
    }
    g.globalAlpha = 1;
  }

  _windArrows(g, o) {
    const sp = 38, grid = o.grid;
    g.strokeStyle = css('--text'); g.globalAlpha = 0.55; g.lineWidth = 1.1; g.lineCap = 'round';
    for (let y = sp / 2; y < this.H; y += sp) for (let x = sp / 2; x < this.W; x += sp) {
      const [lat, lon] = this.inv(x, y); if (lat < -88 || lat > 88) continue;
      const w = grid.sample(lat, lon, o.ft), kt = Math.hypot(w.u, w.v) * 1.94384; if (kt < 8) continue;
      const len = Math.min(sp * 0.9, 6 + kt / 7), a = Math.atan2(-w.v, w.u);
      const x2 = x + Math.cos(a) * len / 2, y2 = y + Math.sin(a) * len / 2, x1 = x - Math.cos(a) * len / 2, y1 = y - Math.sin(a) * len / 2;
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2);
      g.lineTo(x2 - Math.cos(a - 0.5) * 4, y2 - Math.sin(a - 0.5) * 4); g.moveTo(x2, y2); g.lineTo(x2 - Math.cos(a + 0.5) * 4, y2 - Math.sin(a + 0.5) * 4);
      g.stroke();
    }
    g.globalAlpha = 1;
  }

  _sigmets(ctx, o) {
    const t = (o.time || Date.now()) / 1000, ft = o.ft;
    for (const s of o.obs.sigmets || []) {
      if (s.u && t > s.u) continue;
      if (ft != null && ((s.b && ft < s.b - 2000) || (s.t && ft > s.t + 2000))) continue;
      const col = css(HAZARD[s.h] || '--muted');
      ctx.beginPath();
      let prev = null;
      s.p.forEach(([lon, lat], i) => {
        // keep each polygon continuous across the antimeridian
        const L = prev == null ? lon : lon + 360 * Math.round((prev - lon) / 360); prev = L;
        const [x, y] = this.proj(lat, i ? L : lon); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.closePath();
      ctx.fillStyle = col; ctx.globalAlpha = 0.12; ctx.fill(); ctx.globalAlpha = 0.9;
      ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.setLineDash([5, 3]); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
  }

  _pireps(ctx, o) {
    for (const r of o.obs.pireps || []) {
      const [x, y] = this.proj(r.la, r.lo); if (x < -6 || y < -6 || x > this.W + 6 || y > this.H + 6) continue;
      ctx.fillStyle = css(`--l${r.i}`); ctx.strokeStyle = css('--card'); ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(x, y - 6); ctx.lineTo(x + 5.5, y + 4); ctx.lineTo(x - 5.5, y + 4); ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  }

  _lightning(ctx, pts) {
    ctx.strokeStyle = '#ffd400'; ctx.lineWidth = 1.6;
    for (const [lat, lon] of pts) {
      const [x, y] = this.proj(lat, lon); if (x < -4 || y < -4 || x > this.W + 4 || y > this.H + 4) continue;
      ctx.beginPath(); ctx.moveTo(x - 3, y); ctx.lineTo(x + 3, y); ctx.moveTo(x, y - 3); ctx.lineTo(x, y + 3); ctx.stroke();
    }
  }

  _hover(e) {
    if (!this.onHover) return;
    const r = this.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const [lat, lon] = this.inv(x, y);
    this.onHover({ x, y, lat, lon: ((lon + 540) % 360) - 180 });
  }

  _interact() {
    const c = this.canvas; let drag = null; const pts = new Map();
    const redraw = () => { this.baseKey = ''; this.render(this.state); };
    let raf = 0; const soon = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; redraw(); }); };
    const clampView = () => { const v = this.view; v.s = Math.min(Math.max(v.s, 0.04), Math.max(360 / this.W, 170 / this.H)); v.latC = Math.max(-80, Math.min(80, v.latC)); };
    this.zoom = (f, x = this.W / 2, y = this.H / 2) => {
      const [lat, lon] = this.inv(x, y); this.view.s *= f; clampView();
      const [lat2, lon2] = this.inv(x, y); this.view.latC += lat - lat2; this.view.lonC += lon - lon2; soon();
    };
    c.addEventListener('pointerdown', (e) => { c.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); drag = { x: e.clientX, y: e.clientY }; });
    c.addEventListener('pointermove', (e) => {
      if (pts.size === 2 && pts.has(e.pointerId)) {
        const [a, b] = [...pts.values()], d0 = Math.hypot(a[0] - b[0], a[1] - b[1]);
        pts.set(e.pointerId, [e.clientX, e.clientY]);
        const [a2, b2] = [...pts.values()], d1 = Math.hypot(a2[0] - b2[0], a2[1] - b2[1]);
        if (d0 > 0 && d1 > 0) this.zoom(d0 / d1);
        return;
      }
      if (drag && pts.has(e.pointerId)) {
        this.view.lonC -= (e.clientX - drag.x) * this.view.s / this.view.k; this.view.latC += (e.clientY - drag.y) * this.view.s;
        clampView(); drag = { x: e.clientX, y: e.clientY }; soon();
      } else this._hover(e);
    });
    const up = (e) => { pts.delete(e.pointerId); if (!pts.size) drag = null; };
    c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
    c.addEventListener('pointerleave', () => this.onHover?.(null));
    c.addEventListener('wheel', (e) => {
      e.preventDefault(); const r = c.getBoundingClientRect();
      this.zoom(Math.exp(e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    c.style.touchAction = 'none'; c.style.cursor = 'grab';
  }
}
