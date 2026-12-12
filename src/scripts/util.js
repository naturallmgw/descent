export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
export const calm = () => window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
// Read a CSS custom property from an element (default: the page), resolved to a colour string.
export const cssv = (name, el = document.documentElement) => getComputedStyle(el).getPropertyValue(name).trim();
// Fit a canvas to its CSS size at the device pixel ratio; returns [ctx, width, height] in CSS pixels.
export function fit(cv, h) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = cv.clientWidth; const hh = h ?? cv.clientHeight;
  cv.width = Math.round(w * dpr); cv.height = Math.round(hh * dpr);
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w, hh];
}
// Seeded random numbers, so pictures look the same on every visit.
export function rng(seed = 7) { let s = seed >>> 0; return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
export function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
// Marching squares: draw the contour lines of grid values g (nx by ny, spacing step px) at the given level.
export function contour(ctx, g, nx, ny, step, level) {
  ctx.beginPath();
  for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const a = g[j * nx + i], b = g[j * nx + i + 1], c = g[(j + 1) * nx + i + 1], d = g[(j + 1) * nx + i];
    const idx = (a > level ? 8 : 0) | (b > level ? 4 : 0) | (c > level ? 2 : 0) | (d > level ? 1 : 0);
    if (idx === 0 || idx === 15) continue;
    const x = i * step, y = j * step;
    const t = (p, q) => (level - p) / (q - p);
    const T = [x + t(a, b) * step, y], R = [x + step, y + t(b, c) * step], B = [x + t(d, c) * step, y + step], L = [x, y + t(a, d) * step];
    const seg = (p, q) => { ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); };
    switch (idx) {
      case 1: case 14: seg(L, B); break;
      case 2: case 13: seg(B, R); break;
      case 3: case 12: seg(L, R); break;
      case 4: case 11: seg(T, R); break;
      case 5: seg(L, T); seg(B, R); break;
      case 6: case 9: seg(T, B); break;
      case 7: case 8: seg(L, T); break;
      case 10: seg(T, R); seg(L, B); break;
    }
  }
  ctx.stroke();
}
