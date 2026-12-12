// The hero map: a loss landscape drawn as contour lines, with "walkers" that run
// gradient descent with momentum down it. Click the map to drop a walker.
// Also draws the quieter contour header behind every lesson title.
import { fit, contour, cssv, rng, calm } from './util.js';

// The landscape, in world units: x from 0 to A (the canvas aspect ratio), y from 0 to 1.
function makeLand(A, seed) {
  const r = rng(seed);
  const pits = [
    { x: A * 0.74, y: 0.56, a: 1.25, s: 0.17 },   // the deepest valley, on the right
    { x: A * 0.52, y: 0.82, a: 0.55, s: 0.09 },   // local minima where walkers can get stuck
    { x: A * 0.9, y: 0.2, a: 0.5, s: 0.08 },
    { x: A * 0.36, y: 0.3, a: 0.45, s: 0.1 },
  ];
  const hills = [];
  for (let i = 0; i < 7; i++) hills.push({ x: r() * A, y: r(), a: 0.18 + r() * 0.3, s: 0.06 + r() * 0.1 });
  const cx = A * 0.68, cy = 0.55;
  return (x, y) => {
    let f = 0.55 * ((x - cx) * (x - cx) * 0.55 + (y - cy) * (y - cy) * 1.4);
    for (const p of pits) { const dx = x - p.x, dy = y - p.y; f -= p.a * Math.exp(-(dx * dx + dy * dy) / (2 * p.s * p.s)); }
    for (const h of hills) { const dx = x - h.x, dy = y - h.y; f += h.a * Math.exp(-(dx * dx + dy * dy) / (2 * h.s * h.s)); }
    f += 0.025 * Math.sin(9 * x + 2) * Math.cos(7 * y);
    return f;
  };
}

function rgbOf(col) { const c = document.createElement('canvas').getContext('2d'); c.fillStyle = col; const v = c.fillStyle; if (v[0] === '#') return [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16)); return v.match(/[\d.]+/g).slice(0, 3).map(Number); }

// Draw contours (and an elevation tint) of land onto ctx. Returns the grid and its range.
function drawMap(ctx, W, H, land, opt) {
  const step = opt.step || 7;
  const nx = Math.ceil(W / step) + 1, ny = Math.ceil(H / step) + 1;
  const g = new Float32Array(nx * ny);
  let lo = Infinity, hi = -Infinity;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = land((i * step) / H, (j * step) / H); g[j * nx + i] = v;
    if (v < lo) lo = v; if (v > hi) hi = v;
  }
  ctx.clearRect(0, 0, W, H);
  if (opt.tint) {
    const off = document.createElement('canvas'); off.width = nx; off.height = ny;
    const oc = off.getContext('2d'); const im = oc.createImageData(nx, ny);
    const [r, gg, b] = rgbOf(opt.tint); const top = rgbOf(opt.tintTop || opt.tint);
    for (let k = 0; k < nx * ny; k++) {
      const t = Math.pow((g[k] - lo) / (hi - lo), 0.7);
      im.data[k * 4] = r + (top[0] - r) * t; im.data[k * 4 + 1] = gg + (top[1] - gg) * t; im.data[k * 4 + 2] = b + (top[2] - b) * t;
      im.data[k * 4 + 3] = 255 * opt.tintA * (1 - t * 0.85);
    }
    oc.putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, nx * step, ny * step);
  }
  const levels = opt.levels || 26;
  ctx.lineJoin = 'round';
  for (let k = 1; k < levels; k++) {
    const lv = lo + (hi - lo) * Math.pow(k / levels, 1.6);
    const major = k % 5 === 0;
    ctx.strokeStyle = major ? opt.c2 : opt.c1; ctx.lineWidth = major ? 1.6 : 1;
    contour(ctx, g, nx, ny, step, lv);
  }
  return { lo, hi };
}

// ---- hero ----
export { makeLand };
export function hero(cv) {
  const base = document.createElement('canvas'); // contours live here; walkers on top
  let ctx, W, H, A, land, range, walkers = [], best = Infinity, raf = 0, visible = true, lastSpawn = 0;
  const still = calm();
  const R = rng(42);
  const nEl = document.getElementById('lg-n'), lEl = document.getElementById('lg-l');
  const lossOf = (f) => Math.max(0, (f - range.lo) * 10);

  function layout() {
    [ctx, W, H] = fit(cv);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    base.width = cv.width; base.height = cv.height;
    const bc = base.getContext('2d'); bc.setTransform(dpr, 0, 0, dpr, 0, 0);
    A = W / H; land = makeLand(A, 11);
    const dark = document.documentElement.dataset.theme === 'dark';
    range = drawMap(bc, W, H, land, { c1: cssv('--contour'), c2: cssv('--contour2'), tint: dark ? '#4fd1c5' : '#12736c', tintTop: dark ? '#0a1120' : '#f4eedf', tintA: dark ? 0.22 : 0.2, levels: 28 });
    walkers = []; best = Infinity;
    for (let i = 0; i < (still ? 6 : 4); i++) spawn();
    if (still) { for (const w of walkers) for (let k = 0; k < 900; k++) move(w); }
    draw();
  }
  function grad(x, y) { const e = 1e-3; return [(land(x + e, y) - land(x - e, y)) / (2 * e), (land(x, y + e) - land(x, y - e)) / (2 * e)]; }
  function spawn(px, py) {
    let x, y;
    if (px == null) { // start somewhere high, preferring the right-hand side where the map shows
      let bestF = -Infinity;
      for (let k = 0; k < 6; k++) { const cx = A * (0.35 + R() * 0.65), cy = 0.05 + R() * 0.9, f = land(cx, cy); if (f > bestF) { bestF = f; x = cx; y = cy; } }
    } else { x = px / H; y = py / H; }
    walkers.push({ x, y, vx: 0, vy: 0, path: [[x, y]], settled: 0, age: 0, fade: 1, hue: walkers.length });
    if (walkers.length > 10) walkers.shift();
  }
  function move(w) {
    if (w.settled > 40) return;
    const [gx, gy] = grad(w.x, w.y);
    w.vx = 0.92 * w.vx - 0.0002 * gx; w.vy = 0.92 * w.vy - 0.0002 * gy;
    w.x += w.vx; w.y += w.vy;
    w.x = Math.min(Math.max(w.x, 0), A); w.y = Math.min(Math.max(w.y, 0), 1);
    const sp = Math.hypot(w.vx, w.vy);
    if (sp < 0.00012) w.settled++; else w.settled = 0;
    const last = w.path[w.path.length - 1];
    if (Math.hypot(w.x - last[0], w.y - last[1]) * H > 3) w.path.push([w.x, w.y]);
    const f = land(w.x, w.y); if (f < best) best = f;
  }
  function draw() {
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(base, 0, 0, W, H);
    const acc = cssv('--acc'), ink = cssv('--card');
    for (const w of walkers) {
      ctx.globalAlpha = w.fade;
      ctx.strokeStyle = acc; ctx.lineWidth = 2.2; ctx.setLineDash([2, 5]); ctx.lineCap = 'round';
      ctx.beginPath(); w.path.forEach(([x, y], i) => (i ? ctx.lineTo(x * H, y * H) : ctx.moveTo(x * H, y * H))); ctx.lineTo(w.x * H, w.y * H); ctx.stroke();
      ctx.setLineDash([]);
      const [sx, sy] = w.path[0];
      ctx.fillStyle = ink; ctx.strokeStyle = acc; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(sx * H, sy * H, 3.5, 0, 7); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.arc(w.x * H, w.y * H, w.settled > 40 ? 6 : 5.5, 0, 7); ctx.fillStyle = acc; ctx.fill();
      ctx.lineWidth = 3; ctx.strokeStyle = ink; ctx.stroke();
      if (w.settled > 40) { ctx.fillStyle = acc; ctx.font = '600 11px JetBrains Mono, monospace'; ctx.fillText('loss ' + lossOf(land(w.x, w.y)).toFixed(2), w.x * H + 10, w.y * H - 8); }
    }
    ctx.globalAlpha = 1;
    if (nEl) nEl.textContent = walkers.length;
    if (lEl && best < Infinity) lEl.textContent = lossOf(best).toFixed(3);
  }
  function tick(t) {
    raf = 0;
    if (!visible) return;
    for (const w of walkers) { move(w); w.age++; if (w.settled > 40) w.done = (w.done || 0) + 1; if (w.done > 260) w.fade -= 0.02; }
    walkers = walkers.filter((w) => w.fade > 0);
    if (t - lastSpawn > 1900 && walkers.filter((w) => !(w.settled > 40)).length < 4) { spawn(); lastSpawn = t; }
    draw();
    raf = requestAnimationFrame(tick);
  }
  cv.addEventListener('pointerdown', (e) => {
    const b = cv.getBoundingClientRect(); spawn(e.clientX - b.left, e.clientY - b.top);
    if (still) { const w = walkers[walkers.length - 1]; for (let k = 0; k < 900; k++) move(w); draw(); }
    else if (!raf) raf = requestAnimationFrame(tick);
  });
  let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(layout, 150); });
  document.addEventListener('themechange', layout);
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible && !still && !raf) raf = requestAnimationFrame(tick); }).observe(cv);
  layout();
  if (!still) raf = requestAnimationFrame(tick);
}

// ---- lesson header: a quiet map in the stage colour ----
export function header(cv) {
  const draw = () => {
    const [ctx, W, H] = fit(cv);
    const land = makeLand(W / H, (document.title.length * 13) % 97);
    const tc = cssv('--tc', cv.closest('.lesson'));
    ctx.globalAlpha = 0.5;
    drawMap(ctx, W, H, land, { c1: tc, c2: tc, levels: 22, step: 8 });
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'destination-out';
    const g2 = ctx.createLinearGradient(0, 0, W, 0); g2.addColorStop(0, 'rgba(0,0,0,1)'); g2.addColorStop(0.5, 'rgba(0,0,0,.75)'); g2.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g2; ctx.fillRect(0, 0, W, H);
    ctx.globalCompositeOperation = 'source-over';
  };
  let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(draw, 150); });
  document.addEventListener('themechange', draw);
  draw();
}
