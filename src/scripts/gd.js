// Linear regression trained by gradient descent, drawn two ways at once:
// left, the data and the current line; right, the loss surface over (w, b) with the path taken.
import { $, fit, cssv, rng, gauss, contour, calm } from './util.js';

export default function init(el) {
  el.innerHTML = `<div class="wg-h"><h4>Gradient descent, live</h4><p>Click the left plot to add points. Drag the learning rate, then press Run.</p></div>
  <div class="wg-grid">
    <figure><figcaption>The data and the line ŷ = w·x + b</figcaption><canvas class="sc" aria-label="Scatter plot of the data with the fitted line"></canvas></figure>
    <figure><figcaption>The loss surface: MSE for every (w, b)</figcaption><canvas class="sf" aria-label="Contour map of the loss over w and b, with the path gradient descent took"></canvas></figure>
  </div>
  <figure style="margin:12px 0 0"><figcaption>Loss after each step</figcaption><canvas class="lc" aria-label="Loss going down over the steps"></canvas></figure>
  <div class="wg-ctl">
    <button type="button" class="pri" data-a="run">Run</button><button type="button" data-a="step">One step</button><button type="button" data-a="reset">Reset</button><button type="button" data-a="exact">Jump to the exact answer</button>
    <label>Learning rate η <input type="range" min="0" max="100" value="64" class="lr" aria-label="Learning rate"> <b class="lrv"></b></label>
  </div>
  <div class="readout" aria-live="polite"><span>step <b class="r-s">0</b></span><span>w <b class="r-w"></b></span><span>b <b class="r-b"></b></span><span>loss <b class="r-l"></b></span><span class="r-msg"></span></div>`;
  const sc = $('.sc', el), sf = $('.sf', el), lc = $('.lc', el);
  const R = rng(5);
  let pts = []; for (let i = 0; i < 22; i++) { const x = 0.3 + R() * 4.7; pts.push([x, 1.8 * x + 2 + gauss(R) * 0.9]); }
  const W0 = [-1, 7];
  let w, b, path, losses, k, timer = 0, surf = null;
  const XR = [0, 5.5], YR = [-2, 14], WR = [-1.6, 4.6], BR = [-4.5, 8.5];
  const lrOf = () => 0.001 * Math.pow(120, $('.lr', el).value / 100);
  const loss = (w, b) => { let s = 0; for (const [x, y] of pts) { const e = w * x + b - y; s += e * e; } return s / pts.length; };
  const grad = (w, b) => { let gw = 0, gb = 0; for (const [x, y] of pts) { const e = w * x + b - y; gw += e * x; gb += e; } return [2 * gw / pts.length, 2 * gb / pts.length]; };
  const exact = () => { const n = pts.length; let sx = 0, sy = 0, sxx = 0, sxy = 0; for (const [x, y] of pts) { sx += x; sy += y; sxx += x * x; sxy += x * y; } const ww = (n * sxy - sx * sy) / (n * sxx - sx * sx); return [ww, (sy - ww * sx) / n]; };
  const reset = () => { [w, b] = W0; path = [[w, b]]; losses = [loss(w, b)]; k = 0; stop(); draw(); };
  const stop = () => { clearInterval(timer); timer = 0; $('[data-a=run]', el).textContent = 'Run'; };
  const step = () => {
    const [gw, gb] = grad(w, b), lr = lrOf();
    w -= lr * gw; b -= lr * gb; k++;
    path.push([w, b]); const L = loss(w, b); losses.push(L);
    if (!isFinite(L) || L > 1e6) { stop(); return false; }
    if (Math.hypot(gw, gb) < 1e-4) { stop(); }
    return true;
  };

  function sfLayout() { // loss surface contours, cached until the data or theme changes
    const [ctx, Wd, Hd] = fit(sf, sf.clientWidth * 0.78);
    const step = 5, nx = Math.ceil(Wd / step) + 1, ny = Math.ceil(Hd / step) + 1, g = new Float32Array(nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const ww = WR[0] + (i * step / Wd) * (WR[1] - WR[0]), bb = BR[1] - (j * step / Hd) * (BR[1] - BR[0]); g[j * nx + i] = Math.log(loss(ww, bb)); }
    const [ew, eb] = exact(), lo = Math.log(loss(ew, eb)), hi = Math.max(...g);
    surf = { g, nx, ny, step, Wd, Hd, lo, hi, ctx };
  }
  const toS = (ww, bb) => [((ww - WR[0]) / (WR[1] - WR[0])) * surf.Wd, ((BR[1] - bb) / (BR[1] - BR[0])) * surf.Hd];

  function draw() {
    const tc = cssv('--tc', el), acc = cssv('--acc'), ink = cssv('--ink'), ink3 = cssv('--ink3'), line = cssv('--line'), card = cssv('--card2');
    // scatter
    const [c, Wd, Hd] = fit(sc, sc.clientWidth * 0.78);
    const X = (x) => 34 + ((x - XR[0]) / (XR[1] - XR[0])) * (Wd - 44), Y = (y) => Hd - 26 - ((y - YR[0]) / (YR[1] - YR[0])) * (Hd - 36);
    c.fillStyle = card; c.fillRect(0, 0, Wd, Hd);
    c.strokeStyle = line; c.lineWidth = 1; c.fillStyle = ink3; c.font = '11px JetBrains Mono, monospace';
    for (let x = 0; x <= 5; x++) { c.beginPath(); c.moveTo(X(x), Y(YR[0])); c.lineTo(X(x), Y(YR[1])); c.stroke(); c.fillText(x, X(x) - 3, Hd - 10); }
    for (let y = 0; y <= 14; y += 4) { c.beginPath(); c.moveTo(X(0), Y(y)); c.lineTo(X(XR[1]), Y(y)); c.stroke(); c.fillText(y, 8, Y(y) + 4); }
    c.strokeStyle = acc; c.globalAlpha = 0.55; c.lineWidth = 1.5; c.setLineDash([3, 3]);
    for (const [x, y] of pts) { c.beginPath(); c.moveTo(X(x), Y(y)); c.lineTo(X(x), Y(w * x + b)); c.stroke(); }
    c.setLineDash([]); c.globalAlpha = 1;
    c.strokeStyle = acc; c.lineWidth = 3; c.beginPath(); c.moveTo(X(XR[0]), Y(w * XR[0] + b)); c.lineTo(X(XR[1]), Y(w * XR[1] + b)); c.stroke();
    for (const [x, y] of pts) { c.beginPath(); c.arc(X(x), Y(y), 5, 0, 7); c.fillStyle = tc; c.fill(); c.strokeStyle = card; c.lineWidth = 1.5; c.stroke(); }
    sc._map = { X, Y, Wd, Hd };
    // surface
    if (!surf) sfLayout();
    const s = surf.ctx; s.clearRect(0, 0, surf.Wd, surf.Hd); s.fillStyle = card; s.fillRect(0, 0, surf.Wd, surf.Hd);
    s.strokeStyle = tc; s.lineWidth = 1.1;
    for (let q = 1; q < 18; q++) { s.globalAlpha = 0.25 + 0.6 * (1 - q / 18); contour(s, surf.g, surf.nx, surf.ny, surf.step, surf.lo + (surf.hi - surf.lo) * Math.pow(q / 18, 1.25)); }
    s.globalAlpha = 1; s.fillStyle = ink3; s.font = '11px JetBrains Mono, monospace'; s.fillText('w →', surf.Wd - 34, surf.Hd - 8); s.fillText('b ↑', 6, 14);
    const [ew, eb] = exact(), [mx, my] = toS(ew, eb);
    s.strokeStyle = ink; s.lineWidth = 2.2; s.beginPath(); s.moveTo(mx - 6, my - 6); s.lineTo(mx + 6, my + 6); s.moveTo(mx + 6, my - 6); s.lineTo(mx - 6, my + 6); s.stroke();
    s.strokeStyle = acc; s.lineWidth = 2.2; s.beginPath();
    path.forEach(([pw, pb], i) => { const [px, py] = toS(pw, pb); i ? s.lineTo(px, py) : s.moveTo(px, py); }); s.stroke();
    path.forEach(([pw, pb], i) => { if (i % Math.max(1, Math.floor(path.length / 40)) && i !== path.length - 1) return; const [px, py] = toS(pw, pb); s.beginPath(); s.arc(px, py, i === path.length - 1 ? 6 : 2.6, 0, 7); s.fillStyle = acc; s.fill(); });
    // loss curve
    const [l, LW, LH] = fit(lc, 80);
    l.fillStyle = card; l.fillRect(0, 0, LW, LH);
    const finite = losses.filter(isFinite), top = Math.log(Math.max(...finite, 1)), bot = Math.log(Math.max(Math.min(...finite), 1e-3));
    l.strokeStyle = tc; l.lineWidth = 2; l.beginPath();
    const n = Math.max(losses.length - 1, 1);
    losses.forEach((L, i) => { const x = 8 + (i / n) * (LW - 16), y = isFinite(L) ? LH - 8 - ((Math.log(Math.max(L, 1e-3)) - bot) / (top - bot || 1)) * (LH - 16) : 4; i ? l.lineTo(x, y) : l.moveTo(x, y); }); l.stroke();
    l.fillStyle = ink3; l.font = '11px JetBrains Mono, monospace'; l.fillText('log scale', LW - 70, 14);
    // readout
    const L = losses[losses.length - 1];
    $('.r-s', el).textContent = k; $('.r-w', el).textContent = isFinite(w) ? w.toFixed(3) : '∞'; $('.r-b', el).textContent = isFinite(b) ? b.toFixed(3) : '∞';
    $('.r-l', el).textContent = isFinite(L) ? (L < 1000 ? L.toFixed(4) : L.toExponential(2)) : '∞';
    $('.lrv', el).textContent = lrOf().toFixed(4);
    const msg = $('.r-msg', el), lr = lrOf();
    msg.className = 'r-msg';
    if (!isFinite(L) || L > 1e6) { msg.textContent = 'Diverged: the steps overshoot and grow. Lower η and reset.'; msg.className = 'r-msg bad'; }
    else if (losses.length > 3 && L > losses[losses.length - 2] * 1.0001) { msg.textContent = 'Loss is going up: η is too big.'; msg.className = 'r-msg bad'; }
    else if (Math.abs(w - ew) < 0.01 && Math.abs(b - eb) < 0.01) msg.textContent = 'Converged to the best line.';
    else if (lr < 0.005 && k > 50) msg.textContent = 'Safe but slow: η is small.';
    else msg.textContent = '';
  }

  el.addEventListener('click', (e) => {
    const a = e.target.closest('button')?.dataset.a; if (!a) return;
    if (a === 'step') { stop(); step(); }
    if (a === 'reset') reset();
    if (a === 'exact') { stop(); [w, b] = exact(); path.push([w, b]); losses.push(loss(w, b)); }
    if (a === 'run') {
      if (timer) stop();
      else { $('[data-a=run]', el).textContent = 'Pause'; timer = setInterval(() => { for (let q = 0; q < (calm() ? 20 : 2); q++) if (!step()) break; if (k > 4000) stop(); draw(); }, calm() ? 200 : 30); }
    }
    draw();
  });
  $('.lr', el).addEventListener('input', draw);
  sc.addEventListener('click', (e) => {
    const m = sc._map, r = sc.getBoundingClientRect(), px = (e.clientX - r.left) * (m.Wd / r.width), py = (e.clientY - r.top) * (m.Hd / r.height);
    const x = XR[0] + ((px - 34) / (m.Wd - 44)) * (XR[1] - XR[0]), y = YR[0] + ((m.Hd - 26 - py) / (m.Hd - 36)) * (YR[1] - YR[0]);
    if (x < 0 || x > XR[1]) return;
    pts.push([x, y]); surf = null; reset();
  });
  document.addEventListener('themechange', () => { surf = null; draw(); });
  let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { surf = null; draw(); }, 150); });
  reset();
}
