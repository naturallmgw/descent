// A 2×2 matrix bending the plane. Sliders set the four numbers; the canvas shows where the grid,
// the two basis arrows and the unit circle land. With data-eig="1" it also draws the eigenvectors:
// the directions the matrix only stretches, never turns.
import { $, $$, fit, cssv } from './util.js';

const PRE = {
  identity: [1, 0, 0, 1], scale: [2, 0, 0, 0.5], rotate: [0.71, -0.71, 0.71, 0.71], shear: [1, 1, 0, 1],
  flip: [-1, 0, 0, 1], project: [1, 0, 0, 0], symmetric: [2, 1, 1, 2], rotate90: [0, -1, 1, 0],
};

export default function init(el) {
  const eig = el.dataset.eig === '1';
  el.innerHTML = `<div class="wg-h"><h4>${eig ? 'Eigenvectors: the directions that only stretch' : 'A matrix is a way to bend space'}</h4><p>Drag the four numbers or pick a preset. The orange and blue arrows are where the two basis vectors land: they are the matrix's columns.</p></div>
  <div class="mat-wrap"><canvas class="mc" aria-label="The plane after the matrix moves it: the grid, the basis arrows and the unit circle"></canvas>
  <div class="mat-side">
    <div class="mat-m" aria-label="The matrix"><span class="br">[</span><div class="mat-g">
      ${['a', 'b', 'c', 'd'].map((k, i) => `<label class="${i % 2 ? 'c2' : 'c1'}"><b class="v-${k}"></b><input type="range" min="-2" max="2" step="0.05" data-k="${i}" aria-label="Entry ${['top left', 'top right', 'bottom left', 'bottom right'][i]}"></label>`).join('')}
    </div><span class="br">]</span></div>
    <div class="wg-ctl"><label>Preset <select class="pre">${Object.keys(PRE).map((k) => `<option>${k}</option>`).join('')}</select></label></div>
    <dl class="mat-ro" aria-live="polite"><div><dt>determinant</dt><dd class="r-det"></dd></div><div><dt>area of the unit square becomes</dt><dd class="r-area"></dd></div>${eig ? '<div><dt>eigenvalues</dt><dd class="r-eig"></dd></div>' : ''}</dl>
    <p class="mat-note"></p>
  </div></div>`;
  let M = [...PRE[eig ? 'symmetric' : 'shear']];
  if (eig) $('.pre', el).value = 'symmetric'; else $('.pre', el).value = 'shear';
  const cv = $('.mc', el), ins = $$('input', el);
  const set = () => ins.forEach((r, i) => { r.value = M[i]; });
  ins.forEach((r) => r.addEventListener('input', () => { M[+r.dataset.k] = +r.value; draw(); }));
  $('.pre', el).addEventListener('change', (e) => { M = [...PRE[e.target.value]]; set(); draw(); });

  function eigen() { // eigenvalues of [[a,b],[c,d]] and, if real, their eigenvectors
    const [a, b, c, d] = M, tr = a + d, det = a * d - b * c, disc = tr * tr / 4 - det;
    if (disc < -1e-9) return { complex: true, re: tr / 2, im: Math.sqrt(-disc) };
    const s = Math.sqrt(Math.max(disc, 0)), ls = [tr / 2 + s, tr / 2 - s];
    const vecs = ls.map((l) => { let v = Math.abs(b) > 1e-9 ? [b, l - a] : Math.abs(c) > 1e-9 ? [l - d, c] : (Math.abs(l - a) < 1e-9 ? [1, 0] : [0, 1]); const n = Math.hypot(...v); return [v[0] / n, v[1] / n]; });
    return { complex: false, ls, vecs };
  }

  function draw() {
    const [a, b, c, d] = M;
    ['a', 'b', 'c', 'd'].forEach((k, i) => { $(`.v-${k}`, el).textContent = (+M[i]).toFixed(2); });
    const ink = cssv('--ink'), ink3 = cssv('--ink3'), line = cssv('--line'), card = cssv('--card2'), o = '#f97316', bl = '#3b82f6', tc = cssv('--tc', el);
    const [ctx, W, H] = fit(cv, Math.min(cv.clientWidth, 420));
    const S = Math.min(W, H) / 7.2, cx = W / 2, cy = H / 2;
    const P = (x, y) => [cx + (a * x + b * y) * S, cy - (c * x + d * y) * S];
    const Praw = (x, y) => [cx + x * S, cy - y * S];
    ctx.fillStyle = card; ctx.fillRect(0, 0, W, H);
    // the untouched grid, faint
    ctx.strokeStyle = line; ctx.lineWidth = 1;
    for (let k = -4; k <= 4; k++) { ctx.beginPath(); ctx.moveTo(...Praw(k, -4)); ctx.lineTo(...Praw(k, 4)); ctx.moveTo(...Praw(-4, k)); ctx.lineTo(...Praw(4, k)); ctx.stroke(); }
    // the moved grid
    ctx.strokeStyle = ink3; ctx.globalAlpha = 0.55;
    for (let k = -4; k <= 4; k++) { ctx.beginPath(); ctx.moveTo(...P(k, -4)); ctx.lineTo(...P(k, 4)); ctx.moveTo(...P(-4, k)); ctx.lineTo(...P(4, k)); ctx.stroke(); }
    ctx.globalAlpha = 1;
    // unit square, filled
    ctx.fillStyle = tc; ctx.globalAlpha = 0.18; ctx.beginPath(); ctx.moveTo(...P(0, 0)); ctx.lineTo(...P(1, 0)); ctx.lineTo(...P(1, 1)); ctx.lineTo(...P(0, 1)); ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
    // unit circle and where it goes
    ctx.setLineDash([4, 4]); ctx.strokeStyle = ink3; ctx.beginPath(); for (let t = 0; t <= 64; t++) { const q = Praw(Math.cos(t / 32 * Math.PI), Math.sin(t / 32 * Math.PI)); t ? ctx.lineTo(...q) : ctx.moveTo(...q); } ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = tc; ctx.lineWidth = 2.2; ctx.beginPath(); for (let t = 0; t <= 64; t++) { const q = P(Math.cos(t / 32 * Math.PI), Math.sin(t / 32 * Math.PI)); t ? ctx.lineTo(...q) : ctx.moveTo(...q); } ctx.stroke();
    // eigenvector lines
    const E = eigen();
    if (eig && !E.complex) E.vecs.forEach((v, i) => {
      ctx.strokeStyle = ink; ctx.globalAlpha = 0.5; ctx.lineWidth = 1.5; ctx.setLineDash([2, 5]);
      ctx.beginPath(); ctx.moveTo(...Praw(-5 * v[0], -5 * v[1])); ctx.lineTo(...Praw(5 * v[0], 5 * v[1])); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      arrow(ctx, Praw(0, 0), Praw(v[0], v[1]), ink3, 2); arrow(ctx, Praw(0, 0), Praw(E.ls[i] * v[0], E.ls[i] * v[1]), ink, 3.2);
      const lp = Praw(E.ls[i] * v[0] * 1.08 + 0.15, E.ls[i] * v[1] * 1.08 + 0.15); ctx.fillStyle = ink; ctx.font = '600 12px JetBrains Mono, monospace'; ctx.fillText(`λ${i + 1}=${E.ls[i].toFixed(2)}`, lp[0], lp[1]);
    });
    arrow(ctx, Praw(0, 0), P(1, 0), o, 3.5); arrow(ctx, Praw(0, 0), P(0, 1), bl, 3.5);
    const det = a * d - b * c;
    $('.r-det', el).textContent = det.toFixed(2);
    $('.r-area', el).textContent = Math.abs(det).toFixed(2) + (det < 0 ? ', flipped over' : '');
    if (eig) $('.r-eig', el).textContent = E.complex ? `${E.re.toFixed(2)} ± ${E.im.toFixed(2)}i (complex)` : `${E.ls[0].toFixed(2)} and ${E.ls[1].toFixed(2)}`;
    let note = Math.abs(det) < 1e-6 ? 'The determinant is 0: the plane is squashed onto a line (or a point), so this matrix has no inverse.' : det < 0 ? 'A negative determinant means the plane is flipped over, like a mirror.' : 'The dashed circle is where you started; the coloured curve is where the matrix sends it.';
    if (eig) note = E.complex ? 'Complex eigenvalues: every direction gets turned, so no real arrow stays on its own line. Rotations do this.' : 'The black arrows lie on their dashed lines: the matrix only stretches them, by the eigenvalue. Every other arrow gets turned.';
    $('.mat-note', el).textContent = note;
  }
  function arrow(ctx, p, q, col, w) {
    const ang = Math.atan2(q[1] - p[1], q[0] - p[0]), L = Math.hypot(q[0] - p[0], q[1] - p[1]); if (L < 2) return;
    const h = Math.min(11, L * 0.4);
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(...p); ctx.lineTo(q[0] - h * 0.8 * Math.cos(ang), q[1] - h * 0.8 * Math.sin(ang)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(...q); ctx.lineTo(q[0] - h * Math.cos(ang - 0.4), q[1] - h * Math.sin(ang - 0.4)); ctx.lineTo(q[0] - h * Math.cos(ang + 0.4), q[1] - h * Math.sin(ang + 0.4)); ctx.closePath(); ctx.fill();
  }
  set(); draw();
  addEventListener('resize', draw); document.addEventListener('themechange', draw);
}
