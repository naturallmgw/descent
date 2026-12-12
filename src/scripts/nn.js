// A neural network playground: a small multilayer perceptron, written from scratch,
// trains with full-batch gradient descent on 2D data while you watch the decision boundary,
// the weights (as edge thickness) and what each hidden neuron has learned (as small maps).
import { $, fit, cssv, rng, gauss, calm } from './util.js';

function data(kind, seed) {
  const r = rng(seed), P = [];
  const n = 220;
  for (let i = 0; i < n; i++) {
    let x, y, c;
    if (kind === 'circle') {
      c = i % 2; const rad = c ? r() * 0.45 : 0.65 + r() * 0.3, a = r() * 6.283; x = rad * Math.cos(a); y = rad * Math.sin(a);
    } else if (kind === 'xor') {
      x = r() * 2 - 1; y = r() * 2 - 1; if (Math.abs(x) < 0.08) x += Math.sign(x || 1) * 0.1; if (Math.abs(y) < 0.08) y += Math.sign(y || 1) * 0.1; c = x * y > 0 ? 1 : 0;
    } else if (kind === 'moons') {
      c = i % 2; const t = r() * Math.PI;
      x = c ? 1 - Math.cos(t) : Math.cos(t); y = c ? 0.5 - Math.sin(t) : Math.sin(t); x = (x - 0.5) * 0.6; y = (y - 0.25) * 0.85;
      x += gauss(r) * 0.06; y += gauss(r) * 0.06;
    } else { // spiral
      c = i % 2; const t = (i / n) * 2 + 0.15, a = t * 3.6 + c * Math.PI; x = t * 0.42 * Math.cos(a) + gauss(r) * 0.03; y = t * 0.42 * Math.sin(a) + gauss(r) * 0.03;
    }
    P.push([x, y, c]);
  }
  return P;
}

// The network: weights W[l] is (fan_in × fan_out), biases B[l] (fan_out). Hidden: tanh. Output: sigmoid.
export { data, makeNet, forward, train };
function makeNet(sizes, seed) {
  const r = rng(seed), W = [], B = [];
  for (let l = 1; l < sizes.length; l++) {
    const s = Math.sqrt(1 / sizes[l - 1]);
    W.push(Array.from({ length: sizes[l - 1] }, () => Array.from({ length: sizes[l] }, () => gauss(r) * s * 1.4)));
    B.push(new Array(sizes[l]).fill(0));
  }
  return { sizes, W, B };
}
function forward(net, x) { // returns activations of every layer for one input
  const A = [x];
  for (let l = 0; l < net.W.length; l++) {
    const a = A[l], W = net.W[l], out = net.B[l].slice(), last = l === net.W.length - 1;
    for (let i = 0; i < a.length; i++) for (let j = 0; j < out.length; j++) out[j] += a[i] * W[i][j];
    A.push(out.map((z) => (last ? 1 / (1 + Math.exp(-z)) : Math.tanh(z))));
  }
  return A;
}
function train(net, P, lr) { // one full-batch gradient-descent step; returns loss and accuracy before the step
  const L = net.W.length, gW = net.W.map((w) => w.map((row) => row.map(() => 0))), gB = net.B.map((b) => b.map(() => 0));
  let loss = 0, right = 0;
  for (const [x, y, c] of P) {
    const A = forward(net, [x, y]), p = A[L][0];
    loss -= c ? Math.log(p + 1e-12) : Math.log(1 - p + 1e-12);
    if ((p > 0.5 ? 1 : 0) === c) right++;
    let d = [p - c]; // dLoss/dz at the output (sigmoid + cross-entropy)
    for (let l = L - 1; l >= 0; l--) {
      const a = A[l];
      for (let i = 0; i < a.length; i++) for (let j = 0; j < d.length; j++) gW[l][i][j] += a[i] * d[j];
      for (let j = 0; j < d.length; j++) gB[l][j] += d[j];
      if (l > 0) d = a.map((ai, i) => { let s = 0; for (let j = 0; j < d.length; j++) s += net.W[l][i][j] * d[j]; return s * (1 - ai * ai); });
    }
  }
  const n = P.length;
  for (let l = 0; l < L; l++) { net.W[l].forEach((row, i) => row.forEach((_, j) => (row[j] -= lr * gW[l][i][j] / n))); net.B[l].forEach((_, j) => (net.B[l][j] -= lr * gB[l][j] / n)); }
  return [loss / n, right / n];
}

function rgb(col) { const c = document.createElement('canvas').getContext('2d'); c.fillStyle = col; const v = c.fillStyle; return v[0] === '#' ? [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16)) : v.match(/[\d.]+/g).slice(0, 3).map(Number); }

export default function init(el) {
  el.innerHTML = `<div class="wg-h"><h4>Watch a network learn</h4><p>Pick a dataset and a network size, then press Train.</p></div>
  <div class="wg-grid">
    <figure><figcaption>The data and what the network predicts</figcaption><canvas class="dm" aria-label="Data points over a map of the network's predictions"></canvas></figure>
    <figure><figcaption>The network: thicker lines are bigger weights</figcaption><canvas class="nw" aria-label="Diagram of the network, with what each hidden neuron responds to"></canvas></figure>
  </div>
  <div class="wg-ctl">
    <button type="button" class="pri" data-a="run">Train</button><button type="button" data-a="step">One step</button><button type="button" data-a="reset">New random weights</button>
    <label>Data <select class="ds"><option value="circle">Circle</option><option value="xor" selected>XOR</option><option value="moons">Two moons</option><option value="spiral">Spiral (hard)</option></select></label>
    <label>Hidden layers <select class="nl"><option>1</option><option>2</option></select></label>
    <label>Neurons per layer <input type="range" class="nh" min="1" max="8" value="4" aria-label="Neurons per hidden layer"><b class="nhv"></b></label>
    <label>Learning rate <input type="range" class="lr" min="0" max="100" value="60" aria-label="Learning rate"><b class="lrv"></b></label>
  </div>
  <div class="readout" aria-live="polite"><span>steps <b class="r-e">0</b></span><span>loss <b class="r-l"></b></span><span>accuracy <b class="r-a"></b></span><span class="r-msg"></span></div>`;
  const dm = $('.dm', el), nw = $('.nw', el);
  let P, net, ep = 0, timer = 0, seed = 3, last = [NaN, NaN], hist = [];
  const lr = () => 0.05 * Math.pow(40, $('.lr', el).value / 100); // 0.05 to 2
  const build = () => {
    P = data($('.ds', el).value, 9);
    const h = +$('.nh', el).value, nl = +$('.nl', el).value;
    net = makeNet([2, ...Array(nl).fill(h), 1], seed++); ep = 0; hist = [];
    last = evalNet();
    draw();
  };
  const evalNet = () => { let loss = 0, right = 0; for (const [x, y, c] of P) { const p = forward(net, [x, y]).at(-1)[0]; loss -= c ? Math.log(p + 1e-12) : Math.log(1 - p + 1e-12); if ((p > 0.5 ? 1 : 0) === c) right++; } return [loss / P.length, right / P.length]; };
  const stop = () => { clearInterval(timer); timer = 0; $('[data-a=run]', el).textContent = 'Train'; };

  function heat(ctx, x0, y0, size, f, res, c0, c1, card) { // paint f(x,y) in [0,1] as a blend of two colours
    const cell = size / res;
    for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
      const x = -1.15 + ((i + 0.5) / res) * 2.3, y = 1.15 - ((j + 0.5) / res) * 2.3, v = f(x, y);
      const t = Math.abs(v - 0.5) * 2 * 0.62, c = v > 0.5 ? c1 : c0;
      ctx.fillStyle = `rgb(${card.map((k, q) => Math.round(k + (c[q] - k) * t)).join(',')})`;
      ctx.fillRect(x0 + i * cell, y0 + j * cell, cell + 0.6, cell + 0.6);
    }
  }
  function draw() {
    const c0 = rgb(cssv('--c-p')), c1 = rgb(cssv('--acc')), card = rgb(cssv('--card2')), ink = cssv('--ink'), ink3 = cssv('--ink3'), line = cssv('--line2');
    const [d, S] = fit(dm, dm.clientWidth);
    heat(d, 0, 0, S, (x, y) => forward(net, [x, y]).at(-1)[0], 56, c0, c1, card);
    const X = (x) => ((x + 1.15) / 2.3) * S, Y = (y) => ((1.15 - y) / 2.3) * S;
    for (const [x, y, c] of P) { d.beginPath(); d.arc(X(x), Y(y), 4.2, 0, 7); d.fillStyle = `rgb(${(c ? c1 : c0).join(',')})`; d.fill(); d.strokeStyle = 'rgba(255,255,255,.9)'; d.lineWidth = 1.4; d.stroke(); }
    // the network diagram
    const [n, NW, NH] = fit(nw, nw.clientWidth);
    n.clearRect(0, 0, NW, NH);
    const sz = net.sizes, cols = sz.length, box = Math.min(46, NH / 10);
    const pos = sz.map((k, l) => Array.from({ length: k }, (_, i) => [24 + box / 2 + (l / (cols - 1)) * (NW - 48 - box), NH / 2 + (i - (k - 1) / 2) * Math.min(box * 1.35, (NH - box - 20) / Math.max(k - 1, 1))]));
    for (let l = 0; l < net.W.length; l++) net.W[l].forEach((row, i) => row.forEach((wv, j) => {
      const [x1, y1] = pos[l][i], [x2, y2] = pos[l + 1][j];
      n.strokeStyle = `rgba(${(wv > 0 ? c1 : c0).join(',')},${Math.min(0.95, 0.25 + Math.abs(wv) * 0.35)})`;
      n.lineWidth = Math.min(7, 0.6 + Math.abs(wv) * 1.8);
      n.beginPath(); n.moveTo(x1 + box / 2, y1); n.bezierCurveTo((x1 + x2) / 2, y1, (x1 + x2) / 2, y2, x2 - box / 2, y2); n.stroke();
    }));
    sz.forEach((k, l) => pos[l].forEach(([x, y], i) => {
      const f = l === 0 ? (a, b) => (i === 0 ? (a + 1.15) / 2.3 : (b + 1.15) / 2.3) : (a, b) => { const v = forward(net, [a, b])[l][i]; return l === sz.length - 1 ? v : (v + 1) / 2; };
      heat(n, x - box / 2, y - box / 2, box, f, 14, c0, c1, card);
      n.strokeStyle = l === sz.length - 1 ? ink : line; n.lineWidth = l === sz.length - 1 ? 2 : 1.2; n.strokeRect(x - box / 2, y - box / 2, box, box);
    }));
    n.fillStyle = ink3; n.font = '600 11px JetBrains Mono, monospace'; n.textAlign = 'center';
    sz.forEach((k, l) => n.fillText(l === 0 ? 'x₁, x₂' : l === sz.length - 1 ? 'output' : `hidden ${l}`, pos[l][0][0], 14));
    n.textAlign = 'start';
    // readout
    $('.r-e', el).textContent = ep; $('.r-l', el).textContent = last[0].toFixed(4); $('.r-a', el).textContent = Math.round(last[1] * 100) + '%';
    $('.nhv', el).textContent = $('.nh', el).value; $('.lrv', el).textContent = lr().toFixed(2);
    const msg = $('.r-msg', el); msg.className = 'r-msg';
    const h = +$('.nh', el).value, ds = $('.ds', el).value;
    if (last[1] >= 0.99) msg.textContent = 'Every point classified correctly.';
    else if (ep > 1500 && h * +$('.nl', el).value <= 2 && ds !== 'moons') { msg.textContent = 'Stuck? With so few neurons the network may not be able to bend the boundary enough. Add neurons.'; }
    else if (hist.length > 50 && hist.at(-1) > hist.at(-50) * 1.05) { msg.textContent = 'The loss is jumping around: try a lower learning rate.'; msg.className = 'r-msg bad'; }
    else msg.textContent = '';
  }
  el.addEventListener('click', (e) => {
    const a = e.target.closest('button')?.dataset.a; if (!a) return;
    if (a === 'step') { stop(); last = train(net, P, lr()); ep++; hist.push(last[0]); last = evalNet(); draw(); }
    if (a === 'reset') { stop(); build(); }
    if (a === 'run') {
      if (timer) stop();
      else { $('[data-a=run]', el).textContent = 'Pause'; timer = setInterval(() => { for (let q = 0; q < (calm() ? 40 : 8); q++) { last = train(net, P, lr()); ep++; hist.push(last[0]); } last = evalNet(); if (ep >= 6000) stop(); draw(); }, calm() ? 300 : 40); }
    }
  });
  ['.ds', '.nl', '.nh'].forEach((s) => $(s, el).addEventListener('input', () => { stop(); build(); }));
  $('.lr', el).addEventListener('input', () => { $('.lrv', el).textContent = lr().toFixed(2); });
  document.addEventListener('themechange', draw);
  let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(draw, 150); });
  build();
}
