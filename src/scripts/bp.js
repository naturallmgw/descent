// Backpropagation, one number at a time: a 2-2-1 network with sigmoid neurons,
// one training example, every forward value and every gradient shown on the graph.
import katex from 'katex';
import { $ } from './util.js';

const sig = (z) => 1 / (1 + Math.exp(-z));
const f4 = (v) => (Math.abs(v) < 1e-9 ? '0' : v.toFixed(4));
function compute(W, b, v, c, x, y) {
  const z = [W[0][0] * x[0] + W[0][1] * x[1] + b[0], W[1][0] * x[0] + W[1][1] * x[1] + b[1]];
  const h = z.map(sig), zo = v[0] * h[0] + v[1] * h[1] + c, p = sig(zo), L = -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
  const dzo = p - y, dv = [dzo * h[0], dzo * h[1]], dc = dzo, dh = [dzo * v[0], dzo * v[1]];
  const dz = [dh[0] * h[0] * (1 - h[0]), dh[1] * h[1] * (1 - h[1])];
  const dW = [[dz[0] * x[0], dz[0] * x[1]], [dz[1] * x[0], dz[1] * x[1]]];
  return { z, h, zo, p, L, dzo, dv, dc, dh, dz, dW, db: dz };
}

export default function init(el) {
  const x = [1.0, 0.5], y = 1, eta = 0.5;
  const W = [[0.4, -0.3], [0.2, 0.6]], b = [0.1, -0.1], v = [0.7, -0.5], c = 0.05;
  const r = compute(W, b, v, c, x, y);
  const W2 = W.map((row, j) => row.map((w, k) => w - eta * r.dW[j][k])), b2 = b.map((bb, j) => bb - eta * r.db[j]), v2 = v.map((vv, j) => vv - eta * r.dv[j]), c2 = c - eta * r.dc;
  const r2 = compute(W2, b2, v2, c2, x, y);
  const S = [
    { on: [], tex: String.raw`x = (${x[0].toFixed(1)},\ ${x[1].toFixed(1)}),\quad y = ${y}`, note: 'One training example: input <b>x = (1.0, 0.5)</b> and the right answer <b>y = 1</b>. The weights on the arrows are where training starts. Two hidden neurons and one output neuron, all using the sigmoid σ(z) = 1 / (1 + e<sup>−z</sup>).' },
    { on: ['h'], fwd: ['z'], tex: String.raw`z_1 = ${W[0][0]}\cdot${x[0].toFixed(1)} + (${W[0][1]})\cdot${x[1].toFixed(1)} + ${b[0]} = ${f4(r.z[0])}\\ z_2 = ${W[1][0]}\cdot${x[0].toFixed(1)} + ${W[1][1]}\cdot${x[1].toFixed(1)} + (${b[1]}) = ${f4(r.z[1])}`, note: '<b>Forward pass, step 1.</b> Each hidden neuron takes a weighted sum of the inputs plus its bias. This number z is called the pre-activation.' },
    { on: ['h'], fwd: ['z', 'h'], tex: String.raw`h_1 = \sigma(${f4(r.z[0])}) = ${f4(r.h[0])},\qquad h_2 = \sigma(${f4(r.z[1])}) = ${f4(r.h[1])}`, note: 'Then each neuron squashes z through the sigmoid. Without this non-linear step, stacking layers would add nothing: a line of lines is still a line.' },
    { on: ['o'], fwd: ['z', 'h', 'o'], tex: String.raw`z_o = ${v[0]}\cdot${f4(r.h[0])} + (${v[1]})\cdot${f4(r.h[1])} + ${c} = ${f4(r.zo)},\qquad \hat y = \sigma(z_o) = ${f4(r.p)}`, note: 'The output neuron does the same with the hidden values. The network says <b>ŷ = ' + f4(r.p) + '</b>: it is only 54% sure the answer is 1.' },
    { on: ['L'], fwd: ['z', 'h', 'o', 'L'], tex: String.raw`L = -\big[y\log\hat y + (1-y)\log(1-\hat y)\big] = -\log ${f4(r.p)} = ${f4(r.L)}`, note: 'The <b>binary cross-entropy loss</b> measures how wrong that is. It would be 0 if ŷ were exactly 1. The forward pass is done. Now we ask: how should each weight change to make L smaller?' },
    { on: ['L', 'o'], fwd: ['z', 'h', 'o', 'L'], bwd: ['dzo'], tex: String.raw`\delta_o = \frac{\partial L}{\partial z_o} = \frac{\partial L}{\partial \hat y}\cdot\frac{\partial \hat y}{\partial z_o} = \hat y - y = ${f4(r.dzo)}`, note: '<b>Backward pass.</b> Start at the end. For a sigmoid output with cross-entropy, the chain rule collapses to something lovely: ŷ − y. Negative means "z<sub>o</sub> should go up".' },
    { on: ['o', 'vh'], fwd: ['z', 'h', 'o', 'L'], bwd: ['dzo', 'dv'], tex: String.raw`\frac{\partial L}{\partial v_1} = \delta_o h_1 = ${f4(r.dv[0])},\quad \frac{\partial L}{\partial v_2} = \delta_o h_2 = ${f4(r.dv[1])},\quad \frac{\partial L}{\partial c} = \delta_o = ${f4(r.dc)}`, note: 'A weight\'s gradient is <b>the error at its output end times the signal at its input end</b>. v<sub>1</sub> carried h<sub>1</sub> into the output, so its blame is δ<sub>o</sub>·h<sub>1</sub>.' },
    { on: ['h', 'vh'], fwd: ['z', 'h', 'o', 'L'], bwd: ['dzo', 'dv', 'dh'], tex: String.raw`\frac{\partial L}{\partial h_1} = \delta_o v_1 = ${f4(r.dh[0])},\qquad \frac{\partial L}{\partial h_2} = \delta_o v_2 = ${f4(r.dh[1])}`, note: 'Now send the error back along the same arrows. Each hidden neuron gets blame in proportion to the weight it was multiplied by. h<sub>2</sub> pushed the output down (v<sub>2</sub> < 0), so its gradient has the opposite sign.' },
    { on: ['h'], fwd: ['z', 'h', 'o', 'L'], bwd: ['dzo', 'dv', 'dh', 'dz'], tex: String.raw`\delta_j = \frac{\partial L}{\partial h_j}\,\sigma'(z_j) = \frac{\partial L}{\partial h_j}\,h_j(1-h_j) \;\Rightarrow\; \delta_1 = ${f4(r.dz[0])},\ \delta_2 = ${f4(r.dz[1])}`, note: 'Pass back through each sigmoid by multiplying by its slope, σ′(z) = h(1 − h). This slope is never above 0.25, which is why deep stacks of sigmoids learn slowly: the vanishing gradient problem.' },
    { on: ['xh'], fwd: ['z', 'h', 'o', 'L'], bwd: ['dzo', 'dv', 'dh', 'dz', 'dw'], tex: String.raw`\frac{\partial L}{\partial w_{jk}} = \delta_j x_k:\quad \begin{bmatrix} ${f4(r.dW[0][0])} & ${f4(r.dW[0][1])} \\ ${f4(r.dW[1][0])} & ${f4(r.dW[1][1])} \end{bmatrix},\qquad \frac{\partial L}{\partial b_j} = \delta_j`, note: 'Same rule as before: error at the output end times the signal at the input end. Every weight in the network now has a gradient, and we only went backwards once. That single sweep is <b>backpropagation</b>.' },
    { on: ['all'], fwd: ['z', 'h', 'o', 'L'], bwd: [], upd: true, tex: String.raw`\theta \leftarrow \theta - \eta\,\frac{\partial L}{\partial \theta},\quad \eta = ${eta}\qquad\Rightarrow\qquad \hat y: ${f4(r.p)} \to ${f4(r2.p)},\quad L: ${f4(r.L)} \to ${f4(r2.L)}`, note: '<b>Update.</b> Move every weight a little against its gradient. Run the forward pass again with the new weights and the prediction is closer to 1 and the loss is lower. Training is this loop, repeated thousands of times over many examples.' },
  ];

  const N = { x1: [70, 90], x2: [70, 230], h1: [270, 90], h2: [270, 230], o: [470, 160], L: [600, 160] };
  function graph(s) {
    const st = S[s], showB = st.bwd || [], fw = st.fwd || [], upd = st.upd;
    const Wc = upd ? W2 : W, vc = upd ? v2 : v;
    const hot = (k) => st.on.includes(k) || st.on.includes('all');
    let g = `<svg viewBox="0 0 660 320" role="img" aria-label="A network with two inputs, two hidden neurons and one output, with values for this step">`;
    const edge = (a, bb, wv, cls, lx, ly) => { const [x1, y1] = N[a], [x2, y2] = N[bb]; return `<line x1="${x1 + 26}" y1="${y1}" x2="${x2 - 26}" y2="${y2}" class="bp-e ${cls}"/><text x="${lx}" y="${ly}" text-anchor="middle" class="bp-w ${cls}">${wv}</text>`; };
    const eh = hot('xh') ? 'hot' : '', ev = hot('vh') ? 'hot' : '';
    const r4 = (q) => (+q.toFixed(3)).toString();
    g += edge('x1', 'h1', 'w₁₁=' + r4(Wc[0][0]), eh, 170, 82) + edge('x2', 'h1', 'w₁₂=' + r4(Wc[0][1]), eh, 140, 191) + edge('x1', 'h2', 'w₂₁=' + r4(Wc[1][0]), eh, 140, 133) + edge('x2', 'h2', 'w₂₂=' + r4(Wc[1][1]), eh, 170, 246);
    g += edge('h1', 'o', 'v₁=' + r4(vc[0]), ev, 372, 110) + edge('h2', 'o', 'v₂=' + r4(vc[1]), ev, 372, 216);
    g += `<line x1="496" y1="160" x2="574" y2="160" class="bp-e"/>`;
    const node = (k, label, val, grad, isHot) => {
      const [cx, cy] = N[k];
      return `<g class="bp-n ${isHot ? 'hot' : ''}"><circle cx="${cx}" cy="${cy}" r="26"/><text x="${cx}" y="${cy + 5}" text-anchor="middle" class="bp-l">${label}</text>${val ? `<text x="${cx}" y="${cy - 34}" text-anchor="middle" class="bp-f">${val}</text>` : ''}${grad ? `<text x="${cx}" y="${cy + 46}" text-anchor="middle" class="bp-g">${grad}</text>` : ''}</g>`;
    };
    g += node('x1', 'x₁', 'x₁ = 1.0', '', false) + node('x2', 'x₂', 'x₂ = 0.5', '', false);
    ['h1', 'h2'].forEach((k, j) => {
      const val = fw.includes('h') ? `h=${f4(r.h[j])}` : fw.includes('z') ? `z=${f4(r.z[j])}` : '';
      const grad = showB.includes('dz') ? `δ=${f4(r.dz[j])}` : showB.includes('dh') ? `∂L/∂h=${f4(r.dh[j])}` : '';
      g += node(k, `h${j ? '₂' : '₁'}`, val, grad, hot('h'));
    });
    g += node('o', 'ŷ', fw.includes('o') ? `ŷ=${f4(upd ? r2.p : r.p)}` : '', showB.includes('dzo') ? `δₒ=${f4(r.dzo)}` : '', hot('o'));
    g += node('L', 'L', fw.includes('L') ? `L=${f4(upd ? r2.L : r.L)}` : '', '', hot('L'));
    return g + '</svg>';
  }

  el.classList.add('stepper');
  el.innerHTML = `<div class="wg-h"><h4>Backpropagation, step by step</h4><p>Forward values in colour above each neuron, gradients below.</p></div>
    <div class="bp-g-wrap"></div>
    <div class="math-step" aria-live="polite"></div>
    <div class="step-note" aria-live="polite"></div>
    <div class="wg-ctl"><button type="button" data-a="back">← Back</button><button type="button" class="pri" data-a="next">Next →</button><button type="button" data-a="reset">Start again</button><span class="readout"><span>Step <b class="sn">0</b> of ${S.length - 1}</span></span></div>`;
  let i = 0;
  const show = () => {
    $('.bp-g-wrap', el).innerHTML = graph(i);
    $('.math-step', el).innerHTML = katex.renderToString(S[i].tex, { displayMode: true, throwOnError: false });
    $('.step-note', el).innerHTML = S[i].note;
    $('.sn', el).textContent = i;
    $('[data-a=back]', el).disabled = i === 0; $('[data-a=next]', el).disabled = i === S.length - 1;
  };
  el.addEventListener('click', (e) => {
    const a = e.target.closest('button')?.dataset.a; if (!a) return;
    if (a === 'next' && i < S.length - 1) i++;
    if (a === 'back' && i > 0) i--;
    if (a === 'reset') i = 0;
    show();
  });
  show();
}
