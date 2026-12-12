// Step-through picture of Python's memory: names on the left, objects on the right,
// arrows for "this name refers to that object". Used by the names-and-objects lesson.
import { $, esc, calm } from './util.js';

const CODE = ['scores = [70, 85]', 'backup = scores', 'backup.append(99)', 'backup = scores.copy()', 'backup.append(50)', 'n = 5', 'm = n', 'm += 1'];
const NAMES = { scores: 40, backup: 104, n: 196, m: 252 };
const OBJ = {
  L1: { x: 270, y: 40, kind: 'list', id: 4352 },
  L2: { x: 270, y: 112, kind: 'list', id: 4416 },
  I5: { x: 270, y: 210, kind: 'int', id: 2208 },
  I6: { x: 420, y: 210, kind: 'int', id: 2240 },
};
const S = [
  { names: {}, objs: {}, note: 'Nothing has run yet. Press <b>Next</b> to run line 1. Watch the right-hand side: that is where the actual data lives.' },
  { names: { scores: 'L1' }, objs: { L1: [70, 85] }, hot: ['L1'], fresh: ['scores'], note: 'Python first builds a <b>list object</b> holding 70 and 85, then makes the name <code>scores</code> refer to it. The name is a label on an arrow. It does not contain the list.' },
  { names: { scores: 'L1', backup: 'L1' }, objs: { L1: [70, 85] }, fresh: ['backup'], note: '<code>backup = scores</code> copies nothing. It makes a second arrow to the <b>same object</b>. Now one list has two names. This is called <b>aliasing</b>.' },
  { names: { scores: 'L1', backup: 'L1' }, objs: { L1: [70, 85, 99] }, hot: ['L1'], note: '<code>append</code> changes the object itself. Lists are <b>mutable</b>. Both names point at that one object, so <code>scores</code> now shows 99 too, even though we never wrote <code>scores</code> on this line.' },
  { names: { scores: 'L1', backup: 'L2' }, objs: { L1: [70, 85, 99], L2: [70, 85, 99] }, hot: ['L2'], fresh: ['backup'], note: '<code>scores.copy()</code> builds a <b>new list object</b> with the same items, and the name <code>backup</code> is moved to it. Same contents, different identity: <code>backup == scores</code> is True, <code>backup is scores</code> is False.' },
  { names: { scores: 'L1', backup: 'L2' }, objs: { L1: [70, 85, 99], L2: [70, 85, 99, 50] }, hot: ['L2'], note: 'Now changing <code>backup</code> leaves <code>scores</code> alone, because they are different objects. This is how you avoid the aliasing bug.' },
  { names: { scores: 'L1', backup: 'L2', n: 'I5' }, objs: { L1: [70, 85, 99], L2: [70, 85, 99, 50], I5: 5 }, hot: ['I5'], fresh: ['n'], note: 'Numbers are objects too. <code>n = 5</code> makes the name <code>n</code> refer to an <b>int object</b> holding 5.' },
  { names: { scores: 'L1', backup: 'L2', n: 'I5', m: 'I5' }, objs: { L1: [70, 85, 99], L2: [70, 85, 99, 50], I5: 5 }, fresh: ['m'], note: 'Just like the list, <code>m = n</code> gives the same object a second name. So far, nothing new.' },
  { names: { scores: 'L1', backup: 'L2', n: 'I5', m: 'I6' }, objs: { L1: [70, 85, 99], L2: [70, 85, 99, 50], I5: 5, I6: 6 }, hot: ['I6'], fresh: ['m'], note: 'Here is the difference. Ints are <b>immutable</b>: Python cannot change the 5. So <code>m += 1</code> builds a <b>new</b> int object, 6, and moves <code>m</code> to it. <code>n</code> still says 5. With immutable objects, aliasing can never surprise you.' },
];

function svg(st) {
  let s = `<svg viewBox="0 0 600 300" role="img" aria-label="Names on the left with arrows to objects on the right"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" class="dg-head"/></marker><marker id="ahn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" class="dg-head new"/></marker></defs>`;
  s += `<text x="20" y="20" class="dg-sub">NAMES</text><text x="270" y="20" class="dg-sub">OBJECTS (the data in memory)</text><line x1="225" y1="10" x2="225" y2="290" class="svgstroke" stroke-dasharray="3 5"/>`;
  const ends = {};
  for (const [k, v] of Object.entries(st.objs)) {
    const o = OBJ[k], hot = (st.hot || []).includes(k) ? ' hot' : '';
    if (o.kind === 'list') {
      const w = 46 + v.length * 46;
      s += `<g><rect x="${o.x}" y="${o.y}" width="${w}" height="48" rx="9" class="dg-obj${hot}"/><text x="${o.x + 8}" y="${o.y + 29}" class="dg-sub">list</text>`;
      v.forEach((x, i) => { s += `<rect x="${o.x + 40 + i * 46}" y="${o.y + 8}" width="40" height="32" rx="5" class="dg-cell"/><text x="${o.x + 51 + i * 46}" y="${o.y + 29}" class="dg-text">${x}</text>`; });
      s += `<text x="${o.x + w + 8}" y="${o.y + 29}" class="dg-sub">id ${o.id}</text></g>`;
      ends[k] = [o.x, o.y + 24];
    } else {
      s += `<g><rect x="${o.x}" y="${o.y}" width="84" height="48" rx="24" class="dg-obj${hot}"/><text x="${o.x + 12}" y="${o.y + 29}" class="dg-sub">int</text><text x="${o.x + 44}" y="${o.y + 30}" class="dg-text">${v}</text><text x="${o.x + 2}" y="${o.y + 66}" class="dg-sub">id ${o.id}</text></g>`;
      ends[k] = [o.x, o.y + 24];
    }
  }
  for (const [n, k] of Object.entries(st.names)) {
    const y = NAMES[n], fr = (st.fresh || []).includes(n);
    s += `<rect x="20" y="${y}" width="118" height="40" rx="8" class="dg-name"/><text x="34" y="${y + 25}" class="dg-text">${n}</text>`;
    const [ex, ey] = ends[k]; const sx = 138, sy = y + 20; const mx = (sx + ex) / 2;
    s += `<path d="M${sx} ${sy} C ${mx} ${sy}, ${mx} ${ey}, ${ex - 3} ${ey}" class="dg-arrow${fr ? ' new' : ''}" marker-end="url(#${fr ? 'ahn' : 'ah'})"/>`;
  }
  return s + '</svg>';
}

export default function init(el) {
  el.classList.add('stepper');
  el.innerHTML = `<div class="wg-h"><h4>What Python does in memory</h4><p>Step through the code one line at a time.</p></div>
  <div class="wg-grid"><figure><figcaption>The code</figcaption><pre class="code-l">${CODE.map((c) => `<span>${esc(c)}</span>`).join('')}</pre></figure>
  <figure><figcaption>Memory after the highlighted line</figcaption><div class="dg"></div></figure></div>
  <div class="step-note" aria-live="polite"></div>
  <div class="wg-ctl"><button type="button" data-a="back">← Back</button><button type="button" class="pri" data-a="next">Next line →</button><button type="button" data-a="play">Play all</button><button type="button" data-a="reset">Start again</button><span class="readout"><span>Step <b class="sn">0</b> of ${CODE.length}</span></span></div>`;
  let i = 0, timer = 0;
  const show = () => {
    $('.dg', el).innerHTML = svg(S[i]);
    [...el.querySelectorAll('.code-l span')].forEach((s, k) => { s.className = k === i - 1 ? 'cur' : k < i - 1 ? 'past' : ''; });
    $('.step-note', el).innerHTML = (i ? `<b class="n">Line ${i}</b>` : '') + S[i].note;
    $('.sn', el).textContent = i;
    $('[data-a=back]', el).disabled = i === 0; $('[data-a=next]', el).disabled = i === CODE.length;
  };
  const stop = () => { clearInterval(timer); timer = 0; $('[data-a=play]', el).textContent = 'Play all'; };
  el.addEventListener('click', (e) => {
    const a = e.target.closest('button')?.dataset.a; if (!a) return;
    if (a === 'next' && i < CODE.length) i++;
    if (a === 'back' && i > 0) i--;
    if (a === 'reset') { i = 0; stop(); }
    if (a === 'play') {
      if (timer) stop();
      else { if (i === CODE.length) i = 0; $('[data-a=play]', el).textContent = 'Pause'; timer = setInterval(() => { if (i >= CODE.length) return stop(); i++; show(); }, calm() ? 3500 : 2600); }
    } else if (a !== 'reset') stop();
    show();
  });
  show();
}
