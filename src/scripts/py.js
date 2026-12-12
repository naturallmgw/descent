// Runnable Python cells. Each .run block holds a highlighted code fence; we swap it for an
// editor (a textarea over a highlighted copy), and run the code with Pyodide, which is
// CPython compiled to WebAssembly. Pyodide and packages such as NumPy and scikit-learn
// download from the jsDelivr CDN the first time a cell runs, then stay cached.
import { $, $$, esc } from './util.js';

const CDN = 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/';
const KW = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case'.split(' '));
const BI = new Set('print len range list dict set tuple int float str bool type id isinstance sum min max abs round sorted reversed enumerate zip map filter open input any all repr super object iter next hash format vars dir help slice frozenset bytes'.split(' '));

// A small Python highlighter that matches the Tokyo Night colours of the static code.
export function highlight(src) {
  const re = /(#[^\n]*)|([rRbBfF]{0,2}"""[\s\S]*?(?:"""|$)|[rRbBfF]{0,2}'''[\s\S]*?(?:'''|$)|[rRbBfF]{0,2}"(?:\\.|[^"\\\n])*"?|[rRbBfF]{0,2}'(?:\\.|[^'\\\n])*'?)|(@[\w.]+)|(\b\d[\d_]*\.?\d*(?:e[+-]?\d+)?j?\b|\.\d+\b)|([A-Za-z_]\w*)|([-+*/%=<>!&|^~@]+|[()[\]{}:,.])/g;
  let out = '', last = 0, m;
  while ((m = re.exec(src))) {
    out += esc(src.slice(last, m.index)); last = re.lastIndex;
    const t = m[0];
    if (m[1]) out += `<span class="tk-c">${esc(t)}</span>`;
    else if (m[2]) out += `<span class="tk-s">${esc(t)}</span>`;
    else if (m[3]) out += `<span class="tk-d">${esc(t)}</span>`;
    else if (m[4]) out += `<span class="tk-n">${esc(t)}</span>`;
    else if (m[5]) {
      const after = src.slice(last).match(/^\s*\(/);
      if (KW.has(t)) out += `<span class="tk-k">${t}</span>`;
      else if (t === 'self' || t === 'cls') out += `<span class="tk-self">${t}</span>`;
      else if (BI.has(t)) out += `<span class="tk-b">${t}</span>`;
      else if (after) out += `<span class="tk-f">${t}</span>`;
      else out += t;
    } else out += `<span class="tk-o">${esc(t)}</span>`;
  }
  return out + esc(src.slice(last)) + '\n';
}

let pyP = null;
function loadPy() {
  if (!pyP) pyP = new Promise((res, rej) => {
    const s = document.createElement('script'); s.src = CDN + 'pyodide.js';
    s.onload = async () => {
      try {
        const py = await window.loadPyodide({ indexURL: CDN });
        await py.runPythonAsync(`import os, warnings\nos.environ['MPLBACKEND'] = 'AGG'\nwarnings.filterwarnings('ignore', message='.*non-interactive.*')\nwarnings.filterwarnings('ignore', message='.*Matplotlib is building the font cache.*')\nwarnings.filterwarnings('ignore', message='.*as_object_map.*')`);
        res(py);
      } catch (e) { rej(e); }
    };
    s.onerror = () => rej(new Error('Could not download Python. Check your connection and try again.'));
    document.head.appendChild(s);
  }).catch((e) => { pyP = null; throw e; });
  return pyP;
}

const FIGS = `
import sys as _s
_imgs = []
if 'matplotlib.pyplot' in _s.modules:
    import matplotlib.pyplot as _plt, io as _io, base64 as _b64
    for _n in _plt.get_fignums():
        _f = _plt.figure(_n); _buf = _io.BytesIO()
        _f.savefig(_buf, format='png', dpi=110, bbox_inches='tight')
        _imgs.append(_b64.b64encode(_buf.getvalue()).decode())
    _plt.close('all')
'|'.join(_imgs)`;

function cleanTrace(msg) {
  const lines = String(msg).split('\n');
  const i = lines.findIndex((l) => l.includes('File "<exec>"'));
  return i > 0 ? ['Traceback (most recent call last):', ...lines.slice(i)].join('\n').trim() : String(msg).trim();
}

let queue = Promise.resolve();
function setup(box) {
  const pre = $('pre', box); if (!pre) return;
  const code = $('code', pre).textContent.replace(/\n$/, '');
  const ed = document.createElement('div'); ed.className = 'ed';
  ed.innerHTML = `<pre aria-hidden="true"><code></code></pre><textarea spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="Python code, editable"></textarea>`;
  const ta = $('textarea', ed), hl = $('pre code', ed);
  const paint = () => { hl.innerHTML = highlight(ta.value); ta.style.height = 'auto'; ta.style.height = ta.scrollHeight + 'px'; ta.style.height = (ta.scrollHeight + ta.offsetHeight - ta.clientHeight) + 'px'; };
  ta.value = code;
  $('.run-src', box).replaceChildren(ed);
  paint();
  ta.addEventListener('input', paint);
  ta.addEventListener('scroll', () => { hl.parentElement.scrollLeft = ta.scrollLeft; });
  ta.addEventListener('keydown', (e) => {
    if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); const s = ta.selectionStart; ta.setRangeText('    ', s, ta.selectionEnd, 'end'); paint(); }
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || e.shiftKey)) { e.preventDefault(); go(); }
  });
  const st = $('.run-st', box), out = $('.run-out', box), btn = $('.run-go', box);
  $('.run-reset', box).addEventListener('click', () => { ta.value = code; paint(); out.hidden = true; });
  const go = () => {
    btn.disabled = true;
    return (queue = queue.then(async () => {
      delete box.dataset.err;
      out.hidden = false; out.innerHTML = '';
      st.className = 'run-st busy';
      try {
        st.textContent = pyP ? 'Starting…' : 'Downloading Python (first run only)…';
        const py = await loadPy();
        const src = ta.value;
        st.textContent = 'Loading packages…';
        await py.loadPackagesFromImports(src);
        const buf = [];
        py.setStdout({ batched: (s) => buf.push(['', s]) });
        py.setStderr({ batched: (s) => buf.push(['err', s]) });
        st.textContent = 'Running…';
        const t0 = performance.now();
        let res, err;
        try { res = await py.runPythonAsync(src); } catch (e) { err = e; }
        const figs = (await py.runPythonAsync(FIGS)) || '';
        let html = buf.map(([c, s]) => `<span class="${c}">${esc(s)}\n</span>`).join('');
        if (res !== undefined && res !== null && !err) {
          const repr = py.globals.get('repr'); html += `<span class="res">${esc(repr(res))}</span>\n`;
          if (res.destroy) res.destroy();
        }
        if (figs) html += figs.split('|').map((b) => `<img alt="Plot made by the code above" src="data:image/png;base64,${b}">`).join('');
        if (err) html += `<span class="err">${esc(cleanTrace(err.message))}</span>`;
        out.innerHTML = `<span class="oh">Output</span>` + (html || '<span class="err" style="color:#565f89">(no output)</span>');
        st.className = 'run-st'; st.textContent = err ? 'Error, see below' : `Done in ${((performance.now() - t0) / 1000).toFixed(2)} s`;
        if (err) box.dataset.err = '1';
      } catch (e) {
        st.className = 'run-st'; st.textContent = 'Could not run';
        out.innerHTML = `<span class="err">${esc(e.message || e)}</span>`;
        box.dataset.err = '1';
      }
      btn.disabled = false;
    }));
  };
  box.runCell = go;
  btn.addEventListener('click', go);
}

// One button above the first cell runs every cell on the page in order, like
// "Run all" in a notebook, and says which cell stopped if one fails.
function runAllBar(boxes) {
  const bar = document.createElement('div'); bar.className = 'runall';
  bar.innerHTML = `<button type="button" class="btn sm">Run every cell <span aria-hidden="true">▶▶</span></button><span class="ra-st" aria-live="polite">The cells share variables, so they run top to bottom.</span>`;
  boxes[0].before(bar);
  const b = $('button', bar), st = $('.ra-st', bar);
  b.addEventListener('click', async () => {
    b.disabled = true;
    for (let i = 0; i < boxes.length; i++) {
      st.textContent = `Running cell ${i + 1} of ${boxes.length}…`;
      await boxes[i].runCell();
      if (boxes[i].dataset.err) { st.textContent = `Cell ${i + 1} stopped with an error.`; boxes[i].scrollIntoView({ block: 'center' }); b.disabled = false; return; }
    }
    st.textContent = `All ${boxes.length} cells ran without errors.`;
    b.disabled = false;
  });
}

export default function init() {
  const boxes = $$('.run');
  boxes.forEach(setup);
  if (boxes.length > 1) runAllBar(boxes);
}
