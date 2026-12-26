// Shared behaviour for every page: theme, progress, copy buttons, quizzes, the course map,
// the hero map, and loading the interactive widgets a page needs.
import { QUIZ } from './quizzes.js';
import { $, $$, esc, calm } from './util.js';

const root = document.documentElement;
const store = { get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (e) { return d; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} } };

// ---- theme ----
const tg = $('#theme');
const setLabel = () => tg && tg.setAttribute('aria-label', root.dataset.theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
setLabel();
tg && tg.addEventListener('click', () => {
  const t = root.dataset.theme === 'dark' ? 'light' : 'dark';
  root.dataset.theme = t;
  try { localStorage.setItem('descent-theme', t); } catch (e) {}
  const m = $('meta[name=theme-color]'); if (m) m.content = t === 'dark' ? '#0a1120' : '#f4eedf';
  setLabel();
  document.dispatchEvent(new Event('themechange'));
});
// Follow the device setting while the visitor hasn't picked a theme here.
if (window.matchMedia) matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
  let saved; try { saved = localStorage.getItem('descent-theme'); } catch (er) {}
  if (saved) return;
  root.dataset.theme = e.matches ? 'dark' : 'light'; setLabel(); document.dispatchEvent(new Event('themechange'));
});

// ---- progress ----
const KEY = 'descent-done';
let done = new Set(store.get(KEY, []));
function sync() {
  $$('.done[data-m]').forEach((b) => {
    const on = done.has(b.dataset.m), big = !!b.closest('.lfoot');
    b.setAttribute('aria-pressed', String(on));
    b.textContent = on ? (big ? 'Done ✓ (click to undo)' : 'Done ✓') : (big ? 'Mark this module done' : 'Mark done');
    const m = b.closest('.mod'); if (m) m.classList.toggle('is-done', on);
  });
  $$('.prog[data-t]').forEach((p) => {
    const ids = $$('.mod', p.closest('.stage')).map((m) => m.id.slice(2));
    const n = ids.filter((id) => done.has(id)).length;
    $('.pt', p).textContent = `${n} of ${ids.length} done`;
    $('.bar i', p).style.width = (100 * n / ids.length) + '%';
  });
}
document.addEventListener('click', (e) => {
  const b = e.target.closest('.done[data-m]'); if (!b) return;
  const id = b.dataset.m; done.has(id) ? done.delete(id) : done.add(id);
  store.set(KEY, [...done]); sync();
});
window.addEventListener('storage', (e) => { if (e.key === KEY) { done = new Set(store.get(KEY, [])); sync(); } });
sync();

// ---- course map: open the right stage for links to a module ----
function reveal(hash, smooth) {
  if (!hash || hash.length < 2) return;
  const el = document.getElementById(decodeURIComponent(hash.slice(1))); if (!el) return;
  const d = el.closest('details.stage') || (el.matches('details.stage') ? el : null);
  if (d && !d.open) d.open = true;
  const beh = smooth && !calm() ? 'smooth' : 'auto';
  if (el.classList.contains('mod')) requestAnimationFrame(() => { el.scrollIntoView({ behavior: beh, block: 'center' }); el.classList.remove('fresh'); void el.offsetWidth; el.classList.add('fresh'); });
  else requestAnimationFrame(() => el.scrollIntoView({ behavior: beh, block: 'start' }));
}
if ($('.trail')) {
  reveal(location.hash, false);
  window.addEventListener('hashchange', () => reveal(location.hash, true));
  document.addEventListener('click', (e) => {
    const a = e.target.closest('a[href*="#"]'); if (!a) return;
    const u = new URL(a.href, location.href); if (u.pathname !== location.pathname || u.hash.length < 2) return;
    if (document.getElementById(u.hash.slice(1))) { e.preventDefault(); history.pushState(null, '', u.hash); reveal(u.hash, true); }
  });
  $('#openall') && $('#openall').addEventListener('click', () => $$('details.stage').forEach((d) => (d.open = true)));
  $('#closeall') && $('#closeall').addEventListener('click', () => $$('details.stage').forEach((d) => (d.open = false)));
}

// ---- copy buttons on static code blocks ----
$$('pre.astro-code').forEach((pre) => {
  if (pre.closest('.run')) return;
  const b = document.createElement('button'); b.type = 'button'; b.className = 'copy'; b.textContent = 'Copy';
  b.addEventListener('click', () => {
    const ok = () => { b.textContent = 'Copied'; setTimeout(() => (b.textContent = 'Copy'), 1400); };
    if (navigator.clipboard) navigator.clipboard.writeText($('code', pre).textContent).then(ok, () => {});
  });
  pre.appendChild(b);
});

// ---- quizzes ----
$$('.quiz[data-q]').forEach((el) => {
  const qs = QUIZ[el.dataset.q]; if (!qs) return;
  let right = 0, answered = 0;
  // Show the options in a fixed but scrambled order, so the right answer is not always in the same place.
  const hash = (t) => { let h = 2166136261; for (let k = 0; k < t.length; k++) h = Math.imul(h ^ t.charCodeAt(k), 16777619); return h >>> 0; };
  const order = (q) => q[1].map((o, j) => [hash(q[0] + '|' + o), j]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  el.innerHTML = qs.map((q, i) => `<div class="qq" data-i="${i}"><p class="q"><span class="qn">Q${i + 1}</span>${esc(q[0])}</p><div class="opts">${order(q).map((j) => `<button type="button" data-j="${j}">${esc(q[1][j])}</button>`).join('')}</div><p class="fb" aria-live="polite"></p></div>`).join('') + '<p class="qscore" aria-live="polite"></p>';
  el.addEventListener('click', (e) => {
    const b = e.target.closest('.opts button'); if (!b || b.disabled) return;
    const box = b.closest('.qq'), q = qs[+box.dataset.i], j = +b.dataset.j;
    $$('button', box).forEach((x) => { x.disabled = true; if (+x.dataset.j === q[2]) x.classList.add('right'); });
    if (j !== q[2]) b.classList.add('wrong'); else right++;
    answered++;
    $('.fb', box).innerHTML = `<b>${j === q[2] ? 'Right.' : 'Not quite.'}</b> ${esc(q[3])}`;
    if (answered === qs.length) $('.qscore', el).textContent = `You got ${right} of ${qs.length}.` + (right === qs.length ? ' Every one. Mark the module done.' : ' Read the explanations, then try the exercises.');
  });
});

// ---- load what this page needs ----
if ($('#topo')) import('./topo.js').then((m) => m.hero($('#topo')));
if ($('.lhead-topo')) import('./topo.js').then((m) => m.header($('.lhead-topo')));
if ($('.run')) import('./py.js').then((m) => m.default());
if ($('[data-w="names"]')) import('./names.js').then((m) => m.default($('[data-w="names"]')));
if ($('[data-w="gd"]')) import('./gd.js').then((m) => m.default($('[data-w="gd"]')));
if ($('[data-w="nn"]')) import('./nn.js').then((m) => m.default($('[data-w="nn"]')));
$$('[data-w="mat"]').forEach((w) => import('./mat.js').then((m) => m.default(w)));
if ($('[data-w="bp"]')) import('./bp.js').then((m) => m.default($('[data-w="bp"]')));

// YouTube: load the player only when the reader presses play
$$('.video[data-yt]').forEach((v) => {
  const btn = $('.yt-face', v); if (!btn) return;
  btn.addEventListener('click', () => {
    const f = document.createElement('iframe');
    f.src = 'https://www.youtube-nocookie.com/embed/' + encodeURIComponent(v.dataset.yt) + '?autoplay=1&rel=0';
    f.referrerPolicy = 'strict-origin-when-cross-origin';
    f.title = btn.getAttribute('aria-label').replace(/^Play the video: /, '');
    f.allow = 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture';
    f.allowFullscreen = true;
    btn.replaceWith(f);
  });
});
