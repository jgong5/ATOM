// hubv2_harness.js — node 20 checks for the hub v2 pages (no browser): runs every inline <script> of a page, in order, in one
// vm context with a fake DOM, then drives it.
//   node hubv2_harness.js user     out_v2/index.html    LIVE_index.html  [OUTDIR]
//   node hubv2_harness.js internal out_v2/internal.html LIVE_index.html
// user: every model x every X/Y option x roofline on/off x Pareto on/off x log flips; every hover tooltip (real / sim / roofline),
// the pinned panel and the table + CSV for every point; every sort; DOM events; P/D cards; 更多细节; legacy-hash redirect;
// phone width; and the rendered table numbers against the live page's table (same formatter). internal: every tab, entry, axis
// pair and roofline mode, tooltips, legacy hashes (#v=dsv41.pd3264[p]). Fails on exceptions, NaN / undefined / Infinity, banned words.
'use strict';
const fs = require('fs');
const vm = require('vm');
const [mode, pagePath, livePath, outdir] = process.argv.slice(2);
const scriptsOf = (html) => [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);

function makePage(path, opt) {
  opt = opt || {};
  const env = {replaced: [], els: {}, h: {doc: {}, win: {}}, hash: opt.hash || '', focused: null, clicked: [], appended: [], clipboard: []};
  const ctx2d = {setTransform() {}, clearRect() {}, beginPath() {}, arc() {}, fill() {}, fillText() {}, fillStyle: '', font: ''};
  function mkEl(id, tag) {
    const e = {
      id, tagName: String(tag || 'div').toUpperCase(), _html: '', hidden: false, textContent: '', style: {}, dataset: {}, _h: {}, _a: {},
      clientWidth: opt.width || 898, offsetWidth: 300, offsetHeight: 160, scrollTop: 0, href: '', download: '',
      classList: {s: new Set(), add(c) { this.s.add(c); }, remove(c) { this.s.delete(c); }, contains(c) { return this.s.has(c); }, toggle(c, on) { if (on === undefined ? !this.s.has(c) : on) this.s.add(c); else this.s.delete(c); }},
      addEventListener(t, f) { (this._h[t] = this._h[t] || []).push(f); },
      getBoundingClientRect() { const w = this._w || this.clientWidth; return {left: 10, top: 100, width: w, height: 440, bottom: 540, right: 10 + w}; },
      getAttribute(a) { return a in this._a ? this._a[a] : null; }, setAttribute(a, v) { this._a[a] = String(v); },
      focus() { env.focused = e; }, blur() {}, scrollIntoView() {}, click() { env.clicked.push(e); }, remove() {},
      appendChild(c) { env.appended.push(c); return c; }, getContext() { return ctx2d; },
      querySelector(sel) { const m = /\[data-([a-z]+)(?:="([^"]*)")?\]/.exec(sel); if (m && this._html.includes('data-' + m[1] + (m[2] ? '="' + m[2] + '"' : ''))) { const q = mkEl('q'); q.dataset[m[1]] = m[2] || '1'; return q; } return null; },
      querySelectorAll() { return []; },
      set innerHTML(v) { this._html = String(v); const m = /<svg id="psvg" viewBox="0 0 (\d+) /.exec(this._html); if (m) { const s = mkEl('psvg'); s._w = +m[1]; env.els.psvg = s; } },
      get innerHTML() { return this._html; },
      contentWindow: {location: {hash: '', reload() {}}},
    };
    if (opt.width && /^pdc\d$/.test(id)) e.clientWidth = opt.width;
    return e;
  }
  function fire(w, t, ev) { for (const f of env.h[w][t] || []) f(ev || {}); }
  const document = {
    getElementById(id) { if (!env.els[id]) env.els[id] = mkEl(id); return env.els[id]; },
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener(t, f) { (env.h.doc[t] = env.h.doc[t] || []).push(f); },
    createElement(tag) { return mkEl('new-' + tag, tag); },
    title: '', hidden: false,
  };
  document.body = mkEl('body'); document.documentElement = mkEl('html');
  const location = {
    get hash() { return env.hash ? '#' + env.hash : ''; },
    set hash(v) { const n = String(v).replace(/^#/, ''); const ch = n !== env.hash; env.hash = n; if (ch) fire('win', 'hashchange'); },
    replace(u) { env.replaced.push(String(u)); },
    get href() { return 'https://example.invalid/compass/page.html' + (env.hash ? '#' + env.hash : ''); },
  };
  const addEventListener = (t, f) => { (env.h.win[t] = env.h.win[t] || []).push(f); };
  const window = {addEventListener, innerWidth: opt.vw || 1280, innerHeight: 900};
  const g = {
    document, location, window, addEventListener, history: {replaceState(a, b, u) { env.hash = String(u).replace(/^#/, ''); }},
    navigator: {clipboard: {writeText(s) { env.clipboard.push(s); return Promise.resolve(); }}},
    URLSearchParams, setTimeout: (f) => { f(); return 1; }, clearTimeout() {}, console, Math, JSON, Set, Map, Object, String, Number, Array, Promise, RegExp, Error,
    isFinite, isNaN, parseFloat, parseInt, innerWidth: opt.vw || 1280, innerHeight: 900, devicePixelRatio: 1,
    matchMedia: () => ({matches: false}), getComputedStyle: () => ({getPropertyValue: () => ''}),
    requestAnimationFrame: () => 1, cancelAnimationFrame() {}, localStorage: {getItem(k) { return k === 'compass-lang' ? 'zh' : null; }, setItem() {}}  /* 2026-12-25: the page is English by default; these checks expect the Chinese texts */,
    Blob: function Blob(parts, o) { this.parts = parts; this.type = o && o.type; env.blob = this; },
    URL: {createObjectURL: () => 'blob:x', revokeObjectURL() {}},
  };
  const ctx = vm.createContext(g);
  const html = fs.readFileSync(path, 'utf8');
  const scripts = scriptsOf(html);
  scripts.forEach((s, i) => vm.runInContext(s, ctx, {filename: path + '#script' + i}));
  return {env, ctx, html, scripts, fire, run: (fn, arg) => vm.runInContext('(' + fn.toString() + ')(' + JSON.stringify(arg === undefined ? null : arg) + ')', ctx)};
}

let fails = 0, checks = 0;
const out = [];
function log(...a) { const s = a.join(' '); out.push(s); console.log(s); }
function fail(...a) { fails++; log('FAIL', ...a); }
const BAD = /NaN|undefined|Infinity|\[object |null"/;
function scan(label, s, banned) {
  checks++;
  const i = String(s).search(BAD);
  if (i >= 0) fail(label, 'bad token', JSON.stringify(String(s).slice(Math.max(0, i - 100), i + 60)));
  if (banned) { const j = String(s).search(banned); if (j >= 0) fail(label, 'banned word', JSON.stringify(String(s).slice(Math.max(0, j - 80), j + 40))); }
}

// --------------------------------------------------------------------------- the user page
function userDriver() {
  const R = {renders: 0, tips: 0, pins: 0, csv: 0, sorts: 0, rows: 0, pareto: 0, roofOnRenders: 0, outputs: [], errors: [], csvSample: '', counts: {}};
  const push = (label, s) => R.outputs.push([label, String(s)]);
  const err = (label, e) => R.errors.push(label + ': ' + (e && e.stack ? e.stack.split('\n').slice(0, 3).join(' | ') : e));
  for (const m of CURVES.models) {
    for (const x of XOPT) for (const y of yOpts(m.id)) for (const rf of [true, false]) for (const par of [false, true]) for (const flip of [false, true]) {
      const tag = [m.id, x, y, rf ? 'rf' : 'norf', par ? 'par' : '', flip ? 'flip' : ''].join('/');
      try {
        cur.t = 'perf'; PS.m = m.id; PS.sel = {}; PS.rsel = {}; PS.x = x; PS.y = y; PS.lx = MET[x].log !== flip; PS.ly = MET[y].log !== flip; PS.par = par; PS.sort = null;
        if (!rf) PS.rsel[m.id] = new Set();
        renderPerf(); R.renders++; if (RFON()) R.roofOnRenders++;
        push(tag + ' view', $('view').innerHTML); push(tag + ' chart', $('pchart').innerHTML);
        if (PF) { R.pareto++; const bx = MET[PS.x].hi ? 1 : -1; for (const f of PF.pts) for (const s of PSER) if (s.real) for (const p of s.pts) { const a = mv(p.real, PS.x), b = mv(p.real, PS.y); if (b > f.y && bx * a > bx * f.x) R.errors.push(tag + ': frontier point dominated'); }
          // 12-10: the simulation and roofline frontiers, each among its own kind of points
          for (const [F, nm, get] of [[PF.sim, 'simulation', (s, p) => (s.real ? p.sim_mean : null)], [PF.roof, 'roofline', (s, p) => rfOf(p)]]) {
            if (!F) { R.errors.push(tag + ': no ' + nm + ' frontier'); continue; }
            const all = []; PSER.forEach((s) => s.pts.forEach((p) => { const o = get(s, p), a = mv(o, PS.x), b = mv(o, PS.y); if (a !== null && b !== null) all.push([a, b]); }));
            for (const f of F.pts) for (const [a, b] of all) if (b >= f.y && bx * a >= bx * f.x && (b > f.y || bx * a > bx * f.x)) R.errors.push(tag + ': ' + nm + ' frontier point dominated');
            for (const [a, b] of all) if (!F.pts.some((f) => f.y >= b && bx * f.x >= bx * a)) { if (!all.some(([a2, b2]) => b2 >= b && bx * a2 >= bx * a && (b2 > b || bx * a2 > bx * a))) R.errors.push(tag + ': ' + nm + ' undominated point missing from its frontier'); }
            if (nm === 'roofline' && !RFON() && F.pts.length) R.errors.push(tag + ': roofline frontier drawn with roofline off');
          }
        }
        HIT.forEach((h, i) => {
          for (const [k, v] of [['real', h.rx], ['sim', h.sx], ['roof', h.fx]]) {
            if (v === null) continue;
            const t = hoverHtml(i, k); R.tips++; push(tag + ' tip ' + i + k, t);
            if (!t.includes('点击查看完整信息') || !t.includes('并发 ') || (k !== 'real' && !!PSER[h.si].pts[h.pi].real) !== t.includes('相对真跑')) R.errors.push(tag + ': tooltip layout ' + i + k);  // 12-08: sim-only points have no 相对真跑 line
          }
          openPin(i); R.pins++; push(tag + ' pin ' + i, $('pin').innerHTML);
          if ($('pin').hidden || !$('pin').innerHTML.includes('data-pinclose')) R.errors.push(tag + ': pin not shown ' + i);
          closePin();
        });
        const csv = tableCsv(), lines = csv.trim().split('\r\n'), npts = PSER.reduce((a, s) => a + s.pts.length, 0);
        R.csv++; push(tag + ' csv', csv);
        if (lines.length !== npts + 1) R.errors.push(tag + ': csv rows ' + (lines.length - 1) + ' != points ' + npts);
        if (!R.csvSample && m.id === 'dsv41' && rf && !par && !flip && x === 'int90') R.csvSample = csv;
        R.rows += npts;
        for (const c of tcols()) for (const dir of ['asc', 'desc']) {
          PS.sort = {id: c.id, dir}; const t = perfTable(); R.sorts++; push(tag + ' sort ' + c.id + dir, t);
          if (c.id !== 'cfg') {
            const rows = trows(tcols()), key = c.id === 'c' ? (r) => r.p.c : (r) => c.v(r.p), vals = rows.map(key).filter((v) => v !== null);
            for (let i = 1; i < vals.length; i++) if ((dir === 'asc' ? vals[i] < vals[i - 1] : vals[i] > vals[i - 1])) { R.errors.push(tag + ': sort order ' + c.id + dir); break; }
          }
        }
        PS.sort = null;
      } catch (e) { err(tag, e); }
    }
  }
  // DOM events: chart hover / click / keys, every control
  try {
    cur.t = 'perf'; PS.m = 'dsv41'; PS.sel = {}; PS.rsel = {}; PS.x = 'int90'; PS.y = 'thr'; PS.lx = true; PS.ly = false; PS.par = false; renderPerf();
    const svg = $('psvg'), h = HIT[0];
    for (const f of svg._h.pointermove || []) f({clientX: 10 + h.rx, clientY: 100 + h.ry});
    R.counts.hoverTipShown = tip.style.display === 'block' && tip.innerHTML.includes('hv-tag');
    for (const f of svg._h.pointermove || []) f({clientX: 10 + h.sx, clientY: 100 + h.sy});
    R.counts.hoverSimKind = HK;
    for (const f of svg._h.click || []) f({clientX: 10 + h.rx, clientY: 100 + h.ry});
    R.counts.clickPin = !$('pin').hidden;
    closePin();
    for (const f of svg._h.keydown || []) f({key: 'ArrowRight', preventDefault() {}});
    for (const f of svg._h.keydown || []) f({key: 'Enter', preventDefault() {}});
    R.counts.keyPin = !$('pin').hidden;
  } catch (e) { err('events', e); }
  return R;
}
function userEvents(P) {  // delegated events through the document handlers
  const ev = (attrs, id) => ({key: attrs.key, altKey: !!attrs.alt, metaKey: false, preventDefault() {}, target: {id: id || '', checked: attrs.checked, value: attrs.value, dataset: attrs.dataset || {}, textContent: '',
    matches(sel) { return sel.split(',').some((s) => { const m = /\[data-([a-z]+)\]/.exec(s.trim()); return m && m[1] in this.dataset; }); },
    closest(sel) { return this.matches(sel) ? this : null; }}});
  const view = () => P.env.els.view.innerHTML;
  const steps = [
    ['click', {dataset: {pm: 'm31'}}], ['change', {value: 'thr_out'}, 'py'], ['change', {value: 'ttft90'}, 'px'], ['click', {dataset: {ptog: 'lx'}}],
    ['click', {dataset: {ptog: 'ly'}}], ['click', {dataset: {ptog: 'par'}}], ['click', {dataset: {ptog: 'par'}}], ['change', {checked: false, dataset: {rfck: '1p1d'}}], ['click', {alt: true, dataset: {cfgleg: 'tp4'}}], ['click', {dataset: {cfgleg: '1p1d'}}], ['keydown', {key: 'Enter', dataset: {cfgleg: '1p1d'}}],
    ['click', {dataset: {sort: 'yr'}}], ['click', {dataset: {sort: 'yr'}}], ['click', {dataset: {csv: '1'}}], ['click', {dataset: {copy: '1'}}],
    ['keydown', {key: 'Escape'}], ['click', {dataset: {cfgnone: '1'}}], ['click', {dataset: {cfgall: '1'}}], ['click', {dataset: {rftog: '1'}}], ['click', {dataset: {rftog: '1'}}],
    ['click', {alt: true, dataset: {cfgleg: 'tp4'}}], ['click', {dataset: {cfgleg: 'tp4'}}], ['click', {dataset: {cfgreset: '1'}}], ['click', {dataset: {pm: 'dsv41'}}], ['click', {dataset: {tab: 'scene'}}], ['click', {dataset: {tab: 'more'}}], ['click', {dataset: {tab: 'opt'}}], ['click', {dataset: {om: 'dsv41'}}], ['click', {dataset: {tab: 'perf'}}],
  ];
  let n = 0;
  for (const [type, attrs, id] of steps) {
    try { P.fire('doc', type, ev(attrs, id)); n++; scan('event ' + type + ' ' + JSON.stringify(attrs), view(), BANNED_USER); }
    catch (e) { fail('event', type, JSON.stringify(attrs), e.stack.split('\n').slice(0, 2).join(' | ')); }
  }
  log('events fired', n, '| hash after', JSON.stringify(P.env.hash.slice(0, 90)), '| csv blobs', P.env.blob ? 1 : 0, '| clipboard', P.env.clipboard.length);
  if (!P.env.blob || !String(P.env.blob.parts[0]).startsWith('﻿模型,配置,并发')) fail('csv download blob');
}
function moreDriver() {
  location.hash = 't=more';
  const v = $('view').innerHTML;
  return {view: v, kpis: (v.match(/class="kpi"/g) || []).length, strips: (v.match(/class="hmblk"/g) || []).length, tiles: (v.match(/<a class="tile/g) || []).length,
    links: [...new Set([...v.matchAll(/href="(internal\.html#v=[^"]+)"/g)].map((m) => m[1]))], svgs: (v.match(/<svg /g) || []).length, title: document.title};
}
function pdDriver() {
  const R = {};
  for (const mid of Object.keys(PD.cards)) {
    location.hash = 't=scene';
    const d = PD.cards[mid], svgs = d.panels.map((pn, i) => $('pdc' + mid + i).innerHTML), npts = d.panels.reduce((a, pn) => a + (/^m31/.test(d.model) ? pn.pts.length : relPts(pn).length)  /* 12-10: m31cap (073ffb4) has M3.1's panel shape */, 0);
    const all = svgs.join('');
    const radii = [...all.matchAll(/<circle cx="[^"]+" cy="[^"]+" r="([\d.]+)" fill="(?!transparent)[^"]*" stroke/g)].map((m) => +m[1]);
    R[mid] = {npts, hits: (all.match(/class="pdhit"/g) || []).length, tips: [...all.matchAll(/data-tip="([^"]*)"/g)].map((m) => m[1]), stars: (all.match(/Z" fill=/g) || []).length,
      minR: Math.min.apply(null, radii), legend: $('view').innerHTML.includes('class="pdkey"'), table: (/^m31/.test(d.model) ? $('view').innerHTML.includes('仿真寻优结果') : $('view').innerHTML.includes('寻优提升：') && $('view').innerHTML.includes('仿真准确性：') && $('view').innerHTML.includes('class="kpis sk"')) && $('view').innerHTML.includes('<table class="acc">') && $('view').innerHTML.includes(esc(d.stitle)),
      lines: d.lines, view: $('view').innerHTML, svgs, widths: svgs.map((s) => +(/width="(\d+)"/.exec(s) || [0, 0])[1])};
  }
  return R;
}
function tableNums(arg) {  // the user page's rendered table cells for one model / axis pair: {short|c: {y: [real, sim, err, roof], x: [...]}}
  PS.m = arg.m; PS.sel = {}; PS.rsel = {}; PS.x = arg.x; PS.y = arg.y; PS.lx = MET[arg.x].log; PS.ly = MET[arg.y].log; PS.par = false; PS.sort = null;
  PS.sel[arg.m] = new Set(cfgsOf(arg.m).filter(hasMain).map(cfgKey)); PS.rsel[arg.m] = new Set(cfgsOf(arg.m).filter(hasRoof).map(cfgKey)); renderPerf();  // 12-08: every configuration, whatever the page's default
  const t = perfTable(), rf = RFON(), out = {};
  for (const tr of t.split('<tbody>')[1].split('</tr>').slice(0, -1)) {
    const cells = [...tr.matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)].map((m) => m[1].replace(/<[^>]+>/g, '').trim());
    const n = rf ? 4 : 3, ys = cells.slice(2, 2 + n), xs = cells.slice(2 + n, 2 + 2 * n);
    out[cells[0] + '|' + cells[1]] = {y: [ys[0], ys[1], ys[2], rf ? ys[3] : null], x: [xs[0], xs[1], xs[2], rf ? xs[3] : null]};
  }
  return out;
}
function liveNums(arg) {  // the live page's table for the same axes, every configuration and roofline row on
  PS.m = arg.m; PS.sel = {}; PS.rsel = {}; PS.x = arg.x; PS.y = arg.y; PS.lx = MET[arg.x].log; PS.ly = MET[arg.y].log; renderPerf();
  const t = perfTable(), rf = RFON(), out = {};
  let short = '';
  for (const tr of t.split('<tbody>')[1].split('</tr>').slice(0, -1)) {
    const cells = [...tr.matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)].map((m) => m[1].replace(/<[^>]+>/g, '').trim());
    if (cells[0]) short = cells[0];
    const n = rf ? 6 : 4, xs = cells.slice(4, 4 + n), ys = cells.slice(4 + n, 4 + 2 * n);
    const pick = (a) => [a[0], a[1], a[3], rf ? a[4] : null];
    out[short + '|' + cells[1]] = {x: pick(xs), y: pick(ys)};
  }
  return out;
}

// --------------------------------------------------------------------------- the internal page
function internalDriver() {
  const R = {renders: 0, tips: 0, outputs: [], errors: [], entries: 0, legacy: {}};
  const push = (label, s) => R.outputs.push([label, String(s)]);
  for (const m of CURVES.models) for (const x of XOPT) for (const y of YOPT) for (const rmode of ['all', 'none', 'roofonly']) {
    if (x === y) continue;
    const tag = [m.id, x, y, rmode].join('/');
    try {
      PS.m = m.id; PS.sel = {}; PS.rsel = {}; PS.x = x; PS.y = y; PS.lx = MET[x].log; PS.ly = MET[y].log;
      if (rmode === 'none') { rselOf(m.id); PS.rsel[m.id] = new Set(); }
      if (rmode === 'roofonly') PS.sel[m.id] = new Set();
      cur.t = 'perf'; renderPerf(); R.renders++;
      push(tag + ' view', $('view').innerHTML); push(tag + ' chart', $('pchart').innerHTML);
      if (PSER.length) HIT.forEach((h, i) => { R.tips++; push(tag + ' tip' + i, tipHtml(i)); });  // no series: no svg, so no hover (HIT is the previous chart's)
    } catch (e) { R.errors.push(tag + ': ' + e.stack.split('\n').slice(0, 2).join(' | ')); }
  }
  for (const t of ['acc', 'cal', 'pages']) { location.hash = 't=' + t; push('tab ' + t, $('view').innerHTML + $('sections').innerHTML); }
  for (const m of DATA.models) for (const e of m.entries) {
    location.hash = 'v=' + m.id + '.' + e.id; R.entries++;
    push('entry ' + m.id + '.' + e.id, $('view').innerHTML + $('entries').innerHTML + $('fhead').innerHTML + $('ph').innerHTML);
    if (cur.m !== m.id || cur.e !== e.id) R.errors.push('entry did not open: ' + m.id + '.' + e.id);
  }
  for (const h of ['v=dsv41.pd3264', 'v=dsv41.pd3264p', 'v=dsv41.a1', 'v=m31.bc&src=detail', 't=acc', 't=cal', 't=pages', 't=perf&pm=m31&cfg=1p1d&x=ttft90&y=thr_out']) {
    location.hash = 'x=1'; location.hash = h; R.legacy[h] = cur.t + ':' + cur.m + '.' + cur.e;
    push('legacy ' + h, $('view').innerHTML);
  }
  return R;
}

const BANNED_USER = /seed|定稿|只做检验|评分表误差|真跑依据|口径/i;
const BANNED_ALL = /定稿|只做检验/;
if (mode === 'user') {
  const P = makePage(pagePath);
  log('scripts', P.scripts.length, '| initial hash replaced:', JSON.stringify(P.env.replaced));
  const R = P.run(userDriver);
  for (const e of R.errors) fail(e);
  for (const [label, s] of R.outputs) scan(label, s, BANNED_USER);
  log('renders', R.renders, '(roofline on', R.roofOnRenders + ', pareto', R.pareto + ')', '| tooltips', R.tips, '| pins', R.pins, '| csv', R.csv, '| table rows', R.rows, '| sorts', R.sorts, '| outputs scanned', R.outputs.length);
  log('chart events: hover tooltip shown', R.counts.hoverTipShown, '| hover kind on sim point', R.counts.hoverSimKind, '| click pins', R.counts.clickPin, '| Enter pins', R.counts.keyPin);
  if (!R.counts.hoverTipShown || R.counts.hoverSimKind !== 'sim' || !R.counts.clickPin || !R.counts.keyPin) fail('chart events');
  userEvents(P);
  const M = P.run(moreDriver);
  scan('更多细节', M.view, BANNED_USER);
  log('更多细节: kpi tiles', M.kpis, '| strips', M.strips, '| tiles', M.tiles, '| svgs', M.svgs, '| internal links', M.links.length, M.links.join(' '), '| title', M.title);
  if (M.kpis !== 4 || M.strips < 10 || M.svgs < 2 || M.links.length) fail('更多细节 content');  // 12-08: the user page links nothing into internal.html
  const FR = P.run(() => {
    const out = [];
    for (const m of CURVES.models) {
      cur.t = 'perf'; PS.m = m.id; PS.sel = {}; PS.rsel = {}; PS.y = defY(m.id); renderPerf();
      const v = $('view').innerHTML, rows = (v.match(/data-cfgleg="/g) || []).length, n = cfgsOf(m.id).length, rf0 = RFON();
      const side = v.slice(v.indexOf('<aside class="pside"'), v.indexOf('</aside>') + 8), sideTxt = side.replace(/<[^>]+>/g, ' ');  // 12-08: main labels only
      const chips = side.includes('data-rfck'), det = side.includes('class="cl"'), hd = side.includes('class="fsec"'), words = /配比|Cell A|cellA|并行策略|单机|两机/.test(sideTxt), pf0 = !!PF && v.includes('data-ptog="par" role="switch" aria-checked="true"');
      const allOn = cfgsOf(m.id).filter(hasMain).every((c) => selOf(m.id).has(cfgKey(c))) && !v.includes('data-cfgall') && v.includes('data-cfgreset="1" disabled');  // 12-08: InferenceX filter
      const k = cfgKey(PSER[0].c); selOf(m.id).delete(k); renderPerf(); const gone = !PSER.some((s) => cfgKey(s.c) === k);
      const rowsAfter = [...$('view').innerHTML.matchAll(/data-cfgrow="([^"]+)"/g)].map((x) => x[1]), last = rowsAfter[rowsAfter.length - 1] === k, resetOn = !$('view').innerHTML.includes('data-cfgreset="1" disabled');
      selOf(m.id).add(k); renderPerf();
      const ck = v.includes('type="checkbox"') || !side.includes('class="sw"'), hint = sideTxt.includes('Alt/⌘+点击');
      const gk = (key) => { const x = new RegExp('<g data-k="' + key + '"( opacity="([^"]+)")?>').exec($('pchart').innerHTML); return x ? (x[2] || '1') : null; };
      const k2 = cfgKey(PSER[PSER.length - 1].c), others = () => PSER.map((s) => cfgKey(s.c)).filter((x) => x !== k2);
      cfgLeg(k2, false, false); const hv = $('view').innerHTML;
      const hiOk = hiOf(m.id).has(k2) && gk(k2) === '1' && others().every((x) => gk(x) === '.18') && hv.includes('data-cfgrow="' + k2 + '" data-cfgleg="' + k2 + '" role="button" tabindex="0" aria-pressed="true"') && perfHash().includes('&hi=' + k2) && !hv.includes('data-cfgreset="1" disabled');
      const k3 = cfgKey(PSER[0].c); if (k3 !== k2) { cfgLeg(k3, false, false); if (!(hiOf(m.id).size === 1 && hiOf(m.id).has(k3) && gk(k3) === '1' && gk(k2) === '.18')) fail('one at a time', m.id); cfgLeg(k2, false, false); }
      cfgLeg(k2, false, false); const unOk = !hiOf(m.id).size && gk(k2) === (PF ? '.2' : '1') && $('view').innerHTML.includes('data-cfgreset="1" disabled');
      cfgLeg(k2, true, false); const hideOk = !selOf(m.id).has(k2) && gk(k2) === null && !hiOf(m.id).has(k2);
      cfgLeg(k2, false, false); const showOk = selOf(m.id).has(k2) && hiOf(m.id).has(k2) && gk(k2) === '1';
      PS.sel = {}; PS.rsel = {}; PS.hi = {}; renderPerf();
      const n0 = [...rselOf(m.id)].filter((x) => selOf(m.id).has(x)).length;  // roofline curves shown by default
      rfToggle(); renderPerf(); const rfOff = !RFON() && $('view').innerHTML.includes('data-rftog="1" role="switch" aria-checked="false"');
      rfToggle(); renderPerf(); const rfBack = RFON() && [...rselOf(m.id)].filter((x) => selOf(m.id).has(x)).length === n0 && $('view').innerHTML.includes('aria-checked="true"');
      out.push({m: m.id, ck, hint, hiOk, unOk, hideOk, showOk, rows, n, rf0, gone, rfOff, rfBack, n0, chips, det, hd, words, pf0, allOn, last, resetOn, sw: $('view').innerHTML.includes('id="prf"'), dd: v.includes('ddbtn'), table: v.includes('id="ptable"'), pd: v.includes('pdcard'), csv: v.includes('data-csv="1"')});
    }
    return out;
  });
  for (const r of FR) {
    log('filter', r.m, '| rows', r.rows + '/' + r.n, '| roofline on by default', r.rf0, '| unchecked hides', r.gone, '| roofline button off', r.rfOff, '| on again', r.rfBack, '(' + r.n0 + ' curves)', '| old switch', r.sw, '| drop-down', r.dd, '| table', r.table, '| P/D card', r.pd, '| csv button', r.csv, '| per-row roofline', r.chips, '| detail labels', r.det, '| group headings', r.hd, '| group words', r.words, '| pareto on', r.pf0, '| all shown by default', r.allOn, '| unchecked row last', r.last, '| reset enabled after uncheck', r.resetOn, '| checkboxes', r.ck, '| hint', r.hint, '| click un-fades', r.hiOk, '| click again fades', r.unOk, '| Alt hides', r.hideOk, '| click hidden shows+un-fades', r.showOk);
    if (r.rows !== r.n || !r.gone || !r.rfOff || !r.rfBack || r.sw || r.dd || r.table || r.pd || !r.csv || r.chips || r.det || r.hd || r.words || !r.allOn || !r.last || !r.resetOn || r.ck || !r.hint || !r.hiOk || !r.unOk || !r.hideOk || !r.showOk) fail('filter', r.m);
  }
  const PDR = P.run(pdDriver);
  for (const [mid, r] of Object.entries(PDR)) {
    log('P/D card', mid, '| points', r.npts, '| hit targets', r.hits, '| tooltips', r.tips.length, '| stars', r.stars, '| min marker r', r.minR, '| legend', r.legend, '| table', r.table, '| widths', r.widths.join(','));
    if (r.hits !== r.npts || r.tips.length !== r.npts || !r.legend || !r.table || r.minR < 4 || !r.stars) fail('P/D card', mid);
    for (const t of r.tips) scan('pd tip ' + mid, t, BANNED_USER);
    scan('pd view ' + mid, r.view, BANNED_USER);
    log('  card text', mid + ':', r.lines.join(' / '));
  }
  // legacy hashes: the head script and the page script both send them to internal.html with the same hash
  for (const h of ['v=dsv41.a1', 'v=dsv41.pd3264', 'v=dsv41.pd3264p', 't=acc', 't=cal', 't=pages', 'v=m31.bc&src=detail', 't=acc&m=glm']) {
    const Q = makePage(pagePath, {hash: h});
    const want = 'internal.html#' + h;
    const ok = Q.env.replaced.length >= 1 && Q.env.replaced.every((u) => u === want);
    log('legacy #' + h, '->', JSON.stringify(Q.env.replaced[0]), ok ? 'ok' : 'WRONG');
    if (!ok) fail('legacy redirect', h);
  }
  for (const h of ['', 't=perf&pm=m31&cfg=1p1d&x=ttft90&y=thr_out', 'cfg=dpa4&x=int50', 't=more', 't=scene', 't=opt&om=dsv41', 't=perf&par=1', 't=perf&par=0', 't=perf&pm=dsv41&hi=dpa4', 't=perf&pm=dsv41&hi=dpa4,depa2&par=0']) {
    const Q = makePage(pagePath, {hash: h});
    log('stays #' + h, '| replaced', JSON.stringify(Q.env.replaced), '| tab', Q.run(() => cur.t), '| model', Q.run(() => PS.m), '| y', Q.run(() => PS.y), '| par', Q.run(() => PS.par));
    if (Q.env.replaced.length) fail('non-legacy hash redirected', h);
    if (Q.run(() => PS.par) !== !h.includes('par=0')) fail('pareto default', h);  // 12-08: Pareto on unless #par=0
    if (h.includes('hi=dpa4')) {  // 12-08 v7: a highlighted configuration survives the link; the others fade to .18 (Pareto or not)
      const hr = Q.run(() => { const svg = $('pchart').innerHTML, gs = [...svg.matchAll(/<g data-k="([^"]+)"( opacity="([^"]+)")?>/g)].map((x) => [x[1], x[3] || '1']);
        return {hi: [...hiOf('dsv41')].join(','), ok: gs.length > 1 && gs.every(([k, o]) => (k === 'dpa4' ? o === '1' : o === '.18')), pf: svg.includes('class="pfs"'), row: $('view').innerHTML.includes('data-cfgleg="dpa4" role="button" tabindex="0" aria-pressed="true"'), hash: perfHash().includes('&hi=dpa4')}; });
      log('  link highlight', JSON.stringify(hr)); if (hr.hi !== 'dpa4' || !hr.ok || !hr.row || !hr.hash || hr.pf !== !h.includes('par=0')) fail('link highlight', h);
    }
    if (h === '') {
      const pf = Q.run(() => !!PF && $('pchart').innerHTML.includes('class="pfs"') && !$('pchart').innerHTML.includes('class="pf"') && $('view').innerHTML.includes('data-ptog="par" role="switch" aria-checked="true"')); log('default view: Pareto frontier drawn', pf); if (!pf) fail('pareto default view');
      // 12-08 InferenceX: no ring, no chart label; only series with no frontier point fade (opacity .2), frontier series keep their look
      const pv = Q.run(() => { const svg = $('pchart').innerHTML, gs = [...svg.matchAll(/<g data-k="([^"]+)"( opacity="([^"]+)")?>/g)].map((x) => [x[1], x[3] || '1']);
        const fk = new Set([...PF.sim.series, ...PF.roof.series].map((si) => cfgKey(PSER[si].c)));  // 12-10 v12: no real frontier
        const pfg = (/<g class="pf">([\s\S]*?)<\/g>/.exec(svg) || [0, ''])[1], lines = (pfg.match(/<path /g) || []).length, dots = (pfg.match(/r="4.5" fill="var\(--c\d+\)"/g) || []).length;
        const grp = (c) => (new RegExp('<g class="' + c + '">([\\s\\S]*?)</g>').exec(svg) || [0, ''])[1];
        const sg = grp('pfs'), rg = grp('pfr'), sl = (sg.match(/<path /g) || []).length, sd = (sg.match(/r="4" fill="var\(--panel\)" stroke="var\(--c\d+\)"/g) || []).length;
        const rl = (rg.match(/stroke-dasharray="0.5 4.5"/g) || []).length, rd = (rg.match(/fill="var\(--panel\)" stroke="var\(--c\d+\)"/g) || []).length;
        const three = sl === (PF.sim.pts.length > 1 ? 1 : 0) && sd === PF.sim.pts.length && rl === (PF.roof.pts.length > 1 ? 1 : 0) && rd === PF.roof.pts.length && PF.sim.pts.length > 0 && (!RFON() || PF.roof.pts.length > 0);
        return {rings: /r="9"/.test(svg), label: />帕累托前沿</.test(svg), frontOk: gs.every(([k, o]) => o === '.2') && lines === 0 && dots === 0 && PF.pts.length === 0 && three, nf: fk.size, ns: PSER.length, lines, dots, np: PF.pts.length, sl, sd, ns2: PF.sim.pts.length, rl, rd, nr: PF.roof.pts.length}; });  // 12-10: three frontiers  // 12-08 v6: one line; every curve faded
      log('default view: rings', pv.rings, '| chart label', pv.label, '| all curves .2 + one frontier line + own-colour points', pv.frontOk, '(' + pv.lines + ' line, ' + pv.dots + '/' + pv.np + ' points; simulation ' + pv.sl + ' line, ' + pv.sd + '/' + pv.ns2 + '; roofline ' + pv.rl + ' line, ' + pv.rd + '/' + pv.nr + '; ' + pv.nf + ' of ' + pv.ns + ' configurations on the frontier)');
      if (pv.rings || pv.label || !pv.frontOk) fail('pareto look');
    }
  }
  // phone width: a 300 px chart column, every model
  const PH = makePage(pagePath, {width: 300, vw: 390});
  const ph = PH.run(() => CURVES.models.map((m) => { cur.t = 'perf'; PS.m = m.id; PS.sel = {}; PS.rsel = {}; PS.y = 'thr'; renderPerf(); const w = +(/<svg id="psvg" viewBox="0 0 (\d+)/.exec($('pchart').innerHTML) || [0, 0])[1];
    location.hash = 't=scene'; const pw = [0, 1, 2, 3, 4].map((i) => ($('pdc' + m.id + i) ? +(/width="(\d+)"/.exec($('pdc' + m.id + i).innerHTML) || [0, 0])[1] : null)); location.hash = 't=perf'; return [m.id, w, pw]; }));
  log('phone (column 300 px): chart / P/D widths', JSON.stringify(ph));
  for (const [mid, w, pw] of ph) if (w > 300 || pw.some((x) => x !== null && x > 300)) fail('phone width', mid);
  // rendered numbers against the live page's table (same formatter): real, sim, error, roofline for every point and axis pair
  if (livePath) {
    const L = makePage(livePath);
    let cells = 0, diff = 0, pts = 0;
    for (const m of P.run(() => CURVES.models.map((x) => x.id))) for (const x of ['int90', 'int50', 'ttft90', 'e2e50']) for (const y of P.run((mid) => yOpts(mid), m)) {
      const u = P.run(tableNums, {m, x, y}), l = L.run(liveNums, {m, x, y});
      for (const k of Object.keys(l)) {
        if (!u[k]) { diff++; log('  missing on user page', m, x, y, k); continue; }
        pts++;
        for (const ax of ['x', 'y']) for (let i = 0; i < 4; i++) { if (l[k][ax][i] === null && u[k][ax][i] === null) continue; cells++; if (l[k][ax][i] !== u[k][ax][i]) { diff++; if (diff < 10) log('  DIFF', m, x, y, k, ax, i, JSON.stringify(l[k][ax][i]), JSON.stringify(u[k][ax][i])); } }
      }
      for (const k of Object.keys(u)) if (!l[k]) { diff++; log('  extra on user page', m, x, y, k); }
    }
    log('rendered table vs live page: point-rows', pts, '| cells compared (real, sim, error, roofline)', cells, '| differences', diff);
    if (diff || !cells) fail('rendered numbers differ from the live page');
  }
  if (outdir) {  // chart SVGs for a look with tools/raster.js (not a browser), the CSV sample
    fs.mkdirSync(outdir, {recursive: true});
    fs.writeFileSync(outdir + '/user_csv_sample.csv', R.csvSample);
    PDR.dsv41.svgs.forEach((s, i) => fs.writeFileSync(outdir + '/pd_dsv41_' + i + '.svg.html', s));
    if (PDR.m31) fs.writeFileSync(outdir + '/pd_m31_0.svg.html', PDR.m31.svgs[0]);  // 12-09: the M3.1 成功案例 card is gone
    const A = makePage(pagePath), shot = (name, arg) => fs.writeFileSync(outdir + '/' + name + '.svg.html', A.run((a) => {
      PS.m = a.m; PS.sel = {}; PS.rsel = {}; PS.x = a.x; PS.y = a.y; PS.lx = MET[a.x].log; PS.ly = MET[a.y].log; PS.par = !!a.par; if (a.norf) PS.rsel[a.m] = new Set(); PS.hi = {}; if (a.hi) PS.hi[a.m] = new Set(a.hi); renderPerf();
      if (a.hover !== undefined) { const h = HIT[a.hover]; highlight(a.hover, 'sim', 10 + h.sx, 100 + h.sy); }
      return $('pchart').innerHTML; }, arg));
    shot('main_dsv41', {m: 'dsv41', x: 'int90', y: 'thr'});
    shot('main_dsv41_pareto', {m: 'dsv41', x: 'int90', y: 'thr', par: true, norf: true});
    shot('main_dsv41_default', {m: 'dsv41', x: 'int90', y: 'thr', par: true});  // 12-08: the default view (Pareto + roofline)
    shot('main_dsv41_click', {m: 'dsv41', x: 'int90', y: 'thr', par: true, hi: ['depa2']});  // 12-08 v7: one configuration clicked (not faded)
    shot('main_m31_out', {m: 'm31', x: 'int90', y: 'thr_out', hover: 3});
    shot('main_glm_ttft', {m: 'glm', x: 'ttft90', y: 'thr', par: true});
    const PH2 = makePage(pagePath, {width: 300, vw: 390});
    fs.writeFileSync(outdir + '/phone_dsv41.svg.html', PH2.run(() => { PS.m = 'dsv41'; renderPerf(); return $('pchart').innerHTML; }));
    fs.writeFileSync(outdir + '/phone_pd_dsv41_0.svg.html', PH2.run(() => { location.hash = 't=scene'; return $('pdc' + 'dsv41' + '0').innerHTML; }));
  }
} else if (mode === 'internal') {
  const P = makePage(pagePath);
  const R = P.run(internalDriver);
  for (const e of R.errors) fail(e);
  for (const [label, s] of R.outputs) scan(label, s, BANNED_ALL);
  log('internal: renders', R.renders, '| tooltips', R.tips, '| entries opened', R.entries, '| outputs scanned', R.outputs.length);
  for (const [h, v] of Object.entries(R.legacy)) log('  #' + h, '->', v);
  if (R.legacy['v=dsv41.pd3264'] !== 'pages:dsv41.pd3264' || R.legacy['v=dsv41.pd3264p'] !== 'pages:dsv41.pd3264p') fail('pd3264 entries');
  const t = P.run(() => [document.title, $('asof').textContent]);
  log('internal title', JSON.stringify(t));
}
// 12-08 v3: two USER pages, every rendered number (the same table formatter on both): a layout change must not move any value
if (mode === 'text') {  // visible text of one tab (livePath = tab id), for wording review
  const P = makePage(pagePath, {hash: 't=' + livePath});
  const h = P.env.els.view ? P.env.els.view._html : '';
  const t = h.replace(/<svg[\s\S]*?<\/svg>/g, ' [图] ').replace(/<(p|div|h2|h3|tr|li|summary|table)\b[^>]*>/g, '\n').replace(/<t[dh]\b[^>]*>/g, ' | ').replace(/<[^>]+>/g, '')
    .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/[ \t]+/g, ' ').replace(/\n\s*\n+/g, '\n');
  if (outdir) { fs.mkdirSync(outdir, {recursive: true}); (h.match(/<svg[\s\S]*?<\/svg>/g) || []).forEach((v, i) => fs.writeFileSync(outdir + '/' + livePath + '_' + i + '.svg.html', v)); }
  console.log(t.trim());
  process.exit(0);
}
if (mode === 'usereq') {
  const A = makePage(pagePath), B = makePage(livePath);
  let cells = 0, diff = 0, rows = 0;
  for (const m of A.run(() => CURVES.models.map((x) => x.id))) for (const x of ['int90', 'int50', 'ttft90', 'e2e50']) for (const y of A.run((mid) => yOpts(mid), m)) {
    const a = A.run(tableNums, {m, x, y}), b = B.run(tableNums, {m, x, y});
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
      if (!a[k] || !b[k]) { diff++; log('  row only on', a[k] ? 'new' : 'reference', m, x, y, k); continue; }
      rows++;
      for (const ax of ['x', 'y']) for (let i = 0; i < 4; i++) { cells++; if (a[k][ax][i] !== b[k][ax][i]) { diff++; if (diff < 20) log('  DIFF', m, x, y, k, ax, i, JSON.stringify(b[k][ax][i]), JSON.stringify(a[k][ax][i])); } }
    }
  }
  log('user page numbers vs reference user page: rows', rows, '| cells', cells, '| differences', diff);
  if (diff || !cells) fail('numbers differ');
}
log(fails ? 'RESULT: ' + fails + ' failure(s), ' + checks + ' scans' : 'RESULT: 0 failures, ' + checks + ' scans');
process.exit(fails ? 1 : 0);
