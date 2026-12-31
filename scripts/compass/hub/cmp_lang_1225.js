// cmp_lang.js LIVE.html NEW.html OUTDIR: drives the live page, the new page in Chinese and the new page in English through the same states.
//   Chinese: every output equals the live page's, character for character (only "&lang=zh" in links is taken out).
//   English: no Chinese left, no NaN / undefined / banned words, and the same numbers as the Chinese output (data texts swapped by the page's own EN table first).
'use strict';
const fs = require('fs'), vm = require('vm');
const H = fs.readFileSync(__dirname + '/hubv2_harness.js', 'utf8');
const body = H.slice(H.indexOf('const scriptsOf'), H.indexOf('let fails = 0'))
  .replace("const location = {", "const location = {search: opt.search || '',")
  .replace("localStorage: {getItem() { return null; }, setItem() {}}", "localStorage: opt.store === 'throw' ? {getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); }} : {getItem(k) { return k in env.store ? env.store[k] : null; }, setItem(k, v) { env.store[k] = String(v); }}")
  .replace("const env = {", "const env = {store: Object.assign({}, typeof opt.store === 'object' ? opt.store : {}), langBtns: null, ")
  .replace("querySelector() { return null; }, querySelectorAll() { return []; },\n    addEventListener(t, f) { (env.h.doc", "querySelector() { return null; }, querySelectorAll(s) { if (s !== '[data-lang]') return []; if (!env.langBtns) env.langBtns = ['en', 'zh'].map((l) => { const b = mkEl('lb' + l, 'button'); b.dataset.lang = l; return b; }); return env.langBtns; },\n    addEventListener(t, f) { (env.h.doc");
if (!body.includes('langBtns.map') && !body.includes("env.langBtns = ['en'")) throw new Error('harness text changed');
const makePage = new Function('fs', 'vm', body + '; return makePage;')(fs, vm);

function driver(arg) {
  const O = [], push = (label, s) => O.push([label, String(s)]), E = [];
  const step = (label, f) => { try { f(); } catch (e) { E.push(label + ': ' + (e && e.stack ? e.stack.split('\n').slice(0, 3).join(' | ') : e)); } };
  const frame = (l) => { push(l + ' title', document.title); push(l + ' sections', $('sections').innerHTML); push(l + ' asof', $('asof').textContent); };
  for (const m of CURVES.models) for (const x of XOPT) for (const y of yOpts(m.id)) for (const rf of [true, false]) for (const par of [false, true]) for (const flip of [false, true]) {
    const tag = ['perf', m.id, x, y, rf ? 'rf' : 'norf', par ? 'par' : 'nopar', flip ? 'flip' : 'std'].join('/');
    step(tag, () => {
      cur.t = 'perf'; PS.m = m.id; PS.sel = {}; PS.rsel = {}; PS.hi = {}; PS.x = x; PS.y = y; PS.lx = MET[x].log !== flip; PS.ly = MET[y].log !== flip; PS.par = par; PS.sort = null;
      if (!rf) PS.rsel[m.id] = new Set();
      renderPerf(); push(tag + ' view', $('view').innerHTML); push(tag + ' chart', $('pchart').innerHTML); push(tag + ' hash', perfHash());
      HIT.forEach((h, i) => { for (const [k, v] of [['real', h.rx], ['sim', h.sx], ['roof', h.fx]]) if (v !== null) push(tag + ' tip ' + i + k, hoverHtml(i, k)); openPin(i); push(tag + ' pin ' + i, $('pin').innerHTML); closePin(); });
      push(tag + ' csv', tableCsv()); push(tag + ' table', perfTable());
    });
  }
  for (const m of CURVES.models) step('hidden ' + m.id, () => {
    PS.m = m.id; PS.sel = {}; PS.rsel = {}; PS.hi = {}; PS.x = 'int90'; PS.y = defY(m.id); PS.lx = MET.int90.log; PS.ly = MET[PS.y].log; PS.par = true; PS.sort = null;
    renderPerf(); const ks = cfgsOf(m.id).map(cfgKey);
    cfgLeg(ks[0], false, false); push('hi ' + m.id, $('view').innerHTML + $('pchart').innerHTML + ' ' + perfHash());
    cfgLeg(ks[0], true, false); push('hide1 ' + m.id, $('view').innerHTML + $('pchart').innerHTML + ' ' + perfHash());
    PS.sel[m.id] = new Set(); PS.rsel[m.id] = new Set(); renderPerf(); push('none ' + m.id, $('view').innerHTML + $('pchart').innerHTML);
    PS.sel = {}; PS.rsel = {}; PS.hi = {};
  });
  step('more', () => { location.hash = 't=more'; frame('more'); push('more view', $('view').innerHTML); });
  step('scene', () => { location.hash = 't=scene'; frame('scene'); push('scene view', $('view').innerHTML); for (const mid of Object.keys(PD.cards)) PD.cards[mid].panels.forEach((pn, i) => push('scene chart ' + mid + i, $('pdc' + mid + i).innerHTML)); });
  for (const om of Object.keys(ROOF_LAYOUTS)) step('opt ' + om, () => {
    location.hash = 't=opt&om=' + om; frame('opt ' + om); push('opt view ' + om, $('view').innerHTML);
    for (const id of arg.ids) if ($(id).innerHTML) push('opt ' + om + ' #' + id, $(id).innerHTML);
    const pts = rdPts(), pf = rdPareto(pts); pts.forEach((d, i) => { push('opt tip ' + om + i, rdTip(d, false)); push('opt tip F ' + om + i, rdTip(d, true)); });
  });
  step('perf tab', () => { location.hash = 't=perf&pm=dsv41'; frame('perf'); });
  return {O, E, EN: typeof EN === 'object' ? EN : null};
}
const [livePath, newPath, outdir] = process.argv.slice(2), ids = [...new Set([...fs.readFileSync(newPath, 'utf8').matchAll(/id="([a-z]+)"/gi)].map((m) => m[1]))].filter((i) => /^rd|^opt|roof/i.test(i));
let fails = 0; const fail = (...a) => { fails++; if (fails <= 60) console.log('FAIL', ...a); };
const run = (path, opt) => { const P = makePage(path, opt); const r = P.run(driver, {ids}); for (const e of r.E) fail(path.split('/').slice(-2).join('/'), opt.hash || '', e); return {P, ...r}; };
for (const width of [0, 300]) {
  const W = width ? {width, vw: 360} : {}, label = width ? 'phone' : 'desktop';
  const live = run(livePath, {...W}), zh = run(newPath, {...W, hash: 'lang=zh'}), en = run(newPath, {...W});
  // --- Chinese = live
  let same = 0, diff = 0; const strip = (s) => s.replace(/&(amp;)?lang=zh/g, '');
  if (live.O.length !== zh.O.length) fail(label, 'number of outputs', live.O.length, zh.O.length);
  live.O.forEach(([l, s], i) => { const [l2, s2] = zh.O[i] || []; if (l === l2 && s === strip(s2)) same++; else { diff++; if (diff <= 5) { let k = 0; const b = strip(s2 || ''); while (k < s.length && s[k] === b[k]) k++; fail(label, 'zh differs', l, l2, '\n   live:', JSON.stringify(s.slice(Math.max(0, k - 60), k + 120)), '\n   new: ', JSON.stringify(b.slice(Math.max(0, k - 60), k + 120))); } } });
  console.log(label, '| Chinese mode against the live page: same', same, 'different', diff);
  // --- English
  const CJK = /[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]/, BAD = /NaN|undefined|Infinity|\[object |null"|seed/i; let cjk = 0, bad = 0, nums = 0, numd = 0; const left = new Map(), lab = new Map();
  const keys = Object.keys(en.EN).sort((a, b) => b.length - a.length), E1 = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const NUM = /\d+(?:[.,]\d+)*/g, parts = (s) => { const tips = [...s.matchAll(/(?:data-tip|aria-label|title)="([^"]*)"/g)].map((m) => m[1]).join(' \u0001 '); return (s.replace(/<[^>]+>/g, ' ') + ' \u0001 ' + tips).replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/<[^>]+>/g, ' ').replace(/&lt;[^&]*&gt;/g, ' ').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&'); };
  const cache = new Map();
  en.O.forEach(([l, s], i) => {
    if (CJK.test(s)) { cjk++; const t = parts(s); for (const m of t.matchAll(/[^\u0001<>]{0,40}[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef][^\u0001<>]{0,60}/g)) { const k = m[0].trim(); if (!left.has(k)) left.set(k, l); } if (!/[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]/.test(t)) left.set('(in markup) ' + s.slice(s.search(CJK) - 60, s.search(CJK) + 30), l); }
    if (BAD.test(s)) { bad++; if (bad <= 5) fail(label, 'en bad token', l, s.slice(Math.max(0, s.search(BAD) - 80), s.search(BAD) + 40)); }
    let z = strip(zh.O[i][1]), key = z; if (cache.has(z)) z = cache.get(z); else { let t = parts(z); if (/[\u4e00-\u9fff]/.test(t)) for (const k of keys) if (t.includes(k)) t = t.split(k).join(en.EN[k]); cache.set(key, t); z = t; }
    const a = (z.match(NUM) || []).sort().join(' '), b = (parts(s).match(NUM) || []).sort().join(' ');
    if (a === b) nums++; else { numd++; const A = a.split(' '), B = b.split(' '), only = (x, y) => { const c = {}; y.forEach((v) => c[v] = (c[v] || 0) + 1); return x.filter((v) => !(c[v]-- > 0)); }; const w = 'zh only [' + only(A, B).join(' ') + '] en only [' + only(B, A).join(' ') + ']'; if (!lab.has(w)) lab.set(w, []); lab.get(w).push(l); }
  });
  console.log(label, '| English mode: outputs', en.O.length, '| with Chinese left', cjk, '| bad tokens', bad, '| same numbers as in Chinese', nums, 'not', numd);
  for (const [k, l] of [...left].slice(0, 80)) fail(label, 'Chinese left in', l + ':', JSON.stringify(k));
  for (const [w, ls] of [...lab].slice(0, 40)) console.log('  numbers:', w, '|', ls.length, 'outputs, first', ls[0]);
  if (outdir && !width) { fs.writeFileSync(outdir + '/zh.json', JSON.stringify(zh.O)); fs.writeFileSync(outdir + '/en.json', JSON.stringify(en.O)); }
}
console.log('RESULT:', fails, 'failure(s)');
