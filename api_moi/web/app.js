{
const $ = id => document.getElementById(id), C = window.CONFIG;
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt()};`);
const NAMES = { person: 'Person', hardhat: 'Hard hat', no_hardhat: 'No hard hat', vest: 'Safety vest', no_vest: 'No safety vest', boots: 'Boots', gloves: 'Gloves', goggles: 'Goggles', mask: 'Face mask', no_mask: 'No face mask', safety_cone: 'Safety cone', vehicle: 'Vehicle', truck: 'Truck', crane: 'Crane', excavator: 'Excavator', machinery: 'Machinery' };
const VIEWS = [['review', 'To review'], ['people', 'Everyone'], ['objects', 'Objects']];
const S = { src: null, file: null, w: 0, h: 0, name: '', res: null, sample: null, sel: null, view: 'review', mask: false, profile: C.PROFILES[0].id, review: {}, err: '', busy: false, zoom: false };
let job = 0, ctl = null, toastT = 0, blobUrl = '', saver = null;

const name = l => NAMES[l] || l.replace(/_/g, ' ');
const status = p => p.hardhat === 'missing' || p.vest === 'missing' ? 'missing' : p.hardhat === 'unknown' || p.vest === 'unknown' ? 'unknown' : 'ok';
const text = p => {
  const m = [p.hardhat === 'missing' && 'hard hat', p.vest === 'missing' && 'safety vest'].filter(Boolean);
  const u = [p.hardhat === 'unknown' && 'hard hat', p.vest === 'unknown' && 'safety vest'].filter(Boolean);
  return m.length ? 'Possibly missing ' + m.join(' and ') : u.length ? 'Unclear: ' + u.join(' and ') : 'Hard hat and vest on';
};
const rank = p => status(p) === 'missing' ? (p.priority ? 0 : 1) : status(p) === 'unknown' ? 2 : 3;
const people = () => (S.res?.persons || []).map((p, i) => ({ ...p, n: i + 1 })).sort((a, b) => rank(a) - rank(b) || a.n - b.n);
const shown = () => S.view === 'review' ? people().filter(p => status(p) !== 'ok') : people();
const prompts = () => [...new Set($('prompt').value.split(/[,;\n]/).map(s => s.trim()).filter(Boolean))];

function toast(t) { $('toast').textContent = t; $('toast').hidden = false; clearTimeout(toastT); toastT = setTimeout(() => $('toast').hidden = true, 4500) }

// ---------- hiển thị ----------
function fit() {
  if (!S.w || $('work').hidden) return;
  const c = $('canvas'), small = matchMedia('(max-width:860px)').matches, W = c.clientWidth;
  const H = small ? Math.min(W * S.h / S.w, innerHeight * .62) : c.clientHeight;
  const k = Math.min(W / S.w, H / S.h);
  c.style.height = small ? H + 'px' : '';
  // phóng tới vật đang chọn; đổi kích thước thật nên nét khung và nhãn không bị phóng theo
  const b = S.zoom && S.sel && target()?.box; let K = k, x = 0, y = 0;
  if (b) {
    K = Math.max(k, Math.min(k * 8, W / Math.max(1, (b[2] - b[0]) * 1.5), H / Math.max(1, (b[3] - b[1]) * 1.35)));
    const lim = (v, m) => Math.max(-m, Math.min(m, v));
    x = lim((S.w / 2 - (b[0] + b[2]) / 2) * K, Math.max(0, (S.w * K - W) / 2));
    y = lim((S.h / 2 - (b[1] + b[3]) / 2) * K, Math.max(0, (S.h * K - H) / 2));
  }
  const p = $('photo').style;
  p.width = S.w * K + 'px'; p.height = S.h * K + 'px'; p.transform = `translate(calc(-50% + ${x}px),calc(-50% + ${y}px))`;
  $('zoomout').hidden = !(K > k * 1.01);
}
const target = () => [...S.res?.persons || [], ...S.res?.detections || []].find(o => o.id === S.sel);
const pos = b => `left:${b[0] / S.w * 100}%;top:${b[1] / S.h * 100}%`;
const rect = (b, c) => `<rect class="${c}" x="${b[0]}" y="${b[1]}" width="${Math.max(0, b[2] - b[0])}" height="${Math.max(0, b[3] - b[1])}" rx="${S.w / 400}"/>`;

function overlay() {
  const o = $('over'); o.setAttribute('viewBox', `0 0 ${S.w || 1} ${S.h || 1}`);
  let g = '', t = '';
  if (S.res && S.view === 'objects') {
    const area = d => (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]);
    for (const d of [...S.res.detections].sort((a, b) => area(b) - area(a))) {   // vật nhỏ nằm trên để bấm được
      if (d.label === 'person') continue;
      const dim = S.sel && S.sel !== d.id ? ' dim' : '', c = d.label.startsWith('no_') ? ' missing' : '';
      if (S.mask) g += d.mask.map(m => `<polygon class="m${c}${dim}" points="${m.map(q => q.join()).join(' ')}"/>`).join('');
      g += rect(d.box, 'halo' + dim) + rect(d.box, 'b' + c + dim);
      t += `<button class="hit" tabindex="-1" aria-hidden="true" title="${esc(name(d.label))}" data-id="${esc(d.id)}" style="${pos(d.box)};width:${(d.box[2] - d.box[0]) / S.w * 100}%;height:${(d.box[3] - d.box[1]) / S.h * 100}%"></button>`;
      if (S.sel === d.id) t += `<span class="${c}${d.box[1] < S.h * .05 ? ' in' : ''}" style="${pos(d.box)}">${esc(name(d.label))}</span>`;
    }
  } else if (S.res) {
    for (const p of shown().reverse()) {
      const st = status(p), dim = S.sel && S.sel !== p.id ? ' dim' : '';
      if (S.mask) for (const d of S.res.detections) if (d.person_id === p.id && d.label === 'person') g += d.mask.map(m => `<polygon class="m ${st}${dim}" points="${m.map(q => q.join()).join(' ')}"/>`).join('');
      g += rect(p.box, 'halo' + dim) + rect(p.box, `b ${st}${dim}`);
      const lab = S.sel === p.id ? `${p.n}. ${text(p)}` : p.n;
      t += `<button class="hit" tabindex="-1" aria-hidden="true" data-id="${esc(p.id)}" style="${pos(p.box)};width:${(p.box[2] - p.box[0]) / S.w * 100}%;height:${(p.box[3] - p.box[1]) / S.h * 100}%"></button>`
        + `<span data-id="${esc(p.id)}" class="${st}${dim}${p.box[1] < S.h * .05 ? ' in' : ''}" style="${pos(p.box)};cursor:pointer">${esc(lab)}</span>`;
    }
  }
  o.innerHTML = g; $('tags').innerHTML = t;
  // giữ nhãn dài không tràn mép phải
  for (const e of $('tags').querySelectorAll('span')) { const x = e.offsetLeft + e.offsetWidth - $('photo').clientWidth; if (x > 0) e.style.left = Math.max(0, e.offsetLeft - x) + 'px' }
}

function crop(b) {
  const s = Math.min(Math.max(b[2] - b[0], (b[3] - b[1]) * .5) * 1.15, S.w, S.h), k = 56 / s;
  const x = Math.min(Math.max(0, (b[0] + b[2]) / 2 - s / 2), S.w - s), y = Math.min(Math.max(0, b[1] - s * .06), S.h - s);
  return `background-size:${S.w * k}px ${S.h * k}px;background-position:${-x * k}px ${-y * k}px`;
}
const DONE = { yes: 'Confirmed', no: 'False alarm' };

function list() {
  const L = $('list'), top = L.scrollTop;
  if (!S.res) {
    L.innerHTML = S.busy ? '' : `<div class="none">${esc(S.err || 'Connect the model to analyze this photo.')}<button class="main" data-act="${S.err && Api.ready() ? 'retry' : 'connect'}">${S.err && Api.ready() ? 'Try again' : 'Connect'}</button></div>`;
    return;
  }
  if (S.view === 'objects') {
    const d = S.res.detections.filter(d => d.label !== 'person').sort((a, b) => b.score - a.score);
    L.innerHTML = d.map(d => `<div class="row${S.sel === d.id ? ' on' : ''}"><button data-id="${esc(d.id)}" aria-pressed="${S.sel === d.id}"><span class="crop" style="${crop(d.box)}"></span><b>${esc(name(d.label))}</b><span class="pill">${Math.round(d.score * 100)}%</span></button></div>`).join('') || '<p class="none">No objects found.</p>';
  } else {
    L.innerHTML = shown().map(p => {
      const st = status(p), on = S.sel === p.id, r = S.review[p.id];
      return `<div class="row${on ? ' on' : ''}"><button data-id="${esc(p.id)}" aria-expanded="${on}"><span class="crop" style="${crop(p.box)}"></span><span><b>Person ${p.n}</b><small class="${st}">${text(p)}</small></span><span class="pill">${r ? DONE[r] : p.priority ? 'Priority' : ''}</span></button>`
        + (on && st !== 'ok' ? `<div class="more">${p.reason ? `<p>${esc(p.reason)}</p>` : ''}${st === 'missing' ? `<div><button data-r="yes" aria-pressed="${r === 'yes'}">Correct</button><button data-r="no" aria-pressed="${r === 'no'}">False alarm</button></div>` : ''}</div>` : '') + '</div>';
    }).join('') || `<p class="none">${S.res.persons.length ? 'No one needs review.' : 'No people found in this photo.'}</p>`;
  }
  L.scrollTop = top;
  if (S.src) for (const e of L.querySelectorAll('.crop')) e.style.backgroundImage = `url("${S.src}")`;
}

const seg = (el, items, cur) => $(el).innerHTML = items.map(([v, n]) => `<button type="button" role="radio" aria-checked="${v === cur}" data-v="${v}">${n}</button>`).join('');

function render() {
  seg('view', VIEWS, S.view); seg('profile', C.PROFILES.map(p => [p.id, p.name]), S.profile);
  const all = S.res?.persons || [], n = all.filter(p => status(p) === 'missing').length, u = all.filter(p => status(p) === 'unknown').length;
  $('head').textContent = S.busy ? 'Analyzing' : !S.res ? (S.err ? 'Analysis failed' : 'Not connected') : n ? `${n} ${n > 1 ? 'people' : 'person'} possibly missing PPE` : u ? `${u} ${u > 1 ? 'people' : 'person'} unclear` : all.length ? 'No one flagged' : 'No people found';
  $('sub').textContent = S.res ? `Out of ${all.length} ${all.length === 1 ? 'person' : 'people'}. Needs human confirmation.` : S.name;
  $('view').hidden = !S.res;
  $('mask').disabled = !S.res?.detections.some(d => d.mask.length); $('mask').setAttribute('aria-pressed', S.mask);
  $('jpg').disabled = $('json').disabled = !S.res;
  $('jpg').hidden = $('json').hidden = !!window.claude && !saver;
  $('busy').hidden = !S.busy; $('go').disabled = S.busy;
  const c = $('conn'); c.className = 'conn' + (Api.ready() ? (S.err ? ' bad' : ' on') : '');
  c.lastElementChild.textContent = S.sample !== null && !$('work').hidden ? 'Sample data' : Api.ready() ? (S.err ? 'Connection error' : 'API set') : 'API not connected';
  if (S.sample !== null && !$('work').hidden) c.className = 'conn';
  list(); fit(); overlay();
}

function select(id) { S.sel = S.sel === id ? null : id; S.zoom = !!S.sel; render(); $('list').querySelector('.on')?.scrollIntoView({ block: 'nearest' }) }

// ---------- mở ảnh ----------
function show() { $('start').hidden = true; $('work').hidden = false; $('img').src = S.src; render(); fit(); overlay() }
function reset(o) { ctl?.abort(); job++; Object.assign(S, { res: null, sel: null, review: {}, err: '', view: 'review', mask: false, busy: false, sample: null, file: null, zoom: false }, o) }

function openSample(i) {
  const s = SAMPLES[i], r = s.result;
  reset({ src: s.src, name: s.name, sample: i, w: r.image.width, h: r.image.height, res: Api.adapt(r, r.image.width, r.image.height) });
  if (!shown().length) S.view = 'people';
  const f = shown()[0]; if (f && status(f) === 'missing') S.sel = f.id;
  show();
}
function openFile(f) {
  if (!f) return;
  if (!/^image\/(jpeg|png|webp)$/.test(f.type)) return toast('Only JPG, PNG or WebP photos are supported.');
  if (f.size > C.MAX_MB * 1048576) return toast(`The photo is larger than ${C.MAX_MB} MB.`);
  const url = URL.createObjectURL(f), im = new Image();
  im.onerror = () => { URL.revokeObjectURL(url); toast('This photo could not be read.') };
  im.onload = () => {
    if (blobUrl) URL.revokeObjectURL(blobUrl); blobUrl = url;
    reset({ src: url, file: f, name: f.name, w: im.naturalWidth, h: im.naturalHeight });
    show(); if (Api.ready()) analyze();
  };
  im.src = url;
}
// SVG mẫu phải đổi sang JPEG trước khi gửi cho mô hình
async function raster() {
  if (S.file) return S.file;
  const c = document.createElement('canvas'); c.width = S.w; c.height = S.h;
  await $('img').decode(); c.getContext('2d').drawImage($('img'), 0, 0, S.w, S.h);
  return new File([await new Promise(r => c.toBlob(r, 'image/jpeg', .95))], 'sample.jpg', { type: 'image/jpeg' });
}
async function analyze() {
  if (!Api.ready()) { toast('Connect the API to analyze.'); return }
  ctl?.abort(); ctl = new AbortController(); const me = ++job;
  Object.assign(S, { busy: true, err: '', res: null, sel: null, review: {}, sample: null, mask: false }); render();
  try {
    const file = await raster(); if (me !== job) return;
    const res = await Api.analyze({ file, w: S.w, h: S.h, prompts: prompts(), profile: S.profile, masks: true }, ctl.signal);
    if (me !== job) return;
    S.res = res; S.view = shown().length ? 'review' : 'people';
    if (S.view !== 'objects' && !res.persons.length && res.detections.length) S.view = 'objects';
  } catch (e) { if (me !== job) return; S.err = e.message }
  S.busy = false; render();
}

// ---------- tải kết quả ----------
async function save(fn, blob) {
  try {
    if (window.claude) return void await saver.save({ filename: fn, data: blob });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = fn; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  } catch { toast('The file could not be downloaded.') }
}
const fname = () => (S.name.replace(/\.[^.]+$/, '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/gi, 'd').replace(/[^\w-]+/g, '-') || 'photo') + '-result';
async function saveJpg() {
  const c = document.createElement('canvas'), x = c.getContext('2d'), k = Math.max(S.w, S.h) / 1200; c.width = S.w; c.height = S.h;
  await $('img').decode(); x.drawImage($('img'), 0, 0, S.w, S.h);
  x.font = `600 ${16 * k}px "Be Vietnam Pro",sans-serif`; x.textBaseline = 'middle';
  const lab = (t, X, Y, bg, fg) => { const w = x.measureText(t).width + 16 * k; X = Math.max(0, Math.min(X, S.w - w)); Y = Math.max(0, Y); x.fillStyle = bg; x.fillRect(X, Y, w, 26 * k); x.fillStyle = fg; x.fillText(t, X + 8 * k, Y + 14 * k) };
  for (const p of people().reverse()) {
    const m = status(p) === 'missing', b = p.box, no = S.review[p.id] === 'no'; x.setLineDash(status(p) === 'unknown' ? [8 * k, 6 * k] : []);
    x.lineWidth = 3 * k; x.strokeStyle = m && !no ? '#ff3d0a' : '#fff'; x.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    lab(m ? `${p.n}. ${no ? 'False alarm' : text(p)}` : String(p.n), b[0], b[1] - 26 * k, m && !no ? '#d9340b' : '#fff', m && !no ? '#fff' : '#171614');
  }
  if (S.sample !== null) lab('Sample data', 0, S.h - 26 * k, '#ffc814', '#171614');
  c.toBlob(b => save(fname() + '.jpg', b), 'image/jpeg', .92);
}
function saveJson() {
  const o = { sample_data: S.sample !== null, image_name: S.name, note: 'Results are suggestions and need human confirmation.', ...S.res, persons: S.res.persons.map(p => ({ ...p, review: { yes: 'confirmed', no: 'false_alarm' }[S.review[p.id]] || null })) };
  save(fname() + '.json', new Blob([JSON.stringify(o, null, 2)], { type: 'application/json' }));
}

// ---------- sự kiện ----------
const pick = () => { $('file').value = ''; $('file').click() };
$('pick').onclick = $('other').onclick = pick; $('file').onchange = e => openFile(e.target.files[0]);
$('try').onclick = () => openSample(0);
$('home').onclick = () => { reset({}); $('work').hidden = true; $('start').hidden = false; render() };
$('ask').onsubmit = e => { e.preventDefault(); analyze() };
$('view').onclick = e => { const v = e.target.dataset.v; if (v) { S.view = v; S.sel = null; render() } };
$('profile').onclick = e => { const v = e.target.dataset.v; if (v) { S.profile = v; render() } };
for (const id of ['view', 'profile']) $(id).onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!d) return; const b = [...$(id).children], i = (b.indexOf(document.activeElement) + d + b.length) % b.length; b[i].click(); $(id).children[i].focus() };
$('mask').onclick = () => { S.mask = !S.mask; render() }; $('jpg').onclick = saveJpg; $('json').onclick = saveJson;
$('list').onclick = e => {
  const r = e.target.closest('[data-r]'), a = e.target.closest('[data-act]'), b = e.target.closest('[data-id]');
  if (a) return a.dataset.act === 'retry' ? analyze() : openCfg();
  if (r) { const v = r.dataset.r; S.review[S.sel] = S.review[S.sel] === v ? null : v; render(); $('list').querySelector(`[data-r=${v}]`)?.focus(); return }
  if (b) { const id = b.dataset.id; select(id); [...$('list').querySelectorAll('[data-id]')].find(x => x.dataset.id === id)?.focus({ preventScroll: true }) }
};
$('canvas').onclick = e => { const b = e.target.closest('[data-id]'); if (b) select(b.dataset.id); else if (S.sel) select(S.sel) };
$('photo').addEventListener('transitionend', () => overlay());
addEventListener('keydown', e => {
  if ($('work').hidden || $('dlg').open || /INPUT/.test(e.target.tagName) || !S.res) return;
  if (e.key === 'Escape' && S.sel) select(S.sel);
  const d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (!d || S.view === 'objects') return;
  const l = shown(); if (!l.length) return; e.preventDefault();
  const i = l.findIndex(p => p.id === S.sel), n = l[i < 0 ? (d > 0 ? 0 : l.length - 1) : (i + d + l.length) % l.length]; if (n.id !== S.sel) select(n.id);
});
addEventListener('paste', e => { const f = [...e.clipboardData.files][0]; if (f) openFile(f) });
let drag = 0;
addEventListener('dragenter', e => { if (e.dataTransfer?.types.includes('Files')) { drag++; $('drop').hidden = false } });
addEventListener('dragleave', () => { if (--drag <= 0) { drag = 0; $('drop').hidden = true } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => { e.preventDefault(); drag = 0; $('drop').hidden = true; openFile(e.dataTransfer.files[0]) });

function openCfg() { $('url').value = Api.base(); $('key').value = Api.key(); $('msg').textContent = ''; $('dlg').showModal() }
$('conn').onclick = openCfg; $('close').onclick = () => $('dlg').close();
$('off').onclick = () => { Api.save('', ''); $('dlg').close(); openSample(0) };
$('cfg').onsubmit = async e => {
  e.preventDefault(); const u = $('url').value.trim(), k = $('key').value.trim();
  if (!u) return $('msg').textContent = 'Enter the API address.';
  $('save').disabled = true; $('msg').textContent = '';
  try { await Api.health(u, k); Api.save(u, k); $('dlg').close(); S.err = ''; render(); toast('Connected.'); if (S.file && !S.res && !$('work').hidden) analyze() }
  catch (x) { $('msg').textContent = x.message } finally { $('save').disabled = false }
};
try { $('prompt').value = sessionStorage.getItem('prompt') || '' } catch {}
$('prompt').oninput = () => { try { sessionStorage.setItem('prompt', $('prompt').value) } catch {} };
const ro = new ResizeObserver(() => { fit(); overlay() }); ro.observe($('canvas')); addEventListener('resize', fit);
window.claude?.use?.('downloads').then(d => { saver = d; render() });
render();
}
