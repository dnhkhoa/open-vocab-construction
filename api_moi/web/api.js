// Lớp nối với server. Nếu API trả JSON khác, chỉ sửa hàm adapt().
window.Api = (() => {
  const C = window.CONFIG;
  const get = (s, k) => { try { return s.getItem(k) || '' } catch { return '' } };
  const set = (s, k, v) => { try { v ? s.setItem(k, v) : s.removeItem(k) } catch {} };
  const api = {
    base: () => (get(localStorage, 'api') || C.API_BASE).replace(/\/+$/, ''),
    key: () => get(sessionStorage, 'key'),           // khóa chỉ giữ trong tab đang mở
    save(base, key) { set(localStorage, 'api', base); set(sessionStorage, 'key', key) },
    ready: () => !!api.base(),
  };

  async function call(path, opt = {}, signal, ms = C.TIMEOUT_MS, base = api.base(), key = api.key()) {
    const ctl = new AbortController(), t = setTimeout(() => ctl.abort('timeout'), ms);
    signal?.addEventListener('abort', () => ctl.abort('cancel'));
    try {
      const r = await fetch(base + path, { ...opt, signal: ctl.signal,
        headers: { ...C.HEADERS, ...(key && { Authorization: 'Bearer ' + key }) } });
      if (!r.ok) throw new Error((await r.json().catch(() => null))?.error || (r.status === 401 || r.status === 403 ? 'The access key is not correct.' : `The server returned error ${r.status}.`));
      return await r.json().catch(() => { throw new Error('The server did not return JSON.') });
    } catch (e) {
      if (ctl.signal.aborted) throw new Error(ctl.signal.reason === 'timeout' ? 'The server took too long to respond.' : 'cancel');
      if (e instanceof TypeError) throw new Error(window.claude
        ? 'The claude.ai preview cannot call the API. Use the downloaded copy.'
        : 'Could not connect. Check the connection window, the address and the server.');
      throw e;
    } finally { clearTimeout(t) }
  }

  const num = v => Number.isFinite(+v) ? +v : 0;
  const state = v => ['ok', 'missing', 'unknown'].includes(v) ? v : 'unknown';
  // Đưa JSON của server về đúng dạng giao diện dùng, theo tọa độ của ảnh đang hiển thị.
  function adapt(j, w, h) {
    const iw = num(j?.image?.width) || w, ih = num(j?.image?.height) || h;
    if (!Array.isArray(j?.persons) || !Array.isArray(j?.detections)) throw new Error('The JSON has no persons or detections.');
    if (Math.abs(iw / ih - w / h) > .02) throw new Error('The photo size from the server does not match (check EXIF rotation).');
    const kx = w / iw, ky = h / ih;
    const box = b => { if (!Array.isArray(b) || b.length !== 4) throw new Error('The JSON has an invalid box.'); return [num(b[0]) * kx, num(b[1]) * ky, num(b[2]) * kx, num(b[3]) * ky] };
    const mask = m => !m?.length ? [] : (Array.isArray(m[0][0]) ? m : [m]).map(p => p.map(q => [num(q[0]) * kx, num(q[1]) * ky]));
    return {
      image: { width: w, height: h },
      persons: j.persons.map((p, i) => ({ id: String(p.id ?? i), box: box(p.box), score: num(p.score),
        hardhat: state(p.hardhat), vest: state(p.vest), priority: !!p.priority, reason: String(p.reason ?? '') })),
      detections: j.detections.map((d, i) => ({ id: String(d.id ?? i), label: String(d.label ?? ''), score: num(d.score),
        box: box(d.box), person_id: d.person_id == null ? null : String(d.person_id), mask: mask(d.mask) })),
      model: String(j.model ?? ''), ms: num(j.timing_ms),
    };
  }

  return Object.assign(api, { adapt,
    health: (base, key) => call(C.HEALTH, {}, null, 8000, base.replace(/\/+$/, ''), key),
    async analyze({ file, w, h, prompts, profile, masks }, signal) {
      const f = new FormData();
      f.append('image', file, file.name || 'image.jpg');
      f.append('profile', profile);
      f.append('prompts', JSON.stringify(prompts));
      f.append('masks', String(masks));
      return adapt(await call(C.ANALYZE, { method: 'POST', body: f }, signal), w, h);
    } });
})();
