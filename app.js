(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const api = async (url, opts = {}) => {
    const r = await fetch(url, { headers: { 'Content-Type': 'application/json' }, ...opts });
    if (r.status === 401) { location.href = '/login'; throw new Error('signed out'); }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || `Error ${r.status}`);
    return j;
  };
  const ago = t => {
    const s = Date.now() / 1000 - t;
    if (s < 60) return 'just now';
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
    return new Date(t * 1000).toLocaleDateString();
  };
  const pct = j => {
    if (j.status === 'done' || j.status === 'review') return 100;
    if (j.status === 'saving' && j.photo_count) return 90 + 10 * (j.saved_count / j.photo_count);
    if (j.sets_total) return 8 + 82 * (j.sets_done / j.sets_total);
    return j.status === 'downloading' ? 4 : 2;
  };

  // ------------------------------------------------------------ tabs
  $$('.tab').forEach(t => t.onclick = () => {
    $$('.tab').forEach(x => x.classList.toggle('active', x === t));
    $$('.tab-body').forEach(b => b.classList.toggle('hidden', b.dataset.body !== t.dataset.tab));
  });

  // ------------------------------------------------------------ status / jobs list
  let status = null;
  async function refresh() {
    try { status = await api('/api/status'); } catch { return; }
    renderPills(status.accounts || []);
    updateCompany();
    renderJobs(status.jobs);
    if (current) loadJob(current, true);
  }

  // one pill per company Dropbox (HSH, CR8LA): connect, or click twice to disconnect
  function renderPills(accounts) {
    const box = $('#dbx-pills');
    for (const a of accounts) {
      let pill = box.querySelector(`[data-acct="${a.id}"]`);
      if (!pill) {
        if (!box.querySelector('[data-acct]')) box.innerHTML = '';
        pill = document.createElement('span'); pill.dataset.acct = a.id; box.appendChild(pill);
      }
      if (pill.dataset.armed) continue;
      if (!a.configured) {
        pill.className = 'pill'; pill.textContent = `${a.label}: Dropbox not set up`; pill.onclick = null;
      } else if (a.connected) {
        pill.className = 'pill ok'; pill.textContent = `${a.label} Dropbox ✓`;
        pill.title = a.account_name + ' · click to disconnect';
        pill.onclick = async () => {
          if (pill.dataset.armed) { await api('/api/dropbox/disconnect', { method: 'POST', body: JSON.stringify({ account: a.id }) });
            delete pill.dataset.armed; refresh(); return; }
          pill.dataset.armed = '1'; pill.textContent = `Disconnect ${a.label}?`;
          setTimeout(() => { delete pill.dataset.armed; refresh(); }, 4000);
        };
      } else {
        pill.className = 'pill action'; pill.textContent = `Connect ${a.label}`; pill.title = '';
        pill.onclick = () => { location.href = `/dropbox/connect?account=${a.id}`; };
      }
    }
  }
  const TAGS = { hsh: 'HsHProd', cr8la: 'CR8LA' };
  const company = () => ($('input[name=company]:checked') || {}).value || 'hsh';
  function updateCompany() {
    const c = company(), a = (status?.accounts || []).find(x => x.id === c);
    $$('.tag-name').forEach(el => { el.textContent = TAGS[c] || 'HsHProd'; });
    const label = c === 'cr8la' ? 'CR8LA' : 'HSH';
    $('#company-hint').textContent = a && !a.connected ? `Connect the ${label} Dropbox first (button at the top)` : `Uses the ${label} Dropbox`;
  }
  try { const saved = localStorage.getItem('hsh-company'); if (saved) { const r = $(`input[name=company][value="${saved}"]`); if (r) r.checked = true; } } catch {}
  $$('input[name=company]').forEach(r => r.onchange = () => { try { localStorage.setItem('hsh-company', company()); } catch {} updateCompany(); });
  updateCompany();

  function renderJobs(jobs) {
    const el = $('#jobs');
    if (!jobs.length) { el.innerHTML = '<p class="muted">No edits yet. Paste a Dropbox link above to start.</p>'; return; }
    el.innerHTML = jobs.map(j => {
      const thumb = j.cover ? `style="background-image:url('/jobs/${j.id}/after/${encodeURIComponent(j.cover)}.jpg')"` : '';
      const progress = ['done', 'error', 'review'].includes(j.status) ? '' : `<div class="progress"><div style="width:${pct(j)}%"></div></div>`;
      const line = j.status === 'done' ? `${j.photo_count} photos` :
        j.status === 'review' ? `Ready for review · ${j.approved_count} of ${j.photo_count} approved` : (j.message || j.status_label);
      return `<a class="job-card" href="#/job/${j.id}">
        <div class="thumb" ${thumb}>${j.cover ? '' : esc(j.status_label)}</div>
        <div class="info"><h3>${esc(j.name)}${j.account && j.account !== 'hsh' ? ` <span class="co-tag">${esc(j.account_label)}</span>` : ''}</h3>
          <div class="status ${j.status}">${esc(line)} · ${ago(j.created)}</div>${progress}</div></a>`;
    }).join('');
  }

  // ------------------------------------------------------------ new edit: dropbox
  $('#start-dbx').onclick = async () => {
    const msg = $('#dbx-msg'); msg.className = 'msg'; msg.textContent = 'Checking the link…';
    $('#start-dbx').disabled = true;
    try {
      const j = await api('/api/jobs', { method: 'POST', body: JSON.stringify({
        source: 'dropbox', link: $('#link').value, name: $('#name').value,
        per_set: +$('#per-set').value, sky_replace: $('#sky').value === '1', look: $('#look').value, save_to_dropbox: $('#save-dbx').checked, account: company() }) });
      msg.textContent = 'Started.'; $('#link').value = ''; $('#name').value = '';
      location.hash = `#/job/${j.id}`;
    } catch (e) { msg.className = 'msg err'; msg.textContent = e.message; }
    $('#start-dbx').disabled = false;
  };

  // ------------------------------------------------------------ new edit: upload
  let picked = [];
  const RAW = /\.(rw2|cr2|cr3|nef|nrw|arw|srf|sr2|raf|orf|dng|pef|rwl|3fr|iiq|erf|mef|mos|srw|x3f)$/i;
  const setFiles = list => {
    picked = [...list].filter(f => RAW.test(f.name));
    const gb = picked.reduce((a, f) => a + f.size, 0) / 1e9;
    $('#up-msg').className = 'msg';
    $('#up-msg').textContent = picked.length ? `${picked.length} RAW files (${gb.toFixed(1)} GB)` : 'No RAW files in that selection';
    $('#start-up').disabled = !picked.length;
  };
  $('#pick').onclick = e => { e.preventDefault(); $('#files').click(); };
  $('#files').onchange = e => setFiles(e.target.files);
  const drop = $('#drop');
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); setFiles(e.dataTransfer.files); };

  $('#start-up').onclick = async () => {
    const btn = $('#start-up'), msg = $('#up-msg'), bar = $('#up-progress');
    btn.disabled = true; bar.classList.remove('hidden');
    try {
      const job = await api('/api/jobs', { method: 'POST', body: JSON.stringify({
        source: 'upload', name: $('#up-name').value, per_set: +$('#up-per-set').value, sky_replace: $('#up-sky').value === '1', look: $('#up-look').value, account: company() }) });
      const total = picked.reduce((a, f) => a + f.size, 0); let sent = 0;
      for (let i = 0; i < picked.length; i++) {
        const fd = new FormData(); fd.append('files', picked[i]);
        msg.textContent = `Uploading ${i + 1} of ${picked.length}…`;
        const r = await fetch(`/api/jobs/${job.id}/upload`, { method: 'POST', body: fd });
        if (!r.ok) throw new Error(`Upload failed on ${picked[i].name}`);
        sent += picked[i].size; $('div', bar).style.width = `${100 * sent / total}%`;
      }
      await api(`/api/jobs/${job.id}/start`, { method: 'POST' });
      msg.textContent = 'Uploaded. Editing has started.'; picked = [];
      location.hash = `#/job/${job.id}`;
    } catch (e) { msg.className = 'msg err'; msg.textContent = e.message; btn.disabled = false; }
    bar.classList.add('hidden'); $('div', bar).style.width = '0';
  };

  // ------------------------------------------------------------ job page
  let current = null, shown = new Set(), cards = new Map();
  function baHTML(jid, name) {
    const n = encodeURIComponent(name);
    return `<img class="after" src="/jobs/${jid}/after/${n}.jpg" alt="Edited ${esc(name)}" loading="lazy">
      <img class="before" src="/jobs/${jid}/before/${n}.jpg" alt="Original ${esc(name)}" loading="lazy">
      <div class="handle"></div><span class="tag l">Before</span><span class="tag r">After</span>`;
  }
  function wireBA(el) {
    const set = x => {
      const r = el.getBoundingClientRect();
      const p = Math.max(0, Math.min(100, 100 * (x - r.left) / r.width));
      $('.before', el).style.clipPath = `inset(0 ${100 - p}% 0 0)`;
      $('.handle', el).style.left = `${p}%`;
    };
    let down = false;
    el.addEventListener('pointerdown', e => { if (e.target.closest('.zoom')) return; down = true; el.setPointerCapture(e.pointerId); set(e.clientX); });
    el.addEventListener('pointermove', e => { if (down) set(e.clientX); });
    el.addEventListener('pointerup', () => { down = false; });
  }

  async function loadJob(jid, quiet) {
    let j;
    try { j = await api(`/api/jobs/${jid}`); } catch (e) { if (!quiet) location.hash = '#/'; return; }
    if (current !== jid) return;
    $('#job-name').textContent = j.name;
    const st = j.status === 'done' ? `${j.photo_count} photos · from ${j.raw_count} RAWs` :
      j.status === 'review' ? `Ready for review · ${j.photo_count} photos from ${j.raw_count} RAWs` + (j.applying ? ` · ${j.applying}` : '') :
      j.status === 'error' ? `Stopped: ${j.error}` : (j.message || j.status_label);
    $('#job-status').textContent = st;
    $('#job-status').className = j.status === 'error' ? 'error' : 'muted';
    $('#job-progress').classList.toggle('hidden', ['done', 'error', 'review'].includes(j.status));
    job = j;
    const local = j.photos.filter(p => !p.in_dropbox);
    const canSend = j.save_to_dropbox && j.dropbox_dest;
    $('#review-bar').classList.toggle('hidden', !(j.status === 'review' && local.length));
    $('#review-count').textContent = `${j.approved_count} of ${j.photo_count} approved` + (j.saved_count ? ` · ${j.saved_count} already in Dropbox` : '');
    const toSend = local.filter(p => p.approved).length;
    $('#send-approved').classList.toggle('hidden', !canSend);
    $('#send-approved').disabled = !toSend || !!j.applying;
    $('#send-approved').textContent = toSend ? `Send ${toSend} approved to ${j.account_label} Dropbox` : `Send approved to ${j.account_label} Dropbox`;
    $('#approve-all').disabled = local.every(p => p.approved) || !!j.applying;
    $('#job-progress div').style.width = `${pct(j)}%`;
    $('#job-zip').classList.toggle('hidden', !j.local_count);
    $('#job-zip').href = `/jobs/${j.id}/download.zip`;
    $('#job-retry').classList.toggle('hidden', !(j.status === 'error' || (j.status === 'done' && j.save_error)));
    $('#job-dest').textContent = !j.dropbox_dest || !j.save_to_dropbox ? '' :
      j.save_error ? `Could not save to Dropbox, so the photos are kept here (use Download all). Reason: ${j.save_error}` :
      j.status === 'review' && !j.saved_count ? `Approved photos will be saved to the ${j.account_label} Dropbox: ${j.dropbox_dest}/` :
      `${j.saved_count} of ${j.sets_total || j.photo_count} saved to the ${j.account_label} Dropbox: ${j.dropbox_dest}/`;
    const failed = $('#job-failed');
    $('#job-failed-box').classList.toggle('hidden', !j.failed.length);
    if (j.failed.length) {
      // group the photos by reason, so the team sees why
      const why = e => /free space/i.test(e) ? 'the server ran out of disk space' : (e || 'unknown error');
      const groups = {};
      j.failed.forEach(f => { const k = why(f.error); (groups[k] = groups[k] || []).push(f.name); });
      failed.textContent = Object.entries(groups).map(([k, n]) => `Could not edit ${n.length} (${k}): ${n.join(', ')}`).join('  ·  ');
    } else failed.textContent = '';
    $('#retry-failed').classList.toggle('hidden', !(j.failed.length && j.source === 'dropbox' && ['review', 'done'].includes(j.status)));
    const gal = $('#gallery');
    for (const p of j.photos) {
      let card = cards.get(p.name);
      if (!card) {
        shown.add(p.name);
        card = document.createElement('div');
        card.className = 'photo';
        card.innerHTML = `<div class="ba">${baHTML(j.id, p.name)}<button class="zoom">Enlarge</button></div><div class="meta"></div>`;
        gal.appendChild(card);
        cards.set(p.name, card);
        card.dataset.adj = JSON.stringify(p.adjust || {});
        wireBA($('.ba', card));
        $('.zoom', card).onclick = e => { e.stopPropagation(); openViewer(j.id, p.name); };
      }
      const adjKey = JSON.stringify(p.adjust || {});
      if (card.dataset.adj !== adjKey) {  // adjusted since last shown: reload the after preview
        card.dataset.adj = adjKey;
        $('.after', card).src = `/jobs/${j.id}/after/${encodeURIComponent(p.name)}.jpg?v=${Date.now()}`;
      }
      const review = j.status === 'review' && !p.in_dropbox && !j.applying;
      const n = encodeURIComponent(p.name);
      const meta = `<span class="muted name">${esc(p.name)} · ${p.frames.length} bracket${p.frames.length === 1 ? '' : 's'}</span>
        <span class="tools">${Object.keys(p.adjust || {}).length ? '<span class="badge adj">Adjusted</span>' : ''}
        ${p.in_dropbox ? '<span class="badge">In Dropbox</span>' : `<a href="/jobs/${j.id}/full/${n}.jpg">Download</a>`}
        ${review ? `<button class="btn small adjust-btn">Adjust</button>
          <button class="btn small approve ${p.approved ? 'on' : ''}">${p.approved ? '✓ Approved' : 'Approve'}</button>` : ''}</span>`;
      const m = $('.meta', card);
      if (m.dataset.html !== meta) {
        m.dataset.html = meta; m.innerHTML = meta;
        const ab = $('.adjust-btn', m), ap = $('.approve', m);
        if (ab) ab.onclick = () => openEditor(p.name);
        if (ap) ap.onclick = async () => {
          ap.disabled = true;
          try { await api(`/api/jobs/${j.id}/photos/${n}/approve`, { method: 'POST', body: JSON.stringify({ approved: !p.approved }) }); }
          catch (e) { alertMsg(e.message); }
          loadJob(j.id, true);
        };
      }
      card.classList.toggle('approved', !!p.approved && !p.in_dropbox);
    }
  }
  const alertMsg = t => { const f = $('#job-failed'); f.classList.remove('hidden'); f.textContent = t; };

  $('#approve-all').onclick = async () => {
    try { await api(`/api/jobs/${current}/approve_all`, { method: 'POST' }); } catch (e) { alertMsg(e.message); }
    loadJob(current, true);
  };
  $('#send-approved').onclick = async () => {
    const b = $('#send-approved'); b.disabled = true;
    try { await api(`/api/jobs/${current}/send`, { method: 'POST' }); } catch (e) { alertMsg(e.message); }
    loadJob(current, true);
  };

  // ------------------------------------------------------------ QC editor (Camera Raw style)
  // Same maths as adjust.py on the server, so the saved photo matches the live preview.
  const SLIDERS = [
    ['Light', [['exposure', 'Exposure', -3, 3, 0.05], ['brightness', 'Brightness'], ['contrast', 'Contrast'],
      ['highlights', 'Highlights'], ['shadows', 'Shadows'], ['whites', 'Whites'], ['blacks', 'Blacks']]],
    ['Color', [['temperature', 'Temperature'], ['tint', 'Tint'], ['vibrance', 'Vibrance'], ['saturation', 'Saturation']]],
    ['Presence', [['clarity', 'Clarity']]],
  ];
  let job = null, ed = null;
  const clamp01 = v => v < 0 ? 0 : v > 1 ? 1 : v;

  function buildSliders() {
    $('#ed-sliders').innerHTML = SLIDERS.map(([g, list]) => `<div class="ed-group"><h3>${g}</h3>${list.map(([k, label, lo = -100, hi = 100, step = 1]) =>
      `<div class="ed-row" data-k="${k}"><label for="sl-${k}">${label}</label><output id="out-${k}">0</output>
       <input id="sl-${k}" type="range" min="${lo}" max="${hi}" step="${step}" value="0"></div>`).join('')}</div>`).join('');
    $$('#ed-sliders input').forEach(inp => {
      const k = inp.closest('.ed-row').dataset.k;
      inp.oninput = () => { ed.s[k] = +inp.value; showVal(k); schedule(); };
      inp.ondblclick = () => { ed.s[k] = 0; inp.value = 0; showVal(k); schedule(); };
    });
  }
  function showVal(k) {
    const v = ed.s[k] || 0;
    $(`#out-${k}`).textContent = k === 'exposure' ? (v > 0 ? '+' : '') + v.toFixed(2) : (v > 0 ? '+' : '') + Math.round(v);
    $(`.ed-row[data-k="${k}"]`).classList.toggle('changed', !!v);
  }
  function setSliders() {
    SLIDERS.forEach(([, list]) => list.forEach(([k]) => { $(`#sl-${k}`).value = ed.s[k] || 0; showVal(k); }));
  }

  // tone + white balance (everything before clarity), per pixel, as adjust._stage1
  function stage1(src, s) {
    const g = k => (s[k] || 0) / 100, n = src.length / 4, out = new Float32Array(n * 3);
    const t = g('temperature'), ti = g('tint'), wb = [1 + 0.12 * t, 1 - 0.08 * ti, 1 - 0.12 * t];
    const e = s.exposure || 0, b = g('brightness'), c = g('contrast');
    const gam = b > 0 ? 1 / (1 + 0.6 * b) : 1 - 0.6 * b, a = c * (c > 0 ? 0.9 : 0.45);
    const luts = wb.map(m => { const L = new Float32Array(256);
      for (let v = 0; v < 256; v++) {
        let x = v / 255 * m;
        if (e) x = Math.pow(Math.pow(Math.max(x, 0), 2.2) * Math.pow(2, e), 1 / 2.2);
        x = clamp01(x);
        if (b) x = Math.pow(x, gam);
        if (c) x = x + 2 * a * x * (1 - x) * (2 * x - 1);
        L[v] = x;
      } return L; });
    const h = g('highlights'), sh = g('shadows'), wv = g('whites'), bv = g('blacks');
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      let r = luts[0][src[j]], gg = luts[1][src[j + 1]], bb = luts[2][src[j + 2]];
      if (h || sh) {
        const L = (r + gg + bb) / 3;
        let dL = 0;
        if (h) { const w = Math.min(Math.max((L - 0.45) / 0.55, 0), 1); dL += 0.30 * h * w * w * (h > 0 ? 1 - L : L); }
        if (sh) { const w = Math.min(Math.max((0.55 - L) / 0.55, 0), 1); dL += 0.40 * sh * w * w * (sh > 0 ? 1 - L : L); }
        const f = clamp01(L + dL) / Math.max(L, 1e-4); r *= f; gg *= f; bb *= f;
      }
      if (wv) { r *= 1 + 0.25 * wv * r * r; gg *= 1 + 0.25 * wv * gg * gg; bb *= 1 + 0.25 * wv * bb * bb; }
      if (bv) { r += 0.12 * bv * (1 - r) ** 3; gg += 0.12 * bv * (1 - gg) ** 3; bb += 0.12 * bv * (1 - bb) ** 3; }
      out[i * 3] = clamp01(r); out[i * 3 + 1] = clamp01(gg); out[i * 3 + 2] = clamp01(bb);
    }
    return out;
  }
  // blurred brightness for clarity (Gaussian ~ three box blurs), sigma = width / 100
  function blurLum(px, w, h) {
    const n = w * h; let a = new Float32Array(n), b = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = (px[i * 3] + px[i * 3 + 1] + px[i * 3 + 2]) / 3;
    const sigma = w / 100, r = Math.max(1, Math.round((Math.sqrt(12 * sigma * sigma / 3 + 1) - 1) / 2));
    const pass = (src, dst, horiz) => {
      const len = horiz ? w : h, lines = horiz ? h : w, step = horiz ? 1 : w, lstep = horiz ? w : 1;
      for (let l = 0; l < lines; l++) {
        const o = l * lstep; let acc = 0;
        for (let k = -r; k <= r; k++) acc += src[o + Math.min(len - 1, Math.max(0, k)) * step];
        for (let x = 0; x < len; x++) {
          dst[o + x * step] = acc / (2 * r + 1);
          acc += src[o + Math.min(len - 1, x + r + 1) * step] - src[o + Math.max(0, x - r) * step];
        }
      }
    };
    for (let k = 0; k < 3; k++) { pass(a, b, true); pass(b, a, false); }
    return a;
  }
  function render() {
    ed.timer = 0;
    if (!ed.src) return;
    const { w, h } = ed, s = ed.s, g = k => (s[k] || 0) / 100;
    const px = stage1(ed.src, s);
    const cl = g('clarity'), v = g('vibrance'), sa = g('saturation');
    const blur = cl ? blurLum(px, w, h) : null;
    const out = ed.img.data;
    for (let i = 0, j = 0; i < w * h; i++, j += 4) {
      let r = px[i * 3], gg = px[i * 3 + 1], bb = px[i * 3 + 2];
      if (cl) {
        const L = (r + gg + bb) / 3, d = 0.8 * cl * (L - blur[i]) * (1 - Math.abs(2 * L - 1));
        r = clamp01(r + d); gg = clamp01(gg + d); bb = clamp01(bb + d);
      }
      if (v || sa) {
        const L = (r + gg + bb) / 3, ch = Math.max(r, gg, bb) - Math.min(r, gg, bb);
        const k = 1 + sa + v * (1 - Math.min(Math.max(ch * 2, 0), 1));
        r = L + (r - L) * k; gg = L + (gg - L) * k; bb = L + (bb - L) * k;
      }
      out[j] = clamp01(r) * 255 + 0.5; out[j + 1] = clamp01(gg) * 255 + 0.5; out[j + 2] = clamp01(bb) * 255 + 0.5; out[j + 3] = 255;
    }
    ed.ctx.putImageData(ed.img, 0, 0);
  }
  const schedule = () => { ed.dirty = true; edMsg(''); if (!ed.timer) ed.timer = requestAnimationFrame(render); };
  const edMsg = (t, err) => { const m = $('#ed-msg'); m.textContent = t; m.className = 'ed-msg' + (err ? ' err' : ''); };
  const editable = () => (job?.photos || []).filter(p => !p.in_dropbox);

  function openEditor(name) {
    if (!$('#ed-sliders').children.length) buildSliders();
    const p = (job.photos || []).find(x => x.name === name);
    if (!p) return;
    ed = { name, s: { ...(p.adjust || {}) }, saved: JSON.stringify(p.adjust || {}), dirty: false, src: null, timer: 0 };
    $('#ed-name').textContent = name;
    const list = editable(), idx = list.findIndex(x => x.name === name);
    $('#ed-prev').disabled = idx <= 0; $('#ed-next').disabled = idx < 0 || idx >= list.length - 1;
    setSliders(); edMsg(''); $('#ed-loading').classList.remove('hidden');
    $('#editor').classList.remove('hidden'); document.body.style.overflow = 'hidden';
    const im = new Image();
    im.onload = () => {
      if (!ed || ed.name !== name) return;
      const c = $('#ed-canvas'); c.width = ed.w = im.naturalWidth; c.height = ed.h = im.naturalHeight;
      ed.ctx = c.getContext('2d', { willReadFrequently: true });
      ed.ctx.drawImage(im, 0, 0);
      ed.src = ed.ctx.getImageData(0, 0, ed.w, ed.h).data.slice();
      ed.img = ed.ctx.createImageData(ed.w, ed.h);
      $('#ed-loading').classList.add('hidden');
      render();
    };
    im.onerror = () => { $('#ed-loading').textContent = 'Could not load this photo.'; };
    im.src = `/jobs/${job.id}/edit/${encodeURIComponent(name)}.jpg?v=${Date.now()}`;
  }
  let closeArmed = false;
  function closeEditor(force) {
    if (!ed) return;
    const changed = JSON.stringify(clean(ed.s)) !== JSON.stringify(clean(JSON.parse(ed.saved)));
    if (changed && !force && !closeArmed) {
      closeArmed = true; edMsg('You have unsaved changes. Close again to discard them.', true);
      setTimeout(() => { closeArmed = false; }, 4000); return;
    }
    closeArmed = false;
    $('#editor').classList.add('hidden'); document.body.style.overflow = ''; ed = null;
  }
  const clean = s => Object.fromEntries(Object.entries(s).filter(([, v]) => +v));
  async function save(approve) {
    const btns = $$('.ed-buttons button'); btns.forEach(b => b.disabled = true);
    edMsg('Saving the full-size photo…');
    try {
      const body = { settings: clean(ed.s) }; if (approve) body.approved = true;
      const r = await api(`/api/jobs/${job.id}/photos/${encodeURIComponent(ed.name)}/adjust`, { method: 'POST', body: JSON.stringify(body) });
      ed.saved = JSON.stringify(r.photo.adjust || {});
      edMsg(approve ? 'Saved and approved.' : 'Saved.');
      await loadJob(job.id, true);
      if (approve) { const list = editable(), i = list.findIndex(x => x.name === ed.name);
        if (i >= 0 && i < list.length - 1) openEditor(list[i + 1].name); else closeEditor(true); }
    } catch (e) { edMsg(e.message, true); }
    btns.forEach(b => b.disabled = false);
  }
  $('#ed-save').onclick = () => save(false);
  $('#ed-save-approve').onclick = () => save(true);
  $('#ed-reset').onclick = () => { ed.s = {}; setSliders(); schedule(); };
  $('#ed-close').onclick = () => closeEditor(false);
  const go = d => {
    const list = editable(), i = list.findIndex(x => x.name === ed.name), nx = list[i + d];
    if (!nx) return;
    const changed = JSON.stringify(clean(ed.s)) !== JSON.stringify(clean(JSON.parse(ed.saved)));
    if (changed && !closeArmed) { closeArmed = true; edMsg('Unsaved changes. Click again to leave without saving.', true);
      setTimeout(() => { closeArmed = false; }, 4000); return; }
    closeArmed = false; openEditor(nx.name);
  };
  $('#ed-prev').onclick = () => go(-1);
  $('#ed-next').onclick = () => go(1);
  let allArmed = false;
  $('#ed-all').onclick = async () => {
    const b = $('#ed-all');
    if (!allArmed) { allArmed = true; b.textContent = 'Click again to confirm';
      edMsg('This replaces the adjustments on every photo not yet in Dropbox with these settings.');
      setTimeout(() => { allArmed = false; b.textContent = 'Apply to all photos'; }, 5000); return; }
    allArmed = false; b.textContent = 'Apply to all photos';
    try {
      await api(`/api/jobs/${job.id}/apply_all`, { method: 'POST', body: JSON.stringify({ settings: clean(ed.s) }) });
      ed.saved = JSON.stringify(clean(ed.s));
      closeEditor(true); loadJob(current, true);
    } catch (e) { edMsg(e.message, true); }
  };
  const orig = $('#ed-orig');
  const showOrig = on => { if (!ed?.src) return;
    if (on) { const im = ed.ctx.createImageData(ed.w, ed.h); im.data.set(ed.src); ed.ctx.putImageData(im, 0, 0); } else render(); };
  orig.addEventListener('pointerdown', () => showOrig(true));
  ['pointerup', 'pointerleave', 'pointercancel'].forEach(ev => orig.addEventListener(ev, () => showOrig(false)));
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && ed) closeEditor(false); });

  function openViewer(jid, name) {
    const v = $('#viewer'), ba = $('#viewer-ba');
    ba.innerHTML = baHTML(jid, name).replaceAll(' loading="lazy"', '');
    const af = $('.after', ba);
    af.onerror = () => { af.onerror = null; af.src = `/jobs/${jid}/after/${encodeURIComponent(name)}.jpg`; };
    af.src = `/jobs/${jid}/full/${encodeURIComponent(name)}.jpg`;  // full-size edit (preview if it now lives in Dropbox)
    $('#viewer-cap').textContent = name;
    v.classList.remove('hidden'); wireBA(ba);
  }
  $('.viewer-close').onclick = () => $('#viewer').classList.add('hidden');
  document.addEventListener('keydown', e => { if (e.key === 'Escape') $('#viewer').classList.add('hidden'); });

  $('#retry-failed').onclick = async () => { await api(`/api/jobs/${current}/retry_failed`, { method: 'POST' }); loadJob(current); };
  $('#job-retry').onclick = async () => { await api(`/api/jobs/${current}/retry`, { method: 'POST' }); loadJob(current); };
  let deleteArmed = false;
  $('#job-delete').onclick = async () => {
    const b = $('#job-delete');
    if (!deleteArmed) { deleteArmed = true; b.textContent = 'Click again to delete'; setTimeout(() => { deleteArmed = false; b.textContent = 'Delete'; }, 4000); return; }
    try { await api(`/api/jobs/${current}`, { method: 'DELETE' }); location.hash = '#/'; refresh(); }
    catch (e) { b.textContent = e.message; }
  };

  // ------------------------------------------------------------ routing
  function route() {
    const m = location.hash.match(/^#\/job\/([\w-]+)/);
    $('#viewer').classList.add('hidden');
    if (m) {
      if (current !== m[1]) { current = m[1]; shown = new Set(); cards = new Map(); $('#gallery').innerHTML = ''; }
      $('#home').classList.add('hidden'); $('#job').classList.remove('hidden');
      loadJob(current);
    } else {
      current = null;
      $('#job').classList.add('hidden'); $('#home').classList.remove('hidden');
    }
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);
  if (/dropbox=connected/.test(location.search)) history.replaceState(null, '', '/');
  route(); refresh(); setInterval(refresh, 4000);
})();
