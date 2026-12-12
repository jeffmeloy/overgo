const state = {
  catalog: null,
  examples: [],
  projects: [],
  current: null,
  sse: null,
};

const STAGE_LABELS = {
  screen_plan: '1. Screen Plan',
  assets: '2. Assets & Cards',
  audio: '3. Sound & Dialog',
  video_render: '4. Video Render',
  video_review: '5. Video Review (Qwen4)',
  video_edit: '6. Edit & Re-Verify',
  composite: '7. Composite',
  upscale: '8. Upscale',
};

const SAMPLE_BOOK = `Mara stepped onto the rain-slicked harbor pier as the brass lantern flared amber against the dark water.

"If the iron steamer sails before dawn, we lose the only chart across the strait," Jonah whispered, shielding the compass from the mist.

Far out beyond the breakwater, a foghorn echoed across the harbor while heavy anchor chains began to groan.

Mara lifted the lantern higher. "Then we board before the tide turns."`;

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function boot() {
  const [health, catalog, list, exRes] = await Promise.all([
    api('/api/health'),
    api('/api/catalog'),
    api('/api/projects'),
    api('/api/examples'),
  ]);
  state.catalog = catalog;
  state.examples = exRes.examples || [];
  state.projects = list.projects || [];

  const gpuBadge = document.getElementById('gpu-badge');
  if (health.gpu && health.gpu.available) {
    gpuBadge.textContent = `${health.gpu.name} (${health.gpu.total_gb} GB)`;
    gpuBadge.classList.add('ok');
  } else {
    gpuBadge.textContent = 'CPU / Simulated VRAM';
  }

  bindControls();
  renderProjectList();
  if (state.projects.length > 0) {
    await selectProject(state.projects[0].id);
  } else {
    renderLoRAList([]);
    renderEmpty();
  }
}

function bindControls() {
  document.querySelectorAll('.tab').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-view').forEach(v => v.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });

  document.querySelectorAll('.chip[data-vram]').forEach(chip => {
    chip.addEventListener('click', () => {
      document.getElementById('cfg-vram').value = chip.dataset.vram;
    });
  });

  document.getElementById('cfg-engine').addEventListener('change', () => {
    renderLoRAList(readSelectedLoRAs());
  });

  document.getElementById('btn-probe-overgo').addEventListener('click', probeOvergo);

  const modal = document.getElementById('new-modal');
  document.getElementById('btn-new-project').addEventListener('click', () => modal.showModal());
  document.getElementById('btn-cancel-modal').addEventListener('click', () => modal.close());
  document.getElementById('btn-fill-sample').addEventListener('click', () => {
    document.getElementById('new-title').value = 'The Lantern Pier — Chapter 1';
    document.getElementById('new-book').value = SAMPLE_BOOK;
  });
  document.getElementById('btn-fill-monkeys-paw').addEventListener('click', () => {
    const ex = state.examples.find(e => e.id === 'monkeys-paw-opening');
    if (ex) {
      document.getElementById('new-title').value = ex.title;
      document.getElementById('new-book').value = ex.book_text;
    }
  });
  document.getElementById('btn-fill-monkeys-paw-full').addEventListener('click', () => {
    const ex = state.examples.find(e => e.id === 'monkeys-paw-full');
    if (ex) {
      document.getElementById('new-title').value = ex.title;
      document.getElementById('new-book').value = ex.book_text;
    }
  });

  document.getElementById('new-project-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const title = document.getElementById('new-title').value.trim();
    const book_text = document.getElementById('new-book').value.trim();
    const proj = await api('/api/projects', {
      method: 'POST',
      body: JSON.stringify({ title, book_text }),
    });
    modal.close();
    await refreshProjects(proj.id);
  });

  document.getElementById('btn-save-config').addEventListener('click', async () => {
    if (!state.current) return;
    const cfg = collectConfig(state.current.config);
    state.current = await api(`/api/projects/${state.current.id}/config`, {
      method: 'PATCH',
      body: JSON.stringify(cfg),
    });
    renderAll();
  });

  document.getElementById('btn-run').addEventListener('click', async () => {
    if (!state.current) return;
    await api(`/api/projects/${state.current.id}/run`, { method: 'POST', body: '{}' });
    pollUntilSettled(state.current.id);
  });

  document.getElementById('btn-pause').addEventListener('click', async () => {
    if (!state.current) return;
    await api(`/api/projects/${state.current.id}/pause`, { method: 'POST' });
    await reloadCurrent();
  });

  document.getElementById('btn-backup').addEventListener('click', async () => {
    if (!state.current) return;
    const target = prompt('Backup destination folder (e.g. /content/drive/MyDrive/overgo_bookstudio_backups):');
    if (!target) return;
    try {
      const res = await api(`/api/projects/${state.current.id}/backup`, {
        method: 'POST',
        body: JSON.stringify({ target_dir: target }),
      });
      alert(`Backed up ${res.copied_files} files to ${res.target_dir}`);
    } catch (err) {
      alert(`Backup failed: ${err.message}`);
    }
  });
}

function collectConfig(base) {
  const [w, h] = document.getElementById('cfg-res').value.split('x').map(Number);
  return {
    ...base,
    vram_budget_gb: Number(document.getElementById('cfg-vram').value) || 24,
    video_engine: document.getElementById('cfg-engine').value,
    width: w || 1280,
    height: h || 720,
    upscale_scale: Number(document.getElementById('cfg-upscale').value) || 2,
    overgo_url: document.getElementById('cfg-overgo-url').value.trim(),
    overgo_api_key: document.getElementById('cfg-api-key').value.trim(),
    comfy_url: document.getElementById('cfg-comfy-url').value.trim(),
    music_track_path: document.getElementById('cfg-music-path').value.trim(),
    llm_model: document.getElementById('cfg-llm-model').value.trim() || base.llm_model,
    image_model: document.getElementById('cfg-image-model').value.trim() || base.image_model,
    vlm_model: document.getElementById('cfg-vlm-model').value.trim(),
    tts_model: document.getElementById('cfg-tts-model').value.trim() || base.tts_model,
    video_model: document.getElementById('cfg-video-model').value.trim() || base.video_model,
    edit_model: document.getElementById('cfg-edit-model').value.trim() || base.edit_model,
    dry_run: document.getElementById('cfg-dry-run').checked,
    hybrid_fallback: document.getElementById('cfg-hybrid-fallback').checked,
    use_speed_lora: document.getElementById('cfg-speed-lora').checked,
    normalize_audio: document.getElementById('cfg-loudnorm').checked,
    burn_subtitles: document.getElementById('cfg-burn-srt').checked,
    loras: readSelectedLoRAs(),
  };
}

async function probeOvergo() {
  const statusEl = document.getElementById('overgo-status');
  const url = document.getElementById('cfg-overgo-url').value.trim();
  const key = document.getElementById('cfg-api-key').value.trim();
  statusEl.textContent = 'Probing Overgo…';
  try {
    const q = new URLSearchParams({ url });
    if (key) q.set('key', key);
    const res = await api(`/api/overgo/probe?${q.toString()}`);
    if (!res.reachable) {
      statusEl.textContent = `Offline (${res.error || 'unreachable'})`;
      return;
    }
    const mode = res.swap_proxy ? `overgo-swap (${res.active_model || 'idle'})` : 'overgo-server';
    statusEl.textContent = `Connected · ${mode} · ${(res.models || []).length} models`;
    const dl = document.getElementById('overgo-models-list');
    dl.innerHTML = (res.models || []).map(m => `<option value="${escapeHTML(m)}"></option>`).join('');
  } catch (err) {
    statusEl.textContent = `Probe failed: ${err.message}`;
  }
}

function readSelectedLoRAs() {
  const out = [];
  document.querySelectorAll('.lora-check:checked').forEach(cb => {
    const str = Number(document.querySelector(`.lora-str[data-id="${cb.dataset.id}"]`)?.value || 0.7);
    out.push({ id: cb.dataset.id, strength: str });
  });
  return out.slice(0, 3);
}

async function refreshProjects(selectId) {
  const list = await api('/api/projects');
  state.projects = list.projects || [];
  renderProjectList();
  if (selectId) await selectProject(selectId);
}

async function selectProject(id) {
  state.current = await api(`/api/projects/${id}`);
  syncConfigForm(state.current.config);
  connectSSE(id);
  renderProjectList();
  renderAll();
}

async function reloadCurrent() {
  if (!state.current) return;
  state.current = await api(`/api/projects/${state.current.id}`);
  renderAll();
}

function connectSSE(id) {
  if (state.sse) state.sse.close();
  state.sse = new EventSource(`/api/projects/${id}/events`);
  state.sse.addEventListener('progress', async () => {
    await reloadCurrent();
  });
}

async function pollUntilSettled(id) {
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 250));
    if (!state.current || state.current.id !== id) return;
    await reloadCurrent();
    if (state.current.status !== 'running') return;
  }
}

function syncConfigForm(cfg) {
  document.getElementById('cfg-vram').value = cfg.vram_budget_gb;
  document.getElementById('cfg-engine').value = cfg.video_engine;
  document.getElementById('cfg-res').value = `${cfg.width}x${cfg.height}`;
  document.getElementById('cfg-upscale').value = String(cfg.upscale_scale || 2);
  document.getElementById('cfg-overgo-url').value = cfg.overgo_url || 'http://127.0.0.1:8080';
  document.getElementById('cfg-api-key').value = cfg.overgo_api_key || '';
  document.getElementById('cfg-comfy-url').value = cfg.comfy_url || '';
  document.getElementById('cfg-music-path').value = cfg.music_track_path || '';
  document.getElementById('cfg-llm-model').value = cfg.llm_model || '';
  document.getElementById('cfg-image-model').value = cfg.image_model || '';
  document.getElementById('cfg-vlm-model').value = cfg.vlm_model || '';
  document.getElementById('cfg-tts-model').value = cfg.tts_model || '';
  document.getElementById('cfg-video-model').value = cfg.video_model || '';
  document.getElementById('cfg-edit-model').value = cfg.edit_model || '';
  document.getElementById('cfg-dry-run').checked = !!cfg.dry_run;
  document.getElementById('cfg-hybrid-fallback').checked = !!cfg.hybrid_fallback;
  document.getElementById('cfg-speed-lora').checked = !!cfg.use_speed_lora;
  document.getElementById('cfg-loudnorm').checked = !!cfg.normalize_audio;
  document.getElementById('cfg-burn-srt').checked = !!cfg.burn_subtitles;
  renderLoRAList(cfg.loras || []);
}

function renderLoRAList(selected) {
  const container = document.getElementById('lora-list');
  const engine = document.getElementById('cfg-engine').value;
  const graph = engine === 'minimax-h3-fl2va' ? 'fl2va' : engine === 'minimax-h3-ref2va' ? 'ref2va' : '';
  const selMap = new Map(selected.map(s => [s.id, s.strength]));

  container.innerHTML = '';
  for (const l of (state.catalog?.loras || [])) {
    if (l.category === 'speed') continue;
    const compat = !graph || l.graphs.includes(graph);
    const checked = compat && selMap.has(l.id);
    const strength = selMap.get(l.id) ?? l.default_strength;
    const row = document.createElement('div');
    row.className = `lora-row ${compat ? '' : 'incompatible'}`;
    row.innerHTML = `
      <div class="lora-top">
        <label class="check">
          <input class="lora-check" type="checkbox" data-id="${l.id}" ${checked ? 'checked' : ''} ${compat ? '' : 'disabled'} />
          <span>${l.label}</span>
        </label>
        <span class="muted">${l.size_hint}</span>
      </div>
      <div class="lora-top">
        <span class="muted">${l.category} · ${l.graphs.join('/')}</span>
        <input class="lora-str" data-id="${l.id}" type="number" step="0.05" min="0.1" max="1.5" value="${strength}" style="width:62px" ${compat ? '' : 'disabled'} />
      </div>
    `;
    container.appendChild(row);
  }
  const updateCount = () => {
    const n = document.querySelectorAll('.lora-check:checked').length;
    document.getElementById('lora-count').textContent = `${n}/3`;
  };
  container.querySelectorAll('.lora-check').forEach(cb => cb.addEventListener('change', updateCount));
  updateCount();
}

function renderProjectList() {
  const el = document.getElementById('project-list');
  if (!state.projects.length) {
    el.innerHTML = `<div class="muted">No projects yet. Click + New.</div>`;
    return;
  }
  el.innerHTML = '';
  for (const p of state.projects) {
    const item = document.createElement('div');
    item.className = `project-item ${state.current?.id === p.id ? 'active' : ''}`;
    item.innerHTML = `<span>${escapeHTML(p.title)}</span><span class="badge ${badgeCls(p.status)}">${p.status}</span>`;
    item.addEventListener('click', () => selectProject(p.id));
    el.appendChild(item);
  }
}

function renderEmpty() {
  document.getElementById('tab-storyboard').innerHTML = `<div class="panel">Click <b>+ New</b> to paste a book chapter and run the 8-stage pipeline.</div>`;
}

function renderAll() {
  const p = state.current;
  if (!p) return renderEmpty();

  document.getElementById('proj-title').textContent = p.title;
  document.getElementById('proj-meta').textContent = `${p.vram_plan.tier_label} · Peak ≤ ${p.vram_plan.peak_across_stages_gb} GB · ${p.config.video_engine} · ${p.config.dry_run ? 'DRY-RUN' : 'LIVE OVERGO'}`;

  renderStageRail(p);
  renderStoryboard(p);
  renderAssets(p);
  renderVRAMPlan(p);
  renderOutput(p);
}

function renderStageRail(p) {
  const rail = document.getElementById('stage-rail');
  rail.innerHTML = '';
  for (const st of (state.catalog?.stages || [])) {
    const ss = p.stage_status?.[st] || { status: 'idle', completed: 0, total: 0 };
    const pill = document.createElement('div');
    pill.className = `stage-pill ${ss.status}`;
    pill.title = `Click to run from ${STAGE_LABELS[st] || st}`;
    pill.innerHTML = `
      <div class="name">${STAGE_LABELS[st] || st}</div>
      <div class="sub">${ss.status}${ss.total ? ` (${ss.completed}/${ss.total})` : ''}</div>
    `;
    pill.addEventListener('click', async () => {
      await api(`/api/projects/${p.id}/run`, { method: 'POST', body: JSON.stringify({ stage: st }) });
      pollUntilSettled(p.id);
    });
    rail.appendChild(pill);
  }
}

function renderStoryboard(p) {
  const el = document.getElementById('tab-storyboard');
  const shots = [];
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      for (const sh of (sc.shots || [])) shots.push({ ch, sc, sh });
    }
  }
  if (!shots.length) {
    el.innerHTML = `<div class="panel">No shots planned yet. Click <b>▶ Run Pipeline</b> to convert the book excerpt into a screen plan and render all stages.</div>`;
    return;
  }
  const frag = document.createDocumentFragment();
  if (p.review_summary && p.review_summary.total_reviewed > 0) {
    const rs = p.review_summary;
    const banner = document.createElement('div');
    banner.className = 'panel';
    banner.style.marginBottom = '12px';
    banner.innerHTML = `
      <div class="card-head">
        <strong>Controlling-Model Video Review (${escapeHTML(rs.controlling_model || p.config.vlm_model || p.config.llm_model)})</strong>
        <div>
          <span class="badge ok">Avg QA ${Number(rs.average_score || 0).toFixed(2)}</span>
          <span class="badge">Reviewed ${rs.total_reviewed}</span>
          <span class="badge ok">1st-Pass OK ${rs.passed_first_pass}</span>
          ${rs.flagged_for_edit ? `<span class="badge warn">Flagged ${rs.flagged_for_edit} · Edited ${rs.edited_shots} · Fixed ${rs.passed_after_edit}</span>` : ''}
        </div>
      </div>
    `;
    frag.appendChild(banner);
  }
  const grid = document.createElement('div');
  grid.className = 'card-grid';
  for (const { sh } of shots) {
    const att = (sh.attempts || []).find(a => a.id === sh.selected_attempt_id) || (sh.attempts || []).slice(-1)[0];
    const card = document.createElement('div');
    card.className = 'card';
    const imgHTML = att?.preview_path
      ? (att.preview_path.endsWith('.mp4') || att.preview_path.endsWith('.webm')
        ? `<video controls loop muted style="width:100%;height:185px;object-fit:cover;background:#070b15" src="/artifacts/${p.id}/${att.preview_path}"></video>`
        : `<img src="/artifacts/${p.id}/${att.preview_path}" alt="${sh.id}" />`)
      : '';
    const takeOpts = (sh.attempts || []).map(a =>
      `<option value="${a.id}" ${a.id === att?.id ? 'selected' : ''}>${a.id} (${a.kind}, QA ${a.qa_score.toFixed(2)})</option>`
    ).join('');
    const audioHTML = sh.audio_path ? `<audio controls style="width:100%;height:32px" src="/artifacts/${p.id}/${sh.audio_path}"></audio>` : '';
    const rev = sh.review;
    const reviewDelta = rev && rev.before_score > 0
      ? `<span class="badge ${rev.pass ? 'ok' : 'warn'}">${rev.before_score.toFixed(2)} → ${rev.overall_score.toFixed(2)}</span>`
      : '';
    const reviewSub = rev
      ? `<div class="muted" style="font-size:11px">🎬 Review (${escapeHTML(rev.reviewed_by_model || 'Qwen4')}, R${rev.round || 1}): Char ${Number(rev.character_score || 0).toFixed(2)} · Set ${Number(rev.setting_score || 0).toFixed(2)} · Act ${Number(rev.action_score || 0).toFixed(2)}</div>`
      : '';
    const findingsHTML = rev && (rev.findings || []).length
      ? `<div style="display:flex;flex-direction:column;gap:3px">${rev.findings.map(f => `<div class="badge ${f.severity === 'critical' ? 'err' : 'warn'}" style="white-space:normal;text-align:left;border-radius:6px">[${escapeHTML(f.category)}/${escapeHTML(f.severity)}] ${escapeHTML(f.detail)}</div>`).join('')}</div>`
      : '';
    card.innerHTML = `
      ${imgHTML}
      <div class="card-body">
        <div class="card-head">
          <strong>${sh.id} · ${sh.mode.toUpperCase()}</strong>
          <div>
            ${sh.continuation_mode ? `<span class="badge">${sh.continuation_mode}</span>` : ''}
            ${reviewDelta}
            ${sh.qa_score ? `<span class="badge ${sh.qa_score >= 0.8 ? 'ok' : 'warn'}">QA ${sh.qa_score.toFixed(2)}</span>` : ''}
          </div>
        </div>
        <div class="muted">${escapeHTML(sh.reference_line || '')}</div>
        <div>${escapeHTML(sh.visual_prompt)}</div>
        <div class="muted">🎥 ${escapeHTML(sh.camera)} · ⏱ ${(sh.measured_audio_sec || sh.target_seconds).toFixed(1)}s</div>
        ${takeOpts ? `<select class="take-select" style="background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font-size:12px">${takeOpts}</select>` : ''}
        ${sh.dialog_text ? `<div class="muted">💬 "${escapeHTML(sh.dialog_text)}"</div>` : ''}
        ${audioHTML}
        ${reviewSub}
        ${findingsHTML}
        ${sh.qa_notes ? `<div class="muted">${escapeHTML(sh.qa_notes)}</div>` : ''}
        <div class="actions" style="margin-top:4px;flex-wrap:wrap">
          <button class="btn btn-secondary btn-sm btn-review">🔍 Review</button>
          <button class="btn btn-secondary btn-sm btn-edit">✎ ${sh.needs_edit ? 'Apply Fix' : 'LiveEdit'}</button>
          <button class="btn btn-secondary btn-sm btn-regen">↻ Regenerate</button>
          <button class="btn btn-secondary btn-sm btn-edit-text">📝 Prompt/Dialog</button>
          <button class="btn btn-secondary btn-sm btn-lock">${sh.locked ? '🔒 Locked' : '🔓 Lock'}</button>
        </div>
      </div>
    `;
    const selEl = card.querySelector('.take-select');
    if (selEl) {
      selEl.addEventListener('change', async () => {
        state.current = await api(`/api/projects/${p.id}/shots/${sh.id}`, {
          method: 'PATCH',
          body: JSON.stringify({ selected_attempt_id: selEl.value }),
        });
        renderAll();
      });
    }
    card.querySelector('.btn-edit-text').addEventListener('click', async () => {
      const vp = prompt(`Visual prompt for ${sh.id}:`, sh.visual_prompt);
      if (vp === null) return;
      const dlg = prompt(`Spoken dialog for ${sh.id}:`, sh.dialog_text || '');
      if (dlg === null) return;
      const cam = prompt(`Camera direction for ${sh.id}:`, sh.camera || '');
      if (cam === null) return;
      state.current = await api(`/api/projects/${p.id}/shots/${sh.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ visual_prompt: vp, dialog_text: dlg, camera: cam }),
      });
      renderAll();
    });
    card.querySelector('.btn-review').addEventListener('click', async () => {
      state.current = await api(`/api/projects/${p.id}/shots/${sh.id}/review`, { method: 'POST', body: '{}' });
      renderAll();
    });
    card.querySelector('.btn-regen').addEventListener('click', async () => {
      state.current = await api(`/api/projects/${p.id}/shots/${sh.id}/regenerate`, { method: 'POST', body: '{}' });
      renderAll();
    });
    card.querySelector('.btn-edit').addEventListener('click', async () => {
      const instr = prompt(`Edit instruction for ${sh.id} (via ${p.config.edit_model || 'LiveEdit'}):`, sh.edit_instruction || 'match lighting with previous shot');
      if (!instr) return;
      state.current = await api(`/api/projects/${p.id}/shots/${sh.id}/regenerate`, {
        method: 'POST',
        body: JSON.stringify({ edit_instruction: instr }),
      });
      renderAll();
    });
    card.querySelector('.btn-lock').addEventListener('click', async () => {
      state.current = await api(`/api/projects/${p.id}/shots/${sh.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ locked: !sh.locked }),
      });
      renderAll();
    });
    grid.appendChild(card);
  }
  el.innerHTML = '';
  frag.appendChild(grid);
  el.appendChild(frag);
}

function renderAssets(p) {
  const el = document.getElementById('tab-assets');
  const chars = p.characters || [];
  const locs = p.locations || [];
  if (!chars.length && !locs.length) {
    el.innerHTML = `<div class="panel">Character &amp; location reference cards appear here after Stage 1 &amp; 2.</div>`;
    return;
  }
  const grid = document.createElement('div');
  grid.className = 'card-grid';
  for (const c of chars) {
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      ${c.face_image_path ? `<img src="/artifacts/${p.id}/${c.face_image_path}" alt="${c.name}" />` : ''}
      <div class="card-body">
        <div class="card-head">
          <strong>Picture ${c.slot_index}: ${escapeHTML(c.name)}</strong>
          <span class="badge ${c.consistency_pass ? 'ok' : 'warn'}">${c.consistency_pass ? 'Verified' : 'Pending'}</span>
        </div>
        <div class="muted">Voice: ${escapeHTML(c.voice_profile)}</div>
        <div>${escapeHTML(c.visual_prompt)}</div>
        <div class="muted">${escapeHTML(c.consistency_note || '')}</div>
        <div class="actions"><button class="btn btn-secondary btn-sm btn-edit-char">✎ Edit Card / Voice</button></div>
      </div>
    `;
    card.querySelector('.btn-edit-char').addEventListener('click', async () => {
      const vp = prompt(`Visual prompt for ${c.name}:`, c.visual_prompt);
      if (vp === null) return;
      const voice = prompt(`Voice profile for ${c.name}:`, c.voice_profile);
      if (voice === null) return;
      state.current = await api(`/api/projects/${p.id}/characters/${c.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ visual_prompt: vp, voice_profile: voice }),
      });
      renderAll();
    });
    grid.appendChild(card);
  }
  for (const l of locs) {
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `
      ${l.image_path ? `<img src="/artifacts/${p.id}/${l.image_path}" alt="${l.name}" />` : ''}
      <div class="card-body">
        <div class="card-head">
          <strong>Location: ${escapeHTML(l.name)}</strong>
          <span class="badge">Environment</span>
        </div>
        <div>${escapeHTML(l.visual_prompt)}</div>
      </div>
    `;
    grid.appendChild(card);
  }
  el.innerHTML = '';
  frag.appendChild(grid);
  el.appendChild(frag);
}

function renderVRAMPlan(p) {
  const vp = p.vram_plan;
  const el = document.getElementById('tab-vram');
  const warnings = (vp.warnings || []).map(w => `<div class="badge warn" style="margin:4px 0;display:block;border-radius:6px;padding:6px 10px">⚠ ${escapeHTML(w)}</div>`).join('');
  const rows = (vp.stages || []).map(s => `
    <tr>
      <td><strong>${STAGE_LABELS[s.stage] || s.stage}</strong></td>
      <td>${escapeHTML(s.model_class)}</td>
      <td>${escapeHTML(s.quantization)}</td>
      <td>${s.total_blocks ? `${s.resident_blocks}/${s.total_blocks} ${s.block_streaming ? '(stream + prefetch)' : '(resident)'}` : 'Full'}</td>
      <td>${s.vae_tile_width ? `${s.vae_tile_width}×${s.vae_tile_height} × ${s.vae_temporal_tile}f${s.prefer_light_vae ? ' · LightVAE' : ''}` : '—'}</td>
      <td><strong>${s.peak_vram_gb.toFixed(2)} GB</strong></td>
      <td class="muted">${escapeHTML(s.notes)}</td>
    </tr>
  `).join('');

  el.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="card-head">
        <strong>${escapeHTML(vp.tier_label)}</strong>
        <div>
          <span class="badge ok">Peak ≤ ${vp.peak_across_stages_gb} GB / ${vp.budget_vram_gb} GB</span>
          <span class="badge">Max ${vp.max_frames_per_segment} frames/segment · ${vp.continuation_overlap_frames}f overlap</span>
          <span class="badge">${vp.recommended_steps} steps · ${vp.on_the_fly_lora_fusion ? 'On-the-fly LoRA' : 'Resident LoRA'}</span>
        </div>
      </div>
      ${warnings}
    </div>
    <table>
      <thead>
        <tr><th>Stage</th><th>Model</th><th>Quantization</th><th>Residency / Streaming</th><th>VAE Tiling</th><th>Peak VRAM</th><th>Notes</th></tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
    <div class="panel" style="margin-top:12px">
      <div class="panel-head">
        <h2>Installed MiniMax H3 Checkpoints &amp; LoRAs</h2>
        <button id="btn-scan-h3" class="btn btn-secondary btn-sm">Scan Models Folder</button>
      </div>
      <div id="h3-scan-result" class="muted">Click Scan Models Folder to inspect local .safetensors headers (zero weight IO) and check H3 readiness.</div>
    </div>
    <div class="panel" style="margin-top:12px">
      <div class="panel-head">
        <h2>Drama 3 Quantized GGUF Audio &amp; MoE Scaling</h2>
        <button id="btn-inspect-drama3" class="btn btn-secondary btn-sm">Inspect Local Drama 3 GGUF</button>
      </div>
      <div id="drama3-plan-box" class="muted">Loading Drama 3 VRAM profile…</div>
    </div>
    <div class="panel" style="margin-top:12px">
      <div class="panel-head">
        <h2>Large Quantized Video DiT Scaling Matrix (${vp.budget_vram_gb} GB VRAM)</h2>
      </div>
      <div id="dit-matrix-box" class="muted">Loading DiT block-streaming schedules…</div>
    </div>
  `;
  const scanBtn = document.getElementById('btn-scan-h3');
  if (scanBtn) {
    scanBtn.addEventListener('click', async () => {
      const box = document.getElementById('h3-scan-result');
      box.textContent = 'Scanning .safetensors headers…';
      try {
        const inv = await api('/api/h3/scan');
        if (!inv.reports || !inv.reports.length) {
          box.textContent = `No .safetensors found in ${(inv.scanned_dirs || []).join(', ') || 'OVERGO_DATA_ROOT/{models,loras}'}.`;
          return;
        }
        box.innerHTML = inv.reports.map(r =>
          `<div><span class="badge">${escapeHTML(r.kind)}</span> <strong>${escapeHTML(r.path.split('/').pop())}</strong> · ${escapeHTML(r.quant_layout)} · ${(r.total_weight_bytes / (1024 ** 3)).toFixed(2)} GB${r.transformer_blocks ? ` · ${r.transformer_blocks} blocks` : ''}${r.pruned_adaln ? ' · pruned AdaLN' : ''}</div>`
        ).join('');
      } catch (err) {
        box.textContent = `Scan error: ${err.message}`;
      }
    });
  }
  api(`/api/drama3/profile?vram_gb=${vp.budget_vram_gb}`).then(d => {
    const box = document.getElementById('drama3-plan-box');
    if (!box) return;
    const pr = d.profile, ms = d.moe_scaling;
    box.innerHTML = `<div><span class="badge ok">${escapeHTML(pr.name)}</span> <strong>${pr.total_weight_gb} GB</strong> (${escapeHTML(pr.backbone_file)} + ${escapeHTML(pr.mmproj_file)}) · MoE Cache: ${ms.resident_expert_slots}/${ms.total_experts} experts ${ms.fully_resident ? '(100% resident)' : `(LRU streamed · ${ms.estimated_miss_ms.toFixed(2)} ms/miss)`}</div><div class="muted" style="margin-top:4px">${escapeHTML(pr.recommended_reason)}</div><div id="drama3-inspect-out" class="muted" style="margin-top:6px"></div>`;
  }).catch(() => {});
  const d3Btn = document.getElementById('btn-inspect-drama3');
  if (d3Btn) {
    d3Btn.addEventListener('click', async () => {
      const out = document.getElementById('drama3-inspect-out') || document.getElementById('drama3-plan-box');
      out.textContent = 'Inspecting local Drama 3 GGUF headers…';
      try {
        const rep = await api('/api/drama3/inspect');
        out.innerHTML = `<span class="badge ${rep.ready_for_overgo ? 'ok' : 'warn'}">${rep.ready_for_overgo ? 'Overgo Ready' : 'Incomplete'}</span> arch=${escapeHTML(rep.backbone_arch || 'mmproj-only')} · ${rep.backbone_layers || 0} layers · ${rep.backbone_experts || 0} experts · ${rep.codebook_mtp_layers} MTP layers · ${rep.mmproj_tensors} mmproj tensors${rep.has_speaker_encoder ? ' · speaker encoder present' : ''}`;
      } catch (err) {
        out.textContent = `Drama 3 inspect: ${err.message}`;
      }
    });
  }
  api(`/api/lowvram/schedules?vram_gb=${vp.budget_vram_gb}`).then(d => {
    const box = document.getElementById('dit-matrix-box');
    if (!box || !d.schedules) return;
    box.innerHTML = `<table><thead><tr><th>Model</th><th>Resident / Total</th><th>Streamed / Step</th><th>Est. H2D / Step</th><th>3D VAE Tiles</th><th>LoRA Mode</th></tr></thead><tbody>` +
      d.schedules.map(s => `<tr><td><strong>${escapeHTML(s.model)}</strong></td><td>${s.stream_plan.resident_blocks}/${s.stream_plan.total_blocks}</td><td>${s.streamed_gb_per_step} GB</td><td>${s.est_h2d_ms_per_step} ms</td><td>${(s.vae_tiles || []).length}</td><td>${s.on_the_fly_lora_fusion ? 'On-the-fly' : 'Resident'}</td></tr>`).join('') +
      `</tbody></table>`;
  }).catch(() => {});
}

function renderOutput(p) {
  const el = document.getElementById('tab-output');
  const compLink = p.composite_path ? `<a class="btn btn-secondary btn-sm" target="_blank" href="/artifacts/${p.id}/${p.composite_path}">Composite (${p.composite_path})</a>` : '<span class="muted">Not composited yet</span>';
  const srtLink = p.subtitles_path ? `<a class="btn btn-secondary btn-sm" target="_blank" href="/artifacts/${p.id}/${p.subtitles_path}">Subtitles (.srt)</a>` : '';
  const upLink = p.upscaled_path ? `<a class="btn btn-primary btn-sm" target="_blank" href="/artifacts/${p.id}/${p.upscaled_path}">Upscaled (${p.upscaled_path})</a>` : '<span class="muted">Not upscaled yet</span>';
  const playable = [p.upscaled_path, p.composite_path].find(x => x && (x.endsWith('.mp4') || x.endsWith('.webm')));
  const playerHTML = playable ? `<video controls style="width:100%;max-height:380px;border-radius:8px;background:#000;margin-top:8px" src="/artifacts/${p.id}/${playable}"></video>` : '';
  const logs = (p.events || []).slice().reverse().map(ev =>
    `<div><span class="muted">[${new Date(ev.timestamp).toLocaleTimeString()}]</span> <span class="badge ${badgeCls(ev.level)}">${ev.stage || ev.level}</span> ${escapeHTML(ev.message)}</div>`
  ).join('');
  el.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head">
        <h2>Rendered Deliverables</h2>
        <button id="btn-export-workspace" class="btn btn-secondary btn-sm">📁 Export to assets/ &amp; final_output/</button>
      </div>
      <div class="actions" style="flex-wrap:wrap">${compLink} ${srtLink} ${upLink}</div>
      ${playerHTML}
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Live Production Log (SSE)</h2></div>
      <div class="log-box">${logs || '<div class="muted">No events yet.</div>'}</div>
    </div>
  `;
  const expBtn = document.getElementById('btn-export-workspace');
  if (expBtn) {
    expBtn.addEventListener('click', async () => {
      try {
        const res = await api(`/api/projects/${p.id}/export`, { method: 'POST', body: '{}' });
        alert(`Exported ${res.images} images, ${res.audio} audio WAVs, ${res.clips} clips, and ${(res.final_outputs || []).length} final outputs into ${res.workspace_dir}`);
      } catch (err) {
        alert(`Export failed: ${err.message}`);
      }
    });
  }
}

function badgeCls(st) {
  if (st === 'completed' || st === 'info') return 'ok';
  if (st === 'failed' || st === 'error') return 'err';
  if (st === 'paused' || st === 'warn') return 'warn';
  return '';
}

function escapeHTML(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

boot().catch(err => {
  document.body.innerHTML = `<pre style="color:#f87171;padding:24px">BookStudio failed to boot: ${err.message}</pre>`;
});
