import { renderScriptStudioView } from './view_script_studio.js';
import { renderNLETimelineView } from './view_nle_timeline.js';

const state = {
  catalog: null,
  examples: [],
  projects: [],
  current: null,
  selectedDirectorShotId: null,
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
    flavour_skill: document.getElementById('cfg-flavour')?.value || base.flavour_skill || 'gothic_suspense',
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
  if (document.getElementById('cfg-flavour')) {
    document.getElementById('cfg-flavour').value = cfg.flavour_skill || 'gothic_suspense';
  }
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
  const viewCtx = {
    api,
    onProjectUpdated: (proj) => {
      state.current = proj;
      renderAll();
    },
  };
  renderScriptStudioView(document.getElementById('tab-script'), p, viewCtx);
  renderStoryboard(p);
  renderDirectorTab(p);
  renderAssets(p);
  renderNLETimelineView(document.getElementById('tab-nle'), p, viewCtx);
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
  // Script Continuity & Pacing Audit panel (part of Movie Edit workflow)
  const contPanel = document.createElement('div');
  contPanel.className = 'panel';
  contPanel.style.marginBottom = '12px';
  const rep = state.continuity && state.continuity.projectId === p.id ? state.continuity.report : null;
  const issueHTML = rep
    ? ((rep.issues || []).length
      ? `<div style="margin-top:8px;display:flex;flex-direction:column;gap:4px">${rep.issues.map(iss => `<div class="badge ${iss.severity === 'error' ? 'err' : 'warn'}" style="white-space:normal;text-align:left;border-radius:6px">[${escapeHTML(iss.code)}] ${iss.shot_id ? escapeHTML(iss.shot_id) + ': ' : ''}${escapeHTML(iss.detail)}${iss.suggestion ? ' — ' + escapeHTML(iss.suggestion) : ''}</div>`).join('')}</div>`
      : `<div class="muted" style="margin-top:6px;font-size:12px">✅ All ${rep.total_shots} shots pass cast presence, 180° axis, speaker, and pacing checks (${rep.total_duration_sec}s · ${rep.average_wpm} WPM).</div>`)
    : `<div class="muted" style="margin-top:6px;font-size:12px">Audit screenplay for vanishing cast, 180° flips, speaker mismatches, and pacing before rendering or during movie edits.</div>`;
  contPanel.innerHTML = `
    <div class="card-head">
      <strong>Script Continuity &amp; M6 Movie Edit</strong>
      <div style="display:flex;gap:6px;flex-wrap:wrap">
        <button class="btn btn-secondary btn-sm btn-audit-script">📋 Audit Script</button>
        <button class="btn btn-primary btn-sm btn-autofix-script">✨ Auto-Repair Script Continuity</button>
      </div>
    </div>
    ${issueHTML}
  `;
  contPanel.querySelector('.btn-audit-script').addEventListener('click', async () => {
    const report = await api(`/api/projects/${p.id}/continuity`);
    state.continuity = { projectId: p.id, report };
    renderAll();
  });
  contPanel.querySelector('.btn-autofix-script').addEventListener('click', async () => {
    const out = await api(`/api/projects/${p.id}/script-auto-repair`, { method: 'POST', body: '{}' });
    state.current = out.project;
    state.continuity = { projectId: p.id, report: out.repair.after };
    renderAll();
  });
  frag.appendChild(contPanel);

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
    const takeOpts = (sh.attempts || []).map(a => {
      const span = a.range_end_sec > a.range_start_sec ? ` [${a.range_start_sec.toFixed(1)}–${a.range_end_sec.toFixed(1)}s]` : '';
      return `<option value="${a.id}" ${a.id === att?.id ? 'selected' : ''}>${a.id} (${a.kind}${span}, QA ${a.qa_score.toFixed(2)})</option>`;
    }).join('');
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
    const bgCast = (sh.background_character_ids || []).length
      ? `<div class="muted" style="font-size:11px">👥 In Room (BG): ${escapeHTML(sh.background_character_ids.join(', '))}</div>`
      : '';
    const fixFramesHTML = (sh.fix_frames || []).length
      ? `<div class="muted" style="font-size:11px">🖼 Fix Frames: ${sh.fix_frames.map(ff => `${escapeHTML(ff.id)}@${ff.time_sec}s (${ff.verified ? 'OK' : 'WARN'} ${Number(ff.vlm_score || 0).toFixed(2)})`).join(' · ')}</div>`
      : '';
    const shotDur = Number(sh.measured_audio_sec || sh.target_seconds || 5.0);
    const defaultIn = (shotDur * 0.25).toFixed(1);
    const defaultOut = (shotDur * 0.75).toFixed(1);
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
        ${bgCast}
        <div>${escapeHTML(sh.visual_prompt)}</div>
        <div class="muted">🎥 ${escapeHTML(sh.camera)} · ⏱ ${shotDur.toFixed(1)}s</div>
        ${takeOpts ? `<select class="take-select" style="background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font-size:12px">${takeOpts}</select>` : ''}
        ${sh.dialog_text ? `<div class="muted">💬 "${escapeHTML(sh.dialog_text)}"</div>` : ''}
        ${audioHTML}
        ${reviewSub}
        ${findingsHTML}
        ${fixFramesHTML}
        ${sh.qa_notes ? `<div class="muted">${escapeHTML(sh.qa_notes)}</div>` : ''}
        <div style="display:flex;gap:4px;align-items:center;margin-top:4px;flex-wrap:wrap;font-size:11px">
          <span class="muted">M6 Range:</span>
          <input class="range-in" type="number" step="0.1" min="0" max="${shotDur.toFixed(1)}" value="${defaultIn}" style="width:54px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;padding:2px 4px" />
          <span class="muted">–</span>
          <input class="range-out" type="number" step="0.1" min="0" max="${shotDur.toFixed(1)}" value="${defaultOut}" style="width:54px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:4px;padding:2px 4px" />
          <span class="muted">s</span>
          <button class="btn btn-secondary btn-sm btn-fix-frame">🖼 Fix Frame</button>
          <button class="btn btn-secondary btn-sm btn-repair-range">✂ Repair Range</button>
        </div>
        <div class="actions" style="margin-top:4px;flex-wrap:wrap">
          <button class="btn btn-secondary btn-sm btn-review">🔍 Review</button>
          <button class="btn btn-secondary btn-sm btn-script-edit">📝 Script Edit</button>
          <button class="btn btn-secondary btn-sm btn-edit">✎ ${sh.needs_edit ? 'Apply Fix' : 'LiveEdit'}</button>
          <button class="btn btn-secondary btn-sm btn-regen">↻ Regenerate</button>
          <button class="btn btn-secondary btn-sm btn-lock">${sh.locked ? '🔒 Locked' : '🔓 Lock'}</button>
        </div>
      </div>
    `;
    const selEl = card.querySelector('.take-select');
    if (selEl) {
      selEl.addEventListener('change', async () => {
        state.current = await api(`/api/projects/${p.id}/shots/${sh.id}/select-take`, {
          method: 'POST',
          body: JSON.stringify({ attempt_id: selEl.value }),
        });
        renderAll();
      });
    }
    card.querySelector('.btn-script-edit').addEventListener('click', async () => {
      const vp = prompt(`Script visual beat for ${sh.id}:`, sh.visual_prompt);
      if (vp === null) return;
      const dlg = prompt(`Spoken dialog for ${sh.id}:`, sh.dialog_text || '');
      if (dlg === null) return;
      const spk = prompt(`Speaker ID for ${sh.id}:`, sh.speaker_id || '');
      if (spk === null) return;
      const bg = prompt(`Background / in-room cast IDs (comma-separated) for ${sh.id}:`, (sh.background_character_ids || []).join(','));
      if (bg === null) return;
      const secStr = prompt(`Target seconds for ${sh.id}:`, String(sh.target_seconds || 5.0));
      if (secStr === null) return;
      const bgList = bg.split(',').map(x => x.trim()).filter(Boolean);
      const out = await api(`/api/projects/${p.id}/shots/${sh.id}/script-edit`, {
        method: 'POST',
        body: JSON.stringify({
          visual_prompt: vp,
          dialog_text: dlg,
          speaker_id: spk,
          background_character_ids: bgList,
          target_seconds: parseFloat(secStr) || sh.target_seconds,
        }),
      });
      state.current = out.project;
      state.continuity = { projectId: p.id, report: out.continuity };
      renderAll();
    });
    card.querySelector('.btn-fix-frame').addEventListener('click', async () => {
      const inSec = parseFloat(card.querySelector('.range-in').value) || 0;
      const outSec = parseFloat(card.querySelector('.range-out').value) || shotDur;
      const midSec = Number(((inSec + outSec) / 2).toFixed(2));
      const instr = prompt(`Fix-Frame instruction at ${midSec}s for ${sh.id}:`, sh.edit_instruction || 'match canonical face and prop hand position');
      if (!instr) return;
      const out = await api(`/api/projects/${p.id}/shots/${sh.id}/fix-frame`, {
        method: 'POST',
        body: JSON.stringify({ time_sec: midSec, instruction: instr }),
      });
      state.current = out.project;
      renderAll();
    });
    card.querySelector('.btn-repair-range').addEventListener('click', async () => {
      const inSec = parseFloat(card.querySelector('.range-in').value) || 0;
      const outSec = parseFloat(card.querySelector('.range-out').value) || shotDur;
      const instr = prompt(`Surgical M6 range repair [${inSec}s..${outSec}s] for ${sh.id}:`, sh.edit_instruction || 'repair hand/prop continuity while keeping head and tail locked');
      if (!instr) return;
      const out = await api(`/api/projects/${p.id}/shots/${sh.id}/repair-range`, {
        method: 'POST',
        body: JSON.stringify({ in_sec: inSec, out_sec: outSec, instruction: instr }),
      });
      state.current = out.project;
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

function renderDirectorTab(p) {
  const el = document.getElementById('tab-director');
  if (!el) return;
  const shots = [];
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      for (const sh of (sc.shots || [])) shots.push({ ch, sc, sh });
    }
  }
  if (!shots.length) {
    el.innerHTML = `<div class="panel">Plan a book project first to open the interactive 3D Action Director &amp; Two-Pass H3 Prompt Inspector.</div>`;
    return;
  }
  if (!state.selectedDirectorShotId || !shots.some(x => x.sh.id === state.selectedDirectorShotId)) {
    state.selectedDirectorShotId = shots[0].sh.id;
  }
  const cur = shots.find(x => x.sh.id === state.selectedDirectorShotId) || shots[0];
  const { sc, sh } = cur;
  const blk = sh.stage_blocking || {
    shot_id: sh.id, width: 640, height: 360, fps: 24, frames: 49, depth_near: 1.0, depth_far: 8.5,
    actors: [{ id: 'actor-1', character_id: 'char-1', name: 'Lead', gender: 'M', start_pos: { x: 0, y: 0, z: 0 }, end_pos: { x: 0, y: 0, z: 0 }, yaw_deg: 0, action: 'standing_talk', speaking: true }],
    props: [],
    camera: { start_pos: { x: 0, y: 1.5, z: 4.2 }, start_target: { x: 0, y: 1.2, z: 0 }, end_pos: { x: 0, y: 1.5, z: 3.1 }, end_target: { x: 0, y: 1.2, z: 0 }, fov_deg: 48, easing: 'easeOut' },
    lighting: { key_pos: { x: -2, y: 2.4, z: 1.5 }, warmth: 0.75, fill_intensity: 0.3 },
  };
  const val = sh.director_validation;
  const valBadge = val
    ? `<span class="badge ${val.status === 'PASS' ? 'ok' : val.status === 'WARNING' ? 'warn' : 'err'}">H3 Contract: ${escapeHTML(val.status)}${val.auto_repaired ? ' (repaired)' : ''}</span>`
    : `<span class="badge">Not directed yet</span>`;
  const shotOpts = shots.map(({ sh: s }) => `<option value="${s.id}" ${s.id === sh.id ? 'selected' : ''}>${s.id} (${s.mode}) — ${escapeHTML((s.dialog_text || s.visual_prompt || '').slice(0, 52))}</option>`).join('');

  const passes = sh.blocking_passes || {};
  const passImgs = [
    ['OpenPose Skeleton', passes.pose_path],
    ['Z-Depth Map', passes.depth_path],
    ['Clay Shaded (Start)', passes.shaded_path],
    ['End Keyframe (t=1.0)', passes.end_keyframe_path],
  ].filter(([, rel]) => !!rel).map(([label, rel]) => `
    <div style="flex:1;min-width:140px">
      <div class="muted" style="font-size:11px;margin-bottom:4px">${label}</div>
      <img src="/artifacts/${p.id}/${rel}?t=${Date.now()}" style="width:100%;border-radius:6px;border:1px solid var(--border)" alt="${label}" />
    </div>
  `).join('');

  const actorRows = (blk.actors || []).map((a, idx) => `
    <div class="lora-row" style="padding:8px">
      <div class="lora-top">
        <strong>${escapeHTML(a.name)}</strong>
        <span class="badge">${a.gender || 'M'} · ${a.speaking ? 'Speaking' : 'Silent'}</span>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;font-size:12px">
        <label>X <input class="act-x" data-idx="${idx}" type="number" step="0.2" value="${a.start_pos.x}" style="width:54px" /></label>
        <label>Z <input class="act-z" data-idx="${idx}" type="number" step="0.2" value="${a.start_pos.z}" style="width:54px" /></label>
        <label>Yaw° <input class="act-yaw" data-idx="${idx}" type="number" step="10" value="${a.yaw_deg}" style="width:56px" /></label>
        <label>Action
          <select class="act-action" data-idx="${idx}">
            ${['seated', 'standing_talk', 'walking', 'reaching', 'startled'].map(act => `<option value="${act}" ${a.action === act ? 'selected' : ''}>${act}</option>`).join('')}
          </select>
        </label>
      </div>
    </div>
  `).join('');

  el.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head" style="flex-wrap:wrap;gap:8px">
        <div style="display:flex;align-items:center;gap:8px;flex:1">
          <h2>3D Action Director &amp; Two-Pass H3 Prompt</h2>
          <select id="dir-shot-select" style="max-width:420px">${shotOpts}</select>
        </div>
        <div class="actions">
          ${valBadge}
          <button id="btn-run-director" class="btn btn-primary btn-sm">🎬 Run Two-Pass H3 Director</button>
          <button id="btn-save-blocking" class="btn btn-secondary btn-sm">💾 Save 3D &amp; Bake Passes</button>
        </div>
      </div>
      <div class="muted" style="margin-top:6px;font-size:12px">
        <strong>Continuous Flow (${escapeHTML(sh.transition_in || 'continuous_latent')} → ${escapeHTML(sh.transition_out || 'continuous_latent')}):</strong>
        Entry: ${escapeHTML(sh.entry_state || 'Scene opening')} · Exit: ${escapeHTML(sh.exit_state || 'Carry motion smoothly')} · Lighting: ${escapeHTML(sc.lighting_key || sc.mood || '')}
      </div>
    </div>

    <div style="display:grid;grid-template-columns:1.15fr 1fr;gap:12px;margin-bottom:12px">
      <div class="panel">
        <div class="panel-head">
          <h3>Interactive 3D Blocking Viewport</h3>
          <label class="muted" style="font-size:12px">Scrub t: <input id="dir-scrub" type="range" min="0" max="1" step="0.02" value="0.15" style="vertical-align:middle" /> <span id="dir-scrub-val">0.15</span></label>
        </div>
        <canvas id="dir-canvas" width="560" height="315" style="width:100%;border-radius:8px;border:1px solid var(--border);background:#0b1220"></canvas>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px;font-size:12px">
          <label>Cam Start Z <input id="cam-sz" type="number" step="0.3" value="${blk.camera.start_pos.z}" style="width:58px" /></label>
          <label>Cam End Z <input id="cam-ez" type="number" step="0.3" value="${blk.camera.end_pos.z}" style="width:58px" /></label>
          <label>FOV° <input id="cam-fov" type="number" step="2" value="${blk.camera.fov_deg}" style="width:54px" /></label>
          <label>Easing
            <select id="cam-easing">
              ${['linear', 'easeOut', 'easeInOut'].map(e => `<option value="${e}" ${blk.camera.easing === e ? 'selected' : ''}>${e}</option>`).join('')}
            </select>
          </label>
        </div>
        <div style="margin-top:8px;display:flex;flex-direction:column;gap:6px">${actorRows}</div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <h3>Compiled 6-Section MiniMax H3 Prompt</h3>
          <span class="badge">${escapeHTML(p.config.flavour_skill || 'gothic_suspense')}</span>
        </div>
        <pre style="white-space:pre-wrap;font-size:12px;line-height:1.45;max-height:460px;overflow:auto;background:var(--bg);padding:10px;border-radius:8px;border:1px solid var(--border)">${escapeHTML(sh.director_prompt || 'Click Run Two-Pass H3 Director to compile <Subject N> / <Picture N> / <d>[S1] ...</d> prompt.')}</pre>
      </div>
    </div>

    ${passImgs ? `<div class="panel"><div class="panel-head"><h3>Baked 3D Multi-Pass Conditioning Guides (OpenPose · Z-Depth · Shaded · End Keyframe)</h3></div><div style="display:flex;gap:10px;flex-wrap:wrap">${passImgs}</div></div>` : ''}
  `;

  document.getElementById('dir-shot-select').addEventListener('change', (e) => {
    state.selectedDirectorShotId = e.target.value;
    renderDirectorTab(p);
  });

  const drawStage = (t) => {
    const canvas = document.getElementById('dir-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = '#0b1220';
    ctx.fillRect(0, 0, W, H);
    const camZ = blk.camera.start_pos.z + (blk.camera.end_pos.z - blk.camera.start_pos.z) * t;
    const camX = blk.camera.start_pos.x + (blk.camera.end_pos.x - blk.camera.start_pos.x) * t;
    const camY = blk.camera.start_pos.y + (blk.camera.end_pos.y - blk.camera.start_pos.y) * t;
    const focal = (H * 0.5) / Math.tan(((blk.camera.fov_deg || 48) * Math.PI / 180) * 0.5);
    const proj = (pt) => {
      const dz = camZ - pt.z;
      if (dz <= 0.2) return null;
      return [W * 0.5 + ((pt.x - camX) / dz) * focal, H * 0.5 - ((pt.y - camY) / dz) * focal, dz];
    };
    ctx.strokeStyle = 'rgba(148,163,184,0.22)';
    ctx.lineWidth = 1;
    for (let g = -3; g <= 3; g += 0.75) {
      const a = proj({ x: g, y: 0, z: -3 }), b = proj({ x: g, y: 0, z: 2 });
      if (a && b) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
      const c = proj({ x: -3, y: 0, z: g }), d = proj({ x: 3, y: 0, z: g });
      if (c && d) { ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke(); }
    }
    const colors = ['#f59e0b', '#38bdf8', '#f472b6', '#34d399'];
    (blk.actors || []).forEach((a, i) => {
      const ax = a.start_pos.x + (a.end_pos.x - a.start_pos.x) * t;
      const az = a.start_pos.z + (a.end_pos.z - a.start_pos.z) * t;
      const hipY = a.action === 'seated' ? 0.55 : 0.95;
      const head = proj({ x: ax, y: hipY + 0.68, z: az });
      const neck = proj({ x: ax, y: hipY + 0.50, z: az });
      const hip = proj({ x: ax, y: hipY, z: az });
      const foot = proj({ x: ax, y: 0.04, z: az });
      if (!head || !neck || !hip || !foot) return;
      ctx.strokeStyle = colors[i % colors.length];
      ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(neck[0], neck[1]); ctx.lineTo(hip[0], hip[1]); ctx.lineTo(foot[0], foot[1]); ctx.stroke();
      ctx.fillStyle = colors[i % colors.length];
      ctx.beginPath(); ctx.arc(head[0], head[1], Math.max(7, (0.14 / head[2]) * focal), 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '12px system-ui, sans-serif';
      ctx.fillText(`${a.name} (${a.action})`, head[0] - 28, head[1] - 14);
    });
  };
  drawStage(0.15);

  const scrub = document.getElementById('dir-scrub');
  scrub.addEventListener('input', () => {
    const v = Number(scrub.value);
    document.getElementById('dir-scrub-val').textContent = v.toFixed(2);
    drawStage(v);
  });

  document.getElementById('btn-run-director').addEventListener('click', async () => {
    state.current = await api(`/api/projects/${p.id}/shots/${sh.id}/direct`, { method: 'POST', body: '{}' });
    renderAll();
  });

  document.getElementById('btn-save-blocking').addEventListener('click', async () => {
    const updated = JSON.parse(JSON.stringify(blk));
    updated.camera.start_pos.z = Number(document.getElementById('cam-sz').value) || 4.2;
    updated.camera.end_pos.z = Number(document.getElementById('cam-ez').value) || 3.1;
    updated.camera.fov_deg = Number(document.getElementById('cam-fov').value) || 48;
    updated.camera.easing = document.getElementById('cam-easing').value;
    document.querySelectorAll('.act-x').forEach(inp => {
      const idx = Number(inp.dataset.idx);
      updated.actors[idx].start_pos.x = Number(inp.value) || 0;
      updated.actors[idx].end_pos.x = Number(inp.value) || 0;
    });
    document.querySelectorAll('.act-z').forEach(inp => {
      const idx = Number(inp.dataset.idx);
      updated.actors[idx].start_pos.z = Number(inp.value) || 0;
      updated.actors[idx].end_pos.z = Number(inp.value) || 0;
    });
    document.querySelectorAll('.act-yaw').forEach(inp => {
      updated.actors[Number(inp.dataset.idx)].yaw_deg = Number(inp.value) || 0;
    });
    document.querySelectorAll('.act-action').forEach(sel => {
      updated.actors[Number(sel.dataset.idx)].action = sel.value;
    });
    state.current = await api(`/api/projects/${p.id}/shots/${sh.id}/blocking`, {
      method: 'PUT',
      body: JSON.stringify(updated),
    });
    renderAll();
  });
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
