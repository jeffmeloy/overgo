// Modular Script, Scene State, @Assets, Table Read, Beat Split & 3-Tier Prompt Assist View.
// Drives only the public BookStudio HTTP API with optimistic expected_revision concurrency.

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function renderScriptStudioView(container, p, { api, onProjectUpdated }) {
  if (!container) return;
  if (!p) {
    container.innerHTML = `<div class="panel">Select or create a project to inspect its versioned screenplay, scene states, and @asset references.</div>`;
    return;
  }

  const scenes = [];
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      scenes.push({ ch, sc });
    }
  }
  const staleCount = scenes.reduce((n, { sc }) => n + (sc.shots || []).filter(sh => sh.stale).length, 0);

  container.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head" style="flex-wrap:wrap;gap:8px">
        <div>
          <h3>Screenplay, Scene State &amp; @Asset Registry</h3>
          <span class="muted">Rev <b>${p.revision || 1}</b> · ${scenes.length} scene(s) · ${(p.characters || []).length} cast + ${(p.locations || []).length} set/prop @assets · Stale shots: <b>${staleCount}</b></span>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button id="btn-import-3act" class="btn btn-secondary btn-sm">Import Full 3-Act Monkey's Paw</button>
          <button id="btn-run-table-read" class="btn btn-primary btn-sm">Run Pre-Render Table Read</button>
          <button id="btn-save-ckpt-script" class="btn btn-secondary btn-sm">Save Checkpoint</button>
        </div>
      </div>
      <div id="table-read-out" style="margin-top:8px"></div>
    </div>

    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head"><h3>Canonical Screenplay @Assets (Multi-View Sheets)</h3></div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:6px">
        ${(p.characters || []).map(c => `<span class="badge" title="${esc(c.visual_prompt)}">${esc(c.handle || '@' + c.id)} · ${esc(c.sheet_layout || 'turnaround_16x9')}</span>`).join('')}
        ${(p.locations || []).map(l => `<span class="badge" title="${esc(l.visual_prompt)}">${esc(l.handle || '@' + l.id)} · ${esc(l.kind || 'location')} (${esc(l.sheet_layout || 'grid_2x2')})</span>`).join('')}
      </div>
    </div>

    <div id="script-scenes-list">
      ${scenes.map(({ ch, sc }) => renderSceneBlock(p, ch, sc)).join('') || '<div class="panel muted">No screenplay scenes yet. Click <b>Import Full 3-Act Monkey\'s Paw</b> or run <b>Screen Plan</b>.</div>'}
    </div>
  `;

  container.querySelector('#btn-import-3act')?.addEventListener('click', async () => {
    try {
      const res = await api(`/api/projects/${p.id}/import-screenplan`, {
        method: 'POST',
        body: JSON.stringify({ example_id: 'monkeys-paw-full-3act' }),
      });
      onProjectUpdated(res.project);
    } catch (err) {
      alert(`Import failed: ${err.message}`);
    }
  });

  container.querySelector('#btn-run-table-read')?.addEventListener('click', async () => {
    const out = container.querySelector('#table-read-out');
    out.innerHTML = '<span class="muted">Running text-only table read…</span>';
    try {
      const rep = await api(`/api/projects/${p.id}/table-read`, { method: 'POST', body: '{}' });
      const badge = rep.pass && rep.warning_count === 0
        ? `<span class="badge" style="background:#14532d;color:#bbf7d0">PASS · 0 errors / 0 warnings (${rep.total_lines} lines, ${rep.total_assets} @assets)</span>`
        : `<span class="badge" style="background:#7c2d12;color:#fed7aa">${rep.error_count} error(s), ${rep.warning_count} warning(s)</span>`;
      const items = (rep.findings || []).map(f =>
        `<div style="font-size:12px;margin-top:4px;padding:6px;border-radius:6px;background:rgba(255,255,255,0.04)">
          <b>[${esc(f.severity)}] ${esc(f.code)}</b> · line <code>${esc(f.line_id || f.shot_id)}</code> (${esc(f.defect_class)}): ${esc(f.message)}
          ${f.suggestion ? `<div class="muted">→ ${esc(f.suggestion)}</div>` : ''}
        </div>`
      ).join('');
      out.innerHTML = badge + items;
    } catch (err) {
      out.innerHTML = `<span style="color:#fca5a5">Table read error: ${esc(err.message)}</span>`;
    }
  });

  container.querySelector('#btn-save-ckpt-script')?.addEventListener('click', async () => {
    const label = prompt('Checkpoint label (lightweight JSON snapshot, zero media copy):', `rev-${p.revision || 1}`);
    if (label === null) return;
    try {
      const res = await api(`/api/projects/${p.id}/checkpoints`, {
        method: 'POST',
        body: JSON.stringify({ label }),
      });
      onProjectUpdated(res.project);
    } catch (err) {
      alert(`Checkpoint failed: ${err.message}`);
    }
  });

  // Wire per-shot Split Beat & 3-Tier Prompt Assist controls.
  container.querySelectorAll('.btn-split-shot').forEach(btn => {
    btn.addEventListener('click', async () => {
      const shotId = btn.dataset.shot;
      try {
        const res = await api(`/api/projects/${p.id}/shots/${shotId}/split`, {
          method: 'POST',
          body: JSON.stringify({ expected_revision: p.revision || 1 }),
        });
        if (!res.split) {
          alert(`Shot ${shotId} is short enough for one segment — no split needed.`);
          return;
        }
        onProjectUpdated(res.project);
      } catch (err) {
        alert(`Split failed: ${err.message}`);
      }
    });
  });

  container.querySelectorAll('.btn-assist-preview, .btn-assist-apply').forEach(btn => {
    btn.addEventListener('click', async () => {
      const shotId = btn.dataset.shot;
      const apply = btn.classList.contains('btn-assist-apply');
      const card = btn.closest('.script-shot-card');
      const scope = card.querySelector('.assist-scope').value;
      const target = card.querySelector('.assist-target').value;
      const style = card.querySelector('.assist-style').value;
      const instruction = card.querySelector('.assist-instr').value.trim();
      const diffEl = card.querySelector('.assist-diff');
      try {
        const res = await api(`/api/projects/${p.id}/shots/${shotId}/prompt-assist`, {
          method: 'POST',
          body: JSON.stringify({
            expected_revision: p.revision || 1,
            scope,
            target,
            style,
            instruction,
            apply,
          }),
        });
        const a = res.assist;
        if (apply) {
          onProjectUpdated(res.project);
          return;
        }
        diffEl.innerHTML = (a.changes || []).length === 0
          ? '<span class="muted">No changes proposed (enter an instruction or pick another scale/style).</span>'
          : (a.changes || []).map(ch => `
              <div style="font-size:12px;margin-top:4px;padding:6px;border-radius:6px;background:rgba(255,255,255,0.05)">
                <span class="badge">${esc(ch.status)}</span> <b>${esc(ch.field)}</b>
                <div class="muted" style="text-decoration:line-through">${esc(ch.before)}</div>
                <div style="color:#86efac">${esc(ch.after)}</div>
              </div>
            `).join('');
      } catch (err) {
        diffEl.innerHTML = `<span style="color:#fca5a5">${esc(err.message)}</span>`;
      }
    });
  });
}

function renderSceneBlock(p, ch, sc) {
  const ss = sc.scene_state || {};
  const wardrobe = Object.entries(ss.wardrobe_states || {}).map(([k, v]) => `${k}=${v}`).join(' · ');
  const props = Object.entries(ss.prop_owners || {}).map(([k, v]) => `${k}→${v}`).join(' · ');
  const stateCues = (sc.lines || []).filter(l => l.kind === 'state_cue');

  return `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head">
        <div>
          <h3>${esc(sc.title || sc.id)} <span class="muted">(${esc(ch.id)} / ${esc(sc.id)})</span></h3>
          <div class="muted" style="font-size:12px">
            Set: <code>${esc(sc.location_id)}</code> · Weather: <code>${esc(ss.weather_state || 'dry_indoors')}</code> · Light: <code>${esc(ss.lighting_state || sc.lighting_key || '')}</code>
            ${props ? ` · Props: <code>${esc(props)}</code>` : ''}
            ${wardrobe ? `<br/>Wardrobe: ${esc(wardrobe)}` : ''}
          </div>
        </div>
      </div>
      ${stateCues.map(c => `<div style="font-size:12px;margin:6px 0;padding:6px;border-left:3px solid #38bdf8;background:rgba(56,189,248,0.08)"><b>State Cue <code>${esc(c.id)}</code>:</b> ${esc(c.text)}</div>`).join('')}
      <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px">
        ${(sc.shots || []).map(sh => renderShotRow(sh)).join('')}
      </div>
    </div>
  `;
}

function renderShotRow(sh) {
  const staleBadge = sh.stale
    ? `<span class="badge" style="background:#7c2d12;color:#fed7aa" title="${esc(sh.stale_reason || '')}">STALE</span>`
    : (sh.rendered_digest ? `<span class="badge" style="background:#14532d;color:#bbf7d0">FRESH</span>` : `<span class="badge">UNRENDERED</span>`);
  return `
    <div class="script-shot-card" style="padding:10px;border:1px solid rgba(255,255,255,0.08);border-radius:8px;background:rgba(255,255,255,0.02)">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
        <div>
          <b>${esc(sh.id)}</b> · ${Number(sh.target_seconds || 0).toFixed(1)}s · <code>${esc(sh.transition_in || sh.mode)}</code> ${staleBadge}
          ${(sh.asset_refs || []).map(a => `<span class="badge" style="margin-left:4px">${esc(a)}</span>`).join('')}
        </div>
        <div style="display:flex;gap:6px">
          <button class="btn btn-secondary btn-sm btn-split-shot" data-shot="${esc(sh.id)}">Split Beat</button>
        </div>
      </div>
      <div style="font-size:12px;margin-top:6px">
        <div><b>Action (<code>${esc(sh.id)}-act</code>):</b> ${esc(sh.visual_prompt)}</div>
        ${sh.dialog_text ? `<div style="margin-top:3px"><b>Dialogue (<code>${esc(sh.id)}-dlg</code> · ${esc(sh.speaker_id)}):</b> "${esc(sh.dialog_text)}"</div>` : ''}
        <div class="muted" style="margin-top:3px">Camera: ${esc(sh.camera)} · Digest: <code>${esc((sh.input_digest || '').slice(0, 10))}</code></div>
      </div>
      <details style="margin-top:6px;font-size:12px">
        <summary style="cursor:pointer;color:#93c5fd">✨ 3-Tier Prompt Assist (Field / Block / Clip + Atomic Undo)</summary>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px">
          <select class="assist-scope"><option value="field">Tier 1: Field</option><option value="block" selected>Tier 2: Block</option><option value="clip">Tier 3: Whole Clip</option></select>
          <select class="assist-target"><option value="camera">camera</option><option value="visual_prompt">visual_prompt</option><option value="acting">acting</option><option value="soundscape">soundscape</option><option value="continuity">continuity</option></select>
          <select class="assist-style"><option value="short">Short</option><option value="detailed" selected>Detailed</option><option value="elaborate">Elaborate</option></select>
          <input class="assist-instr" type="text" placeholder="Direction note (preserves @assets)..." style="flex:1;min-width:180px" />
          <button class="btn btn-secondary btn-sm btn-assist-preview" data-shot="${esc(sh.id)}">Preview Diff</button>
          <button class="btn btn-primary btn-sm btn-assist-apply" data-shot="${esc(sh.id)}">Apply (+Undo Ckpt)</button>
        </div>
        <div class="assist-diff" style="margin-top:6px"></div>
      </details>
    </div>
  `;
}
