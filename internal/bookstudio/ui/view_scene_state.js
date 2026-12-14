// Modular Scene State & Pre-Render Gate View (presence, marks, prop ownership,
// lighting/weather/wardrobe state cues, and pre-GPU continuity/table-read gate).

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function renderSceneStateView(container, p, { api }) {
  if (!container) return;
  if (!p) {
    container.innerHTML = `<div class="panel">Select a project to inspect per-scene cast presence, prop ownership, lighting/weather state, and the pre-render gate.</div>`;
    return;
  }

  const charName = new Map((p.characters || []).map(c => [c.id, c.name || c.id]));
  const locName = new Map((p.locations || []).map(l => [l.id, l.name || l.id]));
  const scenes = [];
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      scenes.push({ ch, sc });
    }
  }

  container.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head" style="flex-wrap:wrap;gap:8px">
        <div>
          <h3>Pre-Render Structural, Pacing &amp; Safe-Zone Gate</h3>
          <span class="muted">Validates transitions, render modes, 180° axis, cast presence, subtitle safe-zones, and @asset bindings before GPU spend.</span>
        </div>
        <button id="btn-run-pre-render-gate" class="btn btn-primary btn-sm">✓ Run Pre-Render Gate</button>
      </div>
      <div id="pre-render-gate-out" class="muted" style="margin-top:8px;font-size:12px">Click <b>Run Pre-Render Gate</b> to audit all scenes and shots.</div>
    </div>

    <div style="display:flex;flex-direction:column;gap:10px">
      ${scenes.length === 0
        ? `<div class="panel muted">No scenes yet. Import a screenplay or run Stage 1.</div>`
        : scenes.map(({ ch, sc }) => renderSceneStateCard(ch, sc, charName, locName)).join('')}
    </div>
  `;

  container.querySelector('#btn-run-pre-render-gate')?.addEventListener('click', async () => {
    const out = container.querySelector('#pre-render-gate-out');
    out.textContent = 'Running pre-render gate...';
    try {
      const gate = await api(`/api/projects/${p.id}/pre-render-gate`);
      const badge = gate.pass
        ? `<span class="badge ok">PASS</span>`
        : `<span class="badge warn">BLOCKED (${gate.error_count} errors, ${gate.warning_count} warnings)</span>`;
      const issues = [
        ...(gate.continuity?.issues || []).map(i => `[${i.severity}] ${i.code} (${i.shot_id || i.scene_id || 'project'}): ${i.detail}`),
        ...(gate.table_read?.findings || []).map(f => `[${f.severity}] ${f.code} (${f.shot_id || f.line_id || 'script'}): ${f.detail}`),
      ];
      out.innerHTML = `
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">${badge} <span>${gate.continuity?.total_shots || 0} shots · ${Number(gate.continuity?.total_duration_sec || 0).toFixed(1)}s · avg ${Number(gate.continuity?.average_wpm || 0).toFixed(0)} WPM</span></div>
        ${issues.length === 0
          ? '<div class="muted">Zero continuity, transition, pacing, or asset-binding findings. Safe to render.</div>'
          : `<ul style="margin:4px 0 0 18px;padding:0">${issues.map(line => `<li>${esc(line)}</li>`).join('')}</ul>`}
      `;
    } catch (err) {
      out.textContent = `Pre-render gate failed: ${err.message}`;
    }
  });
}

function renderSceneStateCard(ch, sc, charName, locName) {
  const st = sc.scene_state || {};
  const present = (st.present_character_ids || []).map(id => charName.get(id) || id);
  const props = Object.entries(st.prop_owners || {});
  const wardrobe = Object.entries(st.wardrobe_states || {});
  const marks = (sc.set_layout?.initial_cast || []).map(m => `${charName.get(m.character_id) || m.character_id} @ ${m.mark_id || 'mark'} (${m.posture || 'standing'})`);
  const shots = sc.shots || [];
  const staleCount = shots.filter(s => s.stale).length;

  return `
    <div class="panel">
      <div class="panel-head" style="flex-wrap:wrap;gap:6px">
        <div>
          <strong>Act ${esc(ch.index)} · ${esc(sc.id)} — ${esc(sc.title || 'Untitled Scene')}</strong>
          <span class="muted"> · Set: ${esc(locName.get(sc.location_id) || sc.location_id || 'unset')}</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <span class="badge">${shots.length} shots</span>
          ${staleCount > 0 ? `<span class="badge warn">${staleCount} stale</span>` : `<span class="badge ok">in sync</span>`}
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:8px;font-size:12px">
        <div>
          <div class="muted">Present Cast</div>
          <div>${present.length ? esc(present.join(', ')) : '<span class="muted">None recorded</span>'}</div>
        </div>
        <div>
          <div class="muted">Lighting &amp; Weather State</div>
          <div>${esc(st.lighting_state || sc.lighting_key || 'natural')} · ${esc(st.weather_state || 'dry_interior')}</div>
        </div>
        <div>
          <div class="muted">Prop Ownership</div>
          <div>${props.length ? props.map(([k, v]) => `<code>${esc(k)}</code> → ${esc(charName.get(v) || v)}`).join('<br/>') : '<span class="muted">No bound props</span>'}</div>
        </div>
        <div>
          <div class="muted">Wardrobe Cues</div>
          <div>${wardrobe.length ? wardrobe.map(([k, v]) => `${esc(charName.get(k) || k)}: ${esc(v)}`).join('<br/>') : '<span class="muted">Default canonical cards</span>'}</div>
        </div>
      </div>
      ${marks.length ? `<div class="muted" style="font-size:12px;margin-top:8px"><b>Initial Room Marks:</b> ${esc(marks.join(' · '))}</div>` : ''}
    </div>
  `;
}
