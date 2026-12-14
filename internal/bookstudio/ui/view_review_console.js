// Modular Qwen4 VLM & ASR Review Console View — shows per-shot evidence frames,
// scores, and one-click finding routing (script_defect -> Script Studio, render_defect -> Re-roll).

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function renderReviewConsoleView(container, p, { api, onProjectUpdated, onJumpToTab }) {
  if (!container) return;
  if (!p) {
    container.innerHTML = `<div class="panel">Select a project to inspect Qwen4 VLM &amp; ASR consistency review findings.</div>`;
    return;
  }

  const shots = [];
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      for (const sh of (sc.shots || [])) shots.push(sh);
    }
  }
  const reviewed = shots.filter(s => s.review);
  const passed = reviewed.filter(s => s.review.pass).length;

  container.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head" style="flex-wrap:wrap;gap:8px">
        <div>
          <h3>Qwen4 VLM &amp; ASR Review Console</h3>
          <span class="muted">${reviewed.length}/${shots.length} shots reviewed · ${passed} passed · route script defects to Script Studio or render defects to Range Patch / Re-roll</span>
        </div>
      </div>
    </div>

    <div style="display:flex;flex-direction:column;gap:10px">
      ${shots.map(sh => renderReviewShotCard(p.id, sh)).join('')}
    </div>
  `;

  container.querySelectorAll('.btn-run-review-shot').forEach(btn => {
    btn.addEventListener('click', async () => {
      btn.disabled = true;
      btn.textContent = 'Reviewing...';
      try {
        const updated = await api(`/api/projects/${p.id}/shots/${btn.dataset.shot}/review`, { method: 'POST', body: '{}' });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Review failed: ${err.message}`);
        btn.disabled = false;
        btn.textContent = '🔍 Review Shot';
      }
    });
  });

  container.querySelectorAll('.btn-route-script').forEach(btn => {
    btn.addEventListener('click', () => {
      if (onJumpToTab) onJumpToTab('script', btn.dataset.shot);
    });
  });

  container.querySelectorAll('.btn-route-reroll').forEach(btn => {
    btn.addEventListener('click', async () => {
      const instr = btn.dataset.edit || prompt(`Render fix instruction for ${btn.dataset.shot}:`, '');
      if (instr === null) return;
      try {
        const updated = await api(`/api/projects/${p.id}/shots/${btn.dataset.shot}/regenerate`, {
          method: 'POST',
          body: JSON.stringify({ edit_instruction: instr }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Re-roll failed: ${err.message}`);
      }
    });
  });
}

function renderReviewShotCard(projId, sh) {
  const rv = sh.review;
  const att = (sh.attempts || []).find(a => a.id === sh.selected_attempt_id) || (sh.attempts || []).slice(-1)[0];
  const kf = att?.keyframe_path || '';

  return `
    <div class="panel" style="font-size:12px">
      <div class="panel-head" style="flex-wrap:wrap;gap:6px">
        <div>
          <strong>${esc(sh.id)}</strong>
          ${rv
            ? `<span class="badge ${rv.pass ? 'ok' : 'warn'}">${rv.pass ? 'PASS' : 'NEEDS EDIT'} · overall ${Number(rv.overall_score || 0).toFixed(2)} (char ${Number(rv.character_score || 0).toFixed(2)} / set ${Number(rv.setting_score || 0).toFixed(2)} / act ${Number(rv.action_score || 0).toFixed(2)})</span>`
            : `<span class="badge">Unreviewed</span>`}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button class="btn btn-secondary btn-sm btn-run-review-shot" data-shot="${esc(sh.id)}">🔍 Review Shot</button>
          <button class="btn btn-secondary btn-sm btn-route-script" data-shot="${esc(sh.id)}">✎ Fix in Script</button>
          <button class="btn btn-secondary btn-sm btn-route-reroll" data-shot="${esc(sh.id)}" data-edit="${esc(rv?.edit_instruction || '')}">↻ Re-roll Render</button>
        </div>
      </div>
      <div style="display:flex;gap:12px;margin-top:8px;flex-wrap:wrap;align-items:flex-start">
        ${kf ? `<img src="/artifacts/${esc(projId)}/${esc(kf)}" alt="${esc(sh.id)} keyframe" style="width:200px;border-radius:6px;border:1px solid rgba(255,255,255,0.1)" />` : ''}
        <div style="flex:1;min-width:240px">
          ${rv?.summary ? `<div style="margin-bottom:6px"><b>Verdict:</b> ${esc(rv.summary)}</div>` : '<div class="muted">No VLM review verdict yet.</div>'}
          ${rv?.edit_instruction ? `<div style="margin-bottom:6px;color:#fbbf24"><b>Suggested Edit:</b> ${esc(rv.edit_instruction)}</div>` : ''}
          ${(rv?.findings || []).length ? `<ul style="margin:4px 0 0 16px;padding:0">${rv.findings.map(f => `<li><b>[${esc(f.severity || 'minor')} · ${esc(f.category || 'general')}]</b> ${esc(f.detail)}</li>`).join('')}</ul>` : ''}
        </div>
      </div>
    </div>
  `;
}
