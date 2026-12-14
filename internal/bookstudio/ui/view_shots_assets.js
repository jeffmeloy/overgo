// Modular Character/Location Asset Cards, Media Upload (magic-byte verified),
// and Per-Shot Take Comparison (Approve / Discard staging) View.

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function renderShotsAssetsView(container, p, { api, onProjectUpdated }) {
  if (!container) return;
  if (!p) {
    container.innerHTML = `<div class="panel">Select a project to view Krea+Kontext character diptychs, location plates, and compare shot takes.</div>`;
    return;
  }

  const chars = p.characters || [];
  const locs = p.locations || [];
  const shots = [];
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      for (const sh of (sc.shots || [])) shots.push(sh);
    }
  }

  container.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head" style="flex-wrap:wrap;gap:8px">
        <div>
          <h3>Canonical Reference Cards (FLUX.1-Krea + Kontext)</h3>
          <span class="muted">${chars.length} cast · ${locs.length} sets/props · upload custom PNG/JPEG/WebP/WAV/MP4 (magic-byte verified)</span>
        </div>
        <div style="display:flex;gap:8px;align-items:center">
          <input id="asset-upload-input" type="file" accept=".png,.jpg,.jpeg,.webp,.wav,.mp3,.mp4" style="font-size:12px" />
          <button id="btn-asset-upload" class="btn btn-secondary btn-sm">⬆ Upload Asset</button>
        </div>
      </div>
      <div id="asset-upload-status" class="muted" style="font-size:12px;margin-top:6px"></div>
      <div class="card-grid" style="margin-top:10px">
        ${chars.map(c => {
          const img = c.turnaround_sheet_path || c.face_image_path || '';
          return `
            <div class="card">
              ${img ? `<img src="/artifacts/${esc(p.id)}/${esc(img)}" alt="${esc(c.name)}" />` : ''}
              <div class="card-body">
                <div class="card-head">
                  <strong>${esc(c.handle || '@' + c.id)} · ${esc(c.name)}</strong>
                  <span class="badge ${c.consistency_pass ? 'ok' : 'warn'}">${c.consistency_pass ? 'Verified' : 'Pending'}</span>
                </div>
                <div class="muted" style="font-size:12px">Layout: ${esc(c.sheet_layout || 'diptych')} · Voice: ${esc(c.voice_profile || 'default')}</div>
                <div style="font-size:12px;margin-top:4px">${esc(c.visual_prompt)}</div>
                <div class="actions" style="margin-top:6px">
                  <button class="btn btn-secondary btn-sm btn-edit-char" data-char="${esc(c.id)}">✎ Edit Card / Voice</button>
                </div>
              </div>
            </div>`;
        }).join('')}
        ${locs.map(l => {
          const img = l.grid_sheet_path || l.image_path || '';
          return `
            <div class="card">
              ${img ? `<img src="/artifacts/${esc(p.id)}/${esc(img)}" alt="${esc(l.name)}" />` : ''}
              <div class="card-body">
                <div class="card-head">
                  <strong>${esc(l.handle || '@' + l.id)} · ${esc(l.name)}</strong>
                  <span class="badge">${esc(l.kind || 'location')}</span>
                </div>
                <div style="font-size:12px;margin-top:4px">${esc(l.visual_prompt)}</div>
              </div>
            </div>`;
        }).join('')}
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h3>Shot Takes &amp; Approve / Discard Staging</h3>
        <span class="muted">${shots.filter(s => s.stale).length} stale · ${shots.length} total shots</span>
      </div>
      <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px">
        ${shots.map(sh => renderShotTakesRow(p.id, sh)).join('')}
      </div>
    </div>
  `;

  container.querySelector('#btn-asset-upload')?.addEventListener('click', async () => {
    const input = container.querySelector('#asset-upload-input');
    const status = container.querySelector('#asset-upload-status');
    const file = input?.files?.[0];
    if (!file) {
      status.textContent = 'Select a PNG, JPEG, WebP, WAV, MP3, or MP4 file first.';
      return;
    }
    status.textContent = `Uploading ${file.name}...`;
    try {
      const buf = await file.arrayBuffer();
      const res = await fetch(`/api/projects/${p.id}/assets/upload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: buf,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      status.innerHTML = `Uploaded verified <b>${esc(data.kind)}</b>: <code>${esc(data.path)}</code> (${data.bytes} bytes)`;
    } catch (err) {
      status.textContent = `Upload rejected: ${err.message}`;
    }
  });

  container.querySelectorAll('.btn-edit-char').forEach(btn => {
    btn.addEventListener('click', async () => {
      const c = chars.find(x => x.id === btn.dataset.char);
      if (!c) return;
      const vp = prompt(`Visual prompt for ${c.name}:`, c.visual_prompt || '');
      if (vp === null) return;
      const voice = prompt(`Voice profile for ${c.name}:`, c.voice_profile || '');
      if (voice === null) return;
      try {
        const updated = await api(`/api/projects/${p.id}/characters/${c.id}`, {
          method: 'PATCH',
          body: JSON.stringify({ visual_prompt: vp, voice_profile: voice }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Character update failed: ${err.message}`);
      }
    });
  });

  container.querySelectorAll('.btn-approve-take').forEach(btn => {
    btn.addEventListener('click', async () => {
      try {
        const updated = await api(`/api/projects/${p.id}/shots/${btn.dataset.shot}/select-take`, {
          method: 'POST',
          body: JSON.stringify({ attempt_id: btn.dataset.take }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Select take failed: ${err.message}`);
      }
    });
  });

  container.querySelectorAll('.btn-reroll-shot').forEach(btn => {
    btn.addEventListener('click', async () => {
      const instr = prompt(`Optional edit note for regenerating ${btn.dataset.shot}:`, '');
      if (instr === null) return;
      try {
        const updated = await api(`/api/projects/${p.id}/shots/${btn.dataset.shot}/regenerate`, {
          method: 'POST',
          body: JSON.stringify({ edit_instruction: instr }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Regenerate failed: ${err.message}`);
      }
    });
  });
}

function renderShotTakesRow(projId, sh) {
  const attempts = sh.attempts || [];
  const activeID = sh.selected_attempt_id || (attempts.length ? attempts[attempts.length - 1].id : '');
  const latestID = attempts.length ? attempts[attempts.length - 1].id : '';
  const hasPendingCandidate = attempts.length >= 2 && latestID !== activeID;

  return `
    <div style="padding:8px 10px;border:1px solid rgba(255,255,255,0.08);border-radius:8px;font-size:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px">
        <div>
          <strong>${esc(sh.id)}</strong> · ${esc(sh.mode || 't2v')} · ${esc(sh.transition_in || 'cut')} · ${Number(sh.target_seconds || 0).toFixed(1)}s
          ${sh.stale ? `<span class="badge warn" title="${esc(sh.stale_reason || 'stale')}">STALE</span>` : `<span class="badge ok">CLEAN</span>`}
          ${hasPendingCandidate ? `<span class="badge warn">Candidate Ready</span>` : ''}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          ${attempts.map(att => {
            const isActive = att.id === activeID;
            return `<button class="btn ${isActive ? 'btn-primary' : 'btn-secondary'} btn-sm btn-approve-take" data-shot="${esc(sh.id)}" data-take="${esc(att.id)}">${isActive ? '★ ' : '✓ Approve '}${esc(att.id)}</button>`;
          }).join('')}
          <button class="btn btn-secondary btn-sm btn-reroll-shot" data-shot="${esc(sh.id)}">↻ Re-roll</button>
        </div>
      </div>
      ${sh.asset_refs?.length ? `<div class="muted" style="margin-top:4px">Refs: ${esc(sh.asset_refs.join(', '))}</div>` : ''}
    </div>
  `;
}
