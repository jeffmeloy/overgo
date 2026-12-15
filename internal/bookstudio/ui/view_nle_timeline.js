// Modular NLE Timeline, Proportional Strip, WebP/Proxy Previews, CPU Audio Patch (-c:v copy),
// Multi-Lane Overlap Switch, Keyboard Transport (Space, J/K/L, I/O, M), Checkpoints & Share Teasers.

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

let transportBound = false;

export function renderNLETimelineView(container, p, { api, onProjectUpdated }) {
  if (!container) return;
  if (!p) {
    container.innerHTML = `<div class="panel">Select a project to scrub the NLE timeline, apply CPU audio patches, manage checkpoints, and export Draft vs. Master cuts.</div>`;
    return;
  }

  const fps = Math.max(1, Number(p.config?.fps || 24));
  const snapFrames = Math.max(1, Math.round(fps * 0.5));
  const shots = [];
  let totalDur = 0;
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      for (const sh of (sc.shots || [])) {
        const dur = Math.max(0.5, Number(sh.measured_audio_sec || sh.target_seconds || 4.0));
        shots.push({ sh, sceneId: sc.id, startSec: totalDur, durSec: dur });
        totalDur += dur;
      }
    }
  }
  const activeVideo = p.draft_path || p.composite_path || (shots.find(x => (x.sh.attempts || []).length)?.sh?.attempts?.slice(-1)?.[0]?.video_path) || '';

  container.innerHTML = `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head" style="flex-wrap:wrap;gap:8px">
        <div>
          <h3>NLE Timeline, Audio Patches &amp; Two-Tier Export</h3>
          <span class="muted">Keys: <code>Space</code> Play/Pause · <code>J/K/L</code> Shuttle · <code>I/O</code> Mark Range · <code>M</code> Marker · Total ${totalDur.toFixed(1)}s</span>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button id="btn-export-draft" class="btn btn-secondary btn-sm">⚡ Export Draft (Packet-Copy)</button>
          <button id="btn-export-nle-xml" class="btn btn-secondary btn-sm">🎬 Export Resolve / Premiere (XML+EDL)</button>
          <button id="btn-build-dailies" class="btn btn-secondary btn-sm">📋 Build Dailies + Notes</button>
          <button id="btn-export-teaser-gif" class="btn btn-secondary btn-sm">🎞 Share GIF Teaser</button>
          <button id="btn-export-teaser-webp" class="btn btn-secondary btn-sm">✨ Share WebP Teaser</button>
          <button id="btn-save-ckpt-nle" class="btn btn-secondary btn-sm">💾 Save JSON Checkpoint</button>
        </div>
      </div>
      <div id="nle-teaser-status" class="muted" style="font-size:12px;margin-top:6px"></div>

      ${activeVideo && activeVideo.endsWith('.mp4') ? `
        <div style="margin-top:10px">
          <video id="nle-preview-video" controls style="width:100%;max-height:360px;border-radius:8px;background:#000" src="/artifacts/${esc(p.id)}/${esc(activeVideo)}"></video>
          <div id="nle-transport-readout" class="muted" style="font-size:12px;margin-top:4px">Loaded: <code>${esc(activeVideo)}</code></div>
        </div>` : `<div class="muted" style="margin-top:8px">Render shots or click <b>Export Draft</b> to scrub proxy/master video here.</div>`}

      ${shots.length > 0 ? `
        <div style="margin-top:12px">
          <div class="muted" style="font-size:11px;margin-bottom:4px">Proportional Timeline Strip (click to seek · drag clips within a scene to reorder · teal = clean, amber = stale)</div>
          <div id="nle-timeline-strip" style="display:flex;gap:3px;width:100%;overflow-x:auto;padding:4px;background:rgba(0,0,0,0.35);border-radius:8px">
            ${shots.map(({ sh, sceneId, startSec, durSec }) => {
              const pct = Math.max(4, (durSec / Math.max(1, totalDur)) * 100);
              const border = sh.stale ? '#f59e0b' : '#14b8a6';
              const staleTip = sh.stale && sh.stale_reason ? ` · STALE: ${sh.stale_reason}` : '';
              return `
                <button class="nle-strip-clip" draggable="true" data-scene="${esc(sceneId)}" data-start="${startSec.toFixed(2)}" data-shot="${esc(sh.id)}"
                  title="${esc(sh.id)} (${durSec.toFixed(1)}s · ${esc(sh.transition_in || 'cut')}${esc(staleTip)})"
                  style="flex:${pct.toFixed(2)} 1 72px;min-width:64px;padding:6px 4px;border-radius:5px;border:1px solid ${border};background:rgba(20,184,166,0.12);color:inherit;cursor:grab;text-align:left;font-size:11px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">
                  <div><b>${esc(sh.id)}</b>${sh.stale ? ' ⚠' : ''}</div>
                  <div class="muted">${durSec.toFixed(1)}s</div>
                </button>`;
            }).join('')}
          </div>
        </div>` : ''}
    </div>

    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head"><h3>Lightweight JSON Checkpoints (Zero Media Duplication)</h3></div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:6px">
        ${(p.checkpoints || []).length === 0
          ? '<span class="muted">No checkpoints yet. Prompt Assist and Save Checkpoint create instant undo snapshots here.</span>'
          : (p.checkpoints || []).slice().reverse().map(ck => `
              <div style="padding:6px 10px;border-radius:6px;background:rgba(255,255,255,0.05);display:flex;align-items:center;gap:8px;font-size:12px">
                <b>${esc(ck.label)}</b> <span class="muted">(${esc(ck.id)} · ${ck.shot_count} shots)</span>
                <button class="btn btn-secondary btn-sm btn-restore-ckpt" data-ckpt="${esc(ck.id)}">↩ Restore</button>
              </div>`).join('')}
      </div>
    </div>

    <div class="panel">
      <div class="panel-head"><h3>Per-Shot NLE Lanes, Snap-0.5s Trims, Take Staging &amp; CPU Audio Patches</h3></div>
      <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px">
        ${shots.map(({ sh }) => renderShotNLECard(p.id, sh, fps, snapFrames)).join('')}
      </div>
    </div>
  `;

  let draggedClip = null;
  container.querySelectorAll('.nle-strip-clip').forEach(btn => {
    btn.addEventListener('click', () => {
      const vid = document.getElementById('nle-preview-video');
      const readout = document.getElementById('nle-transport-readout');
      const t = Number(btn.dataset.start) || 0;
      if (vid) {
        vid.currentTime = t;
      }
      if (readout) {
        readout.textContent = `Jumped to ${btn.dataset.shot} @ ${t.toFixed(2)}s`;
      }
    });
    btn.addEventListener('dragstart', (e) => {
      draggedClip = { shotId: btn.dataset.shot, sceneId: btn.dataset.scene };
      e.dataTransfer?.setData('text/plain', btn.dataset.shot);
    });
    btn.addEventListener('dragover', (e) => {
      if (draggedClip && draggedClip.sceneId === btn.dataset.scene && draggedClip.shotId !== btn.dataset.shot) {
        e.preventDefault();
      }
    });
    btn.addEventListener('drop', async (e) => {
      e.preventDefault();
      if (!draggedClip || draggedClip.sceneId !== btn.dataset.scene || draggedClip.shotId === btn.dataset.shot) return;
      const sceneShots = shots.filter(x => x.sceneId === btn.dataset.scene).map(x => x.sh.id);
      const fromIdx = sceneShots.indexOf(draggedClip.shotId);
      const toIdx = sceneShots.indexOf(btn.dataset.shot);
      draggedClip = null;
      if (fromIdx < 0 || toIdx < 0 || fromIdx === toIdx) return;
      const [moved] = sceneShots.splice(fromIdx, 1);
      sceneShots.splice(toIdx, 0, moved);
      try {
        const updated = await api(`/api/projects/${p.id}/scenes/${btn.dataset.scene}/reorder-shots`, {
          method: 'POST',
          body: JSON.stringify({ expected_revision: p.revision || 1, shot_ids: sceneShots }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Reorder failed: ${err.message}`);
      }
    });
  });

  container.querySelector('#btn-export-draft')?.addEventListener('click', async () => {
    try {
      const res = await api(`/api/projects/${p.id}/export-draft`, { method: 'POST', body: '{}' });
      alert(`Draft exported (${res.clips} clips, stream-copy): ${res.draft_path}`);
      const fresh = await api(`/api/projects/${p.id}`);
      onProjectUpdated(fresh);
    } catch (err) {
      alert(`Draft export failed: ${err.message}`);
    }
  });

  const exportTeaser = async (format) => {
    const status = container.querySelector('#nle-teaser-status');
    status.textContent = `Building capped ${format.toUpperCase()} share teaser...`;
    try {
      const res = await api(`/api/projects/${p.id}/share-teaser`, {
        method: 'POST',
        body: JSON.stringify({ format }),
      });
      status.innerHTML = `Ready: <a href="${esc(res.url)}" target="_blank">${esc(res.teaser_path)}</a>`;
    } catch (err) {
      status.textContent = `Teaser export failed: ${err.message}`;
    }
  };
  container.querySelector('#btn-export-teaser-gif')?.addEventListener('click', () => exportTeaser('gif'));
  container.querySelector('#btn-export-teaser-webp')?.addEventListener('click', () => exportTeaser('webp'));

  container.querySelector('#btn-export-nle-xml')?.addEventListener('click', async () => {
    const status = container.querySelector('#nle-teaser-status');
    status.textContent = 'Exporting FCPXML 1.10, FCP 7 XML, and CMX3600 EDL...';
    try {
      const res = await api(`/api/projects/${p.id}/export-nle`, {
        method: 'POST',
        body: JSON.stringify({ format: 'all' }),
      });
      status.textContent = `Exported ${res.clip_count} clips (${res.total_sec}s) to ${(res.files || []).length} NLE files.`;
    } catch (err) {
      status.textContent = `NLE export failed: ${err.message}`;
    }
  });

  container.querySelector('#btn-build-dailies')?.addEventListener('click', async () => {
    const status = container.querySelector('#nle-teaser-status');
    status.textContent = 'Scoring takes on CPU and assembling dailies reel + notes.md...';
    try {
      const res = await api(`/api/projects/${p.id}/dailies`, {
        method: 'POST',
        body: JSON.stringify({}),
      });
      status.textContent = `Dailies ready: ${res.takes_included} takes across ${res.shots_reviewed} shots (${res.flagged_shots} flagged).`;
    } catch (err) {
      status.textContent = `Dailies build failed: ${err.message}`;
    }
  });

  container.querySelector('#btn-save-ckpt-nle')?.addEventListener('click', async () => {
    const label = prompt('Checkpoint label:', `nle-rev-${p.revision || 1}`);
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

  container.querySelectorAll('.btn-restore-ckpt').forEach(btn => {
    btn.addEventListener('click', async () => {
      try {
        const res = await api(`/api/projects/${p.id}/checkpoints/${btn.dataset.ckpt}/restore`, { method: 'POST', body: '{}' });
        onProjectUpdated(res.project);
      } catch (err) {
        alert(`Restore failed: ${err.message}`);
      }
    });
  });

  container.querySelectorAll('.btn-shot-preview').forEach(btn => {
    btn.addEventListener('click', async () => {
      const card = btn.closest('.nle-shot-card');
      const slot = card.querySelector('.nle-preview-slot');
      const mode = btn.dataset.mode || 'webp';
      slot.textContent = `Generating ${mode} preview...`;
      try {
        const res = await api(`/api/projects/${p.id}/shots/${btn.dataset.shot}/preview`, {
          method: 'POST',
          body: JSON.stringify({ mode }),
        });
        if (mode === 'proxy') {
          const vid = document.getElementById('nle-preview-video');
          if (vid) {
            vid.src = res.url;
          }
          slot.innerHTML = `Proxy loaded: <a href="${esc(res.url)}" target="_blank">${esc(res.preview_path)}</a>`;
        } else {
          slot.innerHTML = `<img src="${esc(res.url)}" alt="${esc(btn.dataset.shot)} loop" style="max-height:110px;border-radius:6px;margin-top:4px" />`;
        }
      } catch (err) {
        slot.textContent = `Preview failed: ${err.message}`;
      }
    });
  });

  container.querySelectorAll('.btn-trim-snap').forEach(btn => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.nle-shot-card');
      const field = btn.dataset.field === 'out' ? '.nle-trim-out' : '.nle-trim-in';
      const delta = Number(btn.dataset.delta) || 0;
      const inp = card.querySelector(field);
      const cur = Number(inp.value) || 0;
      const next = Math.max(0, Math.round((cur + delta) / snapFrames) * snapFrames);
      inp.value = String(next);
      card.querySelector('.btn-save-nle')?.click();
    });
  });

  container.querySelectorAll('.btn-approve-take').forEach(btn => {
    btn.addEventListener('click', async () => {
      try {
        const updated = await api(`/api/projects/${p.id}/shots/${btn.dataset.shot}/select-take`, {
          method: 'POST',
          body: JSON.stringify({ attempt_id: btn.dataset.attempt }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Approve take failed: ${err.message}`);
      }
    });
  });

  container.querySelectorAll('.btn-discard-take').forEach(btn => {
    btn.addEventListener('click', async () => {
      try {
        const updated = await api(`/api/projects/${p.id}/shots/${btn.dataset.shot}/discard-take`, {
          method: 'POST',
          body: JSON.stringify({ expected_revision: p.revision || 1, attempt_id: btn.dataset.attempt }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`Discard take failed: ${err.message}`);
      }
    });
  });

  container.querySelectorAll('.btn-save-nle').forEach(btn => {
    btn.addEventListener('click', async () => {
      const card = btn.closest('.nle-shot-card');
      const shotId = btn.dataset.shot;
      const nle = {
        trim_in_frames: Number(card.querySelector('.nle-trim-in').value) || 0,
        trim_out_frames: Number(card.querySelector('.nle-trim-out').value) || 0,
        video_lane: Number(card.querySelector('.nle-lane').value) || 1,
        overlap_switch: {
          enabled: card.querySelector('.nle-ov-en').checked,
          switch_at_frame: Number(card.querySelector('.nle-ov-at').value) || 0,
          fade_frames: Number(card.querySelector('.nle-ov-fade').value) || 6,
          audio_follow: card.querySelector('.nle-ov-audio').value,
        },
      };
      try {
        const updated = await api(`/api/projects/${p.id}/shots/${shotId}/nle`, {
          method: 'PUT',
          body: JSON.stringify({ expected_revision: p.revision || 1, nle }),
        });
        onProjectUpdated(updated);
      } catch (err) {
        alert(`NLE save failed: ${err.message}`);
      }
    });
  });

  container.querySelectorAll('.btn-cpu-audio').forEach(btn => {
    btn.addEventListener('click', async () => {
      const card = btn.closest('.nle-shot-card');
      const shotId = btn.dataset.shot;
      const body = {
        expected_revision: p.revision || 1,
        in_sec: Number(card.querySelector('.aud-in').value) || 0,
        out_sec: Number(card.querySelector('.aud-out').value) || 1.5,
        gain_db: Number(card.querySelector('.aud-db').value),
        ramp_ms: 20,
      };
      try {
        const res = await api(`/api/projects/${p.id}/shots/${shotId}/audio-patch`, {
          method: 'POST',
          body: JSON.stringify(body),
        });
        onProjectUpdated(res.project);
      } catch (err) {
        alert(`CPU audio patch failed: ${err.message}`);
      }
    });
  });

  if (!transportBound) {
    transportBound = true;
    window.addEventListener('keydown', (e) => {
      const tag = (e.target?.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      const vid = document.getElementById('nle-preview-video');
      if (!vid) return;
      const readout = document.getElementById('nle-transport-readout');
      if (e.code === 'Space') {
        e.preventDefault();
        vid.paused ? vid.play() : vid.pause();
      } else if (e.key === 'j' || e.key === 'J') {
        vid.currentTime = Math.max(0, vid.currentTime - 1 / 24);
      } else if (e.key === 'k' || e.key === 'K') {
        vid.pause();
      } else if (e.key === 'l' || e.key === 'L') {
        vid.currentTime = Math.min(vid.duration || 999, vid.currentTime + 1 / 24);
      } else if ((e.key === 'i' || e.key === 'I') && readout) {
        readout.textContent = `Marked In: ${vid.currentTime.toFixed(2)}s (frame ${Math.round(vid.currentTime * 24)})`;
      } else if ((e.key === 'o' || e.key === 'O') && readout) {
        readout.textContent = `Marked Out: ${vid.currentTime.toFixed(2)}s (frame ${Math.round(vid.currentTime * 24)})`;
      } else if ((e.key === 'm' || e.key === 'M') && readout) {
        readout.textContent = `Marker dropped @ ${vid.currentTime.toFixed(2)}s`;
      }
    });
  }
}

function renderShotNLECard(projId, sh, fps, snapFrames) {
  const nle = sh.nle || {};
  const ov = nle.overlap_switch || {};
  const patches = sh.edit_stack || [];
  const attempts = sh.attempts || [];
  const selectedId = sh.selected_attempt_id || (attempts.length ? attempts[attempts.length - 1].id : '');
  const activeTake = attempts.find(a => a.id === selectedId) || attempts[attempts.length - 1] || null;
  const candidateTakes = attempts.filter(a => activeTake && a.id !== activeTake.id);
  const trimInSec = ((nle.trim_in_frames || 0) / fps).toFixed(1);
  const trimOutSec = ((nle.trim_out_frames || 0) / fps).toFixed(1);

  return `
    <div class="nle-shot-card" style="padding:10px;border:1px solid ${sh.stale ? 'rgba(245,158,11,0.45)' : 'rgba(255,255,255,0.08)'};border-radius:8px;font-size:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px">
        <div>
          <b>${esc(sh.id)}</b> · ${Number(sh.target_seconds || 0).toFixed(1)}s · Lane ${nle.video_lane || 1} · Edits: ${patches.length} · Takes: ${attempts.length}
          ${sh.stale ? `<span class="badge warn" title="${esc(sh.stale_reason || 'stale')}">⚠ STALE</span>` : ''}
        </div>
        <div style="display:flex;gap:6px">
          <button class="btn btn-secondary btn-sm btn-shot-preview" data-shot="${esc(sh.id)}" data-mode="webp">▶ WebP Loop</button>
          <button class="btn btn-secondary btn-sm btn-shot-preview" data-shot="${esc(sh.id)}" data-mode="proxy">🎞 Keyframe Proxy</button>
        </div>
      </div>
      ${sh.stale && sh.stale_reason ? `<div class="muted" style="font-size:11px;color:#fbbf24;margin-top:3px">Stale reason: ${esc(sh.stale_reason)}</div>` : ''}
      <div class="nle-preview-slot muted" style="font-size:11px;margin-top:4px"></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:6px">
        <label>Trim In (f / ${trimInSec}s) <input class="nle-trim-in" type="number" min="0" value="${nle.trim_in_frames || 0}" style="width:54px" /></label>
        <button class="btn btn-secondary btn-sm btn-trim-snap" data-field="in" data-delta="${-snapFrames}">-0.5s</button>
        <button class="btn btn-secondary btn-sm btn-trim-snap" data-field="in" data-delta="${snapFrames}">+0.5s</button>
        <label>Trim Out (f / ${trimOutSec}s) <input class="nle-trim-out" type="number" min="0" value="${nle.trim_out_frames || 0}" style="width:54px" /></label>
        <button class="btn btn-secondary btn-sm btn-trim-snap" data-field="out" data-delta="${-snapFrames}">-0.5s</button>
        <button class="btn btn-secondary btn-sm btn-trim-snap" data-field="out" data-delta="${snapFrames}">+0.5s</button>
        <label>Lane <select class="nle-lane"><option value="1" ${(nle.video_lane || 1) === 1 ? 'selected' : ''}>Video 1</option><option value="2" ${nle.video_lane === 2 ? 'selected' : ''}>Video 2</option></select></label>
        <label><input class="nle-ov-en" type="checkbox" ${ov.enabled ? 'checked' : ''} /> Overlap Switch</label>
        <label>At (f) <input class="nle-ov-at" type="number" min="0" value="${ov.switch_at_frame || 0}" style="width:54px" /></label>
        <label>Fade (f) <input class="nle-ov-fade" type="number" min="0" value="${ov.fade_frames || 6}" style="width:48px" /></label>
        <select class="nle-ov-audio">
          <option value="video_on_screen" ${(ov.audio_follow || 'video_on_screen') === 'video_on_screen' ? 'selected' : ''}>Audio: on screen</option>
          <option value="j_cut" ${ov.audio_follow === 'j_cut' ? 'selected' : ''}>J-cut</option>
          <option value="l_cut" ${ov.audio_follow === 'l_cut' ? 'selected' : ''}>L-cut</option>
        </select>
        <button class="btn btn-secondary btn-sm btn-save-nle" data-shot="${esc(sh.id)}">Save NLE</button>
      </div>
      ${activeTake && candidateTakes.length > 0 ? `
        <div class="nle-take-compare" style="margin-top:8px;padding-top:8px;border-top:1px dashed rgba(255,255,255,0.12)">
          <div class="muted" style="font-size:11px;margin-bottom:6px">Side-by-Side Take Staging — Approve candidate or Discard to keep current take:</div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px">
            <div style="padding:8px;border-radius:6px;border:1px solid #14b8a6;background:rgba(20,184,166,0.08)">
              <div><b>Active: ${esc(activeTake.id)}</b> <span class="badge ok">SELECTED</span></div>
              <div class="muted" style="font-size:11px">Seed ${esc(activeTake.seed ?? 0)} · ${esc(activeTake.status || 'completed')}</div>
              ${activeTake.keyframe_path ? `<img src="/artifacts/${esc(projId)}/${esc(activeTake.keyframe_path)}" alt="${esc(activeTake.id)}" style="width:100%;max-height:110px;object-fit:cover;border-radius:4px;margin-top:4px" />` : ''}
            </div>
            ${candidateTakes.map(cand => `
              <div style="padding:8px;border-radius:6px;border:1px solid rgba(255,255,255,0.16);background:rgba(255,255,255,0.03)">
                <div><b>Candidate: ${esc(cand.id)}</b></div>
                <div class="muted" style="font-size:11px">Seed ${esc(cand.seed ?? 0)} · ${esc(cand.status || 'completed')}</div>
                ${cand.keyframe_path ? `<img src="/artifacts/${esc(projId)}/${esc(cand.keyframe_path)}" alt="${esc(cand.id)}" style="width:100%;max-height:110px;object-fit:cover;border-radius:4px;margin-top:4px" />` : ''}
                <div style="display:flex;gap:6px;margin-top:6px">
                  <button class="btn btn-secondary btn-sm btn-approve-take" data-shot="${esc(sh.id)}" data-attempt="${esc(cand.id)}">✓ Approve Take</button>
                  <button class="btn btn-secondary btn-sm btn-discard-take" data-shot="${esc(sh.id)}" data-attempt="${esc(cand.id)}">✕ Discard</button>
                </div>
              </div>`).join('')}
          </div>
        </div>` : ''}
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:6px;padding-top:6px;border-top:1px dashed rgba(255,255,255,0.08)">
        <span>CPU Audio Patch (20ms ramp, -c:v copy):</span>
        <label>In <input class="aud-in" type="number" step="0.1" value="0.0" style="width:58px" />s</label>
        <label>Out <input class="aud-out" type="number" step="0.1" value="1.5" style="width:58px" />s</label>
        <label>Gain <input class="aud-db" type="number" step="1" min="-60" max="12" value="-60" style="width:58px" /> dB</label>
        <button class="btn btn-secondary btn-sm btn-cpu-audio" data-shot="${esc(sh.id)}">Mute / Duck Range</button>
      </div>
    </div>
  `;
}
