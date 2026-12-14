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

  const shots = [];
  let totalDur = 0;
  for (const ch of (p.chapters || [])) {
    for (const sc of (ch.scenes || [])) {
      for (const sh of (sc.shots || [])) {
        const dur = Math.max(0.5, Number(sh.measured_audio_sec || sh.target_seconds || 4.0));
        shots.push({ sh, startSec: totalDur, durSec: dur });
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
          <div class="muted" style="font-size:11px;margin-bottom:4px">Proportional Timeline Strip (click a clip to jump playhead · teal = clean, amber = stale)</div>
          <div id="nle-timeline-strip" style="display:flex;gap:3px;width:100%;overflow-x:auto;padding:4px;background:rgba(0,0,0,0.35);border-radius:8px">
            ${shots.map(({ sh, startSec, durSec }) => {
              const pct = Math.max(4, (durSec / Math.max(1, totalDur)) * 100);
              const border = sh.stale ? '#f59e0b' : '#14b8a6';
              return `
                <button class="nle-strip-clip" data-start="${startSec.toFixed(2)}" data-shot="${esc(sh.id)}"
                  title="${esc(sh.id)} (${durSec.toFixed(1)}s · ${esc(sh.transition_in || 'cut')})"
                  style="flex:${pct.toFixed(2)} 1 72px;min-width:64px;padding:6px 4px;border-radius:5px;border:1px solid ${border};background:rgba(20,184,166,0.12);color:inherit;cursor:pointer;text-align:left;font-size:11px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">
                  <div><b>${esc(sh.id)}</b></div>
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
      <div class="panel-head"><h3>Per-Shot NLE Lanes, Trims, Fast Previews &amp; CPU Audio Patches</h3></div>
      <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px">
        ${shots.map(({ sh }) => renderShotNLECard(sh)).join('')}
      </div>
    </div>
  `;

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

function renderShotNLECard(sh) {
  const nle = sh.nle || {};
  const ov = nle.overlap_switch || {};
  const patches = sh.edit_stack || [];
  return `
    <div class="nle-shot-card" style="padding:10px;border:1px solid rgba(255,255,255,0.08);border-radius:8px;font-size:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px">
        <div><b>${esc(sh.id)}</b> · ${Number(sh.target_seconds || 0).toFixed(1)}s · Lane ${nle.video_lane || 1} · Edits: ${patches.length}</div>
        <div style="display:flex;gap:6px">
          <button class="btn btn-secondary btn-sm btn-shot-preview" data-shot="${esc(sh.id)}" data-mode="webp">▶ WebP Loop</button>
          <button class="btn btn-secondary btn-sm btn-shot-preview" data-shot="${esc(sh.id)}" data-mode="proxy">🎞 Keyframe Proxy</button>
        </div>
      </div>
      <div class="nle-preview-slot muted" style="font-size:11px;margin-top:4px"></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:6px">
        <label>Trim In (f) <input class="nle-trim-in" type="number" min="0" value="${nle.trim_in_frames || 0}" style="width:54px" /></label>
        <label>Trim Out (f) <input class="nle-trim-out" type="number" min="0" value="${nle.trim_out_frames || 0}" style="width:54px" /></label>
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
