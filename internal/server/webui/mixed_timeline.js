import { studioMenu } from "./studio_navigation.js";
import { joinReview } from "./join_review.js";
import { sectionDirection } from "./recording_sections.js";

export function syncPicture(overgo, video, time, paused, status) {
  if (!video.src) return;
  // A tiny scrub can cross a closure. Tolerate drift only during playback
  // and avoid restarting a seek on every refresh of a held picture.
  if (Math.abs(video.currentTime - time) > (paused ? 0 : 1 / 24)) video.currentTime = time;
  if (paused) video.pause();
  else if (video.paused && !video.ended) {
    if (status) video.play().catch(error => { status.textContent = error.message; });
    else overgo.quiet(video.play(), "A scrub or new shot can interrupt muted playback.");
  }
}

// The timeline and the source recording use different clocks. Each caller
// passes cuts and samples in its own clock. Only the picture is replaced.
export function pictureMonitor(overgo, base, refresh, alt, label) {
  const { el, contentURL } = overgo;
  let still = el("img", { alt, hidden: true });
  const movie = el("video", { "aria-label": label, playsInline: true, hidden: true });
  movie.muted = true;
  movie.onloadedmetadata = () => refresh();
  const display = el("div", { class: "studio-monitor" }, still, movie, base);
  function showCut(c, sample, rate, paused, hasBase) {
    base.hidden = !hasBase || !!c && !c.inset;
    base.style.width = (c?.inset || 100) + "%";
    if (!c) {
      if (still.dataset.id) {
        still.dataset.id = "";
        still.hidden = movie.hidden = true;
        movie.pause();
      }
      return;
    }
    if (still.dataset.id !== c.picture) {
      const previous = still;
      still = el("img", { alt, src: contentURL(c.picture) });
      previous.replaceWith(still);
      still.dataset.id = c.picture;
      movie.pause();
      movie.hidden = true;
      still.onartifact = blob => {
        if (!blob.type.startsWith("video/") || still.dataset.id !== c.picture) return;
        still.hidden = true;
        movie.src = still.src;
        movie.hidden = false;
      };
    }
    still.style.filter = movie.style.filter = c.intensity ? "brightness(" + c.intensity + "%)" : "";
    if (!movie.hidden) syncPicture(overgo, movie, (sample - c.from + (c.offset || 0)) / rate, paused);
  }
  return { display, showCut };
}

// Each screen plays one original audio interval. Scrubbing or replacing the
// picture seeks the two muted layers without seeking the mix a second time.
export function mixedTimeline(overgo, { part, card, grid, pick, button, act, output, direct, edit }) {
  const { el, api, contentURL, field, controlInput } = overgo;
  let current = "", project = "", jumpTo, snapping;
  const view = part((id, screens, saved, lines, cutaway, evidence, initial, revision, problem, portrait) => {
    if (id !== project) { project = id; current = initial; snapping = saved.mode === "movie" ? "Frame" : "Sample"; }
    const locks = saved.locks || {};
    const linked = Object.values(locks).some(Boolean);
    const tracks = ["Picture", "Sound", "Captions"];
    function lock(name) {
      const key = name.toLowerCase(), next = { ...locks };
      if (locks[key]) delete next[key]; else next[key] = true;
      return button((locks[key] ? "Unlock " : "Lock ") + key, () =>
        edit(["production", "locks"], Object.keys(next).length ? next : null, saved.locks ?? null), "quiet");
    }
    if (problem) {
      jumpTo = null;
      return card("Timeline", overgo.refused(problem), ...tracks.map(lock),
        button("Reset sequence", () => edit(["sequence", ""], { action: "reset" }, revision)));
    }
    const rows = screens.map(s => [s.shot,
      [(s.at / s.rate).toFixed(2) + " s", s.chapter, s.speaker, s.caption || s.shot].filter(Boolean).join(" · ")]);
    const menu = studioMenu(overgo, "Timeline shot", rows, current);
    const editor = el("div");
    const cuts = saved.cuts || [];
    function select(sample = 0) {
      for (const old of editor.querySelectorAll("audio, video")) old.pause();
      const s = screens.find(row => row.shot === menu.value);
      current = s.shot;
      const index = screens.indexOf(s);
      const strip = el("div", { class: "sequence-tracks", role: "group", "aria-label": "Sequence tracks" });
      strip.append(el("strong", { text: "Tracks" }), ...tracks.map(lock));
      const left = Math.max(0, Math.min(index - 2, screens.length - 5));
      for (const [i, r] of screens.slice(left, left + 5).entries()) {
        const picture = r.pictures?.length ? r.pictures.map(c => c.intensity ? "Cue " + c.intensity + "%" + (c.locked ? " · Locked" : "") :
          c.inset ? "Inset " + c.inset + "%" : "Insert").join(" · ") :
          r.clip ? r.scene || r.shot : "Hold";
        for (const text of [(r.at / r.rate).toFixed(3) + " s", picture, r.speaker || "Mix", r.caption || "—"]) {
          strip.append(overgo.action("chip", { text, title: rows[left + i][1], "aria-pressed": String(r === s),
            onclick: () => jumpTo(r.shot) }));
        }
      }
      const label = (tag, name, options) => el(tag, { "aria-label": name, ...options });
      const sound = label("audio", "Timeline sound", { controls: true, src: contentURL(s.sound) });
      const seek = label("input", "Scrub timeline", { class: "ab-divide", type: "range", min: 0, max: s.samples - 1, step: 1, value: 0 });
      const wave = label("canvas", "Timeline waveform", { width: 720, height: 54 });
      const base = label("video", "Original picture", { playsInline: true, src: s.clip && s.clip !== s.sound ? contentURL(s.clip) : null });
      base.onloadedmetadata = () => show();
      base.muted = true;
      const { display, showCut } = pictureMonitor(overgo, base, show, "Cutaway", "Cutaway movie");
      const hold = button("Hold current frame", () => change("hold"));
      function canHold() {
        return !locks.picture && sound.paused && !base.hidden && !base.seeking && base.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
      }
      const updateHold = () => { hold.disabled = !canHold(); };
      base.onloadeddata = base.onseeked = base.onseeking = updateHold;
      const position = el("output");
      const start = s.sound_offset || 0;
      const line = lines?.find(l => l.id === (s.source || s.shot));
      const sourceAt = s.source ? s.source_at || 0 : s.at;
      const recording = saved.mode === "avatar-audio" && saved.ranges?.find(r => r.from <= sourceAt && sourceAt < r.to);
      const turn = recording || line;
      function direction() {
        if (!turn || line?.kind === "narration" || recording && !recording.speaker) return null;
        const speaker = controlInput({ label: "Active presenter", ...pick((saved.presenters || []).map(p => p.id), line && "Scene or project default") });
        speaker.value = recording ? recording.speaker : line.presenter || "";
        const offset = sourceAt - (recording ? recording.from : line.start);
        const performance = direct(saved, speaker, {
          group: line?.group, performance: turn.performance, overlap: recording?.overlap, words: s.caption || "", rate: s.rate,
          timing: s.words && recording,
          samples: recording ? recording.to - recording.from : line.samples, playhead: () => offset + Number(seek.value)
        });
        const save = () => {
          const visual = performance.value();
          if (!visual) return;
          sound.pause();
          if (recording) {
            edit(["production", "ranges"], saved.ranges.map(r => r === recording ? { ...r, speaker: speaker.value, performance: visual } : r), saved.ranges);
          } else {
            const edits = new Map((saved.directions || []).map(d => [d.id, d]));
            edits.set(line.id, { ...edits.get(line.id), id: line.id, presenter: speaker.value, performance: visual });
            edit(["production", "directions"], [...edits.values()], saved.directions ?? null);
          }
        };
        const apply = button("Save performance", save);
        apply.disabled = linked;
        return el("div", {}, field("Active presenter", speaker), performance.host, apply);
      }
      let pictures = s.pictures || [];
      function show() {
        const sample = Math.max(0, Math.round(sound.currentTime * s.rate) - start);
        if (sample >= s.samples) sound.pause();
        seek.value = sample;
        position.textContent = ((s.at + Number(seek.value)) / s.rate).toFixed(3) + " s";
        const c = pictures.find(p => p.from <= sample && sample < p.to);
        showCut(c, sample, s.rate, sound.paused, !!s.clip);
        // A frame mark can fall half a sample before its video timestamp.
        // Seek inside the displayed frame without moving the audio mark.
        const source = sample + (s.offset || 0);
        const time = sound.paused && snap.value === "Frame" && source * 24 % s.rate !== 0 ?
          (frameAt(source) + 0.5) / 24 : source / s.rate;
        syncPicture(overgo, base, time, sound.paused);
        updateHold();
      }
      const jump = sample => { sound.currentTime = (start + sample) / s.rate; show(); };
      const timed = s.words?.flatMap(w => [Math.max(w.from - sourceAt, 0), Math.min(w.to - sourceAt, s.samples)]);
      const snap = controlInput({ label: "Snap to", ...pick([...(saved.mode === "movie" ? [] : ["Sample"]), "Frame", ["Word", timed ? "Word (timed)" : "Word (estimated)"], "Chapter"]) });
      snap.value = saved.mode === "movie" && snapping === "Sample" ? "Frame" : snapping;
      snap.onchange = () => { snapping = snap.value; };
      const words = s.caption?.trim().split(/\s+/).filter(Boolean) || [];
      const chapterStarts = screens.filter((r, i) => !i || r.chapter !== screens[i - 1].chapter);
      const last = screens.at(-1), duration = last.at + last.samples;
      const boundaries = [...chapterStarts.map(r => r.at), duration];
      // The renderer takes the first frame at or after a sample. At
      // 44.1 kHz, rounding a half-sample up would skip that frame.
      const frameStart = frame => Math.floor(frame * s.rate / 24);
      const frameAt = at => Math.ceil((at + 1) * 24 / s.rate) - 1;
      const playhead = () => s.at + Number(seek.value);
      function snapped(sample) {
        if (snap.value === "Chapter") return boundaries.reduce((a, b) => Math.abs(a - sample) <= Math.abs(b - sample) ? a : b);
        if (snap.value === "Word" && timed) return s.at + timed.reduce((a, b) => Math.abs(a + s.at - sample) <= Math.abs(b + s.at - sample) ? a : b);
        if (snap.value === "Word" && words.length) sample = s.at + Math.round((sample - s.at) * words.length / s.samples) * s.samples / words.length;
        if (snap.value === "Frame" || saved.mode === "movie") {
          if (sample === s.at || sample === s.at + s.samples || sample === duration) return sample;
          return frameStart(Math.round(sample * 24 / s.rate));
        }
        return Math.round(sample);
      }
      seek.onkeydown = event => {
        if (snap.value !== "Frame" || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
        event.preventDefault();
        sound.pause();
        const frame = frameAt(playhead()) + (event.key === "ArrowLeft" ? -1 : 1);
        const last = frameAt(s.at + s.samples - 1);
        jump(Math.max(0, frameStart(Math.min(frame, last)) - s.at));
      };
      seek.oninput = () => {
        const at = snapped(playhead());
        const target = snap.value === "Chapter" && chapterStarts.find(r => r.at === at);
        if (snap.value === "Chapter" && at === duration && last !== s) jumpTo(last.shot, last.samples - 1);
        else if (target && target !== s) jumpTo(target.shot);
        else jump(Math.max(0, Math.min(at - s.at, s.samples - 1)));
      };
      sound.onartifact = blob => waveform(wave, s, blob).catch(err => { wave.hidden = true; position.title = err.message; });
      sound.onloadedmetadata = () => { if (s.clip === s.sound) base.src = sound.src; jump(sample); };
      sound.onseeking = () => { if (sound.currentTime * s.rate < start - 1) jump(0); else show(); };
      sound.onpause = show;
      sound.onplay = () => {
        if (sound.currentTime * s.rate >= start + s.samples) jump(0);
        const frame = () => {
          if (!sound.isConnected) sound.pause();
          show();
          if (!sound.paused) requestAnimationFrame(frame);
        };
        frame();
      };
      const range = (name, value) => label("input", name, { class: "text", type: "number", min: 0, step: "any", max: s.samples / s.rate, value });
      const from = range("Picture in", 0), to = range("Picture out", s.samples / s.rate);
      const scope = controlInput({ label: "Apply picture to", ...pick(["Range", "Shot", "Chapter", ["Timeline", "Timeline (absolute seconds)"]]) });
      scope.onchange = () => {
        const absolute = scope.value === "Timeline";
        from.max = to.max = (absolute ? duration : s.samples) / s.rate;
        from.value = (absolute ? s.at : 0) / s.rate;
        to.value = (absolute ? s.at + s.samples : s.samples) / s.rate;
      };
      const absolute = input => snapped(Math.round(input.valueAsNumber * s.rate) + (scope.value === "Timeline" ? 0 : s.at));
      function mark(input, delta) {
        // The marked picture is included. The stored end is exclusive.
        const at = snap.value === "Frame" ?
          Math.max(s.at, Math.min(s.at + s.samples, frameStart(frameAt(playhead()) + delta))) :
          snapped(playhead() + delta);
        input.value = (at - (scope.value === "Timeline" ? 0 : s.at)) / s.rate;
      }
      const slip = label("input", "Slip seconds", { class: "text", type: "number", step: "any", value: 0 });
      const caption = controlInput({ label: "Shot caption", type: "string" });
      caption.value = s.caption || "";
      const before = studioMenu(overgo, "Place before", [["", "End of sequence"], ...rows]);
      function command(name, action, args = () => ({}), locked = linked) {
        const control = button(name, () => {
          sound.pause();
          edit(["sequence", s.shot], { action, ...args() }, revision);
        });
        control.disabled = locked;
        return control;
      }
      const review = [];
      if (saved.mode === "movie" && s.clip) {
        const proposals = el("div", { class: "row", "aria-live": "polite" });
        const status = el("div", { role: "status" });
        const find = button("Find shot boundaries", () => {
          find.after(status, proposals);
          proposals.replaceChildren();
          return overgo.act(status, async signal => {
            status.textContent = "";
            const query = new URLSearchParams({ film: id, boundaries: JSON.stringify({ revision, shot: s.shot }) });
            const found = await api.get("/bookstudio/film?" + query, { signal });
            if (!proposals.isConnected) return;
            if (!found.length) {
              proposals.textContent = "No changes found in this shot.";
              return;
            }
            const marks = studioMenu(overgo, "Suggested split", found.map(mark =>
              [String(mark.at), mark.kind + " · " + ((s.at + mark.at) / s.rate).toFixed(3) + " s"]));
            const preview = offset => {
              sound.pause();
              jump(Math.max(0, Number(marks.value) + offset));
            };
            marks.onchange = () => preview(0);
            proposals.append(field("Suggested split", marks), button("Before", () => preview(-frameStart(1))),
              button("After", () => preview(0)), command("Split here", "split", () => ({ from: Number(marks.value) })));
            preview(0);
          });
        });
        review.push(find);
        const next = screens[index + 1];
        if (next && (next.source || next.shot) === (s.source || s.shot) && next.offset === (s.offset || 0) + s.samples)
          review.push(command("Merge with next", "merge"));
      }
      const destination = () => {
        let target = screens.find(r => r.shot === before.value);
        if (snap.value === "Chapter" && target) target = chapterStarts.findLast(r => r.at <= target.at);
        return { before: target?.shot || "" };
      };
      const offset = label("input", "Insert offset", { type: "number", class: "text", step: "any", min: 0, value: 0 });
      const width = label("input", "Presenter width (%)", { class: "text", type: "number", min: 0, max: 100, value: 0 });
      const source = label("input", "Cutaway file", { class: "text", type: "file", accept: "image/png,image/jpeg,video/mp4" });
      const available = new Map();
      if (saved.footage) available.set(saved.footage, "Project footage");
      if (saved.still) available.set(saved.still, "Project image");
      if (cutaway) available.set(cutaway, "Studio selection · " + overgo.fmt.shortID(cutaway));
      // Keep still portraits within reach even on a long timeline. The
      // preview also resolves a generated portrait or a saved cast picture.
      for (const p of saved.presenters || []) {
        if (p.portrait && p.likeness_consent) available.set(p.portrait, "Portrait · " + p.id);
      }
      if (portrait && !available.has(portrait)) available.set(portrait, "Preview portrait");
      for (const r of screens) if (r.clip) available.set(r.original_clip || r.clip, r.caption || r.shot);
      for (const a of saved.alternates || []) available.set(a.picture, a.name + " · " + a.kind);
      for (const c of cuts) if (!available.has(c.picture)) available.set(c.picture, "Insert · " + overgo.fmt.shortID(c.picture));
      const take = studioMenu(overgo, "Cutaway source", [["", "Upload an image or movie"], ...available], cutaway);
      let uploaded, file;
      async function cutawayID(signal, freeze = false) {
        if (!freeze && take.value) return take.value;
        const selected = freeze ? await overgo.pausedFrame(base) : source.files[0];
        if (!selected) throw new Error("Choose a cutaway first.");
        if (selected !== file) {
          uploaded = (await api.upload("/artifacts/intake", selected, { signal })).id;
          file = selected;
        }
        return uploaded;
      }
      function saveCuts(next, signal) {
        sound.pause();
        next.sort((a, b) => a.from - b.from);
        return api.post("/bookstudio/edit", { film: id, revision, at: ["production", "cuts"], was: saved.cuts ?? null, to: next.length ? next : null }, { signal });
      }
      function change(action, section) {
        return act(async signal => {
          const remove = action === "restore", freeze = action === "hold";
          const all = scope.value === "Timeline";
          const selected = all || section ? screens : scope.value === "Chapter" ? screens.filter(r => r.chapter === s.chapter) : [s];
          const ranged = all || scope.value === "Range";
          const begin = section ? section.from : ranged ? absolute(from) : selected[0].at;
          const end = section ? section.to : ranged ? absolute(to) : selected.at(-1).at + selected.at(-1).samples;
          if (!section && !(begin >= selected[0].at && end <= selected.at(-1).at + selected.at(-1).samples && begin < end))
            throw new Error("Choose a range within the timeline.");
          if (freeze && !canHold()) throw new Error("Pause on a visible frame of the original take.");
          const full = freeze || section?.aligned;
          if (!full && !remove && (!offset.checkValidity() || !width.checkValidity())) throw new Error("Check the source offset and presenter width.");
          const inset = full ? 0 : Number(width.value);
          const origin = full ? 0 : begin - Math.round(Number(offset.value) * s.rate);
          const picture = remove || await cutawayID(signal, freeze);
          const spans = new Map(), next = [];
          const shots = section?.shots || [{ at: begin, use: !remove }];
          for (const r of selected) {
            const at = section && r.source ? r.source_at || 0 : r.at;
            const start = Math.max(begin, at), stop = Math.min(end, at + r.samples);
            if (start >= stop) continue;
            spans.set(r.shot, { from: start - at, to: stop - at });
            for (let i = shots.findLastIndex(c => c.at <= start); i < shots.length && shots[i].at < stop; i++) {
              if (!shots[i].use) continue;
              const inPoint = Math.max(start, shots[i].at);
              next.push({ shot: r.shot, from: inPoint - at, to: Math.min(stop, shots[i + 1]?.at ?? stop) - at,
                picture, inset, offset: freeze ? 0 : inPoint - origin });
            }
          }
          if (!spans.size) throw new Error("This section is outside the edited sequence.");
          for (const c of cuts) {
            const span = spans.get(c.shot);
            if (!span || c.to <= span.from || c.from >= span.to) { next.push(c); continue; }
            if (c.from < span.from) next.push({ ...c, to: span.from });
            if (c.to > span.to) next.push({ ...c, from: span.to, offset: (c.offset || 0) + span.to - c.from });
          }
          await saveCuts(next, signal);
        });
      }
      const place = button("Place picture", () => change("place")), restore = button("Restore original picture", () => change("restore"));
      place.disabled = restore.disabled = !!locks.picture;
      const cues = saved.mode === "avatar-audio" && soundCueEditor(overgo, {
        id, revision, s, cuts, button, grid, act, cutawayID, saveCuts, locked: locks.picture,
        preview(next, sample) {
          pictures = next;
          sound.pause();
          if (sample != null) jump(sample);
          else show();
        }
      });
      editor.replaceChildren(strip, display, el("p", { text: [s.speaker, s.caption].filter(Boolean).join(" · ") }), wave, seek, position, sound,
        grid(field("Snap to", snap), field("Apply picture to", scope), field("In (s)", from), field("Out (s)", to)),
        el("div", { class: "row" }, button("Set in", () => mark(from, 0)), button("Set out", () => mark(to, 1)),
          button("Send selection to output", () => output.select(absolute(from), absolute(to))),
          command("Trim shot", "trim", () => ({ from: absolute(from) - s.at, to: absolute(to) - s.at })),
          command("Split at playhead", "split", () => ({ from: snapped(playhead()) - s.at })), ...review),
        grid(field("Slip source by (s)", slip), field("Place before", before)),
        el("div", { class: "row" }, command("Slip shot", "slip", () => ({ offset: Math.round(slip.valueAsNumber * s.rate) })),
          command("Insert copy", "insert", destination), command("Move shot", "move", destination), command("Move scene", "scene", destination)),
        s.words && el("p", { class: "note", text: "Save caption replaces word timing for this shot. Correct individual words in the recording range." }),
        field("Shot caption", caption), command("Save caption", "caption", () => ({ caption: caption.value }), !!locks.captions),
        grid(field("Cutaway source", take), field("Cutaway file", source), field("Source offset (s)", offset), field("Presenter width (%)", width)),
        el("div", { class: "row" }, place, hold, restore),
        sectionDirection(overgo, { button, grid, pick }, saved, s.rate, section => change(section.shots.some(c => c.use) ? "place" : "restore", section)),
        el("div", {}, cues, direction()));
      show();
    }
    async function waveform(canvas, s, blob) {
      const context = new OfflineAudioContext(1, 1, s.rate);
      const audio = await context.decodeAudioData(await blob.arrayBuffer());
      paintWave(canvas, s, audio);
    }
    menu.onchange = () => select();
    select();
    jumpTo = (shot, sample = 0) => {
      if (!screens.some(s => s.shot === shot)) return false;
      if (menu.value !== shot) { menu.reveal(shot); select(sample); }
      return true;
    };
    const joins = screens.length > 1 && joinReview(overgo, screens, evidence, { button, grid, paintWave, editor,
      selectShot: jumpTo });
    return card("Timeline", field("Timeline shot", menu), editor, joins);
  });
  return { ...view, select: shot => jumpTo?.(shot) };
}

function paintWave(canvas, s, audio) {
  const channels = Array.from({ length: audio.numberOfChannels }, (_, i) => audio.getChannelData(i));
  const brush = canvas.getContext("2d");
  brush.fillStyle = getComputedStyle(canvas).color;
  for (let i = 0; i < canvas.width; i++) {
    let peak = 0;
    const end = Math.min(audio.length, (s.sound_offset || 0) + Math.floor((i + 1) * s.samples / canvas.width));
    const start = (s.sound_offset || 0) + Math.floor(i * s.samples / canvas.width);
    for (const values of channels) for (let j = start; j < end; j++) peak = Math.max(peak, Math.abs(values[j]));
    brush.fillRect(i, (1 - peak) * canvas.height / 2, 1, Math.max(1, peak * canvas.height));
  }
}

// A preview substitutes just this cutaway in the monitor. The selection's
// audio, assignments and transcript never enter the edit.
function soundCueEditor(overgo, { id, revision, s, cuts, button, grid, act, cutawayID, saveCuts, locked, preview }) {
  const { api, el, field } = overgo;
  const hold = !s.speaker && !s.clip;
  if (!hold && !s.pictures?.some(c => c.intensity)) return null;
  const saved = cuts.filter(c => c.shot === s.shot && c.intensity);
  const status = el("p", { role: "status", class: "note", "aria-label": "Sound cue status",
    text: hold ? "Find sharp rises in this shot. Quiet passages hold the picture. Choose a cutaway above to preview a suggestion." :
      "Select a hold without a presenter to suggest new cues." });
  const form = el("div");
  const suggest = button("Suggest sound cues", () => act(async signal => {
    const query = new URLSearchParams({ film: id, sound_cues: JSON.stringify({ revision, shot: s.shot }) });
    const found = await api.get("/bookstudio/film?" + query, { signal });
    status.textContent = found.length + " new · " + saved.length + " saved. " +
      (found.length ? "Preview a cutaway before saving it." : "The picture holds between existing cuts.");
    draw(found);
  }));
  function draw(found) {
    const all = [...found, ...saved];
    if (!all.length) return;
    const menu = studioMenu(overgo, "Sound cue", all.map((c, i) => [String(i),
      (c.locked ? "Locked" : c.picture ? "Saved" : "Suggested") + " · " + (c.from / s.rate).toFixed(3) + " s"]));
    const tools = el("div");
    function select() {
      preview(s.pictures || []);
      const cue = all[Number(menu.value)], length = cue.to - cue.from;
      const rest = cuts.filter(c => c !== cue);
      const time = overgo.controlInput({ label: "Cue time", attrs: { class: "text", type: "number", min: 0, max: (s.samples - length) / s.rate, step: "any",
        value: cue.from / s.rate, required: true } });
      const level = overgo.controlInput({ label: "Cue intensity", attrs: { class: "text", type: "number", min: 1, max: 100, value: cue.intensity, required: true } });
      function apply(save) {
        return act(async signal => {
          if (!time.reportValidity() || !level.reportValidity()) return;
          const from = Math.round(time.valueAsNumber * s.rate), to = from + length;
          if (rest.some(c => c.shot === s.shot && c.from < to && from < c.to)) throw new Error("Move the cue clear of other cutaways.");
          const picture = cue.picture || await cutawayID(signal);
          const changed = { ...cue, shot: s.shot, from, to, intensity: level.valueAsNumber, picture };
          if (save) return saveCuts([...rest, changed], signal);
          const original = cue.picture && s.pictures?.find(p => p.from === cue.from);
          const retained = (s.pictures || []).filter(p => p !== original);
          preview([...retained, { ...changed, picture: original?.picture || picture }], from);
        });
      }
      const save = button("Save cue", () => apply(true));
      const remove = button("Remove cue", () => act(signal => saveCuts(rest, signal)), "quiet");
      const lock = button(cue.locked ? "Unlock cue" : "Lock cue", () =>
        act(signal => saveCuts([...rest, { ...cue, locked: !cue.locked }], signal)));
      time.disabled = level.disabled = save.disabled = remove.disabled = !!(locked || cue.locked);
      lock.disabled = !!locked;
      tools.replaceChildren(grid(field("Time in shot (s)", time), field("Brightness (%)", level)),
        el("div", { class: "row" }, button("Preview cue", () => apply(false)), save, cue.picture && lock,
          cue.picture && remove, button("Reset preview", select, "quiet")));
    }
    menu.onchange = select;
    form.replaceChildren(field("Sound cue", menu), tools);
    select();
  }
  if (saved.length) draw([]);
  return el("div", {}, hold && suggest, status, form);
}
