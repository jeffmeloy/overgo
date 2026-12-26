import { studioMenu } from "./studio_navigation.js";
import { joinReview } from "./join_review.js";

// Each screen plays one original audio interval. Scrubbing or replacing the
// picture seeks the two muted layers without seeking the mix a second time.
export function mixedTimeline(overgo, { part, card, grid, pick, button, act, output, direct, edit }) {
  const { el, api, contentURL, field, controlInput } = overgo;
  let current = "", project = "", jumpTo;
  const view = part((id, screens, saved, lines, cutaway, evidence, initial) => {
    if (id !== project) { project = id; current = initial; }
    const menu = studioMenu(overgo, "Timeline shot", screens.map(s => [s.shot,
      [(s.at / s.rate).toFixed(2) + " s", s.chapter, s.speaker, s.caption || s.shot].filter(Boolean).join(" · ")]), current);
    const editor = el("div");
    const cuts = saved.cuts || [];
    function select() {
      for (const old of editor.querySelectorAll("audio, video")) old.pause();
      const s = screens.find(row => row.shot === menu.value);
      current = s.shot;
      const label = (tag, name, options) => el(tag, { "aria-label": name, ...options });
      const sound = label("audio", "Timeline sound", { controls: true, src: contentURL(s.sound) });
      const seek = label("input", "Scrub timeline", { class: "ab-divide", type: "range", min: 0, max: s.samples - 1, step: 1, value: 0 });
      const wave = label("canvas", "Timeline waveform", { width: 720, height: 54 });
      const base = label("video", "Original picture", { playsInline: true, src: s.clip && s.clip !== s.sound ? contentURL(s.clip) : null });
      base.onloadedmetadata = () => show();
      let still = el("img", { alt: "Cutaway", hidden: true });
      const movie = label("video", "Cutaway movie", { playsInline: true, hidden: true });
      base.muted = movie.muted = true;
      movie.onloadedmetadata = () => show();
      const display = el("div", { class: "studio-monitor" }, still, movie, base);
      const position = el("output");
      const start = s.sound_offset || 0;
      const line = lines?.find(l => l.id === s.shot);
      const recording = saved.mode === "avatar-audio" && saved.ranges?.find(r => r.from <= s.at && s.at < r.to);
      const turn = recording || line;
      function direction() {
        if (!turn || line?.kind === "narration" || recording && !recording.speaker) return null;
        const speaker = controlInput({ label: "Active presenter", ...pick((saved.presenters || []).map(p => p.id), line && "Scene or project default") });
        speaker.value = recording ? recording.speaker : line.presenter || "";
        const offset = recording ? s.at - recording.from : 0;
        const performance = direct(saved, speaker, {
          group: line?.group, performance: turn.performance, words: s.caption || "", rate: s.rate,
          samples: recording ? recording.to - recording.from : s.samples, playhead: () => offset + Number(seek.value)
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
        return el("div", {}, field("Active presenter", speaker), performance.host, button("Save performance", save));
      }
      function sync(video, time) {
        if (!video.src) return;
        if (sound.paused || Math.abs(video.currentTime - time) > 1 / 24) video.currentTime = time;
        if (sound.paused) video.pause();
        else if (video.paused && !video.ended) overgo.quiet(video.play(), "A scrub or new shot can interrupt muted playback.");
      }
      function show() {
        const sample = Math.max(0, Math.round(sound.currentTime * s.rate) - start);
        if (sample >= s.samples) sound.pause();
        seek.value = sample;
        position.textContent = ((s.at + Number(seek.value)) / s.rate).toFixed(3) + " s";
        const c = s.pictures?.find(p => p.from <= sample && sample < p.to);
        base.hidden = !s.clip || !!c && !c.inset;
        base.style.width = (c?.inset || 100) + "%";
        sync(base, (sample + (s.offset || 0)) / s.rate);
        if (c) {
          if (still.dataset.id !== c.picture) {
            const oldStill = still;
            still = el("img", { alt: "Cutaway", src: contentURL(c.picture) });
            oldStill.replaceWith(still);
            still.dataset.id = c.picture;
            still.hidden = false;
            movie.pause();
            movie.hidden = true;
            still.onartifact = blob => {
              if (!blob.type.startsWith("video/") || still.dataset.id !== c.picture) return;
              still.hidden = true;
              movie.src = still.src;
              movie.hidden = false;
            };
          }
          if (!movie.hidden) sync(movie, (sample - c.from + (c.offset || 0)) / s.rate);
        } else {
          still.dataset.id = "";
          still.hidden = movie.hidden = true;
          movie.pause();
        }
      }
      const jump = sample => { sound.currentTime = (start + sample) / s.rate; show(); };
      seek.oninput = () => jump(Number(seek.value));
      sound.onartifact = blob => waveform(wave, s, blob).catch(err => { wave.hidden = true; position.title = err.message; });
      sound.onloadedmetadata = () => { if (s.clip === s.sound) base.src = sound.src; jump(0); };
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
      const scope = controlInput({ label: "Apply picture to", ...pick(["Range", "Shot", "Chapter"]) });
      const width = label("input", "Presenter width (%)", { class: "text", type: "number", min: 0, max: 100, value: 0 });
      const source = label("input", "Cutaway file", { class: "text", type: "file", accept: "image/png,image/jpeg,video/mp4" });
      const choices = screens.filter(row => row.clip).map(row => [row.original_clip || row.clip, row.caption || row.shot]);
      if (cutaway) choices.unshift([cutaway, "Studio selection · " + overgo.fmt.shortID(cutaway)]);
      if (saved.still) choices.unshift([saved.still, "Project image"]);
      if (saved.footage) choices.unshift([saved.footage, "Project footage"]);
      for (const a of saved.alternates || []) choices.push([a.picture, a.name + " · " + a.kind]);
      const take = studioMenu(overgo, "Cutaway source", [["", "Upload an image or movie"], ...new Map(choices)], cutaway);
      function change(remove) {
        return act(async signal => {
          const selected = scope.value === "Chapter" ? screens.filter(r => r.chapter === s.chapter) : [s];
          const begin = scope.value === "Range" ? Math.round(Number(from.value) * s.rate) : 0;
          const end = scope.value === "Range" ? Math.round(Number(to.value) * s.rate) : s.samples;
          if (begin < 0 || end > s.samples || end <= begin) throw new Error("Select a range within the shot.");
          if (!remove && !take.value && !source.files.length) throw new Error("Choose a cutaway first.");
          const picture = remove || take.value || (await api.upload("/artifacts/intake", source.files[0], { signal })).id;
          const ids = new Set(selected.map(r => r.shot));
          const next = cuts.filter(c => !ids.has(c.shot) || scope.value === "Range" && (c.to <= begin || c.from >= end));
          if (scope.value === "Range") for (const c of cuts) {
            if (c.shot !== s.shot || c.to <= begin || c.from >= end) continue;
            if (c.from < begin) next.push({ ...c, to: begin });
            if (c.to > end) next.push({ ...c, from: end, offset: (c.offset || 0) + end - c.from });
          }
          if (!remove) for (const r of selected) next.push({ shot: r.shot, from: begin, to: scope.value === "Range" ? end : r.samples,
            picture, inset: Number(width.value) });
          next.sort((a, b) => a.from - b.from);
          await api.post("/bookstudio/edit", { film: id, at: ["production", "cuts"], was: saved.cuts ?? null, to: next.length ? next : null }, { signal });
        });
      }
      editor.replaceChildren(display, el("p", { text: [s.speaker, s.caption].filter(Boolean).join(" · ") }), wave, seek, position, sound, el("div", {}, direction()),
        grid(field("Apply picture to", scope), field("Picture in (s)", from), field("Picture out (s)", to), field("Presenter width (%)", width)),
        grid(field("Cutaway source", take), field("Cutaway file", source)),
        el("div", { class: "row" }, button("Set in", () => { from.value = Number(seek.value) / s.rate; }),
          button("Set out", () => { to.value = (Number(seek.value) + 1) / s.rate; }),
          saved.mode !== "movie" && button("Send selection to output", () =>
            output.select(s.at + Math.round(Number(from.value) * s.rate), s.at + Math.round(Number(to.value) * s.rate))),
          button("Place picture", () => change(false)), button("Restore original picture", () => change(true))));
      show();
    }
    async function waveform(canvas, s, blob) {
      const context = new OfflineAudioContext(1, 1, s.rate);
      const audio = await context.decodeAudioData(await blob.arrayBuffer());
      paintWave(canvas, s, audio);
    }
    menu.onchange = select;
    select();
    jumpTo = shot => {
      if (!screens.some(s => s.shot === shot)) return false;
      if (menu.value !== shot) { menu.reveal(shot); select(); }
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
