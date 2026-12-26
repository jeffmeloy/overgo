import { studioMenu } from "./studio_navigation.js";
// Compare the source takes, before overlays and transitions. Only the selected
// pair needs media. A hard cut does not require matching colour or motion.
export function joinReview(overgo, screens, evidence, { button, grid, paintWave, editor, selectShot }) {
  const { el, api, field, contentURL } = overgo;
  const panel = el("div"), choices = [];
  const text = value => el("div", { class: "note", text: value });
  const joins = screens.slice(1).map((right, i) => {
    const left = screens[i], before = evidence[i], after = evidence[i + 1];
    const name = left.shot + " → " + right.shot;
    const flags = [];
    if (after?.mode === "continue" && after.from && after.from !== before?.tail) flags.push("Stale predecessor");
    for (const t of [before, after]) for (const f of t?.found || []) flags.push(f.code);
    const title = () => name + (flags.length ? " · " + flags.join(", ") : "");
    choices.push([right.shot, title()]);
    function label() {
      choices[i][1] = title();
      if (menu.value === right.shot) menu.selectedOptions[0].textContent = title();
    }
    return { pair: [left, right], takes: [before, after], name, flags, label };
  });
  const menu = studioMenu(overgo, "Review join", choices);
  const selected = () => choices.findIndex(([key]) => key === menu.value);
  let stop = () => {}, request;
  editor.addEventListener("play", () => stop(), true);
  async function review() {
    stop();
    request?.abort();
    request = new AbortController();
    const signal = AbortSignal.any([overgo.signal, request.signal]);
    const { pair, takes, name, flags, label } = joins[selected()];
    const [left, right] = pair, rate = right.rate;
    editor.querySelector("audio")?.pause();
    const status = el("div", { role: "status", "aria-label": "Join evidence", text: "Reading source takes…" });
    const films = pair.map((s, i) => {
      const film = el("video", { "aria-label": i ? "First frame" : "Last frame", playsInline: true, src: s.clip && contentURL(s.clip) });
      film.muted = true;
      return film;
    });
    const pictures = pair.map((s, i) => el("div", {}, button("Go to " + s.shot, () => { stop(); selectShot(s.shot); }),
      s.clip ? el("div", { class: "studio-monitor" }, films[i]) : text("Picture unavailable")));
    panel.replaceChildren(text(name + " · Source takes before overlays and transitions"), grid(...pictures), status);
    const report = [];
    function flag(issue) {
      if (!flags.includes(issue)) flags.push(issue);
      label();
    }
    const offset = right.at - left.at - left.samples;
    if (rate !== left.rate) { status.textContent = "The two clocks differ. Review each shot separately."; return; }
    // When a dissolve or title occupies the join, audition the unblended
    // sides back to back and name the difference from the assembled cut.
    const lengths = pair.map(s => Math.min(s.samples, rate));
    const size = lengths[0] + lengths[1], edge = lengths[0];
    const mixer = new OfflineAudioContext(2, size, rate);
    const loaded = new Map();
    const readSound = async id => mixer.decodeAudioData(await (await api.blob(contentURL(id), { signal })).arrayBuffer());
    const rates = [];
    for (const [i, s] of pair.entries()) {
      const take = takes[i], checks = take?.checked || [];
      report.push(s.shot + " · Brightness, freeze and motion (frame check) " + (checks.includes("frames") ? "checked" : "unmeasured") +
        " · Identity (look check) " + (checks.includes("look") ? "checked" : "unmeasured"));
      for (const f of take?.found || []) report.push(s.shot + " · " + f.code + " · " + f.detail);
      if (s.clip) {
        try {
          const item = (await api.get("/artifacts?id=" + encodeURIComponent(s.clip), { signal })).artifacts?.[0];
          if (signal.aborted) return;
          const shape = item?.clip;
          if (shape?.fps) {
            rates[i] = shape.fps;
            const needed = Math.ceil(((s.offset || 0) + s.samples) * shape.fps / rate);
            report.push(s.shot + " · MP4 " + shape.frames + " frames at " + shape.fps + " fps");
            if (shape.frames < needed) flag(s.shot + " missing " + (needed - shape.frames) + " frame(s)");
          } else report.push(s.shot + " · Frame count unavailable");
        } catch (err) { if (signal.aborted) return; report.push(overgo.friendlyError(err)); }
      }
      try {
        if (!s.sound) throw new Error("No soundtrack");
        if (!loaded.has(s.sound)) loaded.set(s.sound, readSound(s.sound));
        const audio = await loaded.get(s.sound);
        if (signal.aborted) return;
        const end = (s.sound_offset || 0) + s.samples;
        report.push(s.shot + " · Decoded sound " + audio.length + " samples at " + rate + " Hz");
        if (audio.length < end) flag(s.shot + " short audio tail");
        const source = mixer.createBufferSource();
        source.buffer = audio;
        source.connect(mixer.destination);
        source.start(i ? edge / rate : 0, ((s.sound_offset || 0) + (i ? 0 : s.samples - edge)) / rate, lengths[i] / rate);
      } catch (err) { if (signal.aborted) return; flag(s.shot + " sound unavailable"); report.push(overgo.friendlyError(err)); }
    }
    const mix = await mixer.startRendering();
    if (signal.aborted || !panel.isConnected) return;
    if (offset) report.push("Timeline " + (offset > 0 ? "gap " : "overlap ") + Math.abs(offset) + " samples");
    if (takes[1]?.mode === "continue" && !takes[1].from) report.push("Predecessor unverified");
    status.replaceChildren(text(flags.join(" · ") || "No flags on the available checks"), ...report.map(text));
    const bar = overgo.controlInput({ label: "Join sample", attrs: { type: "range", class: "ab-divide", min: 0, max: size - 1, step: 1 } });
    const wave = el("canvas", { width: 720, height: 54, "aria-label": "Join waveform" });
    paintWave(wave, { samples: size }, mix);
    wave.getContext("2d").clearRect(Math.floor(wave.width * edge / size), 0, 2, wave.height);
    const clock = el("output", { "aria-label": "Join position" });
    function show(sample) {
      bar.value = Math.min(size - 1, Math.max(0, sample));
      const delta = Number(bar.value) - edge;
      clock.textContent = delta + " samples from join";
      films.forEach((film, i) => {
        const s = pair[i], fps = rates[i];
        const at = (s.offset || 0) + (i ? Math.max(0, delta) : s.samples + Math.min(-1, delta));
        const time = fps ? (Math.floor(at * fps / rate) + 0.5) / fps : at / rate;
        if (film.readyState && film.currentTime !== time) film.currentTime = time;
      });
    }
    let context;
    const loop = button("Loop join", () => {
      if (context) return stop();
      editor.querySelector("audio")?.pause();
      context = new AudioContext();
      const source = context.createBufferSource();
      source.buffer = mix;
      source.loop = true;
      source.connect(context.destination);
      const start = context.currentTime;
      source.start(start);
      loop.textContent = "Stop loop";
      function tick() {
        if (context !== source.context) return;
        if (!loop.isConnected || signal.aborted || loop.closest("[hidden]")) return stop();
        show(Math.floor((context.currentTime - start) * rate) % size);
        requestAnimationFrame(tick);
      }
      tick();
    });
    stop = () => {
      if (context) context.close();
      context = null;
      loop.textContent = "Loop join";
    };
    signal.addEventListener("abort", stop, { once: true });
    bar.oninput = () => { stop(); show(Number(bar.value)); };
    function step(direction) {
      stop();
      const at = Number(bar.value) - edge;
      const side = at < 0 || at === 0 && direction < 0 ? 0 : 1;
      const fps = rates[side];
      if (!fps) return;
      const origin = (pair[side].offset || 0) + (side ? 0 : left.samples);
      const frame = Math.floor((origin + at) * fps / rate);
      const next = Math.ceil((frame + direction) * rate / fps) - origin;
      show(edge + (at < 0 && next > 0 ? 0 : next));
    }
    const prev = button("Previous frame", () => step(-1)), next = button("Next frame", () => step(1));
    prev.disabled = next.disabled = !rates[0] || !rates[1];
    panel.append(wave, bar, clock, el("div", { class: "row" }, prev, loop, next, button("At join", () => { stop(); show(edge); })));
    for (const video of films) video.onloadedmetadata = () => show(Number(bar.value));
    show(edge);
  }
  menu.onchange = review;
  const jump = button("Next flagged join", () => {
    const start = selected();
    for (let d = 1; d <= joins.length; d++) {
      const i = (start + d) % joins.length;
      if (joins[i].flags.length) { menu.reveal(choices[i][0]); return review(); }
    }
    stop();
    request?.abort();
    panel.replaceChildren(text("No known flags. Open a join to check its media."));
  });
  return el("div", {}, field("Review join", menu), el("div", { class: "row" }, button("Compare frames", review), jump), panel);
}
