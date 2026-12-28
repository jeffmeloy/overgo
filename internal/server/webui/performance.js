export function onCamera(p, listener, overlap) {
  if (p && overlap) return p.id + " + " + overlap + " speaking · Side by side";
  return p ? p.id + " speaking · Steady front-facing " + p.framing +
    (listener ? " · " + listener + " held in frame as a silent portrait" : p.layout === "pip" ? " · Picture in picture" : " · Full screen") :
    "Choose a presenter to direct this performance.";
}

// A cue belongs to a whole line or recording range, even when the selected
// screen starts partway through it. Only the playhead needs that offset.
export function performanceEditor(overgo, { grid, pick, button, supported }) {
  const { el, field, controlInput } = overgo;
  return (saved, speaker, { group, performance = {}, overlap, words, timing, rate, samples, playhead }) => {
    const cast = saved.presenters || [];
    const fallback = saved.overrides?.find(o => o.scene === group)?.presenter || saved.presenter;
    const prompts = supported(saved.avatar);
    const camera = el("p", { class: "note", "aria-label": "Camera" });
    const neutral = controlInput({ label: "Neutral camera prompt", type: "check", attrs: { type: "checkbox" } });
    neutral.checked = !!performance.neutral_prompt;
    const listener = controlInput({ label: "Silent listener", ...pick(cast.map(p => p.id), "Speaker alone") });
    listener.value = performance.listener || "";
    if (overlap) {
      listener.disabled = true;
      listener.options[0].text = "Two active speakers";
      for (const option of speaker.options) option.disabled = option.value === overlap;
    }
    function frame() {
      const who = speaker.value || fallback;
      const p = cast.find(p => p.id === who);
      for (const option of listener.options) option.disabled = !!who && option.value === who;
      if (listener.value === who) listener.value = "";
      camera.textContent = onCamera(p, listener.value, overlap);
    }
    speaker.addEventListener("change", frame);
    listener.onchange = frame;
    frame();

    const list = el("div", { class: "control-items" }), rows = [];
    const tokens = timing ? timing.words.map(w => w.text) : words.trim().split(/\s+/).filter(Boolean);
    const changed = () => list.dispatchEvent(new Event("change", { bubbles: true }));
    function add(cue) {
      const time = (label, sample) => controlInput({ label, attrs: { type: "number", class: "text", step: "any",
        min: 0, max: samples / rate, required: true, value: sample / rate } });
      const start = time("Cue start", cue.from), end = time("Cue end", cue.to);
      const word = controlInput({ label: "Cue word", ...pick(tokens.map((w, i) => [String(i), (i + 1) + " · " + w]), "Use timecodes") });
      word.onchange = () => {
        if (!word.value) return;
        const i = Number(word.value);
        start.value = (timing ? timing.words[i].from - timing.from : Math.round(samples * i / tokens.length)) / rate;
        end.value = (timing ? timing.words[i].to - timing.from : Math.round(samples * (i + 1) / tokens.length)) / rate;
      };
      start.oninput = end.oninput = () => { word.value = ""; };
      const describe = (label, value, placeholder) => {
        const input = controlInput({ type: "string", label, placeholder });
        input.value = value || "";
        return input;
      };
      const gaze = describe("Gaze", cue.gaze, "Look left");
      const gesture = describe("Gesture", cue.gesture, "Nod");
      const expression = describe("Facial expression", cue.expression, "Smile");
      const row = el("fieldset", { class: "control-group" }, el("legend", { text: "Visual cue" }),
        grid(tokens.length > 0 && field(timing ? "Word (timed)" : "Word (estimated)", word),
        field("Start (s)", start), field("End (s)", end)),
        grid(field("Gaze", gaze), field("Gesture", gesture), field("Facial expression", expression)),
        button("Remove cue", () => { rows.splice(rows.indexOf(read), 1); row.remove(); changed(); }, "quiet"));
      if (!prompts) for (const input of [word, start, end, gaze, gesture, expression]) input.disabled = true;
      const read = () => ({ from: Math.round(start.valueAsNumber * rate), to: Math.round(end.valueAsNumber * rate),
        gaze: gaze.value.trim(), gesture: gesture.value.trim(), expression: expression.value.trim() });
      rows.push(read);
      list.append(row);
    }
    for (const c of performance.cues || []) add(c);
    const message = el("p", { class: "refusal", role: "alert" });
    const ordered = () => rows.map(read => read()).sort((a, b) => a.from - b.from);
    function insert(expression) {
      const cues = ordered();
      const from = playhead ? playhead() : cues.reduce((at, c) => c.from <= at ? Math.max(at, c.to) : at, 0);
      if (from >= samples || cues.some(c => c.from <= from && from < c.to)) {
        message.textContent = from >= samples ? "Choose a free interval before the end." :
          "This time already has a cue. Edit its expression or move the playhead.";
        return;
      }
      message.textContent = "";
      add({ from, to: cues.find(c => c.from > from)?.from ?? samples, expression });
      changed();
    }
    function value() {
      const cues = ordered();
      message.textContent = "";
      let last = 0;
      for (const c of cues) {
        if (!(c.from >= last && c.to > c.from && c.to <= samples) || !(c.gaze || c.gesture || c.expression)) {
          message.textContent = "Give each cue a direction and a non-overlapping interval within this performance.";
          return null;
        }
        last = c.to;
      }
      return { listener: listener.value, neutral_prompt: neutral.checked || undefined, cues: cues.length ? cues : undefined };
    }
    const host = el("fieldset", { class: "control-group" },
      el("legend", { text: playhead ? "Timeline performance" : "Line performance" }), grid(field("Silent listener", listener), camera),
      prompts && field("Neutral camera prompt", neutral),
      prompts && el("p", { class: "note", text: "Ask the presenter to look at the camera without asking them to speak. Preview pauses, the first words and any camera movement." }),
      el("p", { class: "note", text: prompts ?
        "Visual prompts use seconds from the start of this " + (group ? "line" : "recorded range") + (timing ? ". Words use saved timestamps." : ". Word estimates divide the duration evenly.") :
        "Choose an avatar recipe with a prompt to direct gaze, gestures and facial expressions." }),
      list, message, prompts && el("div", { class: "row" },
        button(playhead ? "Add cue at playhead" : "Add visual cue", () => insert("")),
        button("Add pause cue", () => insert("lips gently closed, relaxed jaw"), "quiet")),
      prompts && el("p", { class: "note", text: "A pause cue asks the presenter to close their lips. Set the end time and preview the result. Audio stays unchanged." }));
    return { host, value };
  };
}

// Match a unique passage, preserving punctuation and case from the paste.
// Never interpolate timestamps for inserted words or guess between repeats.
function alignedWords(words, text) {
  if (!text.trim()) return words;
  const tokens = text.trim().split(/\s+/);
  const key = t => t.toLowerCase().replace(/^[\p{P}]+|[\p{P}]+$/gu, "") || t;
  const line = " " + words.map(w => key(w.text)).join(" ") + " ";
  const phrase = " " + tokens.map(key).join(" ") + " ";
  const at = line.indexOf(phrase);
  if (at < 0) return "No match in the saved words. Paste a passage as spoken.";
  if (line.indexOf(phrase, at + 1) >= 0) return "This passage occurs more than once. Include more words.";
  const start = line.slice(0, at).split(" ").length - 1;
  return tokens.map((text, i) => ({ ...words[start + i], text }));
}

// Each reading has its own anonymous voices. A saved interval interrupts
// the proposed turn even if the same person speaks on both sides of it.
function timedRanges(words, saved) {
  const ranges = [];
  let i = 0;
  for (const { label, ...word } of words) {
    while (saved[i]?.to <= word.from) i++;
    if (saved[i]?.from < word.to) continue;
    let turn = ranges.at(-1);
    if (turn?.label !== label || turn.to < saved[i - 1]?.to) {
      turn = { label, from: word.from, words: [] };
      ranges.push(turn);
    }
    turn.to = word.to;
    turn.words.push(word);
  }
  return ranges;
}

export function speakerTurns(overgo, { button, pick, grid, source, formats, uploadRecording, act, edit, studioPages },
  { id, production, track, select, seconds, current, selection, pause }) {
  const { el, field, controlInput, api } = overgo;
  const suggestions = el("div", { "aria-label": "Turn suggestions", role: "status" });
  const interval = t => t.label + " · " + seconds(t.from) + " – " + seconds(t.to);
  function review({ words, terms, evidence }, revision) {
    const paste = controlInput({ label: "Align pasted text", type: "prose", rows: 2, placeholder: "Optional passage from this recording" });
    const preview = el("div"), saved = production.ranges || [];
    const locked = Object.values(production.locks || {}).some(Boolean);
    let ranges;
    const save = button("Save timed ranges", () => {
      pause();
      return act(signal => api.post("/bookstudio/edit", { film: id, revision, at: ["production", "ranges"],
        was: production.ranges ?? null, to: [...saved, ...ranges.map(({ label, ...range }) => range)] }, { signal }));
    });
    paste.oninput = paste.onchange = () => {
      const aligned = alignedWords(words, paste.value);
      ranges = typeof aligned === "string" ? [] : timedRanges(aligned, saved);
      save.disabled = locked || !ranges.length;
      if (!ranges.length) {
        preview.textContent = typeof aligned === "string" ? aligned : "These words already fall in saved ranges.";
        return;
      }
      function row(r) {
        const times = studioPages(overgo, button, r.words, 12, group => el("div", {}, ...group.map(w =>
          button(w.text + " · " + seconds(w.from) + " – " + seconds(w.to), () => select(w.from, w.to, [w])))));
        return el("div", { class: "row" }, button(interval(r), () => select(r.from, r.to, r.words)),
          el("span", { text: r.words.map(w => w.text).join(" ") }), overgo.fold("Word times", false, times));
      }
      preview.replaceChildren(studioPages(overgo, button, ranges, 12, page => el("div", {}, ...page.map(row))));
    };
    paste.oninput();
    return el("div", {}, el("p", { class: "note", text: [terms, evidence].filter(Boolean).join(" ") }),
      field("Align pasted text", paste), preview,
      el("p", { class: "note", text: locked ? "Unlock the timeline tracks to save ranges." :
        "Save all unassigned words as holds, or select a range to correct it and assign a presenter with Save range." }), save);
  }
  const suggest = button("Analyze recording", async () => {
    suggest.disabled = true;
    try {
      const { revision, turns, readings } = await api.get("/bookstudio/film?turns=true&film=" + encodeURIComponent(id), { signal: overgo.signal });
      if (!current(revision)) {
        suggestions.textContent = "The recording has changed. Refresh the project first.";
        return;
      }
      suggestions.replaceChildren();
      if (readings?.length) suggestions.append(studioPages(overgo, button, readings, 1, ([r]) => review(r, revision)));
      else suggestions.append("No saved word timestamps for this recording. Set ranges and captions manually.");
      if (turns?.length) suggestions.append(studioPages(overgo, button, turns, 12, page => el("div", { class: "row" },
        ...page.map(t => button(interval(t), () => select(t.from, t.to))))));
      else if (!readings?.length) suggestions.append(" No saved detections in unassigned intervals.");
    } catch (err) {
      suggestions.textContent = overgo.friendlyError(err);
    } finally {
      suggest.disabled = false;
    }
  });
  const host = el("div", {}, el("div", { class: "row" }, suggest, el("span", { class: "note",
    text: "Review saved speech analysis. Voice numbers apply only within each result. Choose a turn to audition it." })), suggestions);
  const cast = production.presenters || [];
  if (!cast.length) return host;
  const guides = production.guides || [];
  const presenter = controlInput({ label: "Guide presenter", ...pick(cast.map(p => p.id)) });
  const guide = source({}, "guide", "Presenter guide", formats);
  const count = track.mix.reduce((n, piece) => Math.min(n, piece.channels || 1), track.mix[0]?.channels || 1);
  const stereo = count === 2 && track.mix.every(piece => piece.channels === 2);
  const choices = Array.from({ length: count }, (_, i) =>
    [String(i + 1), "Channel " + (i + 1) + (stereo ? (i ? " · Right" : " · Left") : "")]);
  if (stereo) choices.push(["difference", "Stereo difference · Left minus right"], ["balance", "Match background from selection"]);
  const channel = controlInput({ label: "Guide source", ...pick(choices, "Upload files") });
  const warning = el("p", { class: "note" });
  guide.input.multiple = true;
  const without = who => guides.filter(g => g.speaker !== who);
  const remove = button("Remove guide", () => edit(["production", "guides"], without(presenter.value), guides), "quiet");
  const save = button("Save guide", () => {
    const speaker = presenter.value, files = [...guide.input.files];
    save.disabled = true;
    return act(async signal => {
      const input = channel.value === "balance" ? { stereo_difference: true, background: selection() } :
        channel.value === "difference" ? { stereo_difference: true } :
        channel.value ? { channel: Number(channel.value) } : { sources: await uploadRecording(files, signal) };
      return api.post("/bookstudio/edit", { film: id, at: ["production"], was: production,
        to: { ...production, guides: [...without(speaker), { speaker, ...input }] } }, { signal });
    }).finally(update);
  });
  function update() {
    guide.host.hidden = !!channel.value;
    warning.hidden = channel.value !== "difference" && channel.value !== "balance";
    warning.textContent = channel.value === "balance" ?
      "Select steady backing without this speaker. Save guide uses the current range to balance the whole track. Moving sounds may remain. Listen to the guide before animating." :
      "Use this when the voice is on one side and the same backing plays on both. Shared voices cancel too. Listen to the guide before animating.";
    save.disabled = !channel.value && !guide.input.files.length;
    remove.hidden = !guides.some(g => g.speaker === presenter.value);
  }
  presenter.onchange = () => {
    guide.input.value = ""; guide.name.textContent = "";
    const saved = guides.find(g => g.speaker === presenter.value);
    channel.value = saved?.background ? "balance" : saved?.stereo_difference ? "difference" : saved?.channel || "";
    update();
  };
  channel.onchange = update;
  guide.input.addEventListener("change", update);
  presenter.onchange();
  host.append(el("details", {}, el("summary", { text: "Presenter guides" }),
    el("p", { class: "note", text: "For an overlap, supply a separate voice track for each performer from sample zero through the end of the mix. These guides also drive their solo turns. Only the original mix plays." }),
    count > 1 && el("p", { class: "note", text: "If each microphone has its own channel, choose that channel instead. Voices mixed together on one channel stay together." }),
    grid(field("Guide presenter", presenter), count > 1 && field("Guide source", channel), guide.host), warning, el("div", { class: "row" }, save, remove)),
    ...guides.map(g => el("div", { class: "note", text: g.speaker + " · Guide saved · " +
      (g.background ? "Background " + seconds(g.background.start) + " – " + seconds(g.background.end) :
        g.stereo_difference ? "Stereo difference" : g.channel ? "Channel " + g.channel : g.sources.map(s => s.title).join(" → ")) })));
  return host;
}
