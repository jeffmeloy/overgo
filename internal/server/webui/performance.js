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
  return (saved, speaker, { group, performance = {}, overlap, words, rate, samples, playhead }) => {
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
    const tokens = words.trim().split(/\s+/).filter(Boolean);
    const changed = () => list.dispatchEvent(new Event("change", { bubbles: true }));
    function add(cue) {
      const time = (label, sample) => controlInput({ label, attrs: { type: "number", class: "text", step: "any",
        min: 0, max: samples / rate, required: true, value: sample / rate } });
      const start = time("Cue start", cue.from), end = time("Cue end", cue.to);
      const word = controlInput({ label: "Cue word", ...pick(tokens.map((w, i) => [String(i), (i + 1) + " · " + w]), "Use timecodes") });
      word.onchange = () => {
        if (!word.value) return;
        const i = Number(word.value);
        start.value = Math.round(samples * i / tokens.length) / rate;
        end.value = Math.round(samples * (i + 1) / tokens.length) / rate;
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
        grid(tokens.length > 0 && field("Word (estimated)", word),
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
        "Visual prompts use seconds from the start of this " + (group ? "line" : "recorded range") + ". Word estimates divide the duration evenly." :
        "Choose an avatar recipe with a prompt to direct gaze, gestures and facial expressions." }),
      list, message, prompts && el("div", { class: "row" },
        button(playhead ? "Add cue at playhead" : "Add visual cue", () => insert("")),
        button("Add pause cue", () => insert("lips gently closed, relaxed jaw"), "quiet")),
      prompts && el("p", { class: "note", text: "A pause cue asks the presenter to close their lips. Set the end time and preview the result. Audio stays unchanged." }));
    return { host, value };
  };
}

// Suggestions are a read-only view over gaps. Selecting one only moves the
// handles. The same range editor saves manual and suggested intervals.
export function speakerTurns(overgo, { button, pick, grid, source, formats, uploadRecording, act, edit, studioPages },
  { id, production, track, select, seconds, current, selection }) {
  const { el, field, controlInput, api } = overgo;
  const suggestions = el("div", { "aria-label": "Turn suggestions", role: "status" });
  const suggest = button("Suggest turns", async () => {
    suggest.disabled = true;
    try {
      const { revision, turns } = await api.get("/bookstudio/film?turns=true&film=" + encodeURIComponent(id), { signal: overgo.signal });
      if (!current(revision)) {
        suggestions.textContent = "The recording has changed. Refresh the project first.";
        return;
      }
      if (!turns?.length) {
        suggestions.textContent = "No saved detections in unassigned intervals. Choose a range and cast it manually.";
        return;
      }
      suggestions.replaceChildren(studioPages(overgo, button, turns, 12, page => el("div", { class: "row" },
        ...page.map(t => button(t.label + " · " + seconds(t.from) + " – " + seconds(t.to), () => select(t.from, t.to))))));
    } catch (err) {
      suggestions.textContent = overgo.friendlyError(err);
    } finally {
      suggest.disabled = false;
    }
  });
  const host = el("div", {}, el("div", { class: "row" }, suggest, el("span", { class: "note",
    text: "Check saved speech analysis. Voice numbers apply only within each analysis. Choose a turn, then assign its speakers." })), suggestions);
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
