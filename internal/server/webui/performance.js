export function onCamera(p, listener) {
  return p ? p.id + " speaking · Steady front-facing " + p.framing +
    (listener ? " · " + listener + " held in frame as a silent portrait" : p.layout === "pip" ? " · Picture in picture" : " · Full screen") :
    "Choose a presenter to direct this performance.";
}

// A cue belongs to a whole line or recording range, even when the selected
// screen starts partway through it. Only the playhead needs that offset.
export function performanceEditor(overgo, { grid, pick, button, supported }) {
  const { el, field, controlInput } = overgo;
  return (saved, speaker, { group, performance = {}, words, rate, samples, playhead }) => {
    const cast = saved.presenters || [];
    const fallback = saved.overrides?.find(o => o.scene === group)?.presenter || saved.presenter;
    const prompts = supported(saved.avatar);
    const camera = el("p", { class: "note", "aria-label": "Camera" });
    const listener = controlInput({ label: "Silent listener", ...pick(cast.map(p => p.id), "Speaker alone") });
    listener.value = performance.listener || "";
    function frame() {
      const who = speaker.value || fallback;
      const p = cast.find(p => p.id === who);
      for (const option of listener.options) option.disabled = !!who && option.value === who;
      if (listener.value === who) listener.value = "";
      camera.textContent = onCamera(p, listener.value);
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
    function value() {
      const cues = rows.map(read => read()).sort((a, b) => a.from - b.from);
      let last = 0;
      for (const c of cues) {
        if (!(c.from >= last && c.to > c.from && c.to <= samples) || !(c.gaze || c.gesture || c.expression)) {
          message.textContent = "Give each cue a direction and a non-overlapping interval within this performance.";
          return null;
        }
        last = c.to;
      }
      return { listener: listener.value, cues: cues.length ? cues : undefined };
    }
    const host = el("fieldset", { class: "control-group" },
      el("legend", { text: playhead ? "Timeline performance" : "Line performance" }), grid(field("Silent listener", listener), camera),
      el("p", { class: "note", text: prompts ?
        "Visual prompts use seconds from the start of this " + (group ? "line" : "recorded range") + ". Word estimates divide the duration evenly." :
        "Choose an avatar recipe with a prompt to direct gaze, gestures and facial expressions." }),
      list, message, prompts && button(playhead ? "Add cue at playhead" : "Add visual cue", () => {
        const cues = rows.map(read => read());
        const from = playhead ? playhead() : cues.reduce((at, c) => c.from <= at ? Math.max(at, c.to) : at, 0);
        const to = Math.min(samples, ...cues.filter(c => c.from > from).map(c => c.from));
        add({ from: from < samples ? from : 0, to });
        changed();
      }));
    return { host, value };
  };
}
