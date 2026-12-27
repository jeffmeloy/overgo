import { studioMenu } from "./studio_navigation.js";

// A section uses the recording editor's handles. Timed lines and repeats
// become ordinary editable turns, without inserting any sound in the mix.
export function recordingSections(overgo, { button, grid, edit, importText }, production,
  { rate, seconds, from, to, select, speaker, overlap, pause, playhead }) {
  const { controlInput, el, field } = overgo;
  const sections = production.sections || [], ranges = production.ranges || [];
  const menu = studioMenu(overgo, "Recording section", [["", "New section"], ...sections.map((s, i) =>
    [String(i), s.title + " · " + seconds(s.from) + " – " + seconds(s.to)])]);
  const title = controlInput({ label: "Section name", type: "string" });
  const beats = controlInput({ label: "Beat offsets", type: "string", placeholder: "Seconds from section start, separated by commas" });
  const repeatAt = controlInput({ label: "Repeat at", attrs: { class: "text", type: "number", min: 0, step: "any" } });
  const words = controlInput({ label: "Timed lyrics", type: "prose", placeholder: "Start seconds | End seconds | Text" });
  const message = el("p", { class: "note", role: "status" });
  const fail = text => { message.textContent = text; };
  const samples = text => text?.trim() ? Math.round(Number(text) * rate) : NaN;
  const current = () => sections[menu.value];
  function commit(changes) {
    pause();
    edit(["production"], { ...production, ...changes }, production);
  }
  function replace(section) {
    const next = sections.filter(s => s !== current());
    if (section) next.push(section);
    commit({ sections: next.length ? next : null });
  }
  const mark = button("Mark beat", () => {
    const at = playhead() - from.value();
    if (at < 0 || at >= to.value() - from.value()) return fail("Seek inside the selected section to mark a beat.");
    beats.value = [beats.value.trim(), String(at / rate)].filter(Boolean).join(", ");
  });
  const save = button("Save section", () => {
    const offsets = beats.value.trim() ? beats.value.split(",").map(samples) : [];
    if (offsets.some(n => !Number.isSafeInteger(n))) return fail("Enter beat times in seconds.");
    if (!Number.isInteger(from.value()) || !Number.isInteger(to.value())) return fail("Select whole samples for the section.");
    replace({ title: title.value.trim(), from: from.value(), to: to.value(), beats: offsets });
  });
  const remove = button("Delete section", () => replace(null));
  const repeat = button("Repeat section and lines", () => {
    const s = current(), start = samples(repeatAt.value), shift = start - s.from;
    if (!Number.isSafeInteger(start)) return fail("Choose the repeat start in seconds.");
    const lines = ranges.filter(r => r.from < s.to && r.to > s.from);
    if (lines.some(r => r.from < s.from || r.to > s.to)) return fail("Split ranges at the section boundaries before repeating.");
    commit({ sections: [...sections, { ...s, from: start, to: s.to + shift }],
      ranges: [...ranges, ...lines.map(r => ({ ...r, from: r.from + shift, to: r.to + shift }))] });
  });
  const locked = Object.values(production.locks || {}).some(Boolean);
  menu.onchange = () => {
    const s = current();
    title.value = s?.title || "";
    beats.value = (s?.beats || []).map(n => n / rate).join(", ");
    repeatAt.value = s ? s.to / rate : "";
    remove.disabled = repeatAt.disabled = !s;
    repeat.disabled = !s || locked;
    if (s) select(s.from, s.to);
    message.textContent = "";
  };
  menu.onchange();
  const add = button("Add timed lines", () => {
    const lines = [];
    for (const row of words.value.split("\n")) {
      if (!row.trim()) continue;
      const [start, end, ...rest] = row.split("|");
      const text = rest.join("|").trim(), from = samples(start), to = samples(end);
      if (!Number.isSafeInteger(from) || !Number.isSafeInteger(to) || !text) return fail("Check the times and text on line " + (lines.length + 1) + ".");
      lines.push({ from, to, text, speaker: speaker.value, overlap: overlap.value });
    }
    if (!lines.length) return fail("Supply timed lines first.");
    commit({ ranges: [...ranges, ...lines] });
  });
  add.disabled = locked;
  return overgo.fold("Sections, beats and timed lyrics", !!sections.length,
    el("p", { class: "note", text: "Use the recording handles to place or resize a section. Repeating copies its saved markers and lines to another part of the same mix. Direct each section in Timeline." }),
    grid(field("Recording section", menu), field("Section name", title), field("Beat offsets (s)", beats)),
    el("div", { class: "row" }, mark, save, remove, field("Repeat at (s)", repeatAt), repeat),
    el("p", { class: "note", text: locked ? "Unlock the timeline tracks to add or repeat lines." :
      "Paste one line per row using absolute seconds. Lines use the range and overlap speakers selected above. Choose Hold picture for captions alone." }),
    field("Timed lyrics", words), importText("Read timed lines", words), add, message);
}

// Camera changes are ordinary picture cuts. A second camera is aligned to
// the full recording. A cutaway starts at the chosen source offset instead.
export function sectionDirection(overgo, { button, grid, pick }, production, rate, apply) {
  if (production.mode !== "avatar-audio" || !production.sections?.length) return null;
  const { el, field, controlInput } = overgo;
  const menu = studioMenu(overgo, "Direct section", production.sections.map((s, i) =>
    [String(i), s.title + " · " + (s.from / rate).toFixed(3) + " s"]));
  const camera = controlInput({ label: "Section camera", ...pick(["Original performance", "Aligned angle", "Alternate on beats", "Cutaway"]) });
  const preview = el("p", { class: "note", role: "status", "aria-label": "Section shots" });
  const section = () => production.sections[menu.value];
  function plan() {
    const s = section();
    const times = [s.from];
    if (camera.value === "Alternate on beats") {
      for (const beat of s.beats || []) if (beat > 0) times.push(s.from + beat);
    }
    return times.map((at, i) => ({ at, use: camera.value === "Alternate on beats" ? i % 2 === 1 : camera.value !== "Original performance" }));
  }
  function describe() {
    const shots = plan();
    save.disabled = !!production.locks?.picture || camera.value === "Alternate on beats" && shots.length === 1;
    preview.textContent = camera.value === "Alternate on beats" && shots.length === 1 ? "Mark a beat after the section start to switch angles." :
      shots.map(({ at, use }) => (at / rate).toFixed(3) + " s · " + (!use ? "Original" : camera.value === "Cutaway" ? "Cutaway" : "Angle B")).join(" → ");
  }
  const suggest = button("Suggest shots", () => {
    const s = section();
    const vocal = production.ranges?.some(r => r.speaker && r.from < s.to && r.to > s.from);
    camera.value = !vocal ? "Cutaway" : s.beats?.some(n => n > 0) ? "Alternate on beats" : "Original performance";
    describe();
  });
  const save = button("Apply section shots", () => apply({ ...section(), shots: plan(), aligned: camera.value !== "Cutaway" }));
  menu.onchange = camera.onchange = describe;
  describe();
  return el("div", {}, grid(field("Direct section", menu), field("Section camera", camera)),
    el("p", { class: "note", text: "Choose a cutaway source above. Use a synchronized second camera for Angle B. Applying replaces picture cuts across the selected source section." }),
    preview, el("div", { class: "row" }, suggest, save));
}
