import { studioMenu, studioPages } from "./studio_navigation.js";

// Mix pieces, sections, turns and takes share one ordered sample clock.
export function firstAfter(rows, time, end) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (end(rows[mid]) <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function atSample(rows, at) {
  const row = rows[firstAfter(rows, at, r => r.to)];
  return row?.from <= at ? row : undefined;
}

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
      ranges: [...ranges, ...lines.map(r => ({ ...r, from: r.from + shift, to: r.to + shift,
        words: r.words?.map(w => ({ ...w, from: w.from + shift, to: w.to + shift })) }))] });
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

// A moved shot keeps its original sample position here. Where two edits
// reuse the same audio, only Timeline knows which occurrence to display.
function recordingPictures(screens) {
  const start = s => s.source ? s.source_at || 0 : s.at;
  const ordered = screens.slice().sort((a, b) => start(a) - start(b));
  let end = 0;
  return ordered.flatMap((s, i) => {
    const at = start(s), next = ordered[i + 1];
    const repeated = at < end || next && start(next) < at + s.samples;
    end = Math.max(end, at + s.samples);
    if (repeated || !s.pictures) return [];
    return s.pictures.map(c => ({ ...c, from: at + c.from, to: at + c.to }));
  });
}

// One monitor for the original recording. Section cards operate the same
// sample handles as the detailed editor, including for repeated titles.
export function recordingStage(overgo, production, track, { title, portrait, screen, screens, canvas, player, playhead, button, choose }) {
  const { el, action, contentURL } = overgo;
  const { rate, samples, chapters } = track;
  const pictures = recordingPictures(screens);
  const sections = production.sections?.length ? production.sections : chapters.map((c, i) =>
    ({ title: c.title, from: c.at, to: chapters[i + 1]?.at ?? samples }));
  const clock = sample => {
    const n = Math.floor(sample / rate), two = value => String(value).padStart(2, "0");
    return (n >= 3600 ? Math.floor(n / 3600) + ":" : "") + two(Math.floor(n / 60) % 60) + ":" + two(n % 60);
  };
  const stamp = el("span", { class: "performance-stamp" });
  const reference = el("div", { "aria-label": "Portrait reference", hidden: true });
  const empty = el("span", { class: "note", text: "Choose a presenter portrait to preview this recording." });
  const compare = action("secondary", { text: "Compare portrait", hidden: true, onclick: () => {
    screen.hidden = !screen.hidden;
    reference.hidden = !screen.hidden;
    compare.textContent = screen.hidden ? "Show performance" : "Compare portrait";
    compare.setAttribute("aria-pressed", String(screen.hidden));
  } });
  const advice = el("div");
  const facts = el("div");
  const strip = el("div", { class: "performance-sections", role: "group", "aria-label": "Recording sections" });
  const time = el("span", { class: "mono" });
  const pages = el("div");
  const byStart = new Map(sections.map((s, i) => [s.from, i]));
  let selected = -1, first = -1, lastTurn, lastShot, lastStamp, lastSection, lastCut, image;
  function cards(page, start) {
    first = start;
    strip.replaceChildren(...page.map((s, i) =>
      action("secondary", { "aria-pressed": String(start + i === selected), onclick: () => choose(s, start + i) },
        el("span", { text: s.title }), el("small", { text: clock(s.from) }))));
    return strip;
  }
  const heading = el("strong");
  const stage = el("section", { class: "performance-stage", "aria-label": "Lip sync preview" },
    el("div", { class: "performance-row" }, overgo.heading("section", title), compare),
    el("div", { class: "performance-layout" },
      el("div", { class: "performance-monitor" }, screen, reference, empty, stamp),
      el("div", { class: "performance-direction" }, el("strong", { text: "Portrait to audio" }), facts,
        el("div", { class: "performance-note" }, el("strong", { text: "Direction" }), advice))),
    el("div", { class: "performance-row" }, heading, el("span", { class: "note", text: "Select a section to direct it" })),
    pages, canvas, playhead, el("div", { class: "performance-row" }, player, time));
  heading.textContent = production.sections?.length ? "Recording sections" : "Chapters";
  // Keep the visible set bounded for a book with hundreds of chapters.
  function range(start, end) {
    const i = byStart.get(start);
    const next = sections[i]?.to === end ? i : -1;
    if (first >= 0 && next === selected) return;
    selected = next;
    if (first < 0 || selected >= 0 && (selected < first || selected >= first + 5)) {
      pages.replaceChildren(studioPages(overgo, button, sections, 5, cards, Math.max(0, selected)));
    } else {
      for (const [i, b] of [...strip.children].entries()) b.setAttribute("aria-pressed", String(i + first === selected));
    }
  }
  function show(at, turn, shot) {
    const second = Math.floor(at / rate);
    const section = atSample(sections, at);
    if (lastStamp !== second || lastSection !== section) {
      lastSection = section;
      const now = clock(at);
      stamp.textContent = section ? section.title + " · " + now : now;
      time.textContent = now + " / " + clock(samples);
      lastStamp = second;
    }
    const cut = atSample(pictures, at);
    if (lastTurn === turn && lastShot === shot && lastCut === cut && facts.firstChild) return cut;
    lastCut = cut;
    lastTurn = turn;
    lastShot = shot;
    const who = turn?.speaker || production.presenter;
    const performer = production.presenters?.find(p => p.id === who);
    const source = cut ? null : performer?.portrait || (who === production.presenter && portrait);
    if (source !== image) {
      image = source;
      reference.replaceChildren(...(source ? [el("img", { alt: "Source portrait", src: contentURL(source) })] : []));
      screen.hidden = false;
      compare.textContent = "Compare portrait";
      compare.setAttribute("aria-pressed", "false");
    }
    compare.hidden = !source || !shot;
    empty.hidden = !!source || !!shot || !!cut;
    reference.hidden = !source || !!shot && !screen.hidden;
    const active = [who, turn?.overlap].filter(Boolean);
    const names = active.join(" + ");
    const lead = track.guides?.[who], other = track.guides?.[turn?.overlap];
    let timing = lead?.length ? "Presenter guide" : track.guide?.length ? "Voice guide" : "Original mix";
    let direction = turn?.speaker ? "Preview a phrase and the pause that follows before rendering the whole recording." :
      "Picture held. Assign a performer to this range to animate a voice.";
    if (turn?.overlap) {
      // Older projects have only file identifiers. Match recordingLayers.
      if (!lead?.length || !other?.length) {
        timing = "Guides needed";
        const missing = active.filter(id => !track.guides?.[id]?.length);
        direction = "Save a separate voice guide for " + missing.join(" and ") + " before previewing the overlap.";
      } else if (lead.length === other.length && lead.every((p, i) => p.file === other[i].file ||
        p.mono_signal && p.mono_signal === other[i].mono_signal)) {
        timing = "Identical guides";
        direction = "Both guides carry the same audio, even if one has reversed polarity. Replace one with the other speaker’s isolated voice.";
      } else {
        timing = "Separate guides";
        direction = "Preview both voices together and check each entrance before rendering the overlap.";
      }
    }
    facts.replaceChildren(overgo.stat("Soundtrack", production.locks?.sound ? "Full mix · locked" : "Full mix"),
      overgo.stat("Mouth timing", timing), overgo.stat("Performer", names || "Unassigned"));
    advice.textContent = cut ? (cut.inset ? "Presenter inset" : "Cutaway") + " · The original mix continues. Edit the picture in Timeline." : direction;
    return cut;
  }
  return { stage, range, show };
}
