import { studioMenu } from "./studio_navigation.js";

// Script Studio edits the directions for one sentence. The server owns the
// split, sample positions, and which auditions and takes still match.
export function scriptReader(overgo, { part, grid, pick, card, button, edit, again, ask, direct }) {
  const { el, field, action, controlInput, contentURL } = overgo;
  let selected = "", project = "";
  return part((id, saved, lines, revision, running, directed) => {
    if (project !== id) { selected = ""; project = id; }
    const input = (label, value, control) => {
      const node = controlInput({ label, type: "string", ...control });
      node.setAttribute("aria-label", label);
      node.value = value ?? "";
      return node;
    };
    const named = node => field(node.getAttribute("aria-label"), node);
    const split = input("Split by", saved.split || "paragraph", pick([["chapter", "Chapter"], ["paragraph", "Paragraph"], ["speaker", "Speaker"]]));
    split.addEventListener("change", () => {
      split.blur();
      edit(["production", "split"], split.value, saved.split ?? null);
    });
    const speakers = (saved.presenters || []).map(p => p.id);
    const status = l => l.kind === "stage" ? "Stage" : l.approved ? "Approved" : l.clip ? "Review take" :
      l.accepted ? "Accepted" : l.audio ? "Audition" : "Draft";
    const menu = studioMenu(overgo, "Script line", lines.map((l, i) =>
      [l.id, (i + 1) + " · " + l.group + " · " + status(l) + " · " + (l.text || l.source)]), selected);
    const editor = el("div");
    function showLine() {
      selected = menu.value;
      const line = lines.find(l => l.id === selected);
      const kind = input("Line type", line.kind || "camera", pick([["camera", "On camera"], ["narration", "Offscreen narration"], ["stage", "Stage direction"]]));
      const text = input("Line text", line.text || line.source, { type: "prose", rows: 2 });
      const presenter = input("Line presenter", line.presenter, pick(speakers, "Scene or project default"));
      const voice = input("Line voice", line.voice, pick(speakers, "Presenter’s voice"));
      const pause = input("Pause after (ms)", line.pause || 0, { type: "integer" });
      pause.min = "0";
      const pace = input("Pace", line.pace, pick(["slowly", "quickly"], "Natural"));
      const expression = input("Expression", line.expression, { placeholder: "e.g. whispering" });
      const unsupported = !directed && !!(line.pace || line.expression);
      pace.disabled = expression.disabled = !directed && !unsupported;
      const delivery = grid(named(pace), named(expression), !directed && el("p", { class: "note", text: "Select Drama 3 in Project Settings to direct the voice." }));
      const face = named(presenter), sound = named(voice);
      const performance = line.accepted && direct(saved, presenter, {
        group: line.group, performance: line.performance, words: text.value, rate: 48000, samples: line.samples
      });
      function visibility() {
        face.hidden = kind.value !== "camera";
        if (performance) performance.host.hidden = face.hidden;
        delivery.hidden = sound.hidden = kind.value === "stage";
      }
      kind.addEventListener("change", visibility);
      visibility();

      const controls = el("div", {}, named(text), grid(named(kind), face, sound, named(pause)), delivery, performance?.host);
      const save = async group => {
        if (!pause.reportValidity() || !text.reportValidity()) return;
        const edits = new Map((saved.directions || []).map(d => [d.id, d]));
        const visual = performance && !performance.host.hidden ? performance.value() : line.performance;
        if (visual === null) return;
        const cast = { presenter: presenter.value, voice: voice.value };
        if (group) {
          for (const l of lines) if (l.group === line.group) edits.set(l.id, { id: l.id, ...edits.get(l.id), ...cast });
        }
        edits.set(line.id, { ...edits.get(line.id), id: line.id, ...cast, text: text.value === line.source ? "" : text.value, kind: kind.value,
          pause: Number(pause.value), pace: pace.value, expression: expression.value, performance: visual });
        const savedLine = await edit(["production", "directions"], [...edits.values()], saved.directions ?? null);
        if (savedLine?.revision === revision) showLine();
      };
      text.required = true;
      const make = (label, until, blocked) => action("primary", { text: label, disabled: running || blocked,
        onclick: () => ask("/bookstudio/make", { film: id, preview: revision, shot: line.id, until }) });
      const actions = el("div", {},
        line.audio && el("audio", { controls: true, src: contentURL(line.audio), "aria-label": "Line audio" }),
        line.clip && el("video", { class: "workbench-output", controls: true, src: contentURL(line.clip), "aria-label": "Line take" }),
        el("div", { class: "row my-s2" },
          line.kind !== "stage" && !line.audio && make("Audition this line", "lines", !line.audio_key || unsupported),
          line.audio && !line.accepted && button("Accept line", () => edit(["keep", line.audio_key], line.audio)),
          line.audio && button("Try another reading", () => again(line.id)),
          line.accepted && line.kind !== "narration" && !line.clip && make("Render this line", "shots", !!line.waits),
          line.clip && !line.approved && button("Approve take", () => edit(["keep", line.take_key], line.clip))),
        line.waits && el("p", { class: "note", text: line.waits }));
      const message = el("p", { class: "note", role: "status", "aria-label": "Line status",
        text: status(line) + (line.start == null ? "" : " · " + (line.start / 48000).toFixed(3) + " s") });
      const dirty = () => {
        actions.hidden = true;
        menu.disabled = split.disabled = true;
        message.textContent = "Save or discard changes to continue.";
      };
      controls.addEventListener("input", dirty);
      controls.addEventListener("change", dirty);
      menu.disabled = split.disabled = false;
      editor.replaceChildren(controls, el("div", { class: "row my-s2" },
        button("Save line", () => save(false)), button("Save and apply cast to " + line.group, () => save(true)), button("Discard edits", showLine, "quiet")),
        message, actions);
    }
    menu.addEventListener("change", showLine);
    showLine();
    return card("Script Studio", grid(named(split), named(menu)), el("p", { class: "note", text:
      "Speaker mode treats a name followed by a colon and space as a label. Stage directions add only their pause." }), editor);
  });
}
