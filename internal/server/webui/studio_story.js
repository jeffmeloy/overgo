export function ideaForm({ el, controlInput, field }) {
  const idea = controlInput({ type: "prose", label: "Story idea", placeholder: "What happens in the opening shot?" });
  idea.dataset.draftTarget = "story idea";
  const setting = controlInput({ type: "string", label: "Setting", placeholder: "Where does it happen?" });
  return {
    host: el("div", {}, field("Story idea", idea), field("Setting", setting)),
    value: () => ({ action: idea.value, setting: setting.value })
  };
}

export function storyEditor(overgo, { part, grid, pick, button, ask }) {
  const { el, controlInput, field, api } = overgo;
  return part((film, revision, shot, locks = {}, take, adaptation) => {
    const mode = controlInput({ label: "Story mode", ...pick([
      ["faithful", "Faithful adaptation"], ["free", "Free direction"], ["next", "Insert a new shot after this one"]
    ]) });
    mode.value = adaptation ? "faithful" : "free";
    const context = el("div", { class: "preview-text", "aria-label": "Story context", text: [
      shot.source, shot.closes && "Last frame · " + shot.closes,
      take && "Chosen take · " + (take.prompt || take.inputs?.prompt || take.clip), ...(take?.says || [])
    ].filter(Boolean).join("\n") });
    const lockButtons = ["dialogue", "casting", "continuity", "passage"].map(name =>
      button((locks[name] ? "Unlock " : "Lock ") + name, () => ask("/bookstudio/edit", {
        film, at: ["story_locks", shot.id], was: revision, to: { ...locks, [name]: !locks[name] }
      })));
    const note = el("p", { class: "note" });
    const fields = ["action", "camera", "sound"].map(key => {
      const label = "Proposed " + key;
      const input = controlInput({ type: "prose", label, rows: 2 });
      input.dataset.draftTarget = "proposed " + key;
      return { key, label, input };
    });
    const lines = (shot.beats || []).filter(b => b.line).map((b, i) => {
      const label = "Line " + (i + 1) + " · " + (b.voice || b.who);
      const input = controlInput({ type: "prose", label, rows: 2 });
      input.value = b.line;
      return { label, input, line: b.line };
    });
    const controls = rows => grid(...rows.map(({ label, input }) => field(label, input)));
    const dialogue = controls(lines);
    const changes = el("div", { "aria-label": "Story changes", role: "status" });
    const prompt = el("pre", { class: "preview-text", "aria-label": "Proposed prompt" });
    const request = story => ({ film, shot: shot.id, story });
    let pending;
    const apply = button("Apply plan", async () => {
      apply.disabled = true;
      await ask("/bookstudio/rewrite", request(pending));
    });
    function reset() {
      pending = null;
      apply.disabled = true;
      changes.replaceChildren();
      prompt.textContent = "";
    }
    const preview = button("Preview plan", async () => {
      reset();
      preview.disabled = true;
      const story = { revision, mode: mode.value };
      for (const { key, input } of fields) story[key] = input.value;
      if (story.mode === "free" && lines.some(l => l.line !== l.input.value)) story.lines = lines.map(l => l.input.value);
      pending = story;
      try {
        const result = await api.post("/bookstudio/rewrite", request(story), { signal: overgo.signal });
        if (pending !== story) return;
        const proposed = result.shot;
        const diff = (name, was, to) => {
          if ((was || "") !== (to || "")) changes.append(el("p", { text: name + " · " + (was || "—") + " → " + (to || "—") }));
        };
        changes.append(el("strong", { text: (story.mode === "next" ? "Insert " : "Update ") + proposed.id }));
        for (const { key } of fields) diff(key, story.mode === "next" ? "" : shot[key], proposed[key]);
        story.lines?.forEach((to, i) => diff(lines[i].label, lines[i].line, to));
        prompt.textContent = result.prompt;
        story.reviewed = result.reviewed;
        apply.disabled = false;
      } catch (err) {
        if (pending === story) changes.textContent = overgo.friendlyError(err);
      } finally { preview.disabled = false; }
    });
    function showMode() {
      reset();
      const next = mode.value === "next";
      note.textContent = next ? (take ? "The new shot will reference the chosen clip." : "Start a new cut in this setting without repeating the lines.") :
        (mode.value === "faithful" ? "Preserve the passage, speakers and exact words." : "Direct the action and edit unlocked lines. The source passage stays intact.") +
        (take ? " Saved takes and approvals stay in place." : "");
      dialogue.hidden = next;
      for (const { key, input } of fields) input.value = next ? "" : shot[key] || "";
      for (const { input, line } of lines) {
        input.value = line;
        input.readOnly = mode.value !== "free" || !!locks.dialogue || !!locks.passage;
      }
    }
    mode.onchange = showMode;
    for (const { input } of [...fields, ...lines]) input.oninput = input.onchange = reset;
    showMode();
    return [context, el("div", { class: "row my-s2" }, ...lockButtons), field("Story mode", mode), note, controls(fields), dialogue,
      el("div", { class: "row my-s2" }, preview, apply), changes, prompt];
  });
}
