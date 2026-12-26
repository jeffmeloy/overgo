// Budget is measured on the new part of each clip. The server owns every
// attempt and the next take, including while the project is closed.
export function clipChain(overgo, { button, card, grid, part, pick, ask, review }) {
  const { controlInput, el, field } = overgo;
  const note = text => el("p", { class: "note", text });
  const status = part((film, revision, c, running, grid) => {
    if (!c) return [];
    const { clips, seconds, retries } = c.limits;
    const used = c.done * (c.frames - grid.overlap) / grid.fps;
    const stale = c.revision !== revision;
    const label = c.end || (stale ? "Project changed. Choose a new range." : running ? "Stop finishes the current attempt." :
      c.review ? "Review this take before continuing." : "Paused");
    return card("Continuation · " + c.shot,
      el("div", { role: "status", "aria-label": "Chain progress", text:
        c.done + (clips ? " of " + clips : "") + " clips · " + used.toFixed(2) + (seconds ? " of " + seconds : "") + " s · " + label }),
      note("Final · " + retries + " retries per clip · " + c.prompt),
      button("Review " + c.shot, () => review(c.shot)),
      !running && !stale && !c.end && !c.review && button("Resume chain", () => ask("/bookstudio/make",
        { film, shot: c.shot, extend: { revision, take: c.take, method: "resume" } })));
  });
  function settings(film, shot, revision, take, words, length) {
    const amount = (label, value, type = "integer") => {
      return controlInput({ label, type, attrs: { class: "text", type: "number", min: 0, step: type === "integer" ? 1 : "any", value } });
    };
    const clips = amount("Clip limit", 1), seconds = amount("New footage limit (s)", "", "number"), retries = amount("Retries per clip", 0);
    const stop = controlInput({ label: "Stop condition", ...pick([
      ["review", "Review each clip"], ["warnings", "Review on frame warnings"], ["faults", "Only faults or limits"]]) });
    const mode = controlInput({ label: "Chain quality", ...pick([["final", "Final · save motion"], ["draft", "Draft · cannot save motion"]]) });
    mode.options[1].disabled = true;
    return overgo.fold("Continue a range", false,
      note("Use the same prompt and shot length for each clip. Set a clip limit, a duration or both. Repeated frames are excluded. A bad join or missing input always stops the chain."),
      grid(...[clips, seconds, retries].map(input => field(input.getAttribute("aria-label"), input)), field("Chain quality", mode), field("Stop condition", stop)),
      note("Generated takes appear on the timeline. Only you can keep a take."),
      button("Start chain", () => ask("/bookstudio/make", { film, shot, extend: {
        revision, take, method: "native", prompt: words.value, frames: Number(length.value), draft: mode.value === "draft",
        chain: { clips: Number(clips.value), seconds: Number(seconds.value), retries: Number(retries.value), stop: stop.value }
      } })));
  }
  return { status, settings };
}

export function branchEditor(overgo, button, original, branch) {
  const { el, field, controlInput } = overgo;
  const prompt = controlInput({ type: "prose", label: "Branch prompt", rows: 3 });
  prompt.value = original;
  const lines = original.split("\n");
  const locks = lines.map((_, i) => controlInput({ type: "check", attrs: { type: "checkbox", "aria-label": "Lock line " + (i + 1) } }));
  const diff = el("pre", { class: "preview-text", "aria-label": "Prompt changes" });
  const locked = () => locks.flatMap((input, i) => input.checked ? [i + 1] : []);
  const rewrite = button("Rewrite prompt", () => branch(prompt.value, locked()));
  function update() {
    const next = prompt.value.split("\n"), changed = [];
    for (let i = 0; i < Math.max(lines.length, next.length); i++) {
      if (lines[i] === next[i]) continue;
      if (lines[i] !== undefined) changed.push("− " + lines[i]);
      if (next[i] !== undefined) changed.push("+ " + next[i]);
    }
    const blocked = locked().some(n => lines[n - 1] !== next[n - 1]);
    if (blocked) changed.push("Restore the locked lines before rewriting.");
    rewrite.disabled = blocked;
    diff.hidden = !changed.length;
    diff.textContent = changed.join("\n");
  }
  prompt.oninput = update;
  for (const lock of locks) lock.onchange = update;
  update();
  return [field("Branch prompt", prompt), overgo.fold("Lock lines for this rewrite", false,
    ...locks.map((lock, i) => field((i + 1) + " · " + lines[i], lock))), diff,
    el("div", { class: "row my-s2" }, button("Another seed", () => branch()), rewrite)];
}
