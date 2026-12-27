import { studioMenu } from "./studio_navigation.js";

// The server resolves chapter boundaries, approval and clocks. Selection
// values here are absolute sample numbers, including after a stopped render.
export function readerOutput(overgo, { part, card, grid, pick, button, ask }) {
  const { el, action, field, controlInput } = overgo;
  let select;
  const progress = el("p", { class: "note", role: "status", "aria-label": "Output progress" });
  const view = part((id, revision, timeline, pending, cut, running, outputJob, screens) => {
    const { samples, rate, fps, chapters = [], resolutions, complete, frame_samples: step = 1, review = [], blocked } = timeline;
    const movie = !!timeline.frame_samples;
    const last = cut?.output;
    const saved = pending || last || {};
    const menu = (label, choices, value) => {
      const input = controlInput({ label, ...pick(choices) });
      if (value != null) input.value = value;
      return input;
    };
    const scope = menu("Output range", [["selection", "Selection"], ["chapter", "Chapter"], ["production", "Complete production"]], saved.scope || (complete ? "production" : "selection"));
    const chapter = studioMenu(overgo, "Output chapter", chapters.map((c, i) => [String(i + 1), (i + 1) + " · " + c.title]), saved.chapter || 1);
    const quality = menu("Output quality", [["draft", "Draft"], ["final", "Final"]], saved.quality);
    const size = menu("Resolution", resolutions.map(r => [String(r.height), r.width + " × " + r.height]), saved.height);
    const captions = controlInput({ label: "Captions", attrs: { type: "checkbox", checked: saved.captions ?? true } });
    const boundary = (label, value) => controlInput({ label, attrs: { class: "text", type: "number", min: 0, max: samples, step, required: true, value } });
    const from = boundary("Output start sample", saved.from || 0), to = boundary("Output end sample", saved.to || samples);
    const bounds = grid(field("Output start sample", from), field("Output end sample", to));
    const choice = field("Output chapter", chapter);
    const info = el("p", { class: "note", role: "status", "aria-label": "Output duration" });
    const presets = [["none", "Original take"], ["denoise", "NVIDIA RTX · Noise reduction 2"],
      ["deblur", "NVIDIA RTX · Deblur 2"], ["rtx-2", "NVIDIA RTX · 2× Clean high"],
      ["vsr-2", "Kandinsky VSR · 2× experimental"]];
    const project = menu("Project finish", presets, saved.finish?.default);
    const shots = [...new Set(screens.filter(s => s.clip).map(s => s.shot))];
    const overrides = new Map(shots.filter(s => Object.hasOwn(saved.finish?.shots || {}, s)).map(s => [s, saved.finish.shots[s]]));
    const target = studioMenu(overgo, "Finish shot", shots.map(s => [s, s]), overrides.keys().next().value);
    const override = menu("Shot finish", [["", "Use project finish"], ...presets], overrides.get(target.value));
    const summary = el("p", { class: "note", "aria-label": "Finish estimate" });
    const finish = () => shots.length && (project.value !== "none" || overrides.size) ?
      { default: project.value, shots: Object.fromEntries(overrides) } : undefined;
    target.onchange = () => { override.value = overrides.get(target.value) || ""; };
    override.onchange = () => {
      if (override.value) overrides.set(target.value, override.value);
      else overrides.delete(target.value);
      show();
    };
    project.onchange = show;
    const effects = shots.length > 0 && overgo.fold("Finish approved takes", !!saved.finish,
      grid(field("Project finish", project), field("Shot", target), field("Shot finish", override)),
      el("p", { class: "note", text: "Effects apply before fitting to the selected resolution. Finished takes, titles and inserts stay untouched. The original mix and captions keep their timing. VSR requires a single 256 × 256 shot at 24 fps." }),
      summary);
    const request = () => ({
      finish: finish(),
      revision, scope: scope.value, quality: quality.value, height: Number(size.value), captions: captions.checked,
      ...(scope.value === "chapter" ? { chapter: Number(chapter.value) } : {}),
      ...(scope.value === "selection" ? { from: from.valueAsNumber, to: to.valueAsNumber } : {})
    });
    const render = action("primary", { onclick: () => ask("/bookstudio/make", { film: id, output: request() }) });
    const archive = movie && el("a", { text: "Save editing timeline (XML + source media)" });
    function show() {
      bounds.hidden = scope.value !== "selection";
      choice.hidden = scope.value !== "chapter";
      let start = 0, end = samples, known = complete;
      if (!bounds.hidden) {
        start = from.valueAsNumber;
        end = to.valueAsNumber;
        known = true;
      } else if (!choice.hidden) {
        const i = Number(chapter.value) - 1;
        start = chapters[i]?.at;
        end = chapters[i + 1]?.at ?? samples;
        known = !!chapters[i + 1] || complete;
      }
      const valid = Number.isInteger(start) && Number.isInteger(end) && start >= 0 && start < end && end <= samples;
      const missing = review.find(r => r.from < end && r.to > start);
      const refusal = blocked || (!known || !samples ? "Accept spoken lines to establish the duration." :
        !valid ? "Select a range within the first " + samples + " samples." :
        start % step || end % step ? "Choose whole frames (" + step + " samples per frame)." :
        missing ? "Approve shot " + missing.shot + " with Keep this take first." : "");
      render.disabled = running || !!refusal;
      render.textContent = quality.value === "draft" ? "Render preview" : "Export MP4";
      const sizeNow = resolutions.find(r => r.height === Number(size.value));
      const bytes = valid && sizeNow ? Math.ceil(sizeNow.width * sizeNow.height * 1.5 * Math.ceil((end - start) * fps / rate)) : 0;
      const estimate = valid && cut?.bytes && cut.seconds > 0 && last?.height === sizeNow?.height && last?.quality === quality.value &&
        Math.ceil(cut.bytes * (end - start) / rate / cut.seconds);
      summary.textContent = [size.selectedOptions[0]?.text, estimate ? "Estimated MP4 " + overgo.fmt.bytes(estimate) + " from last render" :
        bytes && overgo.fmt.bytes(bytes) + " uncompressed video equivalent",
        overrides.size + (overrides.size === 1 ? " shot override" : " shot overrides"), "Use a selection to preview with sound. File and cache sizes vary."].filter(Boolean).join(" · ");
      info.textContent = refusal || (start / rate).toFixed(3) + " – " + (end / rate).toFixed(3) + " s · " + (end - start) + " samples at " + rate + " Hz";
      if (archive) {
        archive.hidden = render.disabled;
        archive.download = id + "-" + scope.value + ".zip";
        archive.href = "/bookstudio/file?" + new URLSearchParams({ film: id, part: "export", output: JSON.stringify(request()) });
      }
    }
    select = (start, end) => {
      scope.value = "selection";
      from.value = start;
      to.value = end;
      show();
      render.focus();
    };
    for (const input of [scope, chapter, quality, from, to, size, captions]) input.oninput = input.onchange = show;
    show();
    return card("Review and Output", grid(field("Output range", scope), choice), bounds,
      grid(field("Output quality", quality), field("Resolution", size), field("Captions", captions)),
      effects, info, progress, el("div", { class: "row" }, render, archive,
        pending && outputJob && button("Stop render", () => ask("/bookstudio/stop", { film: id, job: outputJob })),
        pending && !running &&
        button("Resume render", () => ask("/bookstudio/make", { film: id, output: { ...pending, revision } }))),
      el("p", { class: "note", text: movie ? "Keep the takes in this range first. Resume reuses finished chapters. The editing timeline includes source clips and recordings. Titles and effects are rendered in the MP4." :
        "Approve the takes in this range first. Completed pictures are reused when you resume." }));
  });
  return { ...view, select: (from, to) => select(from, to),
    show(id, revision, timeline, pending, cut, run, screens = []) {
      const outputJob = run.running && run.output && run.job;
      const reused = !run.running && run.output && !run.left && run.said?.[0] === "Reused MP4";
      progress.hidden = !pending && !reused;
      progress.textContent = reused || outputJob ? run.said?.[0] || "Starting render" : run.output && run.left || "Render interrupted";
      view.show(id, revision, timeline, pending, cut, run.running, outputJob, screens);
    } };
}
