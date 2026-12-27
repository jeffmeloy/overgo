import { studioMenu } from "./studio_navigation.js";

// The server resolves chapter boundaries, approval and clocks. Selection
// values here are absolute sample numbers, including after a stopped render.
export function readerOutput(overgo, { part, card, grid, pick, button, ask }) {
  const { el, action, field, controlInput } = overgo;
  let select;
  const progress = el("p", { class: "note", role: "status", "aria-label": "Output progress" });
  const view = part((id, revision, timeline, pending, last, running, outputJob) => {
    const { samples, rate, chapters = [], resolutions, complete, frame_samples: step = 1, review = [], blocked } = timeline;
    const movie = !!timeline.frame_samples;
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
    const request = () => ({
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
      info, progress, el("div", { class: "row" }, render, archive,
        pending && outputJob && button("Stop render", () => ask("/bookstudio/stop", { film: id, job: outputJob })),
        pending && !running &&
        button("Resume render", () => ask("/bookstudio/make", { film: id, output: { ...pending, revision } }))),
      el("p", { class: "note", text: movie ? "Keep the takes in this range first. Resume reuses finished chapters. The editing timeline includes source clips and recordings. Titles and effects are rendered in the MP4." :
        "Approve the takes in this range first. Completed pictures are reused when you resume." }));
  });
  return { ...view, select: (from, to) => select(from, to),
    show(id, revision, timeline, pending, last, run) {
      const outputJob = run.running && run.output && run.job;
      const reused = !run.running && run.output && !run.left && run.said?.[0] === "Reused MP4";
      progress.hidden = !pending && !reused;
      progress.textContent = reused || outputJob ? run.said?.[0] || "Starting render" : run.output && run.left || "Render interrupted";
      view.show(id, revision, timeline, pending, last, run.running, outputJob);
    } };
}
