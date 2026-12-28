// Keep the ordinary divider for aligned edits. At 1:1 each raster gets
// its own scroll area, including when the new canvas has a different size.
export function compareStills(overgo, { grid, button }, source, picture, resized) {
  const { el, contentURL } = overgo;
  const pair = actual => grid(...[source, picture].map((id, i) => {
    const label = i ? "After" : "Before";
    const img = el("img", { src: contentURL(id), alt: label, class: actual ? "" : "workbench-output",
      "aria-label": actual ? label : i ? resized : "Original image" });
    return el("div", {}, el("strong", { text: label }), el("div", { class: actual ? "studio-pixels" : "" }, img));
  }));
  const view = el("div");
  let actual = false;
  const toggle = button("Actual pixels", () => { actual = !actual; draw(); });
  function draw() {
    toggle.textContent = actual ? "Fit comparison" : "Actual pixels";
    view.replaceChildren(actual || resized ? pair(actual) : overgo.compareResults(source, picture, "image"));
  }
  draw();
  return el("div", {}, toggle, view);
}

export function finishStill(overgo, { card, grid, pick, button, edit, editors }, film, production, characters) {
  const { el, field, controlInput, contentURL } = overgo;
  const { still, alternates = [] } = production;
  const menu = (label, items) => controlInput({ label, ...pick(items) });
  const row = (...items) => el("div", { class: "row my-s2" }, ...items);
  const versions = new Map();
  for (const a of alternates) {
    if (a.kind !== "still") continue;
    if (!versions.has(a.source)) versions.set(a.source, a.inputs.mask?.label || "Original");
    versions.set(a.picture, a.name);
  }
  if (!versions.has(still)) versions.set(still, "Project image");
  const version = menu("Image version", [...versions].map(([id, name], i) => [id, (i + 1) + " · " + name]));
  version.value = still;
  const cast = menu("Character picture", characters);
  const frame = menu("Opening frame recipe", editors.frames.map((slot, i) => [String(i), slot.label]));
  const current = alternates.findLast(a => a.kind === "still" && a.picture === still);
  const actions = el("div", {},
    current && overgo.fold("How this version was made", false,
      el("div", { class: "preview-text", text: JSON.stringify(current.inputs, null, 2) })),
    grid(characters.length > 0 && row(field("Character picture", cast),
      button("Use as character", () => edit(["made", cast.value], { file: still }))),
    editors.frames.length > 0 && row(field("Opening frame recipe", frame), button("Use as first frame", () => {
      const slot = editors.frames[frame.value];
      overgo.openDraft(slot.capability.recipe, { ...(slot.preset ? { preset: slot.preset } : {}), start_image: still });
    }))),
    el("a", { href: contentURL(still), download: current ? film + ".png" : film, text: "Export still" }));
  const restore = button("Restore image", () => edit(["production", "still"], version.value, still));
  const preview = el("div");
  version.onchange = () => {
    restore.disabled = version.value === still;
    actions.hidden = !restore.disabled;
    preview.replaceChildren();
    if (actions.hidden) preview.append(el("img", { class: "workbench-output", src: contentURL(version.value), alt: "Version to restore" }));
  };
  version.onchange();
  return card("Canvas · Project image", versions.size > 1 && row(field("Image version", version), restore), preview, actions);
}

export const stillMethods = [["enhance", "Upscale · Lanczos"], ["rtx", "Clean up or upscale · NVIDIA RTX"],
    ["imagesr", "Enhance or upscale · Kandinsky ImageSR"]];

export function stillControls(overgo, { menu, grid, note }, picture, kind, changed) {
  const { el, field, controlInput } = overgo;
  const scale = menu("Image scale", [2, 3, 4, 1].map(n => [String(n), String(n)]));
  const quality = menu("Image upscale quality", overgo.rtxQualities);
  const strength = label => menu(label, [1, 2, 3, 4].map(n => [String(n), String(n)]), "Off");
  const noise = strength("Image noise reduction"), blur = strength("Image deblur");
  const sharp = controlInput({ label: "Sharpen image", attrs: { type: "checkbox" } });
  const qualityField = field("Upscale quality", quality);
  const effects = el("div", {}, grid(field("Noise reduction", noise), field("Deblur", blur), qualityField, field("Sharpen after effects", sharp)),
    note("RTX processes opaque images only. Choose Original to clean up without changing size. For transparency, use Lanczos."));
  const preserve = note("Enlarge the whole image without redrawing it. Transparency is preserved. Compare at actual pixels before applying.");
  const creativity = menu("ImageSR creativity", Array.from({ length: 9 }, (_, i) =>
    [String(i), i === 4 ? "4 · Default" : String(i)]));
  creativity.value = "4";
  const detail = el("div", {}, field("Creativity", creativity),
    note("ImageSR 2.0 can invent texture and change faces or lettering. Inspect actual pixels before applying. Requires the local Q8_0 model and an opaque image."));
  const enhancement = el("div", {}, field("Image scale", scale), preserve, effects, detail);
  enhancement.onchange = changed;
  function restore(e) {
    kind.value = e.method === "lanczos" ? "enhance" : e.method;
    creativity.value = String(e.creativity ?? 4);
    scale.value = String(e.scale);
    quality.value = e.upscale_level || "clean-high";
    noise.value = String(e.denoise || "");
    blur.value = String(e.deblur || "");
    sharp.checked = !!e.sharpen;
  }
  function read() {
    if (kind.value === "enhance") return { method: "lanczos", scale: Number(scale.value) };
    if (kind.value === "imagesr") return { method: "imagesr", scale: Number(scale.value), creativity: Number(creativity.value) };
    if (kind.value === "rtx") {
      const factor = Number(scale.value);
      if (factor === 1 && !noise.value && !blur.value) {
        throw new Error("Choose noise reduction or deblur to keep the original size.");
      }
      return { method: "rtx", scale: factor, upscale_level: factor > 1 ? quality.value : undefined,
        denoise: Number(noise.value) || undefined, deblur: Number(blur.value) || undefined, sharpen: sharp.checked || undefined };
    }
  }
  function show(image = picture) {
    const rtx = kind.value === "rtx", sr = kind.value === "imagesr", enhancing = kind.value === "enhance" || rtx || sr;
    enhancement.hidden = !enhancing;
    effects.hidden = !rtx;
    detail.hidden = !sr;
    preserve.hidden = rtx || sr;
    for (const option of scale.options) {
      const n = Number(option.value);
      option.textContent = (n === 1 ? "Original" : n + "×") + (image ?
        " · " + n * image.naturalWidth + " × " + n * image.naturalHeight : " · each image");
      option.disabled = option.hidden = option.value === "1" && !rtx && !sr || option.value === "3" && sr;
    }
    if (scale.selectedOptions[0]?.disabled) scale.value = "2";
    qualityField.hidden = scale.value === "1";
    return enhancing;
  }
  return { host: enhancement, show, restore, read };
}

// The same scale, quality, creativity and alpha choices as the project
// canvas. Start a single request at a time, even for a page of images.
export function finishPictures(overgo, panel, sources) {
  const { el, controlInput, field, contentURL, fmt } = overgo;
  const menu = (label, options, empty) => controlInput({ label, type: "pick", options: empty ? [["", empty], ...options] : options });
  const grid = (...nodes) => el("div", { class: "control-grid" }, ...nodes);
  const note = text => el("p", { class: "note", text });
  const button = (text, onclick) => overgo.action("secondary", { type: "button", text, onclick });
  const ids = [...new Set(sources)];
  const probe = el("div", { hidden: true });
  const kind = menu("Finish method", stillMethods);
  const view = el("div"), status = note("");
  status.setAttribute("role", "status");
  const all = ids.length > 1 && controlInput({ type: "check", label: "Finish all images", attrs: { type: "checkbox" } });
  const choose = ids.length > 1 && menu("Image to finish", ids.map((id, i) => [id, (i+1) + " · " + fmt.shortID(id)]));
  const run = button("Finish image"), cancel = button("Cancel finish");
  cancel.hidden = true;
  const controls = stillControls(overgo, { menu, grid, note }, null, kind);
  const form = el("div", {}, grid(field("Method", kind), choose && field("Image", choose), all && field("All " + ids.length + " images", all)), controls.host);
  const reset = () => {
    controls.show(all?.checked ? null : probe.firstChild);
    view.replaceChildren();
    status.textContent = "";
    if (choose) choose.disabled = all.checked;
    run.textContent = all?.checked ? "Finish " + ids.length + " images" : "Finish image";
  };
  form.onchange = reset;
  const start = overgo.runner(run, cancel, {
    onCancel: () => { status.textContent = "Cancelled. Completed images are still available."; },
    onError: err => { status.textContent = overgo.friendlyError(err); }
  });
  run.disabled = true;
  function measure() {
    run.disabled = true;
    const picture = el("img", { src: contentURL(choose ? choose.value : ids[0]), alt: "" });
    picture.onload = () => {
      if (probe.firstChild !== picture) return;
      reset();
      run.disabled = false;
    };
    picture.onerror = () => { if (probe.firstChild === picture) status.textContent = "Unable to read this image."; };
    probe.replaceChildren(picture);
  }
  if (choose) choose.onchange = measure;
  reset();
  measure();
  run.onclick = () => start(async signal => {
    const enhance = controls.read();
    const batch = all?.checked ? ids : [choose ? choose.value : ids[0]];
    view.replaceChildren();
    form.inert = true;
    try {
      for (const [i, source] of batch.entries()) {
        signal.throwIfAborted();
        if (!panel.isConnected) return;
        status.textContent = "Finishing " + (i+1) + " of " + batch.length + "…";
        const result = await overgo.api.post("/bookstudio/finish-still", { source, enhance }, { signal });
        signal.throwIfAborted();
        const link = overgo.studioLink({ id: result, media_type: "image/png" });
        view.append(el("div", {}, note(fmt.shortID(source) + " → " + fmt.shortID(result)),
          compareStills(overgo, { grid, button }, source, result, "Finished image"),
          el("div", { class: "row" }, el("a", { href: contentURL(result), download: "finished-" + (i+1) + ".png", text: "Export PNG" }),
            link, overgo.artifactLink(result, "Show in Gallery", true))));
      }
      status.textContent = "Finished " + batch.length + ". Originals kept.";
    } finally { form.inert = false; }
  });
  panel.append(probe, form, el("div", { class: "row" }, run, cancel), status, view);
}

export function regionSummary({ changed, box: { Min, Max } }) {
  return changed ? changed.toLocaleString() + (changed === 1 ? " pixel changed" : " pixels changed") +
    " · " + (Max.X - Min.X) + " × " + (Max.Y - Min.Y) + " px at (" + Min.X + ", " + Min.Y + ")" :
    "No pixels changed inside the selection.";
}

// One upload, revision and mask for the whole sequence. Each tile keeps
// the exact request it can accept, independent of the current controls.
export async function previewCandidates(overgo, { tiles, status, signal }, ask, count, choose) {
  const { api, el, action, contentURL } = overgo;
  for (let i = 0; i < count && tiles.isConnected && !signal.aborted; i++) {
    const seed = ask.object.seed + i;
    const item = { ...ask, object: { ...ask.object, seed } };
    status.textContent = "Editing candidate " + (i + 1) + " of " + count + " · Seed " + seed;
    const start = performance.now();
    const result = await api.post("/bookstudio/alternate", { ...item, changes: true }, { signal });
    if (!tiles.isConnected || signal.aborted) return;
    const seconds = (performance.now() - start) / 1000;
    const label = "Seed " + seed;
    const tile = action("plain", { disabled: true, "aria-label": "Compare " + label, onclick: () => choose(item, result) },
      el("img", { class: "workbench-output", src: contentURL(result.picture), alt: label }),
      el("strong", { text: label + " · " + seconds.toFixed(2) + " s" }),
      el("span", { class: "note", text: regionSummary(result.changes) }));
    tiles.append(tile);
    tiles.hidden = false;
  }
  if (!signal.aborted) status.textContent = "Choose a candidate to compare with the original.";
}
