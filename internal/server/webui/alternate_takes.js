import { performanceEdit } from "./performance_edit.js";
import { compareStills } from "./still_finish.js";

// A person or wardrobe take may itself be an aligned upload. Describe
// the operation recorded with the result, independent of the open form.
function editMethod(request) {
  if (request?.enhance) {
    const e = request.enhance;
    if (e.method === "imagesr") return "Kandinsky ImageSR · " + e.scale + "× · Creativity " + (e.creativity ?? 4);
    if (e.method === "rtx") return ["NVIDIA RTX", e.denoise && "Noise " + e.denoise, e.deblur && "Deblur " + e.deblur,
      e.scale > 1 && e.scale + "× " + e.upscale_level, e.sharpen && "Sharpen"].filter(Boolean).join(" · ");
    return "Lanczos · " + e.scale + "×";
  }
  if (request?.character) return "Frontal portrait overlay";
  if (request?.wardrobe) return "Garment warp";
  if (request?.candidate) return "Aligned take composite";
  const edit = request?.object;
  if (!edit) return "Saved alternate";
  if (edit.color_only) return "Recoloring · Hue transfer";
  if (edit.finish) return "Generated image";
  if (edit.extend) return "Generated extension";
  return edit.remove ? "Generative removal" : "Generative replacement";
}

// Aligned takes and local edits share one masked comparison. Only
// accepting the result changes the film.
export function alternateTakes(overgo, { card, grid, pick, button, edit, editors },
  { selection, canvas, picture, options, shots, production, film, revision, portraits, paintMask, save, pin }) {
  const { el, field, controlInput, api } = overgo;
  const { source, still, label, from, to } = selection;
  const { duration } = picture;
  const row = (...items) => el("div", { class: "row my-s2" }, ...items);
  const note = text => el("p", { class: "note", text });
  const menu = (label, items, empty) => controlInput({ label, ...pick(items, empty) });
  const { alternates = [] } = production;
  const kinds = canvas ? [] :
    [["person", "Person"], ["object", "Object"], ["wardrobe", "Wardrobe"]];
  if (canvas && (selection.keys || editors.still.length)) kinds.push(["object", selection.keys ? "Selection or edges" : "Extend canvas"]);
  if (canvas) kinds.push(["enhance", "Upscale · Lanczos"], ["rtx", "Clean up or upscale · NVIDIA RTX"],
    ["imagesr", "Enhance or upscale · Kandinsky ImageSR"]);
  if (!still) kinds.push(["background", "Background"]);
  const background = note("Protect the subject marked in teal and change the background outside it. Foreground strokes and hidden frames stay unchanged.");
  const canEnlarge = r => r.pixels > picture.naturalWidth * picture.naturalHeight;
  if (canvas && editors.still.length) {
    kinds.push(["restyle", "Restyle whole image"]);
    if (editors.still.some(canEnlarge)) kinds.push(["upscale", "Upscale · Generative redraw"]);
  }
  if (canvas && selection.keys) kinds.push(["person", "Person"], ["wardrobe", "Wardrobe"]);
  const kind = menu("Alternate kind", kinds);
  const scale = canvas && menu("Image scale", [2, 3, 4, 1].map(n =>
    [String(n), (n === 1 ? "Original" : n + "×") + " · " + n * picture.naturalWidth + " × " + n * picture.naturalHeight]));
  const quality = canvas && menu("Image upscale quality", ["clean-high", "clean-ultra", "clean-medium", "clean-low",
    "high", "ultra", "medium", "low", "bicubic"].map(q => [q, q === "bicubic" ? "Bicubic" :
      q.startsWith("clean-") ? "Clean · " + q.slice(6) : "Compressed · " + q]));
  const strength = label => canvas && menu(label, [1, 2, 3, 4].map(n => [String(n), String(n)]), "Off");
  const noise = strength("Image noise reduction"), blur = strength("Image deblur");
  const sharp = canvas && controlInput({ label: "Sharpen image", attrs: { type: "checkbox" } });
  const qualityField = canvas && field("Upscale quality", quality);
  const effects = canvas && el("div", {}, grid(field("Noise reduction", noise), field("Deblur", blur), qualityField, field("Sharpen after effects", sharp)),
    note("RTX processes opaque images only. Choose Original to clean up without changing size. For transparency, use Lanczos."));
  const preserve = note("Enlarge the whole image without redrawing it. Transparency is preserved. Compare at actual pixels before applying.");
  const creativity = canvas && menu("ImageSR creativity", Array.from({ length: 9 }, (_, i) =>
    [String(i), i === 4 ? "4 · Default" : String(i)]));
  if (canvas) creativity.value = "4";
  const detail = canvas && el("div", {}, field("Creativity", creativity),
    note("ImageSR 2.0 can invent texture and change faces or lettering. Inspect actual pixels before applying. Requires the local Q8_0 model and an opaque image."));
  const enhancement = canvas && el("div", {}, field("Image scale", scale), preserve, effects, detail);
  if (enhancement) enhancement.onchange = showMethod;
  const finish = () => kind.value === "restyle" || kind.value === "upscale" ? kind.value : undefined;
  const name = controlInput({ label: "Alternate name", type: "string", placeholder: "Name this edit" });
  const recipes = still ? editors.still : [...editors.clip, ...editors.still.map(r => ({
    ...r, color: true, choice: [r.choice[0], "Transfer hue · " + r.choice[1]]
  }))];
  const editor = menu("Object editor", recipes.map(r => r.choice), selection.keys && "Aligned take (no model)");
  const region = canvas && menu("Canvas edit", [...(selection.keys ? [["replace", "Replace selection"], ["remove", "Remove selection"]] : []),
    ["extend", "Extend canvas"]]);
  const edges = canvas && ["left", "top", "right", "bottom"].map(side => {
    const input = controlInput({ label: "Extend " + side, attrs: { type: "number", min: 0, step: 1, value: 0 } });
    input.oninput = input.onchange = clear;
    return { side, input };
  });
  const margins = canvas && grid(...edges.map(({ side, input }) => field("Extend " + side + " (px)", input)));
  if (canvas) {
    editor.value = (recipes.find(r => selection.reference && r.replacement) || recipes[0])?.choice[0] || "";
    region.onchange = showMethod;
  }
  const method = recipes.length ? field("Object editor", editor) : note("No compatible local editor for this source.");
  const instruction = controlInput({ label: "Edit instruction", type: "prose", rows: 2, placeholder: "Describe how the edited selection should look." });
  const seed = controlInput({ label: "Edit seed", attrs: { type: "number", class: "text", min: 0, step: 1, value: "0" } });
  const boxed = !still && selection.keys.every(k => k.occluded || k.strokes[0].tool === "box");
  const guidance = note("");
  function inputs(picture, savedLabel, fileLabel, empty) {
    const choices = [...options.values()].filter(s => s.source !== source && !!s.still === !!picture);
    const saved = menu(savedLabel, choices.map(s => [s.source, s.label]), empty);
    const file = controlInput({ label: fileLabel, attrs: { type: "file", accept: picture ? "image/png,image/jpeg" : "video/mp4" } });
    saved.onchange = () => { file.value = ""; clear(); };
    file.onchange = () => { saved.value = ""; clear(); };
    return { saved, file, fields: grid(field(savedLabel, saved), field(fileLabel, file)) };
  }
  const take = inputs(still, "Edited take", "Edited file", "Upload an edited file");
  const replacement = inputs(true, "Replacement picture", "Replacement file", "No saved picture");
  const remove = button("Clear replacement", () => {
    replacement.saved.value = replacement.file.value = "";
    remove.hidden = true;
    clear();
  });
  if (selection.reference) {
    if (!options.has(selection.reference)) replacement.saved.append(el("option", { value: selection.reference, text: "Mask reference" }));
    replacement.saved.value = selection.reference;
  }
  remove.hidden = !selection.reference;
  replacement.fields.append(remove);
  replacement.fields.onchange = () => { remove.hidden = !replacement.saved.value && !replacement.file.files.length; };
  const manual = el("div", {}, note("Aligned take composite · Import an already edited " + (still ? "picture with the same dimensions." :
    "MP4 with the same dimensions, frame count and constant whole-number frame rate. Original audio stays in place.")), take.fields);
  const erase = controlInput({ label: "Guide removal", attrs: { type: "checkbox" } });
  const removal = field("Guide removal", erase);
  const area = canvas && field("Canvas edit", region);
  const composite = still && note("Generated composite · Studio uses pixels from a full image drawn by the editor. This operation doesn’t use native inpainting.");
  const local = el("div", {}, area, margins, grid(field("Instruction", instruction), field("Edit seed", seed)),
    removal, composite,
    guidance, replacement.fields);
  const performance = still ? null : performanceEdit(overgo, { grid, button, menu, note, inputs, clear, showMethod, edit },
    { selection, picture, boxed, portraits, paintMask, production });
  const target = menu("Use alternate in", [...shots.map(shot => [shot, "Shot " + shot]), ["", "Library only"]]);
  const all = controlInput({ label: "Apply to all matching shots", attrs: { type: "checkbox" } });
  const placement = note("");
  const destinations = el("div", {}, grid(field("Use in", target), shots.length > 1 && field("Apply to all matching shots", all)), placement);
  const targets = () => all.checked ? shots : [target.value];
  const saved = alternates.filter(a => a.source === source && (a.kind !== "still" || canvas));
  function describe() {
    const replacing = saved.filter(a => a.shot && targets().includes(a.shot)).map(a => a.name);
    placement.textContent = (target.value ? "Affected shots · " + targets().join(", ") : "Library only · No shots change.") +
      (replacing.length ? " · Keeps in library · " + [...new Set(replacing)].join(", ") : "");
  }
  target.onchange = () => { all.checked = false; all.disabled = !target.value; describe(); };
  all.onchange = describe;
  describe();

  const comparison = el("div"), status = el("p", { role: "status", class: "note", "aria-label": "Alternate status" });
  const cancel = button("Cancel preview", clear);
  let request;
  function pending(controller) {
    request = controller;
    preview.disabled = !!request;
    cancel.hidden = !request;
  }
  function clear() {
    request?.abort();
    pending(null);
    for (const v of comparison.querySelectorAll("video")) v.pause();
    comparison.replaceChildren();
    status.textContent = "";
    const input = !local.hidden && !replacement.fields.hidden ? replacement :
      performance?.host.contains(performance.garment.fields) ? performance.garment : null;
    pin(input ? input.file.files[0] || input.saved.value : selection.reference);
  }
  function compare(picture, title, previous, request) {
    const applied = request || previous?.inputs?.request;
    const objectEdit = applied?.object;
    const resized = objectEdit?.extend ? "Extended image" : applied?.enhance || objectEdit?.finish === "upscale" ? "Upscaled image" : "";
    clear();
    const portrait = applied?.character && (previous?.inputs?.portrait || portraits[applied.character.presenter]?.file);
    pin(portrait || applied?.wardrobe?.garment || objectEdit?.replacement);
    const change = button(previous ? (previous.shot ? "Restore original in " + previous.shot : "Remove from library") : "Accept alternate", async () => {
      const affected = targets();
      // One comparison may have been applied to several shots. Keep a
      // single library copy when those placements are superseded.
      const archived = new Set();
      const next = previous ? alternates.filter(a => a !== previous) : alternates.flatMap(a => {
        if (a.source !== source || !a.shot || !affected.includes(a.shot)) return a;
        const copy = { ...a, shot: undefined };
        const key = JSON.stringify(copy);
        if (archived.has(key)) return [];
        archived.add(key);
        return copy;
      });
      if (!previous) for (const shot of affected) {
        next.push({ source, picture, kind: kind.value, name: name.value.trim() || title, shot: shot || undefined, inputs: { request } });
      }
      change.disabled = true;
      for (const v of comparison.querySelectorAll("video")) v.pause();
      if (await edit(["production", "alternates"], next.length ? next : null, alternates.length ? alternates : null)) clear();
      else change.disabled = false;
    }, previous || canvas ? "secondary" : "primary");
    const use = canvas && !previous && picture !== source && button("Use as project image", async () => {
      use.disabled = true;
      const version = { source, picture, kind: "still", name: name.value.trim() || title, inputs: { request } };
      if (await edit(["production"], { ...production, still: picture, alternates: [...alternates, version] }, production)) clear();
      else use.disabled = false;
    }, "primary");
    comparison.append(note(picture === source ? "The result is identical to the original." : "A · Original " + label + "   /   B · " + title),
      el("strong", { "aria-label": "Edit method", text: (applied?.background ? "Background · " : "") + editMethod(applied) }),
      still ? compareStills(overgo, { grid, button }, source, picture, resized) :
        overgo.compareResults(source, picture, "video", previous?.inputs?.mask.from ?? from),
      row(use, picture !== source && !resized && !objectEdit?.finish && previous?.kind !== "still" && change,
        button(previous ? "Close comparison" : "Discard alternate", clear)));
    if (!previous?.inputs) return;
    const { mask, request: { object, candidate } } = previous.inputs;
    comparison.append(overgo.fold("Saved edit inputs", false,
      el("div", { class: "preview-text", text: JSON.stringify(previous.inputs, null, 2) })));
    if (canvas && applied.enhance) {
      comparison.append(button("Use saved edit inputs", () => {
        const e = applied.enhance;
        kind.value = e.method === "lanczos" ? "enhance" : e.method;
        creativity.value = String(e.creativity ?? 4);
        scale.value = String(e.scale);
        quality.value = e.upscale_level || "clean-high";
        noise.value = String(e.denoise || "");
        blur.value = String(e.deblur || "");
        sharp.checked = !!e.sharpen;
        showMethod();
      }));
    } else if (mask && JSON.stringify(mask) !== JSON.stringify(selection)) {
      comparison.append(button("Restore saved mask", () => save(mask)));
    } else if (candidate || object) {
      comparison.append(button("Use saved edit inputs", () => {
        if (object && !recipes.some(r => r.choice[0] === object.recipe)) {
          status.textContent = "The saved editor is unavailable.";
          return;
        }
        kind.value = object?.finish || (previous.kind === "still" ? "object" : previous.kind);
        editor.value = object?.recipe || "";
        instruction.value = object?.instruction || "";
        seed.value = object?.seed || 0;
        erase.checked = !!object?.remove;
        if (canvas) {
          region.value = object?.extend ? "extend" : object?.remove ? "remove" : "replace";
          for (const { side, input } of edges) input.value = object?.extend?.[side] || 0;
        }
        const input = candidate ? take : replacement, asset = candidate || object.replacement;
        input.file.value = "";
        if (asset && ![...input.saved.options].some(o => o.value === asset)) {
          input.saved.append(el("option", { value: asset, text: "Saved input · " + previous.name }));
        }
        input.saved.value = asset || "";
        remove.hidden = !replacement.saved.value;
        if (candidate) performance?.show("object");
        showMethod();
      }));
    }
  }
  const preview = button("Preview alternate", async () => {
    clear();
    const recipe = editor.value, text = instruction.value.trim();
    if (recipe && !text) { status.textContent = "Enter an edit instruction first."; instruction.focus(); return; }
    if (recipe && (!Number.isSafeInteger(seed.valueAsNumber) || seed.valueAsNumber < 0)) {
      status.textContent = "Enter a nonnegative whole number for the seed."; seed.focus(); return;
    }
    const ask = { film, revision, source, background: kind.value === "background" || undefined };
    if (kind.value === "enhance") ask.enhance = { method: "lanczos", scale: Number(scale.value) };
    if (kind.value === "imagesr") ask.enhance = { method: "imagesr", scale: Number(scale.value), creativity: Number(creativity.value) };
    if (kind.value === "rtx") {
      const factor = Number(scale.value);
      if (factor === 1 && !noise.value && !blur.value) {
        status.textContent = "Choose noise reduction or deblur to keep the original size.";
        return;
      }
      ask.enhance = { method: "rtx", scale: factor, upscale_level: factor > 1 ? quality.value : undefined,
        denoise: Number(noise.value) || undefined, deblur: Number(blur.value) || undefined, sharpen: sharp.checked || undefined };
    }
    let extend;
    if (canvas && recipe && !finish() && region.value === "extend") {
      extend = Object.fromEntries(edges.map(({ side, input }) => [side, input.valueAsNumber]));
      if (edges.some(({ input }) => !input.value || !input.validity.valid) || !Object.values(extend).some(Boolean)) {
        status.textContent = "Add whole pixels to one or more edges."; return;
      }
    }
    const error = performance?.prepare(ask);
    if (error) { status.textContent = error; return; }
    const input = ask.character || ask.enhance ? null : ask.wardrobe ? performance.garment : recipe ? replacement : take;
    const picked = input && !input.fields.hidden && input.file.files[0];
    let asset = input && !input.fields.hidden && input.saved.value;
    if (input && !recipe && !picked && !asset) {
      status.textContent = ask.wardrobe ? "Choose a garment picture or upload one first." : "Choose a saved edit or upload one first.";
      return;
    }
    pending(new AbortController());
    const { signal } = request;
    status.textContent = ask.enhance ? "Enhancing image…" : recipe ? "Editing the selection locally…" : "Applying the saved mask…";
    try {
      if (picked) asset = (await api.upload("/artifacts/intake", picked, { signal })).id;
      if (!preview.isConnected || signal.aborted) return;
      if (recipe) ask.object = { recipe, seed: seed.valueAsNumber, color_only: recipes.find(r => r.choice[0] === recipe)?.color,
        remove: (canvas ? !finish() && region.value === "remove" : !removal.hidden && erase.checked) || undefined, extend, finish: finish(),
        instruction: text, replacement: asset || undefined };
      else if (ask.wardrobe) ask.wardrobe.garment = asset;
      else if (input) ask.candidate = asset;
      const title = ask.enhance ? editMethod(ask) : recipe ? text : ask.character?.presenter || picked?.name || input.saved.selectedOptions[0].text;
      const result = await api.post("/bookstudio/alternate", ask, { signal });
      if (preview.isConnected && !signal.aborted) compare(result, title, null, ask);
    } catch (err) {
      if (!signal.aborted) status.textContent = overgo.friendlyError(err);
    } finally {
      if (!signal.aborted) pending(null);
    }
  });
  seed.oninput = seed.onchange = instruction.oninput = instruction.onchange = clear;
  function showMethod() {
    configure();
    clear();
  }
  function configure() {
    background.hidden = kind.value !== "background";
    method.hidden = background.hidden && kind.value !== "object" && !finish();
    if (method.hidden) editor.value = "";
    if (canvas) {
      for (const option of editor.options) {
        const recipe = recipes.find(r => r.choice[0] === option.value);
        option.disabled = !!finish() && (!recipe || kind.value === "upscale" && !canEnlarge(recipe));
      }
      if (!method.hidden && !editor.selectedOptions[0]?.matches(":enabled")) {
        editor.value = [...editor.options].find(o => !o.disabled)?.value || "";
      }
    }
    const selected = recipes.find(r => r.choice[0] === editor.value);
    const native = performance?.show(kind.value);
    const rtx = kind.value === "rtx", sr = kind.value === "imagesr", enhancing = kind.value === "enhance" || rtx || sr;
    if (enhancement) {
      enhancement.hidden = !enhancing;
      effects.hidden = !rtx;
      detail.hidden = !sr;
      preserve.hidden = rtx || sr;
      for (const option of scale.options) {
        option.disabled = option.hidden = option.value === "1" && !rtx && !sr || option.value === "3" && sr;
      }
      if (scale.selectedOptions[0]?.disabled) scale.value = "2";
      qualityField.hidden = scale.value === "1";
    }
    manual.hidden = enhancing || !!selected || !!native;
    local.hidden = !selected;
    destinations.hidden = enhancing;
    if (canvas && selected) {
      removal.hidden = true;
      area.hidden = composite.hidden = !!finish();
      if (finish()) {
        margins.hidden = destinations.hidden = replacement.fields.hidden = true;
        guidance.textContent = kind.value === "upscale" ? "Redraw on the editor’s larger canvas. Fine details may change." :
          "Redraw the full image at its original size. The saved mask stays with the original.";
        return;
      }
      margins.hidden = region.value !== "extend";
      destinations.hidden = !margins.hidden;
      replacement.fields.hidden = region.value !== "replace" || !selected.replacement;
      guidance.textContent = region.value === "extend" ? "Describe what continues beyond the edges. The entire original stays protected." :
        region.value === "remove" ? "The editor sees the selection filled with the surrounding color. Describe the cleared surface." :
        selected.replacement ? "Optionally add a replacement reference." : selection.reference ?
          "This editor can only use the source. Choose a two-reference editor to include the saved picture." : "This editor takes only the source picture.";
      return;
    }
    if (!selected) return;
    removal.hidden = still || !!selected.color;
    replacement.fields.hidden = removal.hidden ? !selected.replacement : !boxed && background.hidden || erase.checked;
    guidance.textContent = selected.color ? "Recoloring · Transfer the hue change from the first visible frame, keeping the original shading and motion." :
      still ? (selected.replacement ? "Optionally add a second picture as a reference." : "This editor takes only the source picture.") :
      (erase.checked ? "Generative removal" : "Generative replacement") + " · Up to " + selected.frames + " source frames, including hidden frames. Original audio stays in place. " +
      (erase.checked ? "The editor sees the selection cleared to the surrounding color. Describe the cleared surface, such as a blank white panel. Leave nearby details out of the instruction." :
        !background.hidden ? "An optional picture fills the background behind the subject." :
        boxed ? "An optional picture follows the tracked boxes. The editor sees it in place. Describe how it should look and move." : "For a replacement picture, start each visible keyframe with a box.");
  }
  kind.onchange = editor.onchange = erase.onchange = showMethod;
  showMethod();
  const range = still ? "Still" : (from * duration).toFixed(3) + "–" + (to * duration).toFixed(3) + " s";
  const host = card(canvas ? "Canvas · Edit image" : "Timeline · Alternate takes",
    note(label + " · " + range + " · Preview before applying."),
    grid(field("Edit", kind), field("Name", name), method, performance?.methods), enhancement, background, manual, local, performance?.host,
    destinations, row(preview, cancel), status, comparison,
    saved.length > 0 && row(...saved.map(a => button("Compare " + a.name + " · " + (a.kind === "still" ? "Version" : a.shot || "Library"), () => compare(a.picture, a.name, a)))));
  return { host, clear };
}
