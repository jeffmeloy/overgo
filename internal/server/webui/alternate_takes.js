import { frameControls } from "./studio_canvas.js";
import { performanceEdit } from "./performance_edit.js";
import { compareStills, regionSummary, previewCandidates, stillControls, stillMethods } from "./still_finish.js";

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
  if (request?.hold) return "Hold tracked region";
  if (request?.character) return "Frontal portrait overlay";
  if (request?.wardrobe) return "Garment warp";
  if (request?.candidate) return "Aligned take composite";
  const edit = request?.object;
  if (!edit) return "Saved alternate";
  if (edit.preset) return "Repaint · Strength " + edit.strength;
  if (edit.color_only) return "Recoloring · Hue transfer";
  if (edit.finish === "refine") return "Generative refinement · Second pass";
  if (edit.finish) return "Generated image";
  if (edit.extend) return Object.values(edit.extend).some(v => v > 0) ? "Generated extension" : "Crop";
  return edit.remove ? "Generative removal" : "Generative replacement";
}

// Aligned takes and local edits share one masked comparison. Only
// accepting the result changes the film.
export function alternateTakes(overgo, { card, grid, pick, button, edit, editors },
  { selection, canvas, picture, options, shots, production, film, revision, portraits, paintMask, save, pin, useLayer, point }) {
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
  if (canvas) kinds.push(...stillMethods, ["crop", "Crop image"]);
  if (!still) kinds.push(["background", "Background"]);
  const background = note("Protect the subject marked in teal and change the background outside it. Foreground strokes and hidden frames stay unchanged.");
  const canEnlarge = r => r.pixels > picture.naturalWidth * picture.naturalHeight;
  const canRefine = r => r.pixels === picture.naturalWidth * picture.naturalHeight &&
    picture.naturalWidth % r.step === 0 && picture.naturalHeight % r.step === 0;
  if (canvas && editors.still.length) {
    kinds.push(["restyle", "Restyle whole image"]);
    if (editors.still.some(canEnlarge)) kinds.push(["upscale", "Upscale · Generative redraw"]);
    if (editors.still.some(canRefine) && alternates.some(a => a.kind === "still" && a.picture === source && a.inputs?.request?.enhance)) {
      kinds.push(["refine", "Refine enhanced image"]);
    }
  }
  if (canvas && selection.keys) kinds.push(["person", "Person"], ["wardrobe", "Wardrobe"]);
  const kind = menu("Alternate kind", kinds);
  const enhancement = canvas && stillControls(overgo, { menu, grid, note }, picture, kind, showMethod);
  const finish = () => ["restyle", "upscale", "refine"].includes(kind.value) ? kind.value : undefined;
  const name = controlInput({ label: "Alternate name", type: "string", placeholder: "Name this edit" });
  const recipes = still ? (canvas && selection.keys ? editors.still.concat(editors.repaint) : editors.still) : [...editors.clip, ...editors.still.map(r => ({
    ...r, color: true, choice: [r.choice[0], "Transfer hue · " + r.choice[1]]
  }))];
  const editor = menu("Object editor", recipes.map(r => r.choice), selection.keys && "Aligned take (no model)");
  const currentEditor = () => recipes.find(r => r.choice[0] === editor.value);
  const strength = canvas && controlInput({ label: "Repaint strength", attrs: { type: "number", min: 0, max: 1, step: "any" } });
  const repaint = canvas && field("Repaint strength", strength, "Above 0 through 1. Lower values keep more of the source. Sharpening is off.");
  const region = canvas && menu("Canvas edit", [...(selection.keys ? [["replace", "Replace selection"], ["remove", "Remove selection"]] : []),
    ["extend", "Crop or extend canvas"]]);
  const detail = canvas && controlInput({ label: "Detail", attrs: { type: "number", min: 1, step: 1, value: 1 } });
  const count = canvas && controlInput({ label: "Candidates", attrs: { type: "number", min: 1, step: 1, value: 1 } });
  const zoom = canvas && grid(field("Detail (×)", detail, "1 uses the full image. Higher values focus the editor on a smaller area around the saved mask."),
    field("Candidates", count, "Preview consecutive seeds, one at a time."));
  const frame = canvas && frameControls(overgo, { button, grid }, picture, point, clear);
  const margins = frame?.host;
  if (canvas) {
    editor.value = (recipes.find(r => selection.reference && r.replacement) || recipes[0])?.choice[0] || "";
    region.onchange = showMethod;
    strength.oninput = strength.onchange = clear;
    count.oninput = count.onchange = detail.oninput = detail.onchange = clear;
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
  const local = el("div", {}, area, zoom, repaint, grid(field("Instruction", instruction), field("Edit seed", seed)),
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
  const tiles = grid();
  tiles.hidden = true;
  const cancel = button("Cancel preview", () => {
    if (tiles.hidden) return clear();
    request?.abort();
    pending(null);
    status.textContent = "Stopped. Completed candidates are still available.";
  });
  let request;
  function pending(controller) {
    request = controller;
    preview.disabled = !!request;
    cancel.hidden = !request;
    if (!request) for (const tile of tiles.querySelectorAll("button")) tile.disabled = false;
  }
  function clear() {
    tiles.hidden = true;
    tiles.replaceChildren();
    resetComparison();
  }
  function resetComparison() {
    request?.abort();
    pending(null);
    for (const v of comparison.querySelectorAll("video")) v.pause();
    comparison.replaceChildren();
    status.textContent = "";
    const input = !local.hidden && !replacement.fields.hidden ? replacement :
      performance?.host.contains(performance.garment.fields) ? performance.garment : null;
    pin(input ? input.file.files[0] || input.saved.value : selection.reference);
  }
  function compare(picture, title, previous, request, changes = previous?.inputs?.changes, fromTile = false) {
    const applied = request || previous?.inputs?.request;
    const objectEdit = applied?.object;
    const resized = objectEdit?.extend ? (objectEdit.recipe ? "Extended image" : "Cropped image") : applied?.enhance || objectEdit?.finish === "upscale" ? "Upscaled image" : "";
    if (fromTile) resetComparison(); else clear();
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
        button(previous || fromTile ? "Close comparison" : "Discard alternate", fromTile ? resetComparison : clear)));
    if (changes) {
      comparison.prepend(el("p", { class: "note", "aria-label": "Selection changes", text: regionSummary(changes) }));
    }
    if (canvas && objectEdit?.finish === "restyle") {
      const threshold = controlInput({ label: "Difference threshold", attrs: { type: "number", min: 0, max: 510, step: "any" } });
      const mask = el("img", { class: "workbench-output", alt: "Changed pixels", hidden: true });
      const useMask = button("Use changes as mask", () => useLayer(raster));
      let raster;
      const resetMask = () => { raster = undefined; mask.hidden = useMask.hidden = true; };
      threshold.oninput = threshold.onchange = resetMask;
      resetMask();
      const measure = button("Find changes", async () => {
        resetMask();
        if (!threshold.validity.valid) { status.textContent = "Choose a difference threshold between 0 and 510."; return; }
        measure.disabled = threshold.disabled = true;
        try {
          const result = await api.post("/bookstudio/difference-mask", { source, picture, editor: objectEdit,
            threshold: threshold.value ? threshold.valueAsNumber : undefined }, { signal: overgo.signal });
          if (!measure.isConnected) return;
          threshold.value = result.threshold;
          raster = result.raster;
          mask.src = overgo.contentURL(raster);
          mask.hidden = useMask.hidden = false;
          status.textContent = "White marks changes above the threshold. Adjust it or use this mask on the original.";
        } catch (err) {
          if (measure.isConnected) status.textContent = overgo.friendlyError(err);
        } finally { measure.disabled = threshold.disabled = false; }
      });
      comparison.append(field("Difference threshold", threshold, "Leave blank to measure resizing alone. Uniform channel shifts are ignored."),
        row(measure, useMask), mask);
    }
    if (!previous?.inputs) return;
    const { mask, request: { object, candidate } } = previous.inputs;
    comparison.append(overgo.fold("Saved edit inputs", false,
      el("div", { class: "preview-text", text: JSON.stringify(previous.inputs, null, 2) })));
    if (canvas && applied.enhance) {
      comparison.append(button("Use saved edit inputs", () => {
        const e = applied.enhance;
        enhancement.restore(e);
        showMethod();
      }));
    } else if (mask && JSON.stringify(mask) !== JSON.stringify(selection)) {
      comparison.append(button("Restore saved mask", () => save(mask)));
    } else if (candidate || object) {
      comparison.append(button("Use saved edit inputs", () => {
        const savedEditor = object?.preset ? object.recipe + "/" + object.preset : object?.recipe;
        if (object?.recipe && !recipes.some(r => r.choice[0] === savedEditor)) {
          status.textContent = "The saved editor is unavailable.";
          return;
        }
        kind.value = object?.extend && !object.recipe ? "crop" : object?.finish || (previous.kind === "still" ? "object" : previous.kind);
        editor.value = savedEditor || "";
        instruction.value = object?.instruction || "";
        seed.value = object?.seed || 0;
        erase.checked = !!object?.remove;
        if (canvas) {
          detail.value = object?.detail ?? 1;
          region.value = object?.extend ? "extend" : object?.remove ? "remove" : "replace";
          for (const { stored, input } of frame.edges) input.value = object?.extend?.[stored] || 0;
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
        if (object?.preset) strength.value = object.strength;
      }));
    }
  }
  const preview = button("Preview alternate", async () => {
    clear();
    const selected = currentEditor(), text = instruction.value.trim();
    let recipe = selected?.recipe || editor.value, extend;
    if (canvas && !margins.hidden) {
      extend = Object.fromEntries(frame.edges.map(({ stored, input }) => [stored, input.valueAsNumber]));
      if (frame.edges.some(({ input }) => !input.validity.valid || !Number.isSafeInteger(input.valueAsNumber)) || !Object.values(extend).some(Boolean)) {
        status.textContent = "Change one or more edges by whole pixels."; return;
      }
      if (!Object.values(extend).some(n => n > 0)) recipe = "";
      else if (!recipe) { status.textContent = "Choose an image editor to extend the canvas, or use only negative margins to crop."; return; }
    }
    if (selected?.preset && !(strength.valueAsNumber > 0 && strength.valueAsNumber <= 1)) {
      status.textContent = "Enter a repaint strength above 0 through 1."; strength.focus(); return;
    }
    if (recipe && !text) { status.textContent = "Enter an edit instruction first."; instruction.focus(); return; }
    if (recipe && (!Number.isSafeInteger(seed.valueAsNumber) || seed.valueAsNumber < 0)) {
      status.textContent = "Enter a nonnegative whole number for the seed."; seed.focus(); return;
    }
    const ask = { film, revision, source, background: kind.value === "background" || undefined };
    if (canvas) {
      try { ask.enhance = enhancement.read(); }
      catch (err) { status.textContent = err.message; return; }
    }
    const focused = canvas && recipe && !zoom.hidden;
    if (focused && (!detail.value || !detail.validity.valid || !Number.isSafeInteger(detail.valueAsNumber))) {
      status.textContent = "Choose a whole number of 1 or more for Detail."; detail.focus(); return;
    }
    const candidates = focused ? count.valueAsNumber : 1;
    if (focused && (!count.validity.valid || !Number.isSafeInteger(candidates) || !Number.isSafeInteger(seed.valueAsNumber + (candidates - 1)))) {
      status.textContent = "Choose a positive whole count and a starting seed that fits the sequence."; count.focus(); return;
    }
    const error = performance?.prepare(ask);
    if (error) { status.textContent = error; return; }
    const input = ask.character || ask.enhance || ask.hold || extend ? null : ask.wardrobe ? performance.garment : recipe ? replacement : take;
    const picked = input && !input.fields.hidden && input.file.files[0];
    let asset = input && !input.fields.hidden && input.saved.value;
    if (input && !recipe && !picked && !asset) {
      status.textContent = ask.wardrobe ? "Choose a garment picture or upload one first." : "Choose a saved edit or upload one first.";
      return;
    }
    pending(new AbortController());
    const { signal } = request;
    status.textContent = extend && !recipe ? "Cropping image…" : ask.enhance ? "Enhancing image…" : recipe ? "Editing the selection locally…" : "Applying the saved mask…";
    try {
      if (picked) asset = (await api.upload("/artifacts/intake", picked, { signal })).id;
      if (!preview.isConnected || signal.aborted) return;
      if (recipe) ask.object = { recipe, seed: seed.valueAsNumber, color_only: selected?.color,
        preset: selected?.preset, strength: selected?.preset ? strength.valueAsNumber : undefined,
        remove: (canvas ? !finish() && region.value === "remove" : !removal.hidden && erase.checked) || undefined, extend, finish: finish(),
        detail: focused && detail.valueAsNumber > 1 ? detail.valueAsNumber : undefined,
        instruction: text, replacement: asset || undefined };
      else if (extend) ask.object = { extend };
      else if (ask.wardrobe) ask.wardrobe.garment = asset;
      else if (input) ask.candidate = asset;
      const title = ask.enhance || ask.hold || extend && !recipe ? editMethod(ask) : recipe ? text : ask.character?.presenter || picked?.name || input.saved.selectedOptions[0].text;
      if (candidates > 1) {
        await previewCandidates(overgo, { tiles, status, signal }, ask, candidates, (item, result) =>
          compare(result.picture, title + " · Seed " + item.object.seed, null, item, result.changes, true));
        return;
      }
      const measure = still && !ask.enhance && !ask.object?.finish;
      const result = await api.post("/bookstudio/alternate", measure ? { ...ask, changes: true } : ask, { signal });
      if (preview.isConnected && !signal.aborted) {
        compare(measure ? result.picture : result, title, null, ask, result.changes);
        if (result.selection) comparison.append(note(result.selection));
      }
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
        option.disabled = !!finish() && (!recipe || !!recipe.preset || kind.value === "upscale" && !canEnlarge(recipe) ||
          kind.value === "refine" && !canRefine(recipe));
      }
      if (!method.hidden && !editor.selectedOptions[0]?.matches(":enabled")) {
        editor.value = [...editor.options].find(o => !o.disabled)?.value || "";
      }
    }
    const selected = currentEditor();
    const native = performance?.show(kind.value);
    const enhancing = canvas && enhancement.show();
    const cropping = kind.value === "crop";
    manual.hidden = cropping || enhancing || !!selected || !!native;
    local.hidden = !selected;
    destinations.hidden = cropping || enhancing;
    if (canvas) {
      margins.hidden = !cropping && !(selected && !selected.preset && !finish() && region.value === "extend");
      if (!margins.hidden) frame.show();
    }
    if (canvas && selected) {
      removal.hidden = true;
      repaint.hidden = !selected.preset;
      if (selected.preset) {
        region.value = "replace";
        if (strength.dataset.editor !== editor.value) strength.value = selected.strength ?? "";
        strength.dataset.editor = editor.value;
      }
      area.hidden = !!finish() || !!selected.preset;
      composite.hidden = !!finish();
      zoom.hidden = !!finish() || region.value === "extend";
      if (finish()) {
        destinations.hidden = replacement.fields.hidden = true;
        guidance.textContent = kind.value === "upscale" ? "Redraw on the editor’s larger canvas. Fine details may change." :
          kind.value === "refine" ? "Refine the approved enhancement at the same size. Compare the result against the first pass before saving." :
          "Redraw the full image at its original size. The saved mask stays with the original.";
        return;
      }
      destinations.hidden = !margins.hidden;
      replacement.fields.hidden = region.value !== "replace" || !selected.replacement;
      guidance.textContent = selected.preset ? "Repaint the saved selection at source resolution. Detail reduces the window around it." :
        region.value === "extend" ? "Negative margins crop. Describe what to generate in positive margins. The retained pixels stay protected." :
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
    grid(field("Edit", kind), field("Name", name), method, performance?.methods), enhancement?.host, background, manual, local, margins, performance?.host,
    destinations, row(preview, cancel), status, tiles, comparison,
    saved.length > 0 && row(...saved.map(a => button("Compare " + a.name + " · " + (a.kind === "still" ? "Version" : a.shot || "Library"), () => compare(a.picture, a.name, a)))));
  return { host, clear };
}
