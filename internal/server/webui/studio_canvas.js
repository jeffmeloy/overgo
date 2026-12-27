// Work in oriented source pixels. Only the selection preview is scaled.
// Save through the presenter's usual intake after checking permission.
export function portraitCrop(overgo, { button, grid }, source) {
  const { el, field } = overgo;
  const host = el("div");
  let read, bitmap;
  function reset() {
    bitmap?.close();
    bitmap = null;
    read = null;
    host.replaceChildren(button("Crop portrait", open, "quiet"));
  }
  async function open() {
    const panel = el("fieldset", { class: "control-group", "aria-label": "Portrait crop" },
      el("legend", { text: "Portrait crop" }), button("Use full portrait", reset, "quiet"));
    host.replaceChildren(panel);
    read = () => { throw new Error("Wait for the portrait or choose Use full portrait."); };
    try {
      const original = source();
      if (!original) throw new Error("Choose a portrait first.");
      const image = await createImageBitmap(typeof original === "string" ?
        await overgo.api.blob(overgo.contentURL(original), { signal: overgo.signal }) : original);
      if (!host.contains(panel)) { image.close(); return; }
      bitmap = image;
      const { width, height } = image;
      const scale = Math.min(1, 640 / Math.max(width, height));
      const view = el("canvas", { "aria-label": "Select portrait area", width: Math.max(1, Math.round(width * scale)),
        height: Math.max(1, Math.round(height * scale)) });
      view.style.cssText = "display:block;max-width:100%;height:auto;cursor:crosshair;touch-action:none";
      const ctx = view.getContext("2d");
      ctx.scale(view.width / width, view.height / height);
      const fields = ["left", "top", "width", "height"].map((name, i) => {
        const limit = i % 2 ? height : width;
        return overgo.controlInput({ label: "Crop " + name, attrs: { type: "number", class: "text", required: true,
          min: i < 2 ? 0 : 1, max: limit, step: 1, value: i < 2 ? 0 : limit } });
      });
      const status = el("p", { class: "note", role: "status" });
      function show() {
        const [x, y, w, h] = fields.map(f => f.valueAsNumber);
        ctx.clearRect(0, 0, width, height);
        ctx.drawImage(image, 0, 0);
        if (!fields.every(f => f.validity.valid) || x + w > width || y + h > height) {
          status.textContent = "Choose a rectangle within the portrait.";
          return;
        }
        ctx.fillStyle = "rgba(0,0,0,.65)";
        ctx.beginPath();
        ctx.rect(0, 0, width, height);
        ctx.rect(x, y, w, h);
        ctx.fill("evenodd");
        status.textContent = w + " × " + h + " px · Save presenter to use this area.";
        return [x, y, w, h];
      }
      for (const f of fields) f.oninput = f.onchange = show;
      const point = e => {
        const r = view.getBoundingClientRect();
        const at = (v, size) => Math.round(Math.max(0, Math.min(1, v)) * size);
        return [at((e.clientX - r.left) / r.width, width), at((e.clientY - r.top) / r.height, height)];
      };
      view.onpointerdown = e => {
        if (!e.isPrimary || e.button !== 0) return;
        view.setPointerCapture(e.pointerId);
        const [x, y] = point(e);
        view.onpointermove = move => {
          if (!view.hasPointerCapture(move.pointerId)) return;
          const [u, v] = point(move);
          if (u === x || v === y) return;
          [Math.min(x, u), Math.min(y, v), Math.abs(x - u), Math.abs(y - v)].forEach((n, i) => { fields[i].value = n; });
          show();
        };
      };
      panel.append(el("p", { class: "note", text: "Drag around the face and shoulders or enter pixel bounds." }),
        view, grid(fields.map(f => field(f.getAttribute("aria-label"), f))), status);
      show();
      read = async file => {
        const bounds = show();
        if (!bounds) throw new Error(status.textContent);
        const [x, y, w, h] = bounds;
        if (w === width && h === height) return file;
        const canvas = el("canvas", { width: w, height: h });
        canvas.getContext("2d").drawImage(image, x, y, w, h, 0, 0, w, h);
        const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
        if (!png) throw new Error("Could not save the portrait crop.");
        return new File([png], "portrait.png", { type: png.type });
      };
    } catch (err) { panel.append(overgo.failure(err)); }
  }
  reset();
  return { host, reset, file: file => read ? read(file) : file };
}

// Keep the Generation workbench local to this project. Opening a project alone
// doesn't load history, estimate depth or follow another tab's image run.
export function studioCanvas(overgo, { media, looks, button, pick, id, picture, look, setStill, insert, present }) {
  const { el, field, controlInput, fmt } = overgo;
  const capabilities = (Array.isArray(media) ? media : []).filter(c => c.task === "image-gen");
  const host = el("section", { class: "studio-canvas", "aria-label": "Image variations" });
  const fold = overgo.fold("Image variations", false, host);
  const menu = (label, options) => controlInput({ label, ...pick(options) });
  const note = text => el("span", { class: "note", text });
  const row = (...children) => el("div", { class: "row my-s2" }, ...children);
  const selected = () => host.querySelector('[aria-label="Variation"]')?.value || picture;

  function assist(capability, fields) {
    const tools = el("div", { class: "variation-tools" });
    const message = note("");
    const prompt = fields.get("prompt");
    if (prompt) {
      prompt.input.dataset.draftTarget = "image prompt";
      const styles = new Map(looks.map(style => [style.name, style]));
      if (look?.medium) styles.set("Project look", look);
      const saved = menu("Saved look", [...styles.keys()].map(key => [key, key.replaceAll("_", " ")]));
      tools.append(row(field("Saved look", saved), button("Apply look", () => {
        if (prompt.hidden) { message.textContent = "Choose a text prompt to apply a look."; return; }
        message.textContent = "";
        const style = styles.get(saved.value);
        const words = [style.medium, style.materials, style.light, style.lens, style.people, style.details].filter(Boolean).join(", ");
        prompt.input.value = [prompt.input.value.trim(), words].filter(Boolean).join("\n");
        prompt.input.dispatchEvent(new Event("input", { bubbles: true }));
        prompt.input.focus();
      })));
    }
    // A generic numbered reference has no promised identity or style effect.
    // Pin into the recipe's own input so the picture, clearing and replay agree.
    const pins = row();
    const offered = new Set();
    for (const { parent, control } of overgo.mediaSlots([capability], "image")) {
      if (offered.has(control)) continue;
      offered.add(control);
      const target = fields.get(parent.name);
      const input = parent === control ? target.input : target.input.parts.get(control.name).input;
      const role = parent.name === "control" && control.name === "picture" ? "composition (depth)" :
        control.label || control.role || control.name.replaceAll("_", " ");
      const pin = button("Pin " + role, () => {
        const image = selected();
        if (!image) { message.textContent = "Choose a picture in Studio or select a variation first."; return; }
        input.value = image;
        input.dispatchEvent(new Event("change", { bubbles: true }));
        const drawer = input.closest(".advanced-controls");
        if (drawer) drawer.open = true;
        message.textContent = "";
      });
      const visible = () => { pin.hidden = !!target.hidden; };
      new MutationObserver(visible).observe(target.input.closest("label.control") || target.input, { attributes: true, attributeFilter: ["hidden"] });
      visible();
      pins.append(pin);
    }
    tools.append(pins.children.length ? pins : note("This model has no picture reference inputs."), message);
    return tools;
  }

  // A stored run can also contain the prompt document. Keep each picture
  // clickable by ID, including both sides of a sharpened pair.
  function contact(detail) {
    return detail.outputs.map(image => {
      const thumb = el("img", { src: overgo.contentURL(image), alt: "", "data-picture": image, title: fmt.shortID(image) });
      thumb.onartifact = blob => { if (!blob.type.startsWith("image/")) thumb.remove(); };
      return thumb;
    });
  }

  function imageActions(outputs, recorded, capability, chosen) {
    const variation = menu("Variation", outputs.map((image, i) => [image, (i + 1) + " · " + fmt.shortID(image)]));
    variation.value = chosen || outputs.at(-1);
    const seed = capability.controls?.find(c => c.role === "seed" || c.name === "seed");
    return row(field("Variation", variation), seed && recorded[seed.name] != null && note("Seed " + recorded[seed.name]),
      setStill && button("Use as project image", () => setStill(variation.value)),
      insert && button("Add to scene", () => insert(variation.value)),
      present && button("Use as presenter", () => present(variation.value)),
      button("Open as source", () => { location.hash = "bookstudio?" + new URLSearchParams({ asset: variation.value }); }));
  }

  fold.addEventListener("toggle", async () => {
    if (!fold.open || host.firstChild) return;
    if (!capabilities.some(c => !c.refusal)) {
      host.append(overgo.refused(capabilities.map(c => c.refusal).join(" ") || "No active image model is available."));
      return;
    }
    try {
      await overgo.embed("generation", host, { id: "studio-image-" + (id || picture || "new"), capabilities, assist, contact, imageActions });
    } catch (err) { host.replaceChildren(overgo.failure(err)); }
  });
  return fold;
}
