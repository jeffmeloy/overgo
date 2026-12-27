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
