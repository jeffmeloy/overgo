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
