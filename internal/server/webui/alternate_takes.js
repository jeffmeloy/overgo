// The input is an already edited, aligned source. Only the composited
// picture is offered for acceptance, and only an edit changes the film.
export function alternateTakes(overgo, { card, grid, pick, button, edit },
  { selection, duration, options, shots, alternates, film, revision }) {
  const { el, field, controlInput, api } = overgo;
  const { source, still, label, from, to } = selection;
  const row = (...items) => el("div", { class: "row my-s2" }, ...items);
  const note = text => el("p", { class: "note", text });
  const menu = (label, items, empty) => controlInput({ label, ...pick(items, empty) });
  const kind = menu("Alternate kind", [["person", "Person"], ["object", "Object"], ["wardrobe", "Wardrobe"]]);
  const name = controlInput({ label: "Alternate name", type: "string", placeholder: "Name this edit" });
  const references = [...options.values()].filter(s => s.source !== source && !!s.still === !!still);
  const take = menu("Edited take", references.map(s => [s.source, s.label]), "Upload an edited file");
  const file = controlInput({ label: "Edited file", attrs: { type: "file", accept: still ? "image/png,image/jpeg" : "video/mp4" } });
  const target = menu("Use alternate in", [...shots.map(shot => [shot, "Shot " + shot]), ["", "Library only"]]);
  const all = controlInput({ label: "Apply to all matching shots", attrs: { type: "checkbox" } });
  const placement = note("");
  const targets = () => all.checked ? shots : [target.value];
  const saved = alternates.filter(a => a.source === source);
  function describe() {
    const replacing = saved.filter(a => targets().includes(a.shot || "")).map(a => a.name);
    placement.textContent = (target.value ? "Affected shots · " + targets().join(", ") : "Library only · No shots change.") +
      (replacing.length ? " · Replaces " + [...new Set(replacing)].join(", ") : "");
  }
  target.onchange = () => { all.checked = false; all.disabled = !target.value; describe(); };
  all.onchange = describe;
  describe();

  const comparison = el("div"), status = el("p", { role: "status", class: "note", "aria-label": "Alternate status" });
  let request;
  function clear() {
    request?.abort();
    for (const v of comparison.querySelectorAll("video")) v.pause();
    comparison.replaceChildren();
    status.textContent = "";
    preview.disabled = false;
  }
  function compare(picture, title, previous) {
    clear();
    const change = button(previous ? (previous.shot ? "Restore original in " + previous.shot : "Remove from library") : "Accept alternate", async () => {
      const affected = targets();
      const next = previous ? alternates.filter(a => a !== previous) :
        alternates.filter(a => a.source !== source || !affected.includes(a.shot || ""));
      if (!previous) for (const shot of affected) {
        next.push({ source, picture, kind: kind.value, name: name.value.trim() || title, shot: shot || undefined });
      }
      change.disabled = true;
      for (const v of comparison.querySelectorAll("video")) v.pause();
      if (await edit(["production", "alternates"], next.length ? next : null, alternates.length ? alternates : null)) clear();
      else change.disabled = false;
    }, previous ? "secondary" : "primary");
    comparison.append(note("A · Original " + label + "   /   B · " + title),
      overgo.compareResults(source, picture, still ? "image" : "video", from),
      row(change, button(previous ? "Close comparison" : "Discard alternate", clear)));
  }
  const preview = button("Preview alternate", async () => {
    clear();
    const picked = file.files[0];
    if (!picked && !take.value) { status.textContent = "Choose a saved edit or upload one first."; return; }
    request = new AbortController();
    const { signal } = request;
    preview.disabled = true;
    status.textContent = "Applying the saved mask…";
    try {
      const candidate = take.value || (await api.upload("/artifacts/intake", picked, { signal })).id;
      if (!preview.isConnected || signal.aborted) return;
      const picture = await api.post("/bookstudio/alternate", { film, revision: revision(), source, candidate }, { signal });
      if (preview.isConnected && !signal.aborted) compare(picture, picked?.name || take.selectedOptions[0].text);
    } catch (err) {
      if (!signal.aborted) status.textContent = overgo.friendlyError(err);
    } finally {
      if (!signal.aborted) preview.disabled = false;
    }
  });
  take.onchange = () => { file.value = ""; clear(); };
  file.onchange = () => { take.value = ""; clear(); };
  kind.onchange = clear;
  const range = still ? "Still" : (from * duration).toFixed(3) + "–" + (to * duration).toFixed(3) + " s";
  return card("Timeline · Alternate takes",
    note("Import an already edited " + (still ? "picture with the same dimensions." :
      "MP4 with the same dimensions, frame count and constant whole-number frame rate. Original audio stays in place.") +
      " Each preview combines the files locally without running a model."),
    note(label + " · " + range + " · Only the saved mask changes."),
    grid(field("Edit", kind), field("Name", name), field("Saved edit", take), field("Edited file", file)),
    grid(field("Use in", target), shots.length > 1 && field("Apply to all matching shots", all)),
    placement, row(preview), status, comparison,
    saved.length > 0 && row(...saved.map(a => button("Compare " + a.name + " · " + (a.shot || "Library"), () => compare(a.picture, a.name, a)))));
}
