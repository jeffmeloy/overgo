import { shotRole } from "./shot_inputs.js";

// Read the selected artifact on its own. A library page is bounded and need
// not contain an older source opened from a bookmark.
export async function studioLibrary(overgo, id, signal) {
  const read = query => overgo.api.get("/artifacts?" + new URLSearchParams(query), { signal });
  const listed = await read({ id });
  const item = listed.artifacts?.find(entry => entry.descriptor.id === id);
  const usable = row => row?.payload && overgo.studioMedia(row.descriptor.media_type);
  if (!usable(item)) throw new Error("Choose a stored picture, MP4 or audio track.");
  const recent = await Promise.all(["file", "output"].map(kind =>
    read({ kind, newest: 1, limit: overgo.intakeStripLimit })));
  return { item, library: [item, ...recent.flatMap(r => r.artifacts || []).filter(row => usable(row) && row.descriptor.id !== id)] };
}

export function studioSource(overgo, { item, library }, { button, pick, models, media, formats, create, films, insert }) {
  const { el, field, controlInput, fmt, contentURL } = overgo;
  const { id, media_type } = item.descriptor;
  const kind = overgo.mediaKind(media_type);
  const tag = kind === "image" ? "img" : kind;
  const name = ({ descriptor: d }) => ({image: "Picture", video: "Clip", audio: "Recording"})[overgo.mediaKind(d.media_type)] + " " + fmt.shortID(d.id);
  const note = text => el("div", { class: "note", text });
  const menu = (label, choices, empty) => controlInput({ label, ...pick(choices, empty) });
  const shelf = el("nav", { "aria-label": "Media library", class: "studio-library" }, el("strong", { text: "Recent media" }));
  for (const row of library) {
    const link = overgo.studioLink(row.descriptor);
    link.textContent = name(row);
    link.className = "studio-item";
    link.title = row.descriptor.id;
    if (row.descriptor.id === id) link.setAttribute("aria-current", "true");
    if (row.descriptor.media_type.startsWith("image/")) link.prepend(el("img", { src: contentURL(row.descriptor.id), alt: "", loading: "lazy" }));
    shelf.append(link);
  }
  shelf.append(el("a", { href: "#artifacts", text: "Browse all media" }));
  const monitor = el("div", { class: "studio-stage" },
    el(tag, { src: contentURL(id), controls: tag !== "img", alt: name(item), "aria-label": name(item) }));
  const edit = button("Start editing", () => create(edit, name(item), kind === "audio" ?
    { mode: "avatar-audio", recording: id } : { mode: "movie", [kind === "image" ? "still" : "footage"]: id }), "primary");
  const tools = el("div", { class: "studio-tools" }, el("strong", { text: name(item) }), edit);
  const slots = overgo.mediaSlots(Array.isArray(media) ? media : [], kind)
    .filter(s => s.parent === s.control && s.capability.task === "video-gen" && ["reference_1", "start_image", "end_image", "source_clip", "source_artifact", "reference_video"].includes(s.control.name));
  if (kind !== "audio") {
    const label = kind === "image" ? "Animate" : "Generate from clip";
    const recipe = menu("Video input", slots.map((slot, i) => [String(i), slot.label + " · " + shotRole(slot.control)]));
    const generate = button(label, () => {
      const slot = slots[recipe.value];
      overgo.openDraft(slot.capability.recipe, { ...(slot.preset ? { preset: slot.preset } : {}), [slot.control.name]: id });
    });
    generate.disabled = !slots.length;
    tools.append(slots.length ? field("Video input", recipe) : note("No active video model accepts this source."), generate);
    if (kind === "video") {
      const next = button("Continue", () => {});
      next.disabled = true;
      tools.append(next, note("A standalone MP4 has no saved motion state. Open the original take to continue it."));
    }
    const destination = menu("Destination project", films.map(f => [f.id, f.title]), "Choose a project");
    const add = button("Add to scene", () => insert(destination.value, id));
    destination.onchange = () => { add.disabled = !destination.value; };
    destination.onchange();
    tools.append(field("Destination project", destination), add);
  }
  if (kind !== "video") {
    const partner = kind === "image" ? "audio" : "image";
    const label = partner === "image" ? "Portrait" : "Recording";
    const sources = library.filter(row => overgo.mediaKind(row.descriptor.media_type) === partner || partner === "audio" && row.descriptor.media_type.startsWith("video/"));
    const other = menu(label, sources.map(row => [row.descriptor.id, name(row)]), "Choose " + label.toLowerCase());
    const recipe = menu("Performance recipe", models.avatar || []);
    const rights = "Permission to use this portrait";
    const consent = controlInput({ label: rights, type: "check", attrs: { type: "checkbox" } });
    const file = controlInput({ type: "file", label: "Local recording", accept: formats });
    const filename = note("Drop a track on the portrait or choose a file.");
    const perform = button("Perform", () => create(perform, name(item), {
      mode: "avatar-audio", recording: kind === "audio" ? id : other.value, avatar: recipe.value, presenter: "lead",
      presenters: [{ id: "lead", portrait: kind === "image" ? id : other.value, framing: "headshot", layout: "full", likeness_consent: consent.checked }]
    }, file.files));
    function update() { perform.disabled = (!other.value && !file.files.length) || !recipe.value || !consent.checked; }
    other.onchange = () => { file.value = ""; filename.textContent = ""; if (partner === "image") consent.checked = false; update(); };
    recipe.onchange = consent.onchange = update;
    update();
    if (models.avatar?.length) {
      tools.append(field(label, other));
      if (kind === "image") {
        file.multiple = true;
        file.onchange = () => {
          if (file.files.length) other.value = "";
          filename.textContent = Array.from(file.files, f => f.name).join(" → ");
          update();
        };
        monitor.ondragover = event => event.preventDefault();
        monitor.ondrop = event => {
          event.preventDefault();
          if (event.dataTransfer.files.length) {
            file.files = event.dataTransfer.files;
            file.onchange();
          }
        };
        tools.append(file, button("Choose recording", () => file.click()), filename);
      }
      tools.append(field("Performance recipe", recipe), field(rights, consent));
    }
    else tools.append(note("No active model accepts a portrait and driving audio."));
    tools.append(perform);
  }
  const history = overgo.fold("Source and settings", false, el("div", { class: "row" }, overgo.artifactLink(id, "Original", true),
    ...(item.producers || []).map(run => overgo.runLink(run, id))));
  return el("div", { class: "studio-source" }, shelf, monitor, tools, history);
}
