// Numbered references guide the prompt in order. Only the recipe's endpoint
// slots can constrain a frame.
const roles = {
  start_image: "Opening frame", end_image: "Closing frame",
  reference_1: "Person · <Picture 1>", reference_2: "Setting · <Picture 2>",
  location_reference: "Setting · previous take", reference_video: "Motion · <Video 1>",
  source_clip: "Motion · source clip", control_clip: "Motion · control clip", source_artifact: "Source clip",
  reference_video_audio: "Sound · motion soundtrack", driving_audio: "Sound · driving recording"
};

export function shotRole(control) {
  const name = control.name;
  if (roles[name]) return roles[name];
  if (name.startsWith("reference_audio_")) return "Sound · <Audio " + name.slice("reference_audio_".length) + ">";
  return control.label || name.replaceAll("_", " ");
}

function framing(fields, driven) {
  const value = name => {
    const field = fields.get(name);
    return !field?.hidden && Number(field?.input.value || field?.control.bounds?.default);
  };
  const size = prefix => {
    const w = value(prefix + "width"), h = value(prefix + "height");
    if (w && h) return w + " × " + h + " " + (w === h ? "square" : w > h ? "landscape" : "portrait");
  };
  const frames = value("frames"), rate = fields.get("frames")?.control.bounds?.rate;
  const duration = driven ? "Recording duration" : frames && rate ? Number((frames / rate).toFixed(2)) + " s at " + rate + " fps" :
    frames && frames + " frames";
  const output = size("refine_");
  return [duration, size(""), output && "Output " + output].filter(Boolean).join(" · ");
}

// Reuse the recipe's live fields so saved settings, resets and the command
// preview all describe the same finish. Image denoising has no upscale level.
function enhancement({ el, action }, host, fields) {
  const scale = fields.get("upscale"), level = fields.get("upscale_level");
  const noise = fields.get("denoise"), blur = fields.get("deblur");
  if (level?.control.with !== "upscale" || !scale || !noise || !blur) return;
  const entries = [scale, level, noise, blur];
  const summary = el("summary");
  const panel = el("details", { class: "control-group", "aria-label": "Video enhancement" }, summary);
  host.querySelector(".advanced-controls").before(panel);
  const part = entry => entry.input.closest("label.control");
  if (scale.control.unavailable) {
    summary.textContent = "Video enhancement · Unavailable";
    panel.append(el("p", { class: "note", text: scale.control.unavailable }));
    for (const entry of entries) {
      entry.hidden = part(entry).hidden = true;
      entry.input.value = "";
    }
    return;
  }
  const automatic = level.control.default;
  for (const entry of [scale, noise, blur]) entry.input.options[0].text = "Off";
  for (const option of scale.input.options) if (option.value) option.text = option.value + "×";
  for (const option of level.input.options) {
    const name = option.value;
    if (!name) option.text = automatic ? "Auto (" + automatic + ")" : "Choose quality";
    else if (name === "bicubic") option.text = "Bicubic";
    else option.text = name.startsWith("clean-") ? "Clean · " + name.slice(6) : "Compressed · " + name;
  }
  const preset = (text, factor = "", denoise = "", deblur = "") => action("chip", {
    type: "button", text, onclick() {
      scale.input.value = factor;
      level.input.value = factor && !automatic ? "clean-high" : "";
      noise.input.value = denoise;
      blur.input.value = deblur;
      scale.input.dispatchEvent(new Event("change", { bubbles: true }));
    }
  });
  const issue = el("span", { role: "status", class: "note" });
  panel.append(el("div", { class: "preset-chips" }, preset("Original"), preset("Clean up", "", "1", "1"),
    preset("Enhance 2×", "2"), preset("Restore footage", "", "3", "2")),
    el("div", { class: "control-grid" }, ...entries.map(part)),
    el("p", { class: "note", text: "NVIDIA RTX reduces noise, then blur, then enlarges the clip before encoding. Use Clean for generated footage or Compressed to suppress compression artifacts." }), issue);

  const shape = fields.get("class")?.control.shape || fields.get("source_artifact")?.control.shape;
  const number = name => {
    const entry = fields.get(name);
    return Number(entry?.input.value || entry?.control.bounds?.default);
  };
  const update = () => {
    const factor = number("upscale");
    level.hidden = part(level).hidden = !factor;
    if (!factor) level.input.value = "";
    const multiplier = (number("scale") || 1) * (factor || 1);
    const width = (number("width") || shape?.width) * multiplier;
    const height = (number("height") || shape?.height) * multiplier;
    const settings = [noise.input.value && "Noise " + noise.input.value, blur.input.value && "Deblur " + blur.input.value,
      factor && factor + "×"].filter(Boolean);
    const size = width > 0 && height > 0 ? " · " + width + " × " + height : "";
    const text = "Video enhancement · " + (settings.join(" · ") || "Original") + size;
    if (summary.textContent !== text) summary.textContent = text;
    const message = factor && !level.input.value && !automatic ? "Choose an upscale quality. This machine has no measured default." : "";
    if (issue.textContent !== message) issue.textContent = message;
    return message;
  };
  scale.showChosen = update;
  return update;
}

// Keep the editor's constraint across recipe changes, but start a fresh
// request when opening a stored draft. The checkbox is never a model input.
export function shotComposer(overgo) {
  const { el, field, controlInput, fmt } = overgo;
  const label = "Require closing frame";
  const required = controlInput({ type: "check", label, attrs: { type: "checkbox" } });
  return (host, fields, restore) => {
    const finish = enhancement(overgo, host, fields);
    if (!fields.has("prompt")) return finish;
    if (!restore) required.checked = false;
    const facts = el("div", { class: "note" });
    const support = el("div", { class: "note" });
    const issue = el("div", { role: "status" });
    const box = el("fieldset", { class: "control-group shot-inputs", "aria-label": "Shot inputs" },
      el("legend", { text: "Shot inputs" }), facts, support, field(label, required), issue);
    host.querySelector(".advanced-controls").before(box);
    const preset = fields.get("preset");
    const governed = new Set(Object.values(preset?.control.shows || {}).flat());
    if (governed.size) facts.before(preset.input.closest("label"));
    const slots = [];
    for (const [name, entry] of fields) {
      const { control, input } = entry;
      if (control.type !== "artifact" || !["image", "video", "audio"].includes(control.media)) {
        // Keep controls that take each other's place (such as a camera
        // move and an ending) together, outside any one role's disclosure.
        if (governed.has(name)) box.append(input.closest("[data-setting]"));
        continue;
      }
      const part = input.closest("label");
      part.classList.remove("media-optional");
      const state = el("span", { class: "note" });
      const row = el("details", { open: governed.has(name) }, el("summary", {}, shotRole(control), state), part);
      box.append(row);
      const prefix = control.media === "audio" ? "reference_audio_" : "reference_";
      const index = name.startsWith(prefix) ? Number(name.slice(prefix.length)) : 0;
      slots.push({ name, entry, row, state, index, previous: index > 1 && prefix + (index - 1) });
    }
    const active = name => fields.has(name) && !fields.get(name).hidden;
    const chosen = name => active(name) && fields.get(name).input.value;
    function conflict() {
      if (required.checked && !slots.some(s => s.name === "end_image" && s.entry.control.media === "image" && !s.entry.hidden))
        return "This selection cannot set a closing frame. Choose a recipe and preset with a closing frame or clear the requirement.";
      if (required.checked && !chosen("end_image")) return "Choose a closing frame.";
      if (chosen("source_clip") && chosen("control_clip")) return "Choose either a source clip or a control clip.";
      if (chosen("reference_video_audio") && !chosen("reference_video")) return "Add a motion clip for its soundtrack.";
      if (chosen("reference_video") && (chosen("platos_key") === "true" || chosen("driving_audio") || chosen("continuation_latent_id")))
        return "Motion needs a first shot without Plato's Key or driving audio.";
      if (chosen("location_reference") && (chosen("platos_key") !== "true" || chosen("silent_shot") === "true" || chosen("continuation_latent_id")))
        return "A previous setting needs a first shot with Plato's Key and sound.";
      if (chosen("silent_shot") === "true" && (chosen("reference_audio_1") || chosen("reference_video_audio")))
        return "Remove reference sound for a silent shot.";
      if (chosen("driving_audio") && (!chosen("reference_1") || chosen("reference_2") || chosen("reference_audio_1") ||
          chosen("silent_shot") === "true" || chosen("frames")))
        return "Driving audio needs one portrait. Clear frames, reference sounds and silent mode.";
      if (slots.some(s => s.previous && chosen(s.name) && !chosen(s.previous))) return "Fill reference pictures and sounds in order.";
      return "";
    }
    const show = (node, text) => { if (node.textContent !== text) node.textContent = text; };
    return () => {
      show(facts, framing(fields, chosen("driving_audio")));
      let available = 0, mandatory = false;
      for (const { name, entry, row, state, index, previous } of slots) {
        const needed = entry.control.required || name === "end_image" && required.checked;
        // Offer the next numbered slot without burying motion and sound
        // under empty rows. Keep all supplied references visible for edits.
        const later = index > (entry.control.media === "image" ? 2 : 1) && !chosen(previous);
        const hide = !!entry.hidden || later && !needed && !entry.input.value;
        if (row.hidden !== hide) row.hidden = hide;
        if (row.hidden) continue;
        available++;
        mandatory ||= needed;
        show(state, entry.input.value ? " · " + fmt.shortID(entry.input.value) : needed ? " · required" : "");
      }
      show(support, !available ? "Text only" : mandatory ? "Add the required media below." :
        "Text alone or with the inputs below." + (active("reference_1") ? " Fill references in order. Describe each picture’s role in the prompt. References cannot fix the opening or closing frame." : ""));
      show(issue, conflict());
      const finishIssue = finish?.();
      return issue.textContent || finishIssue;
    };
  };
}
