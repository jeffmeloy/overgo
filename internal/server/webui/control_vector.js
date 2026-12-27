// One instance per mounted conversation or Studio project. Nothing here changes
// the model defaults, and a saved vector never opts a new editor into using it.
export function controlVector(overgo, { studio = false, speculative } = {}) {
  const { el, api, field, controlInput, signal, action } = overgo;
  const caps = overgo.capabilities(), config = caps.control_vectors;
  const button = (text, onclick) => action("secondary", { text, onclick });
  const row = (...children) => el("div", { class: "row my-s2" }, ...children);
  const note = text => el("p", { class: "note", text });
  const number = (label, value, attrs) => controlInput({ type: "number", label,
    attrs: { class: "text", type: "number", required: true, value, ...attrs } });
  const toggle = controlInput({ type: "check", label: "Enable control vector", attrs: { type: "checkbox", disabled: true } });
  const maps = controlInput({ type: "pick", label: "Control map" });
  const labels = { add: "Add direction", project: "Remove projection", "project-pos": "Remove positive projection" };
  const mode = controlInput({ type: "pick", label: "Vector mode", options: config.modes.map(m => [m, labels[m] || m]) });
  const strength = number("Vector strength", 1, { step: "any" });
  const status = el("div", { class: "note", role: "status", "aria-label": "Vector status" });
  const title = el("summary");
  const host = el("details", { class: "fold" }, title,
    note("Experimental · Steering can reduce accuracy. " + (studio ? "Applies only to draft previews." : "Applies to chat replies and prompt enhancement.")),
    el("label", { class: "setting-check" }, toggle, "Enable control vector"),
    field("Control map", maps), row(field("Mode", mode), field("Strength", strength)),
    note("Zero leaves the model unchanged. One applies the full direction or projection."), status);
  let loaded = false, revision = 0, create;
  const preview = el("div", { class: "preview-text", role: "status", "aria-label": "Draft preview" });
  function update() {
    revision++;
    preview.replaceChildren();
    strength.setCustomValidity(Number.isFinite(Math.fround(strength.valueAsNumber)) ? "" : "Enter a finite strength.");
    toggle.disabled = !maps.value || !!speculative?.checked;
    if (toggle.disabled) toggle.checked = false;
    title.textContent = "Control vector · " + (toggle.checked ? maps.selectedOptions[0].text : "Off");
    if (speculative?.checked) status.textContent = "Turn off speculative decoding to enable a vector.";
    else status.textContent = maps.value || !loaded ? "" : "No saved vectors for this model and recipe.";
  }
  function reset() {
    toggle.checked = false;
    mode.selectedIndex = 0;
    strength.value = strength.defaultValue;
    update();
  }
  function bind(request) {
    if (!toggle.checked) return request;
    if (!maps.value || !strength.checkValidity() || speculative?.checked) throw Error("Check the control vector settings.");
    request.control_vector = { id: maps.value, mode: mode.value, strength: strength.valueAsNumber };
    return request;
  }
  for (const input of [toggle, maps, mode, strength, speculative].filter(Boolean)) input.addEventListener("change", update);
  strength.oninput = update;
  update();

  const path = "/analyze/control-vector";
  function add(item) {
    if (![...maps.options].some(option => option.value === item.id)) maps.append(el("option", {
      value: item.id, text: item.name + " · " + item.first + "–" + item.last + " · " + overgo.fmt.shortID(item.id)
    }));
  }
  const refresh = button("Refresh vectors", load);
  async function load() {
    if (refresh.disabled) return;
    refresh.disabled = true;
    if (create) create.disabled = true;
    toggle.checked = false;
    const selected = maps.value;
    maps.replaceChildren();
    update();
    status.textContent = "Loading vectors…";
    try {
      let cursor = "";
      do {
        const page = await api.get(path + (cursor ? "?cursor=" + encodeURIComponent(cursor) : ""), { signal });
        for (const item of page.maps) add(item);
        cursor = page.next;
      } while (cursor);
      if (selected && [...maps.options].some(option => option.value === selected)) maps.value = selected;
      loaded = true;
      update();
    } catch (err) { status.textContent = overgo.friendlyError(err); }
    finally { refresh.disabled = false; if (create) create.disabled = false; }
  }
  host.ontoggle = () => { if (host.open && !loaded) load(); };
  host.append(row(refresh, button("Reset vector", reset)));
  if (config.last) {
    const name = controlInput({ type: "string", label: "Vector name" });
    const example = label => controlInput({ type: "prose", label, rows: 2 });
    const positive = example("Positive example"), negative = example("Negative example");
    const bounds = { min: 1, max: config.last, step: 1 };
    const first = number("First layer", 1, bounds), last = number("Last layer", config.last, bounds);
    create = button("Create vector", async () => {
      if (![first, last].every(n => n.reportValidity())) return;
      refresh.disabled = create.disabled = true;
      status.textContent = "Extracting direction…";
      try {
        const item = await api.post(path, { name: name.value.trim(), first: first.valueAsNumber, last: last.valueAsNumber,
          examples: [{ positive: positive.value, negative: negative.value }] }, { signal });
        add(item);
        maps.value = item.id;
        name.value = positive.value = negative.value = "";
        form.open = false;
        reset();
      } catch (err) { status.textContent = overgo.friendlyError(err); }
      finally { refresh.disabled = create.disabled = false; }
    });
    const form = el("details", {}, el("summary", { text: "New vector from examples" }),
      note("Give two examples of the same subject. The direction runs from negative to positive. Only the map and a digest of the examples are saved."),
      field("Vector name", name), field("Positive example", positive), field("Negative example", negative),
      row(field("First layer", first), field("Last layer", last)), create);
    host.append(form);
  }
  if (studio) {
    const text = controlInput({ type: "prose", label: "Draft text", placeholder: "Describe a prompt, scene or lyric draft." });
    const editable = input => studio.contains(input) && !input.disabled && !input.readOnly && input.checkVisibility();
    function offer(input, draft) {
      const original = input.value;
      function write(expected, value) {
        if (!editable(input) || input.value !== expected) {
          preview.textContent = "The field changed or closed. Preview again to use the current draft.";
          return false;
        }
        input.value = value;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        return true;
      }
      return button(input === text ? "Use draft" : "Use as " + input.dataset.draftTarget, () => {
        if (write(original, draft)) preview.replaceChildren(button("Undo draft", () => {
          if (write(draft, original)) preview.replaceChildren();
        }));
      });
    }
    const generate = button("Preview draft", async () => {
      if (!text.value.trim()) { text.focus(); return; }
      if (toggle.checked && !strength.reportValidity()) return;
      const before = text.value, ticket = ++revision;
      generate.disabled = true;
      preview.textContent = "Drafting…";
      try {
        const result = await api.post("/v1/chat/completions", bind({ model: caps.id, max_tokens: caps.generation.max_tokens,
          messages: [{ role: "user", content: before }] }), { signal });
        if (revision !== ticket) return;
        const draft = result.choices[0].message.content;
        if (!draft?.trim()) throw Error("The model returned no draft.");
        const targets = [...studio.querySelectorAll("[data-draft-target]")].filter(editable);
        preview.replaceChildren(el("p", { text: draft }), row(...[text, ...targets].map(input => offer(input, draft))));
      } catch (err) { if (revision === ticket) preview.textContent = overgo.friendlyError(err); }
      finally { generate.disabled = false; }
    });
    text.oninput = update;
    host.append(field("Draft text", text), note("Open a prompt or story field to send it a draft. Dialogue and saved shots stay unchanged."), generate, preview);
  }
  return { host, bind, invalid: () => toggle.checked && !strength.checkValidity() ? strength : null };
}
