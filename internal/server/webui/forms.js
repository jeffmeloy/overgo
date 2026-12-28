/* overgo forms: the one builder of a form (page-forms/builder). A form is a list of controls, each a kind, a name, a
   label and what bounds it; controlInput makes the input of a control's kind and the field part stands it under its
   label. The generation tabs give the controls a capability declares (controlInputs), and a schema's form, the API
   tab's and the agent editor's, gives its fields as controls of two kinds (schemaForm): both are drawn here. */
(function () {
  "use strict";
  // A dataset control that declares a catalog format is a picker of the catalogued datasets holding it;
  // one that declares none (a preference file the catalog does not hold) takes an identity typed in.
  const picksDataset = (control) => control.type === "dataset" && !!control.format;

  // offerDataset lists a dataset's option under its identity: a name that arrives later relabels the
  // option a remembered choice already put there.
  function offerDataset(select, id, text) {
    const found = [...select.options].find((option) => option.value === id);
    if (found) found.text = text;
    else select.appendChild(window.overgo.el("option", { value: id, text }));
  }

  // datasetPicker: the registered datasets holding the control's format, by name; the value is the dataset's
  // identity. (The format is the control's own declaration: media names an artifact slot's file kind.)
  function datasetPicker(control) {
    const { api, el, fmt, friendlyError } = window.overgo;
    const placeholder = el("option", { value: "", text: "select", disabled: control.required, selected: true });
    const select = el("select", { class: "text", "aria-label": control.label || control.role || control.name.replace(/_/g, " ") }, placeholder);
    api.get("/datasets").then((catalog) => {
      const offered = (catalog.datasets || []).filter((entry) => entry.available && (entry.formats || []).includes(control.format));
      for (const entry of offered) offerDataset(select, entry.dataset, entry.name + " · " + fmt.grouped(entry.files) + " files");
      if (!offered.length && select.options.length === 1) placeholder.text = "none registered: import one in the Library";
    }).catch((err) => { placeholder.text = err.status === 404 ? "none registered: import one in the Library" : friendlyError(err); });
    return select;
  }

  // controlInputs renders a capability's declared controls into host: one
  // input per control, typed by the declaration; the returned map binds each
  // control name to its declaration and input. The generation tabs and the
  // front page's generation modes render from the same declaration.
  // An object or a list control is set part by part: an object field by field (a MOSS section's schedule), a list item
  // by item (the adapters a section stacks).
  const setPartByPart = (control) => control.type === "object" || control.type === "list";
  // controlLabel: the name a page shows a control by.
  const controlLabel = (control) => control.label || control.role || control.name.replace(/_/g, " ");

  // controlInputs renders a capability's declared controls into host: one
  // input per control, typed by the declaration; the returned map binds each
  // control name to its declaration and input. The generation tabs and the
  // front page's generation modes render from the same declaration. An
  // object's fields render through it too (nested), with no disclosure or
  // chips of their own.
  window.overgo.controlInputs = function (host, controls, nested, media) {
    const el = window.overgo.el;
    const fields = new Map();
    const advanced = el("details", { class: "advanced-controls" }, el("summary", { text: "Advanced options" }));
    // A group of tuning behind the disclosure (a MOSS request's sampling) is a part of it of its own, made where its
    // first control stands (moss-page/groups).
    const groups = new Map();
    const groupOf = (name) => {
      if (!groups.has(name)) {
        const grid = el("div", { class: "control-grid" });
        advanced.appendChild(el("fieldset", { class: "control-group advanced-group", "data-group": name }, el("legend", { text: name }), grid));
        groups.set(name, grid);
      }
      return groups.get(name);
    };
    host.replaceChildren();
    for (const control of controls || []) {
      const input = controlInput(control);
      fields.set(control.name, { control, input });
      const slot = artifactSlot(control, input, fields);
      let target = host;
      const primary = control.required || geometryControls.has(control.name) || ["prompt", "class", "source", "section"].includes(control.role || control.name);
      if (!nested && (media ? !primary : control.advanced && !control.required)) {
        const group = control.group || (media && ["adapter", "adapters", "adapter_strength"].includes(control.name) && "LoRA");
        target = group ? groupOf(group) : advanced;
      }
      const part = setPartByPart(control) ? input : window.overgo.field(controlLabel(control), input, slot);
      if (media) {
        part.dataset.setting = control.name;
        if (control.role === "section" || slot && !control.required) part.classList.add("media-optional");
      }
      target.appendChild(part);
      if (control.help) target.appendChild(el('details', { class: 'control-help' }, el('summary', { text: 'About ' + controlLabel(control) }), el('p', { class: 'note', text: control.help })));
    }
    if (nested) return fields;
    const chips = presetChips(fields);
    if (chips) host.appendChild(chips);
    if (media || advanced.children.length > 1) host.appendChild(advanced);
    choiceShows(fields, host);
    presetSettings(fields);
    // A canvas of boxes takes the picture's shape, its width and height as set or as declared, as they change.
    const width = fields.get("width"), height = fields.get("height");
    const canvases = [...host.querySelectorAll(".box-canvas")];
    if (canvases.length && width && height) {
      const side = (field) => Number(field.input.value || field.input.placeholder);
      const shape = () => { for (const canvas of canvases) canvas.shape(side(width), side(height)); };
      for (const name of ["input", "change"]) host.addEventListener(name, shape);
      shape();
    }
    return fields;
  };

  // Simple and advanced share the same live inputs. Closing the drawer changes only what is visible.
  window.overgo.mediaSettings = function (host, fields, review) {
    const drawer = host.querySelector(".advanced-controls"), summary = drawer.querySelector("summary");
    const { action, el } = window.overgo;
    const resets = new Map();
    const valueOf = control => control.bounds?.default ?? control.default;
    const mode = el("span", { class: "note" });
    const count = el("span");
    summary.append(count, mode);
    const label = () => { mode.textContent = drawer.open ? "Simple mode" : "Open in workbench"; };
    drawer.addEventListener("toggle", label);
    label();
    const reset = (field) => {
      const { control } = field;
      const preset = fields.get("preset");
      const defaulted = geometryControls.has(control.name) || control.required ||
        Object.hasOwn(preset?.control.settings?.[preset.input.value] || {}, control.name);
      setPart(field, defaulted ? valueOf(control) : "");
      field.input.dispatchEvent(new Event("change", { bubbles: true }));
    };
    const all = action("quiet", { text: "Reset all", type: "button", onclick: () => {
      // Release preset-provided values before clearing the individual overrides.
      if (fields.has("preset")) reset(fields.get("preset"));
      for (const [name, field] of fields) if (name !== "preset" && resets.has(field)) reset(field);
    } });
    summary.after(all);
    function offer(field) {
      const { control, input } = field;
      const part = controlElement(field);
      if (control.shape) {
        const { width, height, min_frames, max_frames, step, rate } = control.shape;
        const length = min_frames ? " · " + min_frames + "–" + max_frames + " frames by " + step + " · " + rate + " fps" : "";
        part.after(el("span", { class: "note", text: width + " × " + height + length }));
      }
      if ((control.role || control.name) === "prompt") return;
      const value = valueOf(control);
      if (input.matches("textarea") && value != null) input.placeholder = value;
      const button = action("quiet", { class: "control-reset", type: "button", text: "Reset", "aria-label": "Reset " + controlLabel(control),
        onclick: () => reset(field) });
      (setPartByPart(control) ? part.querySelector("legend") : part).append(button);
      resets.set(field, button);
      if (input.parts) for (const child of input.parts.values()) offer(child);
    }
    for (const field of fields.values()) offer(field);
    function changes() {
      review?.();
      let changedCount = 0;
      for (const [field, button] of resets) {
        const text = field.input.value;
        const changed = !field.hidden && text !== "" && text !== partText(valueOf(field.control));
        button.hidden = !changed;
        controlElement(field).classList.toggle("overridden", changed);
        if (changed && fields.get(field.control.name) === field) changedCount++;
      }
      all.disabled = !changedCount;
      const note = changedCount ? " · " + changedCount + " changed" : "";
      if (count.textContent !== note) count.textContent = note;
    }
    host.oninput = host.onchange = changes;
    changes();
  };

  // controlInput: the one input a control is set by, typed by its declaration.
  window.overgo.controlInput = controlInput;
  function controlInput(control, ...children) {
    const el = window.overgo.el;
    // A control a tab states with attributes of its own (a number's bounds, a slider, a box that carries data) is
    // made here as the rest are (page-forms/every-tab): its kind gives the element, its label its name, and what else
    // it sets is set as written, with the options or the text it is given.
    if (control.attrs) {
      const tag = control.type === "pick" ? "select" : control.type === "prose" ? "textarea" : "input";
      return el(tag, { "aria-label": control.label || null, ...control.attrs }, ...children);
    }
    if (control.type === "object") return objectInput(control);
    if (control.type === "list") return listInput(control);
    // A field the model's artifact exports values for (a voice) is a
    // choice, never a free input; a boolean is one too.
    const choices = (control.choices || []).length ? control.choices : (control.type === "boolean" ? ["true", "false"] : null);
    // A schema's field (the API tab's form, the agent editor's) and a tab's own (the Library's, a dataset's): a line of
    // text, which may be a secret or a search and may say what it takes; a list written a value a line; and a pick
    // among the options given, one of which always stands, where a choice may be left to the model.
    if (control.type === "string-list") return el("textarea", { class: "text", "aria-label": controlLabel(control), rows: "4", placeholder: "One value per line", required: control.required });
    if (control.type === "string") {
      return el("input", { class: "text", "aria-label": controlLabel(control), type: control.secret ? "password" : control.search ? "search" : "text",
        autocomplete: control.secret ? "off" : null, placeholder: control.placeholder || null, pattern: control.pattern || null,
        "data-identity-kind": control.identity_kind || null, required: control.required });
    }
    // Prose is text of several lines a person writes or pastes; a file is chosen through the browser's own picker,
    // which a control beside it opens; a check is one box of a list of them.
    if (control.type === "prose") return el("textarea", { class: "text", "aria-label": controlLabel(control), rows: String(control.rows || 4), placeholder: control.placeholder || null, required: control.required });
    if (control.type === "file") return el("input", { type: "file", hidden: true, "aria-label": controlLabel(control), accept: control.accept || null });
    if (control.type === "check") return el("input", { type: "checkbox", value: control.value });
    if (control.type === "pick") {
      return el("select", { class: "text", "aria-label": controlLabel(control) }, ...(control.options || []).map(([value, text]) => el("option", { value, text })));
    }
    if (picksDataset(control)) return datasetPicker(control);
    if (choosesPicture(control)) return pictureValue();
    if (choices) {
      return el("select", { class: "text", "aria-label": controlLabel(control) },
        // A field left unset is given the default its control declares where the request is taken in, or the model's
        // own where it declares none (moss-page/faults).
        el("option", { value: "", text: control.required ? "select" : control.default ? "default (" + control.default + ")" : "model's default", disabled: control.required, selected: true }),
        // A choice the declaration names plainly (a MOSS Ultra section) is offered by that name, its value the choice.
        ...choices.map((choice) => el("option", { value: choice, text: (control.names && control.names[choice]) || choice })));
    }
    // A declared bound steps the field by the model's stride. Its default fills a required field and the picture's
    // geometry, which no preset chooses; in a sampling field a request may leave out it is a hint, so a request
    // carries what the person set and a preset chosen beside it is not overridden by values the person never
    // touched (SQA-340, preset-form/do).
    const bounds = control.bounds || {};
    const declared = control.bounds ? String(bounds.default) : null;
    const filled = control.required || geometryControls.has(control.name);
    return el(control.type === "text" ? "textarea" : "input", {
      class: "text", type: control.type === "integer" || control.type === "number" ? "number" : null,
      step: bounds.step || (control.type === "integer" ? "1" : "any"), required: control.required,
      value: filled ? declared : null, placeholder: filled ? null : declared,
    });
  }

  // partsValue gives a group the value a typed input has, so remembered entries and presets set and read it alike: the
  // parts set, as JSON, or empty where none is.
  function partsValue(group, read, write) {
    // A stored empty list can override the recipe's list. Keep it until a
    // person changes the entries or clears the control.
    let empty = false;
    group.addEventListener("input", event => { if (event.target !== group) empty = false; });
    Object.defineProperty(group, "value", {
      get() { const value = read(); return value === null ? (empty ? "[]" : "") : JSON.stringify(value); },
      set(text) {
        let value = null;
        try { value = text ? JSON.parse(text) : null; } catch (_) { /* a malformed entry sets nothing */ }
        empty = Array.isArray(value) && !value.length;
        write(value);
      },
    });
    return group;
  }

  // partText is a value the request holds as its input shows it: an object or a list as JSON, a scalar as its text.
  const partText = (value) => value === undefined || value === null ? "" : (typeof value === "object" ? JSON.stringify(value) : String(value));

  // setPart sets one part's input to a value the request holds; a value a choice does not offer is left unset.
  function setPart(field, value) {
    const text = partText(value);
    field.input.value = field.control.choices?.length && text && !field.control.choices.includes(text) ? "" : text;
  }

  // choiceShows: a choice control that declares the controls each of its choices shows (a MOSS prompt mode: the prompt
  // and negative as written or enhanced, the layout for the builder) shows the chosen one's alone, its declared default
  // where none is chosen; a control hidden so is not sent (controlValues), so the request is the chosen mode's
  // (moss-prompt-mode). A MOSS section shows the fields it runs that another does not alike (moss-page/groups), and a
  // group of tuning shows while a control in it does.
  function choiceShows(fields, host) {
    for (const [, field] of fields) {
      const shows = field.control.shows;
      if (!shows) continue;
      const governed = new Set(Object.values(shows).flat());
      // A setting common to all choices (the negative prompt) keeps its
      // place when a different input replaces the prompt.
      const changes = name => Object.values(shows).some(names => !names.includes(name));
      const apply = () => {
        const shown = shows[field.input.value || field.control.default || ""];
        for (const name of governed) {
          const other = fields.get(name);
          if (!other) continue;
          other.hidden = !!shown && !shown.includes(name);
          controlElement(other).hidden = other.hidden;
        }
        if (shown) takePlaces(shown.filter(changes).map((name) => fields.get(name)).filter(Boolean), [...governed].map((name) => fields.get(name)).filter((other) => other && other.hidden));
        for (const group of host.querySelectorAll(".advanced-group")) {
          group.hidden = ![...group.querySelector(".control-grid").children].some((part) => !part.hidden && !part.matches(".control-help"));
        }
      };
      field.input.addEventListener("change", apply);
      field.input.addEventListener("input", apply);
      // A value set with no event (a remembered entry restored) shows what it chooses through this (rememberedControls).
      field.showChosen = apply;
      apply();
    }
  }

  // controlElement: what a control stands as in the form, its label or its group.
  const controlElement = (field) => field.input.closest("label.control") || field.input;

  // takePlaces: a field a choice shows from behind the disclosure, in place of one the choice hides from the form, takes
  // that one's place: the builder's layout where the prompt was, a depth section's control where the picture was.
  function takePlaces(shown, hidden) {
    const replaced = hidden.find((field) => !controlElement(field).closest(".advanced-controls"));
    if (!replaced) return;
    for (const field of shown) {
      if (controlElement(field).closest(".advanced-controls")) controlElement(replaced).before(controlElement(field));
    }
  }

  // presetSettings: choosing a preset sets each control it fills to its value (a MOSS Ultra section's steps, schedule,
  // denoise, adapters and size) and returns what the preset chosen before it filled, and the person left as it was, to
  // what it held before any preset (a size its declared default), so the page shows what a preset runs; the request
  // still names the preset for what no control offers.
  function presetSettings(fields) {
    const preset = fields.get("preset");
    const settings = preset && preset.control.settings;
    if (!settings) return;
    let filled = {};
    const before = new Map();
    // presetFilled: the field still holds what the last preset filled, not what a person set.
    const presetFilled = (name, field) => Object.hasOwn(filled, name) && field.input.value === partText(filled[name]);
    preset.input.addEventListener("change", () => {
      const chosen = settings[preset.input.value] || {};
      for (const [name, field] of fields) {
        if (name === "preset") continue;
        if (Object.hasOwn(chosen, name)) {
          // What a person set is kept at each choice of a preset, so its release gives back the latest (SQA-462).
          if (!presetFilled(name, field)) before.set(name, field.input.value);
          setPart(field, chosen[name]);
        } else if (presetFilled(name, field)) field.input.value = before.get(name) ?? "";
      }
      filled = chosen;
    });
  }

  // objectInput: an object control's fields, a group of controls of their own.
  function objectInput(control) {
    const el = window.overgo.el;
    const host = el("div", { class: "control-grid" });
    const group = el("fieldset", { class: "control-group", "data-control": control.name }, el("legend", { text: controlLabel(control) }), host);
    const fields = window.overgo.controlInputs(host, control.fields, true);
    group.parts = fields;
    return partsValue(group, () => { const { input } = window.overgo.controlValues(fields); return Object.keys(input).length ? input : null; },
      (value) => { for (const [name, field] of fields) setPart(field, value ? value[name] : null); });
  }

  // csvRows: the rows of a table held as comma-separated text, each a list of its cells; a cell in double quotes may
  // hold commas, line ends and a doubled quote, as the format writes them.
  function csvRows(text) {
    const rows = [];
    let row = [], cell = "", quoted = false;
    for (let index = 0; index < text.length; index++) {
      const letter = text[index];
      if (quoted) {
        if (letter !== '"') cell += letter;
        else if (text[index + 1] === '"') { cell += '"'; index++; }
        else quoted = false;
      } else if (letter === '"') quoted = true;
      else if (letter === ",") { row.push(cell); cell = ""; }
      else if (letter === "\n") { row.push(cell.replace(/\r$/, "")); rows.push(row); row = []; cell = ""; }
      else cell += letter;
    }
    if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
    return rows;
  }
  // The Generate tab reads a pasted table by the same rows (page-data/table).
  window.overgo.csvRows = csvRows;

  // numbersInput: a list of numbers is one box a person pastes or types them into, with spaces, commas or line ends
  // between (a series to forecast, page-data/forecast): a row a number, as other lists are set, is no way to give a
  // hundred of them. The line under the box says how many it holds, or the first entry that is no number, and a box
  // with such an entry sets nothing.
  function numbersInput(control) {
    const el = window.overgo.el;
    const box = controlInput({ type: "prose", label: controlLabel(control), rows: 4, placeholder: "Numbers, with spaces, commas or lines between" });
    const note = el("span", { class: "note", role: "status" });
    const read = () => {
      const entries = box.value.split(/[\s,;]+/).filter(Boolean), values = entries.map(Number);
      return { values, wrong: entries.find((entry, index) => !Number.isFinite(values[index])) };
    };
    box.addEventListener("input", () => {
      const { values, wrong } = read();
      note.textContent = wrong !== undefined ? wrong + " is not a number" : values.length ? values.length + (values.length === 1 ? " number" : " numbers") : "";
    });
    // The numbers may be taken from a column of a registered table: the first file of a dataset held as CSV, its first
    // row the columns' names. They go into the box, where they are changed as pasted numbers are. The choice stands
    // only where the store holds such a dataset.
    const from = controlInput({ type: "pick", label: "Dataset to take the " + controlLabel(control) + " from", options: [["", "From a dataset's column"]] });
    const column = controlInput({ type: "pick", label: "Column to take the " + controlLabel(control) + " from", options: [] });
    from.hidden = column.hidden = true;
    let table = null;
    window.overgo.api.get("/datasets").then((catalog) => {
      for (const entry of (catalog.datasets || []).filter((held) => held.available && (held.formats || []).includes("csv"))) from.appendChild(el("option", { value: entry.name, text: entry.name }));
      from.hidden = from.options.length === 1;
    }, () => { /* a store with no datasets offers none */ });
    from.addEventListener("change", async () => {
      column.hidden = true;
      table = null;
      if (!from.value) return;
      try {
        const preview = await window.overgo.api.post("/datasets/preview", { name: from.value, position: 0, limit: 1 });
        const rows = csvRows((((preview.examples || [])[0] || {}).values || []).map((value) => value.text || "").join(""));
        table = { names: rows[0] || [], rows: rows.slice(1) };
        column.replaceChildren(el("option", { value: "", text: "Choose a column" }), ...table.names.map((name, index) => el("option", { value: String(index), text: name })));
        column.hidden = false;
      } catch (err) { note.textContent = window.overgo.friendlyError(err); }
    });
    column.addEventListener("change", () => {
      if (!table || column.value === "") return;
      box.value = table.rows.map((row) => (row[Number(column.value)] || "").trim()).filter(Boolean).join("\n");
      box.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const group = el("fieldset", { class: "control-group control-list", "data-control": control.name }, el("legend", { text: controlLabel(control) }), box,
      el("div", { class: "row" }, from, column), note);
    return partsValue(group, () => { const { values, wrong } = read(); return values.length && wrong === undefined ? values : null; },
      (value) => { box.value = Array.isArray(value) ? value.join("\n") : ""; box.dispatchEvent(new Event("input")); });
  }

  // listInput: a list control's items, rows a person adds and removes, each the item's control; a list of boxes on the
  // picture is drawn and drawn on besides (boxEditor). A list of numbers is one box of them (numbersInput).
  function listInput(control) {
    const el = window.overgo.el;
    if (control.item && control.item.type === "number") return numbersInput(control);
    const item = { ...control.item, name: control.name };
    const rows = el("div", { class: "control-items" });
    const inputs = [];
    const values = () => inputs.map((input) => partValue(item, input.value)).filter((value) => value !== undefined);
    const changed = () => rows.dispatchEvent(new Event("change", { bubbles: true }));
    const add = (value) => {
      const input = controlInput(item);
      // An item's input stands in no label of its own, so it is named for its list.
      if (!setPartByPart(item)) input.setAttribute("aria-label", controlLabel(control));
      const row = el("div", { class: "control-item" }, input, overgo.action("secondary", { type: "button", text: "Remove", "aria-label": "Remove " + controlLabel(control), onclick: () => {
        inputs.splice(inputs.indexOf(input), 1); row.remove(); changed();
      } }));
      setPart({ control: item, input }, value);
      inputs.push(input);
      rows.appendChild(row);
    };
    const group = el("fieldset", { class: "control-group control-list", "data-control": control.name }, el("legend", { text: controlLabel(control) }), rows,
      overgo.action("secondary", { type: "button", text: "Add", "aria-label": "Add " + controlLabel(control), onclick: () => { add(null); changed(); } }));
    const editor = boxItem(control.item) ? boxEditor(values, (box) => { add(box); changed(); }) : null;
    if (editor) {
      group.insertBefore(editor, rows);
      for (const name of ["input", "change"]) group.addEventListener(name, editor.draw);
    }
    return partsValue(group, () => { const held = values(); return held.length ? held : null; },
      (value) => { inputs.length = 0; rows.replaceChildren(); for (const entry of Array.isArray(value) ? value : []) add(entry); if (editor) editor.draw(); });
  }

  // boxItem says a list's items are boxes on the picture, each a corner and an extent as shares of its canvas (a MOSS
  // layout's regions, as the MOSS Ultra workflow's prompt builder draws them), which a page draws on.
  const boxItem = (item) => item.type === "object" && ["x", "y", "w", "h"].every((name) => (item.fields || []).some((field) => field.name === name));

  // boxEditor: a list's boxes on a canvas of the picture's shape, each numbered as its row; dragging across the canvas
  // adds a box, its corner and extent as shares of the canvas to three places, as the builder's 0-1000 grid holds them.
  // shape(width, height) gives the canvas the picture's shape.
  function boxEditor(boxes, add) {
    const el = window.overgo.el;
    const canvas = el("div", { class: "box-canvas", role: "application", "aria-label": "Draw a region" });
    const place = (node, box) => Object.assign(node.style, { left: box.x * 100 + "%", top: box.y * 100 + "%", width: box.w * 100 + "%", height: box.h * 100 + "%" });
    canvas.draw = () => canvas.replaceChildren(...boxes().map((box, index) => {
      const drawn = el("div", { class: "box", text: String(index + 1) });
      place(drawn, box);
      return drawn;
    }));
    canvas.shape = (width, height) => { canvas.style.aspectRatio = width > 0 && height > 0 ? width + " / " + height : ""; };
    const share = (event) => {
      const bounds = canvas.getBoundingClientRect();
      return [Math.min(Math.max((event.clientX - bounds.left) / bounds.width, 0), 1), Math.min(Math.max((event.clientY - bounds.top) / bounds.height, 0), 1)];
    };
    const round = (value) => Math.round(value * 1000) / 1000;
    const spanned = (from, to) => ({ x: round(Math.min(from[0], to[0])), y: round(Math.min(from[1], to[1])), w: round(Math.abs(to[0] - from[0])), h: round(Math.abs(to[1] - from[1])) });
    let from = null, drawing = null;
    canvas.addEventListener("pointerdown", (event) => {
      from = share(event);
      drawing = el("div", { class: "box drawing" });
      canvas.appendChild(drawing);
      if (canvas.setPointerCapture && event.isPrimary) try { canvas.setPointerCapture(event.pointerId); } catch (_) { /* a synthetic pointer holds no capture */ }
    });
    canvas.addEventListener("pointermove", (event) => { if (from) place(drawing, spanned(from, share(event))); });
    canvas.addEventListener("pointerup", (event) => {
      if (!from) return;
      const box = spanned(from, share(event));
      from = null;
      drawing.remove();
      if (box.w > 0 && box.h > 0) add(box);
    });
    canvas.draw();
    return canvas;
  }

  // partValue is a control's entry as the request holds it: nothing where it is empty, a boolean, a number, an object
  // or a list as typed, text as it is.
  function partValue(control, text) {
    if (text === "") return undefined;
    if (control.type === "boolean") return text === "true";
    if (control.type === "integer" || control.type === "number") return Number(text);
    if (setPartByPart(control)) return JSON.parse(text);
    return text;
  }

  // geometryControls are the bounded fields that size the picture or clip, which its declared default fills: a request
  // without them names no size (a layout prompt's canvas read 0 x 0, an oscillator's clip at scale 0 was refused, the
  // model-journey lane on 2026-11-17), and the chips below set the picture's and the clip's.
  const geometryControls = new Set(["width", "height", "frames", "scale"]);

  // Presets derived from declared bounds alone: aspect ratios keep the default's pixel area over the
  // width and height strides; durations take whole seconds at the frame count's declared rate.
  const aspectPresets = window.overgo.aspectPresets = [["1:1", 1, 1], ["4:3", 4, 3], ["3:2", 3, 2], ["16:9", 16, 9], ["9:16", 9, 16]];
  const durationPresets = [1, 2, 3, 5];
  function presetChips(fields) {
    const el = window.overgo.el;
    const bounded = (name) => { const field = fields.get(name); return field && field.control.bounds && field.control.bounds.step ? field : null; };
    const snap = (field, value) => { const { default: base, step } = field.control.bounds; return base + Math.round((value - base) / step) * step; };
    const chip = (text, apply) => overgo.action("chip", { type: "button", text, onclick(event) {
      apply();
      event.currentTarget.dispatchEvent(new Event("input", { bubbles: true }));
    } });
    const width = bounded("width"), height = bounded("height"), frames = bounded("frames");
    const chips = [];
    if (width && height) {
      const area = width.control.bounds.default * height.control.bounds.default;
      chips.push(...aspectPresets.map(([text, horizontal, vertical]) => chip(text, () => {
        const w = snap(width, Math.sqrt(area * horizontal / vertical)); width.input.value = w; height.input.value = snap(height, area / w);
      })));
    }
    if (frames && frames.control.bounds.rate) chips.push(...durationPresets.map((seconds) => chip(seconds + " s", () => { frames.input.value = snap(frames, seconds * frames.control.bounds.rate); })));
    return chips.length ? el("div", { class: "preset-chips", role: "group", "aria-label": "Presets" }, ...chips) : null;
  }

  // choosesPicture says an artifact slot takes a picture or clip (a MOSS picture, its depth map, a question's image,
  // or a video clip source), which a page has chosen, never typed (moss-page/pictures, video-page/edit-clip).
  const choosesPicture = (control) => control.type === "artifact" && (control.media === "image" || control.media === "video");

  // artifactSlot: what stands beside an artifact slot's input, a media chooser or the store's recent files of the
  // slot's kind; nothing beside any other control.
  function artifactSlot(control, input, fields) {
    if (control.type !== "artifact") return null;
    return choosesPicture(control) ? pictureChooser(control, input, fields) : intakeStrip(control, input);
  }

  // Describe (page-pictures/describe): a model that reads pictures writes what a chosen picture shows into its form's
  // prompt, as a draft the person edits, where the prompt had been typed from nothing beside the picture. The
  // question it is asked is this one, and the model is the store's registered one for a question about a picture,
  // read once a page. The question says what a picture shows and nothing of prompts or generators: asked for "a prompt
  // for an image generator", a real model answered with the request's own words, and asked this it describes the
  // picture (page-close/real-use). A paragraph is longer than the answer a model gives by default, a sentence's
  // worth of tokens, which cut the description off in the middle of one; describeBudget is the paragraph's.
  const describeQuestion = "Describe this picture in one paragraph: its subject, its setting, its light and its style.";
  const describeBudget = 192;
  let pictureReaderFound = null;
  function pictureReader() {
    if (!pictureReaderFound) {
      pictureReaderFound = window.overgo.api.get("/generation/capabilities").then(
        (choices) => (Array.isArray(choices) ? choices : []).find((choice) => choice.task === "vqa" && !choice.refusal) || null,
        () => { pictureReaderFound = null; return null; });
    }
    return pictureReaderFound;
  }
  // The Datasets tab asks the same model for a caption of each picture of a set (page-teach/caption-pictures).
  window.overgo.pictureReader = pictureReader;

  // pictureValue: the input a picture slot holds its chosen picture's stored identity in, never shown or typed; any
  // setting of it, by its chooser, a preset, a remembered entry or an attachment routed to it, says so to the chooser.
  function pictureValue() {
    const input = window.overgo.el("input", { type: "hidden" });
    const native = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
    Object.defineProperty(input, "value", {
      get() { return native.get.call(input); },
      set(id) { native.set.call(input, id); input.dispatchEvent(new Event("picture")); },
    });
    return input;
  }

  // pictureChooser: a picture or clip slot's chooser: the chosen media preview, a file uploaded or dropped on it,
  // stored and named by its identity (with last-of-two race guard), and the store's recent files (intakeStrip).
  function pictureChooser(control, input, fields) {
    const { el, api, contentURL, fmt, friendlyError } = window.overgo;
    const isImage = control.media === "image";
    const noun = isImage ? "picture" : "clip";
    const name = controlLabel(control);
    const shown = el("div", { class: "picture-chosen" });
    const note = el("span", { class: "note", role: "status" });
    const file = el("input", { type: "file", accept: isImage ? "image/*" : "video/*,image/gif", hidden: true, "aria-label": "Upload the " + name });
    const choose = (id) => { input.value = id; input.dispatchEvent(new Event("change", { bubbles: true })); };
    const upload = overgo.action("secondary", { type: "button", text: "Upload", "aria-label": "Upload the " + name, onclick: () => file.click() });
    const clear = overgo.action("secondary", { type: "button", text: "Clear", "aria-label": "Clear the " + name, onclick: () => choose("") });
    // Describe stands where the form has a prompt to write into, a picture is chosen and a model reads pictures.
    const promptOf = () => { const held = fields && fields.get("prompt"); return held && held.control.type === "text" ? held.input : null; };
    let reads = false, describing = null;
    const describe = overgo.action("secondary", { type: "button", text: "Describe", hidden: true, "aria-label": "Describe the " + name + " into the prompt", onclick: async () => {
      const prompt = promptOf(), reader = await pictureReader();
      if (!prompt || !reader || !input.value || describing) return;
      const halt = describing = new AbortController();
      describe.disabled = true; note.textContent = "Describing the picture…";
      try {
        // The budget is asked for where the model's request takes one; a request names no field its model does not declare.
        const budgeted = (reader.controls || []).some((control) => control.name === "max_tokens");
        const text = await overgo.answered(reader, { image: input.value, question: describeQuestion, ...(budgeted ? { max_tokens: describeBudget } : {}) }, halt.signal);
        note.textContent = text ? "" : "The model gave no description.";
        if (!text) return;
        prompt.value = prompt.value.trim() ? prompt.value.replace(/\s*$/, "") + "\n" + text : text;
        prompt.dispatchEvent(new Event("input", { bubbles: true }));
        prompt.focus();
      } catch (err) { note.textContent = friendlyError(err); }
      finally { describing = null; describe.disabled = false; }
    } });
    if (isImage) pictureReader().then((reader) => { reads = !!reader; draw(); });
    const draw = () => {
      clear.hidden = !input.value;
      describe.hidden = !isImage || !input.value || !reads || !promptOf();
      if (!input.value) {
        shown.replaceChildren(el("span", { class: "note", text: "None chosen: upload one, drop one here, or pick a recent one" }));
        return;
      }
      if (isImage) {
        shown.replaceChildren(el("img", { src: contentURL(input.value), alt: "The " + name + " chosen", class: "picture-thumb", title: input.value }));
      } else {
        shown.replaceChildren(el("span", { class: "mono clip-chosen", title: input.value, text: fmt.shortID(input.value) }));
      }
    };
    // store keeps an uploaded file and chooses it, unless a later choice was made in the slot while it was stored: a
    // media item picked, which changes the slot, or another upload begun, which counts past it. The later choice stays
    // (SQA-489, SQA-492: two uploads begun on one value had both read it unchanged, so the first to finish was chosen
    // and the last dropped was not). Either way the recent files relist with it.
    let uploads = 0;
    const store = async (picked) => {
      const validType = picked && (isImage ? picked.type.startsWith("image/") : picked.type.startsWith("video/") || picked.type === "image/gif");
      if (!validType) { note.textContent = isImage ? "Upload or drop a picture file" : "Upload or drop a video or GIF clip"; return; }
      note.textContent = "Storing " + picked.name + "…";
      const asked = input.value, mine = ++uploads;
      try {
        const stored = await api.upload("/artifacts/intake", picked);
        if (input.value === asked && uploads === mine) {
          note.textContent = "";
          choose(stored.id);
        } else note.textContent = picked.name + " is stored, and the " + noun + " chosen meanwhile stays chosen";
        input.dispatchEvent(new CustomEvent("intake", { bubbles: true, detail: { id: stored.id, media: control.media, mime: picked.type, name: picked.name } }));
      } catch (err) { note.textContent = friendlyError(err); }
    };
    input.storePicture = store;
    file.addEventListener("change", () => { store(file.files[0]); file.value = ""; });
    const chooser = el("div", { class: "picture-chooser" }, shown, el("div", { class: "row" }, upload, clear, describe, note), file, intakeStrip(control, input));
    // A click on the thumbnail or around it chooses nothing: the label holding the chooser would pass it to Upload.
    chooser.addEventListener("click", (event) => { if (!event.target.closest("button, input")) event.preventDefault(); });
    chooser.addEventListener("dragover", (event) => { event.preventDefault(); chooser.classList.add("dropping"); });
    chooser.addEventListener("dragleave", () => chooser.classList.remove("dropping"));
    chooser.addEventListener("drop", (event) => { event.preventDefault(); chooser.classList.remove("dropping"); store(event.dataTransfer && event.dataTransfer.files[0]); });
    input.addEventListener("picture", draw);
    draw();
    return chooser;
  }

  // intakeStrip: the store's recent stored files of the slot's media kind (attachments the
  // composer stored, media that came out of a capability), one click filling the slot.
  function intakeStrip(control, input) {
    const el = window.overgo.el;
    const strip = el("div", { class: "intake-strip", role: "group", "aria-label": "Recent " + (control.media || "stored files") });
    const kind = control.media ? control.media + "/" : "";
    const load = () => window.overgo.api.get("/artifacts?kind=file&newest=1&media=" + encodeURIComponent(kind) + "&limit=" + window.overgo.intakeStripLimit).then((listed) => {
      strip.replaceChildren(...(listed.artifacts || []).filter((item) => item.payload).map((item) => {
        const id = item.descriptor.id, source = window.overgo.contentURL(id);
        const preview = item.descriptor.media_type.startsWith("image/") ? el("img", { src: source, alt: "" }) : el("span", { class: "mono", text: item.descriptor.media_type });
        return overgo.action("plain", { class: "intake-thumb", type: "button", "data-id": id, title: id, "aria-label": "use " + window.overgo.fmt.shortID(id), onclick: () => { input.value = id; input.dispatchEvent(new Event("change", { bubbles: true })); } }, preview);
      }));
    }).catch((err) => strip.replaceChildren(el("span", { class: "note", text: window.overgo.friendlyError(err) })));
    input.addEventListener("intake", load); // a fresh attachment stored into the slot relists the strip
    load();
    return strip;
  }
  // intakeStripLimit bounds the stored files a slot lists (the newest first).
  window.overgo.intakeStripLimit = 12;

  // rememberedControls: the last values a capability ran with and the reader's named presets, kept per
  // capability recipe in this browser; the declared defaults stay the fallback. Storage a browser refuses
  // (a private window) keeps nothing, and every read then answers nothing remembered.
  const rememberedPrefix = "overgo.controls.";
  function readRemembered(recipe) {
    try { return JSON.parse(localStorage.getItem(rememberedPrefix + recipe) || "null") || { presets: {} }; }
    catch (_) { return { presets: {} }; }
  }
  function writeRemembered(recipe, kept) {
    try { localStorage.setItem(rememberedPrefix + recipe, JSON.stringify(kept)); } catch (_) { /* storage refused */ }
  }
  window.overgo.rememberedControls = {
    last: (recipe) => readRemembered(recipe).last || null,
    remember(recipe, values) { const kept = readRemembered(recipe); kept.last = values; writeRemembered(recipe, kept); },
    presets: (recipe) => readRemembered(recipe).presets || {},
    savePreset(recipe, name, values) { const kept = readRemembered(recipe); kept.presets = { ...(kept.presets || {}), [name]: values }; writeRemembered(recipe, kept); },
    // values: the fields' settings as typed; an artifact slot holds one turn's input, not a setting.
    values: (fields) => Object.fromEntries([...fields].filter(([, field]) => field.control.type !== "artifact").map(([name, field]) => [name, field.input.value])),
    // apply: values onto the fields as a request holds them (an object or a list as JSON, a remembered entry's text as
    // it is); a value a choice no longer offers is left unset. What each choice shows then follows the restored choice,
    // as choosing it by hand does, so a remembered builder run shows and sends its layout and a depth preset its
    // control (SQA-485).
    apply(fields, values) {
      if (!values) return;
      for (const [name, field] of fields) {
        if (!Object.hasOwn(values, name)) continue;
        const value = partText(values[name]);
        // A dataset's name may not have arrived yet: its identity stands in until it does.
        if (picksDataset(field.control) && value) offerDataset(field.input, value, window.overgo.fmt.shortID(value));
        setPart(field, values[name]);
      }
      for (const [, field] of fields) if (field.showChosen) field.showChosen();
    },
  };

  // presetControls: the settings a person saved for the capability, by name, beside its controls: choosing one fills
  // the fields, and Save settings keeps the current entries under a name. They are named apart from a model's own preset
  // control, which the page had shown beside them under the same name (moss-page/faults).
  window.overgo.presetControls = function (recipe, fields) {
    const el = window.overgo.el;
    const remembered = window.overgo.rememberedControls;
    const choose = el("select", { class: "text w-auto", "aria-label": "saved settings" });
    const name = el("input", { class: "text", type: "text", "aria-label": "Name for these settings", placeholder: "Name for these settings" });
    function list() {
      choose.replaceChildren(el("option", { value: "", text: "Saved settings" }), ...Object.keys(remembered.presets(recipe)).sort().map((preset) => el("option", { value: preset, text: preset })));
    }
    choose.addEventListener("change", () => { if (choose.value) remembered.apply(fields, remembered.presets(recipe)[choose.value]); });
    const save = overgo.action("secondary", { type: "button", text: "Save settings", onclick: () => {
      const label = name.value.trim();
      if (!label) { name.focus(); return; }
      remembered.savePreset(recipe, label, remembered.values(fields));
      name.value = "";
      list();
      choose.value = label;
    } });
    list();
    return el("span", { class: "row presets" }, choose, name, save);
  };

  // controlValues reads the typed inputs back as the request's fields, names the required ones left empty, and refuses a
  // whole number the browser cannot carry exactly: past 2^53 a JSON number arrives rounded, so a seed pasted from a run
  // would silently draw another picture.
  window.overgo.controlValues = function (fields) {
    const input = {};
    const missing = new Set();
    let refused = "", refusal = "";
    for (const [name, field] of fields) {
      // A control the chosen mode hides is not the request's (choiceShows).
      if (field.hidden) continue;
      const value = field.input.value;
      if (value === "") { if (field.control.required) missing.add(name); continue; }
      if (field.control.type === "integer" && !Number.isSafeInteger(Number(value))) {
        if (!refused) { refused = name; refusal = name + " must be a whole number from " + Number.MIN_SAFE_INTEGER + " to " + Number.MAX_SAFE_INTEGER; }
        continue;
      }
      input[name] = partValue(field.control, value);
    }
    return { input, missing, refused, refusal };
  };

  function schemaForm(schema, initial) {
    const overgo = window.overgo;
    const { el } = overgo;
    const root = el("form", { class: "schema-form" });
    const controls = new Map();
    let baseline = JSON.stringify(initial || {});

    function readField(field, input) {
      if (input.value === "") return undefined;
      if (field.type === "string-list") return input.value.split("\n").map((item) => item.trim()).filter(Boolean);
      return input.value;
    }

    function value() {
      const result = {};
      for (const [name, control] of controls) { const current = readField(control.field, control.input); if (current !== undefined) result[name] = current; }
      return result;
    }

    for (const field of schema.fields || []) {
      const input = controlInput({ ...field, type: field.type === "string-list" ? "string-list" : "string" });
      const supplied = initial && initial[field.name];
      if (Array.isArray(supplied)) input.value = supplied.join("\n");
      else if (supplied !== undefined && supplied !== null) input.value = String(supplied);
      const host = overgo.field(field.label, input);
      controls.set(field.name, { field, input });
      root.appendChild(host);
    }

    function validate() {
      if (!root.checkValidity()) return false;
      for (const control of controls.values()) {
        if (control.field.type === "string-list" && control.field.minimum_items &&
            (readField(control.field, control.input) || []).length < control.field.minimum_items) return false;
      }
      return true;
    }

    function dirty() { return JSON.stringify(value()) !== baseline; }
    function markSaved() { baseline = JSON.stringify(value()); }
    function beforeUnload(event) { if (!dirty()) return; event.preventDefault(); event.returnValue = ""; }
    window.addEventListener("beforeunload", beforeUnload);

    return {
      element: root, value, validate, dirty, markSaved,
      dispose() { window.removeEventListener("beforeunload", beforeUnload); },
    };
  }

  window.overgo.schemaForm = schemaForm;
})();
