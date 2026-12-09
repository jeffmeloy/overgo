/* The model pill and its picker: which model serves, shown on every page, the task's own model beside it on the chat
   tab, and the dialog that lists the servable models and swaps the served one. It is the shell's, a file of its own
   that the page lists after boot.js, and it adds what other files call to window.overgo as it runs. */
(function () {
  "use strict";
  const { el, action, errorBanner, friendlyError } = window.overgoParts;
  const { api, shell } = window.overgo;
  const { bytes, grouped } = window.overgo.fmt;
  const MODEL_STORAGE = "overgo.model"; // the last model this browser chose to serve
  // The picker's timers: a library field's focus retry, and the swap button's loading tick.
  const focusRetryMS = 50, loadingTickMS = 1000;

  // modelNames: each catalogued model's name as a person tells it apart: its file, with as many folders
  // above it as it takes when another model shares that name or the file is one shard of several.
  function modelNames(entries) {
    const path = (item) => (item.location || item.model || "").split(/[\\/]/).filter(Boolean);
    const tail = (item, depth) => path(item).slice(-depth).join("/");
    return new Map(entries.map((item) => {
      let depth = /-\d+-of-\d+\./.test(tail(item, 1)) ? 2 : 1;
      while (depth < path(item).length && entries.some((other) => other !== item && tail(other, depth) === tail(item, depth))) depth++;
      return [item.model, tail(item, depth)];
    }));
  }

  // evidenceLine: a catalog entry's committed evidence, shown by the header and the picker alike.
  function evidenceLine(item) {
    const facts = [];
    const benchmark = item.benchmark || {};
    if (benchmark.prompt_tokens_per_second_p50) facts.push(Math.round(benchmark.prompt_tokens_per_second_p50) + " prompt tok/s");
    if (benchmark.decode_tokens_per_second_p50) facts.push(Math.round(benchmark.decode_tokens_per_second_p50) + " decode tok/s");
    for (const entry of item.evals || []) if (entry.metrics && typeof entry.metrics.accuracy === "number") facts.push((entry.suite || "").replace(/^store\//, "") + " " + entry.metrics.accuracy.toFixed(2) + (entry.reproducible === false ? " (hosted)" : ""));
    return facts.join(" · ");
  }
  // memoryLines: a catalogued model's measured device memory -- its benchmark's load and peak, then the peak at
  // each prompt length its long-form run climbed -- each against the device total it ran on.
  function memoryLines(memory) {
    const of = (total) => total ? " of " + bytes(total) : "";
    const lines = [];
    if (memory.peak_bytes) lines.push("measured peak " + bytes(memory.peak_bytes) + of(memory.device_bytes) + (memory.load_bytes ? " · " + bytes(memory.load_bytes) + " after load" : "") + (memory.residency ? " · " + memory.residency : ""));
    if ((memory.context || []).length) lines.push("peak by prompt length: " + memory.context.map((point) => grouped(point.prompt_tokens) + " tokens " + bytes(point.peak_bytes)).join(" · ") + of(memory.context_device_bytes));
    return lines;
  }
  // supportTag: a catalogued model's support tier on a tag, guarded and trainable beside it, every rung and its
  // evidence in the title.
  function supportTag(support, node = el("span")) {
    const beside = support.rungs.filter((rung) => rung.held && (rung.name === "guarded" || rung.name === "trainable")).map((rung) => rung.name);
    // Registered alone reads as a caution, parity-checked as trusted; execution-verified is plain.
    node.className = "tag support-tier" + (support.tier === "registered" ? " caution" : support.tier === "parity-checked" ? " ok" : "");
    node.textContent = [support.tier, ...beside].join(" · ");
    node.title = support.rungs.map((rung) => (rung.held ? "✓ " : "✗ ") + rung.name + ": " + rung.detail).join("\n");
    return node;
  }
  // supportRungs: every rung of a model's support ladder, held or not, with the evidence behind it.
  function supportRungs(support) {
    return el("ul", { class: "support-rungs", "aria-label": "Model support" }, ...support.rungs.map((rung) =>
      el("li", { class: rung.held ? "held" : "" }, el("strong", { text: (rung.held ? "✓ " : "✗ ") + rung.name }), " " + rung.detail)));
  }

  let servedEntry = null;
  let taskModel = null;
  let servedName = 'Choose a model';
  let servedEvidence = '';
  const taskModelHost = el('span', { class: 'task-model-selector', hidden: true });
  document.getElementById('model-pill').after(taskModelHost);
  function renderModelSelection() {
    const pill = document.getElementById('model-pill');
    const chat = document.getElementById('panel-chat');
    const active = taskModel && !!chat && chat.classList.contains('active');
    pill.hidden = !!active;
    taskModelHost.hidden = !active;
    const capability = active && taskModel.capability();
    let name = servedName;
    let evidence = servedEvidence;
    if (active) {
      name = taskModel.picker.selectedOptions[0]?.textContent || 'Choose a model';
      evidence = [capability?.task, capability?.model, capability?.recipe, capability?.verification, capability?.refusal].filter(Boolean).join(' · ');
    }
    pill.textContent = servedName;
    pill.title = servedName + ' — choose a model';
    document.getElementById('model-details').textContent = name;
    document.getElementById('model-evidence').textContent = evidence;
    // The served model's support tier stands beside its pill; the details list every rung.
    const support = !active && servedEntry && servedEntry.support;
    const tier = document.getElementById('model-tier');
    tier.hidden = !support;
    if (support) supportTag(support, tier);
    document.getElementById('model-support').replaceChildren(support ? supportRungs(support) : []);
  }
  function bindTaskModel(picker, capability) {
    const binding = { picker, capability };
    taskModel = binding;
    taskModelHost.replaceChildren(picker);
    picker.addEventListener('change', renderModelSelection);
    renderModelSelection();
    return () => {
      picker.removeEventListener('change', renderModelSelection);
      if (taskModel !== binding) return;
      taskModel = null;
      taskModelHost.replaceChildren();
      renderModelSelection();
    };
  }
  let modelSwitchPending = false;
  let modelSwitchBlocked = false;
  function modelSwitching() { return modelSwitchBlocked; }
  function setModelSwitchBlocked(value) { modelSwitchBlocked = value; document.dispatchEvent(new Event("overgo-model-switch")); }
  function servedModel() { return servedEntry; }
  // showServed: what the status line read of the served model, shown on the pill.
  function showServed(name, entry, evidence) {
    servedName = name;
    servedEntry = entry;
    servedEvidence = evidence;
    renderModelSelection();
  }

  // The served model shows on every page as the banner pill; clicking it lists the servable models, and behind
  // the swap proxy choosing one swaps the serving child live while every page keeps working.
  // libraryStarters: the two ways a model enters an empty store, each a control that opens the Library tab
  // on its form (the local registration row, the hosted provider form) once the tab has mounted.
  // openLibrary: the Library tab, with focus on the field of the form a starter names once the tab has mounted.
  function openLibrary(selector) {
    location.hash = "#library";
    // The field takes focus only once its panel shows; until then the starter waits for it.
    const focus = () => {
      const field = document.querySelector(selector);
      if (field && field.getClientRects().length) field.focus();
      if (!field || document.activeElement !== field) setTimeout(focus, focusRetryMS);
    };
    focus();
  }
  function libraryStarters() {
    return [action("secondary", { text: "Add a local model", onclick: () => openLibrary("input[placeholder='model GGUF or directory on disk']") }),
      action("secondary", { text: "Declare a hosted provider", onclick: () => openLibrary("input[aria-label='provider name']") })];
  }
  function wireModelPicker() {
    const modelPill = document.getElementById("model-pill");
    if (!modelPill) return;
    let panel = null; modelPill.classList.add("clickable");
    modelPill.title = "Switch the served model";
    // close: the picker leaves after a served swap and on Escape; a click on the pill toggles it.
    const close = () => { if (panel) { panel.close(); panel.remove(); panel = null; modelPill.focus(); } };

    // swapModel routes one health probe through the swap proxy with the swap query parameter; the proxy swaps
    // the child to answer it, then the capability document is re-read and the active surface re-mounted.
    async function swapModel(item, name, button) {
      if (modelSwitchPending) return;
      modelSwitchPending = true;
      setModelSwitchBlocked(true);
      const currentPanel = panel;
      const before = window.overgo.capabilities();
      const started = Date.now();
      const chip = { id: "swap-" + name, task: "model switch " + name, state: "running", progress: {} };
      window.overgo.localOperation(chip);
      button.disabled = true;
      for (const choice of currentPanel.querySelectorAll('[data-serve]')) choice.disabled = true;
      const timer = setInterval(() => { button.textContent = "loading… " + Math.round((Date.now() - started) / 1000) + "s"; }, loadingTickMS);
      try {
        // The proxy names its serving child in the header; a server answering directly sends none and cannot swap.
        // The proxy also accounts for the swap in milliseconds ("drain=15000;stop=40;launch=800;ready=4200"): the chip names the parts that took time.
        const swapPhases = (header) => (header || "").split(";").map((part) => part.split("=")).filter(([, ms]) => Number(ms) > 0).map(([phase, ms]) => phase + " " + window.overgo.fmt.elapsed(Number(ms))).join(" · ");
        let via = null, phases = "";
        await api.get("/health?swap=" + encodeURIComponent(item.model), { onHeaders: (headers) => { via = headers.get("X-Overgo-Swap-Proxy"); phases = swapPhases(headers.get("X-Overgo-Swap-Phases")); } });
        shell.invalidateModel();
        const manifest = await api.get("/workspace/manifest");
        if (manifest.model && manifest.model.model === item.model && (!item.recipe || manifest.model.recipe === item.recipe)) {
          try { localStorage.setItem(MODEL_STORAGE, name); } catch (_) { /* storage unavailable */ }
          // Reopening history can request its original model; other switches start a fresh chain.
          const open = window.overgo.conversation();
          if (!open || open.model !== manifest.model.model) window.overgo.rememberConversation(null);
          await shell.remountActive(manifest);
          const serving = window.overgo.capabilities();
          setModelSwitchBlocked(false);
          // The served swap is the operation chip's receipt; the picker has done its work and leaves.
          const elapsed = Math.round((Date.now() - started) / 1000);
          window.overgo.localOperation(Object.assign(chip, { state: "completed", detail: "served " + modelPill.textContent + " after " + elapsed + "s" + (phases ? " (" + phases + ")" : "") +
            (serving ? " · context " + serving.context_length + " · " + Object.keys(serving.modalities || {}).filter((kind) => serving.modalities[kind]).join(", ") : "") }));
          if (panel === currentPanel) close();
          return;
        }
        if (via == null) {
          // Served directly: nothing swaps children, so the original model stays usable and a relaunch is the way.
          if (before && manifest.model && before.model === manifest.model.model && before.recipe === manifest.model.recipe) setModelSwitchBlocked(false);
          window.overgo.localOperation(Object.assign(chip, { state: "failed", failure: "the requested model was not served" }));
          const command = './overgo_gui.sh "' + (item.location || name) + '"';
          const copy = action("secondary", { text: "copy launch" });
          copy.addEventListener("click", () => navigator.clipboard.writeText(command).then(() => { copy.textContent = "copied"; }, () => { copy.textContent = "copy unavailable: select the command"; }));
          if (panel !== currentPanel) return;
          panel.replaceChildren(
            el("div", { class: "note", text: "this server runs without the swap proxy; relaunch it on the model instead" }),
            el("div", { class: "row" }, el("span", { class: "mono", text: command }), copy));
          return;
        }
        throw new Error('The server did not confirm the requested model. Choose a model again or retry loading.');
      } catch (err) {
        // A refused swap may leave the original model usable. Confirm its
        // artifact and recipe before releasing Send; an unknown model stays blocked.
        try {
          const current = await api.get("/workspace/manifest");
          if (before && current.model && before.model === current.model.model && before.recipe === current.model.recipe) {
            await shell.remountActive(current);
            setModelSwitchBlocked(false);
          }
        } catch (_) { /* choose a model again to resolve its unknown state */ }
        let message = friendlyError(err);
        if (err.code === 'resource_busy') message = 'The GPU is reserved for exclusive work. Retry after that reservation ends. Other work can share the GPU when memory fits.';
        else if (err.code === 'insufficient_memory') message = 'There is not enough free GPU memory to load this model. Choose a smaller model or free memory, then retry.';
        else if (err.code === 'model_load_failed') message = 'The model could not start. Check the server log for the load failure, then retry or choose another model.';
        window.overgo.localOperation(Object.assign(chip, { state: "failed", failure: message }));
        if (panel === currentPanel) panel.replaceChildren(errorBanner(message),
          el('details', {}, el('summary', { text: 'Technical details' }), el('div', { class: 'mono', text: err.message })),
          action("primary", { text: 'Retry loading model', onclick: event => swapModel(item, name, event.currentTarget) }),
          action("secondary", { text: "Choose model again", onclick: () => { close(); modelPill.click(); } }), action("secondary", { text: "Close", onclick: close }));
      } finally {
        modelSwitchPending = false;
        clearInterval(timer); button.textContent = "Serve";
        if (panel) for (const choice of panel.querySelectorAll('[data-serve]')) choice.disabled = false;
      }
    }

    modelPill.addEventListener("click", async () => {
      if (panel) { close(); return; }
      panel = el("dialog", { class: "card picker-card", "aria-label": "Choose a model" });
      const currentPanel = panel;
      modelPill.parentElement.appendChild(panel);
      panel.addEventListener("cancel", (event) => { event.preventDefault(); close(); });
      panel.showModal();
      panel.textContent = "loading servable models…";
      try {
        const catalog = await api.get("/catalog/models");
        if (panel !== currentPanel) return;
        // Every entry with bytes on disk that runs as text is listed: an activated one with its evidence, declared
        // task capabilities and a serve control; one nothing has verified with its state and a serve control; a stale
        // activation with the loader's reason and no control.
        const entries = (catalog.models || []).filter((item) => item.present && (item.recipe || (item.candidates || []).includes("inference")));
        const names = modelNames(entries);
        // An empty store names the two ways in; each opens the Library tab's form.
        if (!entries.length) {
          const starters = libraryStarters();
          for (const starter of starters) starter.addEventListener("click", close);
          panel.replaceChildren(el("div", { class: "note", text: "Add a local model or connect a hosted provider." }), el("div", { class: "row" }, ...starters));
          return;
        }
        let remembered = "";
        try { remembered = localStorage.getItem(MODEL_STORAGE) || ""; } catch (_) { /* storage unavailable */ }
        panel.replaceChildren(el("div", { class: "note", text: "Switch the served model; loading one can take a minute" + (remembered && remembered !== modelPill.textContent ? " · last time you served " + remembered : "") }),
          ...entries.map((item) => {
            const name = names.get(item.model);
            // Keyboard path: a focused row serves on Enter; the arrows move between rows.
            const row = el("div", { class: "row", tabindex: "0", onkeydown: (event) => {
              if (event.key === "Enter" && event.target === row) { const serve = [...row.querySelectorAll("button")].find((button) => button.textContent === "Serve"); if (serve) serve.click(); }
              else if (event.key === "ArrowDown" || event.key === "ArrowUp") { const rows = [...currentPanel.querySelectorAll(".row[tabindex]")], next = rows[rows.indexOf(row) + (event.key === "ArrowDown" ? 1 : -1)]; if (next) { event.preventDefault(); next.focus(); } }
            } }, el("span", { class: "mono", text: name }), item.support ? supportTag(item.support) : null,
              item.verification && item.verification !== "verified" ? el("span", { class: "tag", title: item.verification_reason || "It runs from its own files, and nothing has measured it.", text: item.verification }) : null);
            // What the model does and what was measured of it read on the row; its identities wait in the details.
            const does = (item.capabilities || []).map((capability) => capability.task === "inference" ? "text" : capability.task).join(", ");
            const summary = [does, evidenceLine(item)].filter(Boolean).join(" · ");
            if (summary) row.appendChild(el("span", { class: "note picker-summary", text: summary }));
            // The measured memory shows before serving: its first line on the row, the rest in the details.
            const memory = item.memory ? memoryLines(item.memory) : [];
            if (memory.length) row.appendChild(el("span", { class: "note model-memory", text: memory[0] }));
            const facts = el("details", { class: "picker-facts" }, el("summary", { text: "Details" })); row.appendChild(facts);
            for (const line of memory.slice(1)) facts.appendChild(el("span", { class: "note model-memory", text: line }));
            facts.appendChild(el("span", { class: "mono", text: item.model }));
            if (item.location) facts.appendChild(el("span", { class: "mono", text: item.location }));
            if ((item.location || "").startsWith("remote://")) facts.appendChild(el("span", { class: "tag", title: "served at a hosted provider through the relay", text: "remote" }));
            for (const capability of item.capabilities || []) facts.appendChild(el("span", { class: "tag", text: capability.task + (capability.tier && capability.tier !== "verified" ? " · " + capability.tier : "") }));
            if (item.stale) {
              facts.open = true;
              facts.appendChild(el("span", { class: "tag caution", title: item.stale, text: "unservable: " + item.stale }));
              // A keyless hosted model takes its key here; the proxy and the served child hold it in memory only, and the picker relists.
              if (item.key_environment) {
                const key = el("input", { class: "keyfield", type: "password", placeholder: item.key_environment, "aria-label": "provider key" });
                facts.append(key, action("secondary", { text: "Use key", onclick: async () => {
                  try { await api.post("/providers/key", { location: item.location, key: key.value }); if (panel === currentPanel) { close(); modelPill.click(); } } catch (err) { if (panel === currentPanel) panel.textContent = friendlyError(err); }
                } }));
              }
              return row;
            }
            // The model already serving says so in place of an offer to serve it again.
            // It is the served entry when the catalog names it, and the pill's name only when the catalog does not: a repository's weights all share one file name.
            if (servedEntry ? item.model === servedEntry.model : name === modelPill.textContent) { row.appendChild(el("span", { class: "tag ok", text: "Serving" })); return row; }
            row.appendChild(action("secondary", { text: "Serve", "data-serve": "", disabled: modelSwitchPending, onclick: (event) => swapModel(item, name, event.currentTarget) })); return row;
          }));
        const first = panel.querySelector(".row"); if (first) first.focus();
      } catch (err) { if (panel === currentPanel) panel.textContent = friendlyError(err); }
      finally {
        if (panel === currentPanel) panel.prepend(el("div", { class: "dialog-heading" }, el("h2", { text: "Choose a model" }), action("secondary", { text: "Close", onclick: close })));
      }
    });
    // Alt+M opens the picker from anywhere on the page; the first row takes focus.
    modelPill.setAttribute("aria-keyshortcuts", "Alt+M");
    document.addEventListener("keydown", (event) => { if (event.altKey && !event.ctrlKey && event.key.toLowerCase() === "m") { event.preventDefault(); modelPill.click(); } });
  }
  wireModelPicker();

  Object.assign(window.overgo, { servedModel, supportTag, supportRungs, modelNames, evidenceLine, modelSwitching, bindTaskModel, openLibrary, renderModelSelection, showServed });
})();
