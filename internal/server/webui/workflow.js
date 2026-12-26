(function () {
  "use strict";
  const subscribers = new Set();
  const latest = new Map();
  let streamController = null;
  let synchronized = false;

  function terminal(state) { return state === "completed" || state === "cancelled" || state === "failed"; }

  // The recorded JSON and form can enumerate the same schedule or adapter
  // fields in different orders. List order affects the run.
  function sameSetting(a, b) {
    if (a === b) return true;
    if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false;
    return Object.keys(a).length === Object.keys(b).length && Object.keys(a).every(key => Object.hasOwn(b, key) && sameSetting(a[key], b[key]));
  }

  function publish(name, value) {
    if (name === "operation") {
      const operations = new Map((latest.get("operation.snapshot") || []).map((item) => [item.id, item]));
      // A transition queued before a snapshot can arrive after it; a finished operation stays finished.
      const known = operations.get(value.status.id);
      if (known && terminal(known.state) && !terminal(value.status.state)) return;
      operations.set(value.status.id, value.status);
      latest.set("operation.snapshot", [...operations.values()]);
      const activity = latest.get("runtime.activity");
      if (activity) latest.set("runtime.activity", { ...activity, operations: [...operations.values()] });
    } else if (name === "runtime.serving") {
      const snapshot = latest.get("runtime.activity");
      if (!snapshot || BigInt(value.cursor) <= BigInt(snapshot.cursor)) return;
      const activity = [value.activity, ...snapshot.activity.filter((item) => item.id !== value.activity.id)];
      value = {
        ...snapshot,
        cursor: value.cursor,
        publish_failures: value.publish_failures,
        activity: activity.slice(0, snapshot.limit),
        count: Math.min(activity.length, snapshot.limit),
        truncated: snapshot.truncated || activity.length > snapshot.limit,
      };
      name = "runtime.activity";
      latest.set(name, value);
    } else if (name === "resync") {
      // The page's first snapshot lost nothing: it read everything it shows just now.
      const first = !synchronized;
      synchronized = true;
      if (first) return;
    } else if (name !== "workspace.changed" && name !== "agent.output") { // a change or an output piece happened once; replaying it would repeat it
      latest.set(name, value);
      if (name === "operation.snapshot") {
        const activity = latest.get("runtime.activity");
        if (activity) latest.set("runtime.activity", { ...activity, operations: value });
      }
    }
    for (const subscriber of subscribers) subscriber(name, value);
  }

  async function connect() {
    const controller = new AbortController();
    streamController = controller;
    let connected = false;
    try {
      await window.overgo.api.events("/runtime/activity/stream", (name, value) => {
        if (streamController !== controller || controller.signal.aborted) return;
        if (!connected) { connected = true; latest.delete('stream.error'); publish('stream.ready', null); }
        publish(name, value);
      }, { signal: controller.signal });
      if (streamController === controller && !controller.signal.aborted) throw new Error('Activity connection closed. Retrying…');
    } catch (err) {
      if (streamController === controller && !controller.signal.aborted && err.name !== "AbortError") {
        // The idle proxy deliberately has no operation service until a model
        // is selected. Its declared refusal is not a broken connection.
        if (err.type === 'no_model_serves') { latest.delete('stream.error'); publish('stream.idle', err); }
        else publish("stream.error", err);
      }
    } finally {
      // A broken stream (a model swap replaces the serving child) reconnects
      // while anyone still listens; the pause keeps a dead server quiet.
      if (streamController === controller) {
        streamController = null;
        if (subscribers.size) setTimeout(() => { if (!streamController && subscribers.size) connect(); }, streamReconnectDelayMS);
      }
    }
  }
  const streamReconnectDelayMS = 2000;

  function subscribe(handler) {
    subscribers.add(handler);
    queueMicrotask(() => { if (subscribers.has(handler)) for (const [name, value] of latest) handler(name, value); });
    if (!streamController) connect();
    return function unsubscribe() {
      subscribers.delete(handler);
      if (!subscribers.size && streamController) { streamController.abort(); streamController = null; }
    };
  }

  function restart() { if (streamController) streamController.abort(); streamController = null; if (subscribers.size) connect(); }

  window.overgo.runtimeEvents = { subscribe, restart };
  // /runs resolves the request, including legacy records. Only that input may
  // be reused. A digest describes the original and cannot reproduce it.
  window.overgo.recordedRequest = async function (requestID, signal) {
    if (!requestID) return null;
    const blob = await this.api.blob(this.contentURL(requestID), { signal });
    if (!blob.type.includes("json")) return null;
    const value = JSON.parse(await blob.text());
    return value && typeof value === "object" && !Object.hasOwn(value, "request_sha256") ? value : null;
  };
  // liveOperation: the first operation the stream's snapshot holds that
  // matches, or null when it holds none or the stream is down.
  function liveOperations(match) {
    return new Promise((resolve) => {
      let settled = false;
      const unsubscribe = subscribe((name, value) => {
        if (settled || !["operation.snapshot", "stream.idle", "stream.error"].includes(name)) return;
        settled = true;
        resolve(name === "operation.snapshot" ? value.filter(match) : []);
        queueMicrotask(unsubscribe);
      });
    });
  }

  // keptOperation: the run a workflow tab submitted, kept for this browser tab alone (sessionStorage), so the tab
  // reloaded follows its own run and not another tab's of the same model (SQA-486). A browser that keeps nothing
  // answers none, and the tab follows by match.
  const keptOperation = {
    key: (tab) => "overgo.operation." + tab,
    get(tab) { try { return sessionStorage.getItem(this.key(tab)) || ""; } catch (_) { return ""; } },
    set(tab, id) {
      try {
        if (id) sessionStorage.setItem(this.key(tab), id);
        else sessionStorage.removeItem(this.key(tab));
      } catch (_) { /* a tab that keeps nothing follows its run by match after a reload */ }
    },
  };

  // waitOperation follows one operation on the runtime stream to its end: a
  // stream that falls behind takes a fresh snapshot in place of what it missed,
  // terminal transitions included, so a snapshot that no longer holds an
  // operation means the server retired it: after a reconnect, or once this wait
  // has seen it. A snapshot from before the wait's operation existed means nothing.
  // awaiting counts the runs the page follows to their end, work the page awaits though no request of its own is open
  // (a browser wait reads it so: idle-wait).
  window.overgo.awaiting = 0;
  // awaited: one piece of work the page awaits, counted on the page itself until the function answered is called,
  // once. A tab reaches the page's parts through a workspace of its own, and a count it kept by adding to awaiting
  // there was the tab's own, read by no one: the Library counted a download it followed so, and a wait for the
  // download's end was still called idle, one run of every browser test in five.
  window.overgo.awaited = function () {
    let ended = false;
    window.overgo.awaiting++;
    return function end() { if (!ended) { ended = true; window.overgo.awaiting--; } };
  };
  window.overgo.waitOperation = function (id, observe, signal) {
    return new Promise((resolve, reject) => {
      let unsubscribe = function () {}, finished = false, live = false, reconnected = false, seen = false;
      window.overgo.awaiting++;
      function cleanup() { if (!finished) window.overgo.awaiting--; finished = true; unsubscribe(); if (signal) signal.removeEventListener('abort', abort); }
      function abort() { if (finished) return; cleanup(); reject(new DOMException('aborted', 'AbortError')); }
      function finish(current) { if (finished) return; seen = true; if (observe) observe(current); if (!terminal(current.state)) return; cleanup(); resolve(current); }
      if (signal && signal.aborted) { abort(); return; }
      unsubscribe = subscribe((name, value) => {
        if (finished) return;
        if (name === "stream.ready" && live) reconnected = true;
        if (name === "operation" && value.status.id === id) finish(value.status);
        if (name === "operation.snapshot") {
          const current = value.find((item) => item.id === id);
          if (current) finish(current);
          else if (reconnected || seen) { cleanup(); reject(Object.assign(new Error("operation not found"), { status: 404 })); }
        }
      });
      // The replay of the latest state runs first; a connection opened after it is a reconnect.
      queueMicrotask(() => { live = true; });
      if (signal) signal.addEventListener('abort', abort, { once: true });
    });
  };
  // runNotice tells a person a run has ended while the page is not in front. A final state seen on a
  // hidden document puts the count of runs ended since before the tab's title until the page is shown
  // again, and raises a browser notification when its permission is granted. The permission is asked
  // once, from the click that starts a long run, which is the only place a browser takes the request.
  const noticeAskedKey = "overgo.notice.asked";
  let endedHidden = 0, shownTitle = "";
  document.addEventListener("visibilitychange", () => {
    if (document.hidden || !endedHidden) return;
    endedHidden = 0;
    document.title = shownTitle;
  });
  window.overgo.runNotice = {
    ask() {
      if (!("Notification" in window) || Notification.permission !== "default") return;
      try {
        if (localStorage.getItem(noticeAskedKey)) return;
        localStorage.setItem(noticeAskedKey, "1");
      } catch (_) { /* storage refused: the request is made again at the next long run */ }
      Notification.requestPermission();
    },
    ended(label, state) {
      if (!document.hidden) return;
      if (!endedHidden) shownTitle = document.title;
      endedHidden++;
      document.title = "(" + endedHidden + ") " + shownTitle;
      if (!("Notification" in window) || Notification.permission !== "granted") return;
      try {
        const notice = new Notification(label + " " + state);
        notice.addEventListener("click", () => { window.focus(); notice.close(); });
      } catch (_) { /* a browser that refuses a page's notification keeps the title mark */ }
    },
  };
  window.overgo.openDraft = async function (recipe, values) {
    await window.overgo.shell.activate("generation");
    const panel = document.querySelector("#panel-generation.active");
    if (panel) panel.dispatchEvent(new CustomEvent("overgo-draft", { detail: { recipe, values } }));
  };

  window.overgo.workflowWorkspace = function (tab) {
    window.overgo.registerTab({
      id: tab.id,
      async mount(panel, overgo, embedded) {
        const definition = embedded ? { ...tab, ...embedded } : tab;
        const { api, el, clear, fmt } = overgo;
        clear(panel);
        const capabilitySelect = overgo.controlInput({ type: "pick", label: "capability", attrs: { class: "text" } });
        const controls = el("div", { class: "control-grid" });
        // placement: where the selected capability runs, as it declares.
        const placement = el("p", { class: "note workflow-placement" });
        const status = el("div", { class: "note", role: "status", "aria-label": "run status" });
        const progress = el("progress", { class: "workflow-progress", value: 0, max: 1, hidden: true });
        const remaining = el("span", { class: "note", role: "status", "aria-label": "time remaining" });
        const trends = el("div");
        const metrics = el("div");
        const evidence = el("div");
        // previewHost: the run's input as the workflow reads it, when the tab declares a preview.
        const previewHost = el("div");
        // sizeHost: the bytes the run would write, when the tab's server sizes a submission before it runs (definition.sized).
        const sizeHost = el("div");
        const run = overgo.action("primary", { text: "Run" });
        const cancel = overgo.action("secondary", { text: "Cancel", hidden: true });
        // command: the commands that reproduce this submission outside the page; a changed entry clears them.
        const command = overgo.action("secondary", { text: "Show command" });
        const commands = el("div", { class: "workflow-commands", role: "group", "aria-label": "Reproducing commands" });
        // The task first, then its inputs, then the action that runs them, which stays in view as the form scrolls; a run's
        // status, progress and result stand beside the form on a wide screen and below it on a narrow one
        // (moss-page/result).
        panel.append(
          el("div", { class: "workflow-columns" },
            el("div", { class: "workflow-form" },
              el("div", { class: "workflow-task" }, el("label", { class: "control" }, el("span", { text: "Task and model" }), capabilitySelect), placement), controls, previewHost, sizeHost,
              el("div", { class: "row workflow-actions" }, run, cancel, command), commands),
            el("section", { class: "workflow-result", "aria-label": "Run" }, status,
              el("div", { class: "row" }, progress, remaining), trends, metrics, evidence)));

        let capabilities;
        try { capabilities = definition.capabilities || await api.get("/" + definition.scope + "/capabilities"); }
        catch (err) { status.replaceChildren(overgo.failure(err)); run.disabled = true; return; }
        // Publish the choices and their controls together. The selector must
        // not accept a change while the shot composer is still loading.
        const shots = definition.media && capabilities.some(c => c.task === "video-gen" && !c.refusal)
          ? (await import("/shot_inputs.js")).shotComposer(overgo) : null;
        // A task is served by every model activated for it: the recipe is the
        // identity, the model's name the label, and a refused one says why.
        for (const capability of capabilities) {
          capabilitySelect.appendChild(el("option", {
            value: capability.recipe, disabled: !!capability.refusal, title: capability.refusal || "",
            text: capability.task + " / " + (capability.name || fmt.shortID(capability.recipe)) + overgo.unverified(capability) + (capability.refusal ? " (" + capability.refusal + ")" : ""),
          }));
        }
        if (definition.media) {
          const models = capabilities.filter(definition.media);
          const first = models.find(model => model.controls?.some(c => c.role === "prompt" || c.name === "prompt") &&
            !model.controls.some(c => c.required && c.type === "artifact")) || models[0];
          if (first) capabilitySelect.value = first.recipe;
        }
        let fields = new Map(), rendered, reviewShot;
        const drafts = new Map();
        function selected() { return capabilities.find((item) => item.recipe === capabilitySelect.value); }
        // The capability's last entries return with it; its presets sit beside the controls.
        function renderControls(restore = true) {
          const capability = selected();
          if (definition.media?.(rendered)) drafts.set(rendered.recipe, overgo.rememberedControls.values(fields));
          rendered = capability;
          reviewShot = null;
          const media = definition.media?.(capability);
          const expanded = controls.querySelector(".advanced-controls")?.open;
          controls.oninput = controls.onchange = null;
          controls.closest(".workflow-columns").classList.toggle("media-workbench", !!media);
          fields = overgo.controlInputs(controls, capability?.controls, false, media);
          placement.textContent = [capability?.host && "Runs on the host processor: it needs no device memory.", capability?.note].filter(Boolean).join(" ");
          placement.hidden = !placement.textContent;
          if (!capability) return;
          if (restore) overgo.rememberedControls.apply(fields, drafts.get(capability.recipe) || overgo.rememberedControls.last(capability.recipe));
          // A tab may stand a helper before a capability's controls that fills them (definition.assist): a table a
          // person pastes for a table model, whose request is lists of numbers nobody types.
          const helper = definition.assist && definition.assist(capability, fields, overgo);
          if (helper) controls.prepend(helper);
          if (fields.size) controls.appendChild(overgo.presetControls(capability.recipe, fields));
          if (media) {
            controls.querySelector(".advanced-controls").open = !!expanded;
            if (capability.task === "video-gen" && fields.has("prompt")) reviewShot = shots(controls, fields, restore);
            overgo.mediaSettings(controls, fields, reviewShot);
          }
        }
        capabilitySelect.addEventListener("change", () => renderControls());
        const workbench = {
          capabilities, selected, controls, evidence, run, status, submit, restoreDraft, renderOperation,
          get fields() { return fields; },
          open(recipe, values, focus = "prompt") {
            if (capabilitySelect.value !== recipe) {
              capabilitySelect.value = recipe;
              renderControls();
            }
            // Apply preset first so choice-driven Shows/Settings update before slot values.
            if (values && values.preset !== undefined && fields.has("preset") && fields.get("preset").input.value !== values.preset) {
              overgo.rememberedControls.apply(fields, { preset: values.preset });
              const pf = fields.get("preset");
              pf.input.dispatchEvent(new Event("input", { bubbles: true }));
              pf.input.dispatchEvent(new Event("change", { bubbles: true }));
            }
            if (values) overgo.rememberedControls.apply(fields, values);
            for (const [name, value] of Object.entries(values || {})) {
              if (name === "preset") continue;
              const field = fields.get(name);
              if (field && value !== undefined) {
                field.input.dispatchEvent(new Event("input", { bubbles: true }));
                field.input.dispatchEvent(new Event("change", { bubbles: true }));
              }
            }
            const field = fields.get(focus);
            if (field && !field.hidden) (field.input.querySelector("textarea, input, select") || field.input).focus();
          },
        };
        renderControls();
        definition.setup?.(workbench, overgo, embedded);
        // Reuse starts from a fresh form. A remembered optional field must not leak into a stored request.
        function restoreDraft({ recipe, values }) {
          const capability = capabilities.find(item => item.recipe === recipe);
          if (run.disabled || !capability || capability.refusal) {
            status.textContent = run.disabled ? "Wait for the active run before opening a draft." :
              capability?.refusal || "The model that made this run is unavailable.";
            return;
          }
          capabilitySelect.value = recipe;
          renderControls(false);
          workbench.open(recipe, values);
          const { input, missing, refusal } = readControls();
          const changed = Object.keys(values).filter(name => !Object.hasOwn(input, name) || !sameSetting(input[name], values[name]));
          const review = [...new Set([...missing, ...changed])];
          status.textContent = refusal || (review.length ? "The form has changed. Review " + review.join(", ") + "." : "Draft ready for review.");
          return !refusal && !review.length;
        }
        if (definition.id === "generation") overgo.listen(panel, "overgo-draft", (event) => restoreDraft(event.detail));
        if (definition.preview) definition.preview(previewHost, () => ({ task: selected().task, recipe: selected().recipe, input: overgo.controlValues(fields).input }), overgo);
        // The size is asked of the command route, which sizes what it admits: it shows once every required entry is in, is
        // asked again on each change, and a submission the writer would refuse shows its refusal here, before any run.
        if (definition.sized) {
          const sized = overgo.read(sizeHost, async (signal) => {
            const capability = selected();
            const { input, missing, refusal } = overgo.controlValues(fields);
            if (!capability || missing.size || refusal) return {};
            return api.post("/" + definition.scope + "/command", { task: capability.task, recipe: capability.recipe, input }, { signal });
          }, (answer) => sizeHost.replaceChildren(...(answer.bytes ? [el("div", { class: "note", role: "status", "aria-label": "output size", text: "Writes " + fmt.bytes(answer.bytes) + " (" + fmt.grouped(answer.bytes) + " bytes)" })] : [])), { loading: "" });
          for (const [source, events] of [[controls, ["input", "change"]], [capabilitySelect, ["change"]]]) for (const name of events) source.addEventListener(name, () => sized());
          sized();
        }

        let operation = null;
        cancel.addEventListener("click", async () => {
          if (operation) {
            cancel.disabled = true;
            try { await overgo.cancelOperation(operation); } catch (err) { cancel.disabled = false; status.replaceChildren(overgo.failure(err)); }
          }
        });
        function renderOperation(current) {
          status.replaceChildren(definition.scope === 'generation' && current.text || current.state,
            ...(current.run ? [" / ", overgo.runLink(current.run)] : []), current.failure ? " / " + current.failure : "");
          const total = current.progress && current.progress.total;
          const completed = current.progress ? current.progress.completed : 0;
          progress.hidden = !total;
          if (total) { progress.max = total; progress.value = completed; }
          // The step reached shows as it is reported, and the remainder projects the server's elapsed wall over the steps
          // left, as of the last step, where the server has timed one.
          const elapsed = current.progress && current.progress.elapsed_ms;
          remaining.textContent = total && (definition.media?.(current) || completed && !terminal(current.state)) ?
            "step " + completed + " of " + total + (completed && elapsed && !terminal(current.state) ? " · about " + fmt.duration((total - completed) * elapsed / completed) + " remaining" : "") : "";
          const drawn = (current.series || []).filter((series) => definition.trend && definition.trend(series.name) && series.values.length > 1);
          trends.replaceChildren(...drawn.map((series) => el("section", { class: "evidence-block", "data-trend": series.name },
            overgo.heading("section", series.name + " · " + series.reports + " steps"),
            overgo.viz.signedSeries([{ label: series.name, values: series.values, color: "var(--accent)" }]))));
          const table = overgo.table(["measurement", "value"], (current.metrics || []).map((metric) => [metric.name, String(metric.value) + (metric.unit ? " " + metric.unit : "")]), "metric-grid");
          metrics.replaceChildren(...((current.metrics || []).length ? [table] : []));
          // What a running operation reports to be read while it goes (definition.renderLive) stands where its evidence will.
          if (definition.renderLive) definition.renderLive(evidence, current, overgo);
        }
        // follow: the operation's live state until it ends, then its evidence, with the input this page sent it, where it
        // did (a run followed again after a reload has none here).
        async function follow(id, sent) {
          operation = id;
          run.disabled = true;
          cancel.disabled = false;
          cancel.hidden = false;
          status.textContent = "running / " + fmt.shortID(operation);
          try {
            const completed = await overgo.waitOperation(operation, renderOperation);
            // An ended run is no longer the tab's to follow after a reload.
            if (keptOperation.get(definition.id) === id) keptOperation.set(definition.id, "");
            overgo.runNotice.ended(overgo.title, completed.state);
            // The run's capability, where it is still listed, says how its output is read (a forecast's levels).
            if (completed.state === "completed" && definition.renderEvidence) {
              await definition.renderEvidence(evidence, completed, overgo, sent, capabilities.find((capability) => capability.recipe === completed.recipe) || null, workbench);
              workbench.refreshHistory?.(completed.run);
            }
          } catch (err) { status.replaceChildren(overgo.failure(err)); } finally { operation = null; run.disabled = false; cancel.disabled = false; cancel.hidden = true; }
        }
        function readControls() {
          const values = overgo.controlValues(fields);
          values.refusal ||= reviewShot?.();
          return values;
        }
        // submission: the selected capability and its entries, or null after focusing the first missing one.
        function submission() {
          const capability = selected();
          if (!capability) return null;
          const { input, missing, refused, refusal } = readControls();
          if (missing.size) { const [name] = missing; fields.get(name).input.focus(); status.textContent = name + " is required"; return null; }
          if (refusal) { fields.get(refused)?.input.focus(); status.textContent = refusal; return null; }
          return { capability, input };
        }
        function request({ capability, input }) {
          return { task: capability.task, recipe: capability.recipe, input };
        }
        for (const event of ["input", "change"]) controls.addEventListener(event, () => commands.replaceChildren());
        capabilitySelect.addEventListener("change", () => commands.replaceChildren());
        command.addEventListener("click", async () => {
          const submitted = submission();
          if (!submitted) return;
          try {
            const answer = await api.post("/" + definition.scope + "/command", request(submitted));
            // The server quotes for a POSIX shell, which a Windows host reaches through Git Bash or WSL, so the page says so.
            commands.replaceChildren(...answer.commands.map((item) => el("div", { class: "workflow-command" },
              el("span", { class: "tag", text: item.kind === "cli" ? "command line" : "HTTP" }), el("pre", { class: "mono", text: item.text }), overgo.copyButton(item.text))),
              ...(answer.commands.length ? [el("p", { class: "note", text: "Written for a POSIX shell: bash or zsh, or Git Bash or WSL on Windows." })] : []));
          } catch (err) { commands.replaceChildren(overgo.failure(err)); }
        });
        run.addEventListener("click", () => submit(submission()));
        async function submit(submitted) {
          if (!submitted || run.disabled) return;
          const { capability, input } = submitted;
          const settings = overgo.rememberedControls.values(fields);
          if (definition.longRun) overgo.runNotice.ask();
          run.disabled = true;
          workbench.invalidate?.();
          evidence.replaceChildren();
          let accepted;
          try {
            accepted = await api.submit("/" + definition.scope + "/run", request(submitted));
            overgo.rememberedControls.remember(capability.recipe, settings);
          } catch (err) { status.replaceChildren(overgo.failure(err)); run.disabled = false; return; }
          keptOperation.set(definition.id, accepted.operation);
          await follow(accepted.operation, input);
        }
        // resume: a run still going, followed again after the page was reloaded.
        function resume(live) {
          capabilitySelect.value = live.recipe;
          renderControls();
          renderOperation(live);
          follow(live.id);
        }
        // The tab follows the run it submitted while it goes. A tab that kept none follows the only run of its models
        // still going; with several it follows none, offering Cancel for none, until the person chooses one (SQA-486).
        // An embedded form only follows work it submitted. A matching model can be running in another project.
        if (embedded && !keptOperation.get(definition.id)) return;
        liveOperations((item) => !terminal(item.state) && capabilities.some((capability) => capability.recipe === item.recipe)).then((live) => {
          if (!live.length || operation || overgo.signal.aborted) return;
          const kept = keptOperation.get(definition.id);
          const own = live.find((item) => item.id === kept);
          if (own || (!kept && live.length === 1)) { resume(own || live[0]); return; }
          if (kept) return;
          status.replaceChildren(el("span", { text: live.length + " runs of these models are going; follow one: " }),
            ...live.map((item) => overgo.action("secondary", { type: "button", text: "run " + fmt.shortID(item.id), onclick: () => resume(item) })));
        });
      },
    });
  };
})();
