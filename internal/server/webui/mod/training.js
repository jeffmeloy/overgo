(function () {
  "use strict";


  async function readTrace(overgo, id, signal) {
    const trace = await overgo.api.get(overgo.contentURL(id), { signal });
    return trace && (Array.isArray(trace.dpo) || Array.isArray(trace.grpo)) ? trace : null; }

  // Only a child that names this run can describe its execution. A training trace and a
  // serving attempt can both be evidence, but a later run of the recipe is neither.
  async function savedRun(overgo, id, selected, signal) {
    const get = path => overgo.api.get(path, { signal });
    const run = await get("/runs?id=" + encodeURIComponent(id));
    const outputs = run.outputs || [];
    if (run.id !== id || (selected && !outputs.includes(selected))) throw new Error("This output does not belong to the selected run.");
    const output = selected || (outputs.length === 1 ? outputs[0] : "");
    const warnings = [];
    async function optional(read) {
      try { return await read(); }
      catch (err) { signal.throwIfAborted(); warnings.push(overgo.friendlyError(err)); return null; }
    }
    const [request, listing, environment] = await Promise.all([
      optional(() => overgo.recordedRequest(run.request, signal)),
      output && optional(() => get("/artifacts?id=" + encodeURIComponent(output))),
      run.environment && optional(() => get(overgo.contentURL(run.environment))),
    ]);
    const item = listing?.artifacts?.find(item => item.descriptor.id === output && item.payload);
    if (output && !item && listing) warnings.push("The stored output is unavailable.");
    const kind = item && overgo.mediaKind(item.descriptor.media_type || "");
    const attempts = [], evaluations = [];
    let found;
    for (const edge of run.children || []) {
      if (!String(edge.child).startsWith("evidence:") && !String(edge.child).startsWith("evaluation:")) continue;
      const value = await optional(() => get(overgo.contentURL(edge.child)));
      if (value?.run !== id) continue;
      if (Array.isArray(value.dpo) || Array.isArray(value.grpo)) found = { id: edge.child, trace: value };
      if (value.recipe !== run.recipe) continue;
      if (edge.child.startsWith("evaluation:") && Array.isArray(value.metrics)) evaluations.push({ ...value, id: edge.child });
      if (value.resources && value.outcome) attempts.push({ ...value, id: edge.child });
    }
    return { run, output, kind, request, environment, attempts, evaluations, found, warnings };
  }

  function runAddress(current, base) {
    const query = new URLSearchParams({ run: current.run.id });
    if (current.output) query.set("output", current.output);
    if (base) {
      query.set("base", base.run.id);
      if (base.output) query.set("baseOutput", base.output);
    }
    return "runs?" + query;
  }

  // savedReview keeps the side assigned to each run even if the same recipe produced both results.
  function savedReview(overgo, current, base, capabilities) {
    const { el, fmt } = overgo;
    const pair = base && current.run.id !== base.run.id;
    const sides = pair ? [base, current] : [current];
    const labels = pair ? ["A", "B"] : [base ? "A" : "Run"];
    const rows = [];
    function measure(label, value) { rows.push([label, ...sides.map(value)]); }
    measure("Outcome", item => item.run.failure || item.run.outcome);
    measure("Elapsed", item => item.run.measured_ns ? fmt.elapsed(item.run.measured_ns / 1e6) : null);
    measure("Device", item => item.environment?.device);
    measure("Backend", item => item.environment?.backend);
    measure("Commit", item => item.run.code_commit?.slice(0, 12));
    const requestRows = [];
    for (const key of new Set(sides.flatMap(item => Object.keys(item.request || {})))) {
      const values = sides.map(item => Object.hasOwn(item.request || {}, key) ? JSON.stringify(item.request[key]) : null);
      const changed = pair && values[0] !== values[1];
      requestRows.push([changed ? el("strong", { text: key + " · changed" }) : key, ...values]);
    }
    const cards = sides.map((item, index) => {
      const { run, output, request, warnings } = item;
      const capability = capabilities.get(run.recipe);
      const draft = Array.isArray(request) && capability?.task === "forecast" ? { series: request } : request;
      const editable = draft && !Array.isArray(draft) && Object.keys(draft).length;
      const reuse = editable && capability && !capability.refusal ? overgo.action("secondary", {
        text: "Edit settings", onclick: async () => {
          await overgo.shell.activate("generation");
          const panel = document.querySelector("#panel-generation.active");
          if (panel) panel.dispatchEvent(new CustomEvent("overgo-draft", { detail: { recipe: run.recipe, values: draft } }));
        },
      }) : null;
      const choose = (run.outputs || []).length > 1 ? overgo.controlInput({ type: "pick", label: labels[index] + " output", attrs: { class: "text" } },
        el("option", { text: "Select output", value: "", disabled: true, selected: !output }),
        ...run.outputs.map(id => el("option", { value: id, text: fmt.shortID(id), selected: output === id }))) : null;
      if (choose) choose.addEventListener("change", () => {
        const chosen = { ...item, output: choose.value };
        location.hash = item === base ? runAddress(current, chosen) : runAddress(chosen, base);
      });
      return el("div", { class: "saved-run", "data-run": run.id },
        el("div", { class: "row" }, el("span", { class: "tag", text: labels[index] }),
          el("strong", { text: capability?.name || fmt.shortID(run.recipe) }), overgo.runLink(run.id, output)),
        el("div", { class: "row" }, overgo.artifactLink(run.recipe, "Recipe", true), choose,
          output ? overgo.artifactLink(output, "Output", true) : null,
          run.request ? overgo.artifactLink(run.request, "Request", true) : null, reuse),
        !editable ? el("p", { class: "note", text: "No editable request was retained." }) :
          !reuse ? el("p", { class: "note", text: capability?.refusal || "This recipe is unavailable for generation." }) : null,
        ...warnings.map(text => el("p", { class: "note", text })));
    });
    const ready = pair && base.kind === current.kind && ["image", "video"].includes(current.kind);
    const media = ready && overgo.compareResults ? overgo.compareResults(base.output, current.output, current.kind) :
      pair ? el("p", { class: "note", text: "Select two stored pictures or two clips to compare them here." }) : null;
    const pin = overgo.action("quiet", {
      text: base ? "Clear comparison" : "Use as A",
      onclick: () => { location.hash = runAddress(current, base ? null : current); },
    });
    const review = el("div");
    const inspect = overgo.action("primary", { text: "Review evidence", onclick: async () => {
      inspect.disabled = true;
      try {
        await reviewEvidence(overgo, review, sides, labels);
        if (review.isConnected && !overgo.signal.aborted) review.scrollIntoView({ block: "nearest" });
      } finally { inspect.disabled = false; }
    } });
    const section = overgo.section(pair ? "Compare runs" : "Saved result", {
      summary: base && !pair ? "A is selected. Open another run below to compare." : "",
      actions: [pin, inspect],
    }, el("div", { class: "saved-pair" }, ...cards), media, review,
      requestRows.length ? overgo.table(["Settings", ...labels], requestRows) : null, overgo.table(["Execution", ...labels], rows));
    section.classList.add("run-review");
    return section;
  }

  // The scorecard describes the recipe. Its cells must not be presented as readings of this output.
  async function reviewEvidence(overgo, host, sides, labels) {
    const { el, fmt } = overgo;
    host.replaceChildren(el("p", { role: "status", text: "Reading the scorecard…" }));
    let scores, error;
    try { scores = await overgo.api.get("/scorecard", { signal: overgo.signal }); }
    catch (err) { error = overgo.failure(err); }
    if (!host.isConnected || overgo.signal.aborted) return;
    const source = id => overgo.artifactLink(id, fmt.shortID(id).split(":").at(-1), true);
    const attempts = sides.flatMap((item, i) => item.attempts.length ? item.attempts.map(attempt => [
      labels[i], source(attempt.id),
      attempt.failure || attempt.outcome, fmt.elapsed(attempt.measured_ns / 1e6),
      attempt.resources.peak_device_bytes ? fmt.bytes(attempt.resources.peak_device_bytes) : "Not recorded",
      (attempt.lost || []).join(", ") || attempt.realized_residency || null,
    ]) : [[labels[i], "Not recorded", null, null, null, null]]);
    const readings = sides.flatMap((item, i) => item.evaluations.length ? item.evaluations.flatMap(evaluation =>
      evaluation.metrics.map(metric => [labels[i], source(evaluation.dataset),
        metric.name, [metric.value, metric.unit].join(" "), metric.direction, source(evaluation.id)])) :
      [[labels[i], null, "Not recorded", null, null, null]]);
    const recipes = new Set(sides.map(item => item.run.recipe));
    const rows = [...recipes].flatMap(recipe => {
      const label = labels.filter((_, i) => sides[i].run.recipe === recipe).join(" + ");
      const matching = (scores?.rows || []).filter(row => row.recipe === recipe);
      if (!matching.length) return [[label, "No matching recipe", null, null, null, null, null]];
      return matching.map(row => {
        const cell = name => {
          const field = row.cells?.find(value => value.metric === name);
          if (!field || field.reason) return field?.reason || "Not measured";
          const value = field.unit === "bytes" ? fmt.bytes(field.value) : field.unit === "ms" ? fmt.elapsed(field.value) :
            [field.value, field.measure || field.unit].filter(part => part != null).join(" ");
          return field.source ? overgo.artifactLink(field.source, value, true) : value;
        };
        return [label, row.name, row.task, cell("held-out-quality"), cell("first-output"), cell("peak-device-memory"), cell("failure-rate")];
      });
    });
    const [a, b] = sides;
    const caution = !b ? "" : a.run.outcome !== "succeeded" || b.run.outcome !== "succeeded" ? "A run failed or did not finish." :
      !a.run.request || !b.run.request ? "Request identity is missing." :
      a.run.request !== b.run.request ? "The requests differ." :
      !a.run.environment || a.run.environment !== b.run.environment ? "A common execution environment was not recorded." :
      "The request and environment match. Individual runs do not establish a gain.";
    host.replaceChildren(
      overgo.heading("sub", "Serving attempts"),
      caution ? el("p", { class: "note", text: caution }) : null,
      overgo.table(["Run", "Source", "Outcome", "Elapsed", "Peak memory", "Notes"], attempts),
      el("p", { class: "note", text: "Kernel, precision and fallback are unavailable in these records." }),
      overgo.heading("sub", "Run evaluations"),
      overgo.table(["Run", "Dataset", "Metric", "Value", "Direction", "Source"], readings),
      el("div", { class: "row" }, overgo.heading("sub", "Recipe scorecard"), el("a", { href: "#scorecard", text: "Open scorecard" })),
      el("p", { class: "note", text: "These measurements apply to the recipe. Open a value to inspect its source." }),
      error || overgo.table(["Run", "Model", "Task", "Quality", "First output", "Peak memory", "Failure rate"], rows));
  }

  function seriesBlock(overgo, title, series) {
    const legend = overgo.el("div", { class: "series-legend" }, ...series.map((item) => {
      const swatch = overgo.el("i", { class: "swatch" }); swatch.style.background = item.color; // the series' own colour
      return overgo.el("span", {}, swatch, item.label); }));
    return overgo.el("section", { class: "evidence-block" },
      overgo.heading("section", title), legend,
      overgo.viz.signedSeries(series));
  }

  function pairInspector(overgo, observations) {
    const select = overgo.controlInput({ type: "pick", label: "observation step", attrs: { class: "text" } });
    observations.forEach((observation, index) => select.appendChild(overgo.el("option", {
      value: index, text: "step " + observation.step,
    })));
    const detail = overgo.el("div");
    function render() {
      const observation = observations[Number(select.value) || 0];
      const table = overgo.table(["scorer", "chosen", "rejected", "margin"], [
        ["policy", observation.policy_chosen, observation.policy_rejected, observation.policy_margin],
        ["reference", observation.reference_chosen, observation.reference_rejected, observation.reference_margin],
      ]);
      detail.replaceChildren(
        overgo.el("div", { class: "statgrid" },
          overgo.stat("Relative margin", observation.relative_margin),
          overgo.stat("Chosen tokens", observation.chosen_tokens),
          overgo.stat("Rejected tokens", observation.rejected_tokens)), table);
    }
    select.addEventListener("change", render);
    render();
    return overgo.el("section", { class: "evidence-block" },
      overgo.heading("section", "Chosen / rejected pair"), select, detail);
  }

  function renderTrace(overgo, host, record, comparison) {
    const { trace, id, checkpoint, run } = record;
    const observations = trace.objective === "grpo" ? trace.grpo : trace.dpo;
    const colors = ["var(--acc)", "var(--amber)", "var(--ok)"];
    const objectiveBlocks = trace.objective === "grpo" ? [
      seriesBlock(overgo, "GRPO loss", [{ label: "loss", values: observations.map((row) => row.loss), color: colors[0] }]),
      seriesBlock(overgo, "Evaluator reward", [
        { label: "mean", values: observations.map((row) => row.mean_reward), color: colors[0] },
        { label: "dispersion", values: observations.map((row) => row.reward_dispersion), color: colors[1] },
      ]),
    ] : [
      seriesBlock(overgo, "DPO loss", [{ label: "loss", values: observations.map((row) => row.loss), color: colors[0] }]),
      seriesBlock(overgo, "Margin decomposition", [
        { label: "policy", values: observations.map((row) => row.policy_margin), color: colors[0] },
        { label: "reference", values: observations.map((row) => row.reference_margin), color: colors[1] },
        { label: "relative", values: observations.map((row) => row.relative_margin), color: colors[2] },
      ]),
    ];
    host.replaceChildren(
      overgo.el("div", { class: "row artifact-links" },
        overgo.artifactLink(run || trace.run, "run " + overgo.fmt.shortID(run || trace.run), true),
        checkpoint ? overgo.artifactLink(checkpoint, "checkpoint " + overgo.fmt.shortID(checkpoint), true) : null,
        overgo.artifactLink(id, "trace " + overgo.fmt.shortID(id), true)),
      overgo.el("div", { class: "evidence-grid" },
        ...objectiveBlocks,
        seriesBlock(overgo, "Optimizer health / gradient L2", [
          { label: "gradient L2", values: observations.map((row) => row.gradient_l2), color: colors[0] }]),
        seriesBlock(overgo, "Optimizer health / update L2", [
          { label: "update L2", values: observations.map((row) => row.update_l2), color: colors[1] }]),
        seriesBlock(overgo, "Optimizer health / learning rate", [
          { label: "learning rate", values: observations.map((row) => row.learning_rate), color: colors[2] }])),
      trace.objective === "dpo" ? pairInspector(overgo, observations) : null,
      comparison ? checkpointComparison(overgo, comparison, record) : null);
  }

  function checkpointComparison(overgo, baseline, current) {
    if (baseline.trace.objective !== current.trace.objective) return null;
    const rows = (trace) => trace.objective === "grpo" ? trace.grpo : trace.dpo;
    const left = rows(baseline.trace).at(-1);
    const right = rows(current.trace).at(-1);
    const fields = current.trace.objective === "grpo" ?
      ["loss", "mean_reward", "reward_dispersion", "gradient_l2", "update_l2"] :
      ["loss", "policy_margin", "reference_margin", "relative_margin", "gradient_l2", "update_l2"];
    const table = overgo.table(["measurement", "baseline", "current"], fields.map((field) => [field, String(left[field]), String(right[field])]));
    return overgo.el("section", { class: "evidence-block" },
      overgo.heading("section", "Checkpoint comparison"),
      overgo.el("div", { class: "row artifact-links" },
        overgo.artifactLink(baseline.checkpoint, "baseline " + overgo.fmt.shortID(baseline.checkpoint), true),
        overgo.artifactLink(current.checkpoint, "current " + overgo.fmt.shortID(current.checkpoint), true)), table);
  }

  // lengthBins: the token-length distribution's bar count, fewer when lengths span less.
  const lengthBins = 8;
  function lengthDistribution(overgo, lengths) {
    if (!lengths?.length) return null; // a preview that reads only its page lists no lengths
    const low = Math.min(...lengths), high = Math.max(...lengths);
    const width = Math.max(1, Math.ceil((high - low + 1) / lengthBins));
    const counts = new Map();
    for (const length of lengths) { const bin = Math.floor((length - low) / width); counts.set(bin, (counts.get(bin) || 0) + 1); }
    const entries = [...counts.keys()].sort((a, b) => a - b).map((bin) => {
      const from = low + bin * width, to = Math.min(high, from + width - 1);
      return { label: (from === to ? String(from) : from + "–" + to) + " tokens", value: counts.get(bin), title: counts.get(bin) + " sequences" };
    });
    return overgo.el("section", { class: "evidence-block", "aria-label": "Token lengths" },
      overgo.heading("section", "Token lengths · " + lengths.length + " sequences"), overgo.viz.probBars(entries));
  }

  // trainingPreview: a dataset's records as the run's objective encodes them, before the run: each
  // sequence's tokens with the masked prompt prefix faint and the trained response marked, a record
  // pager, and every sequence's token length. request() is the run's task, recipe and input.
  function trainingPreview(host, request, overgo) {
    const { el, fmt } = overgo;
    const status = el("span", { class: "note", role: "status" });
    const body = el("div");
    const prev = overgo.action("secondary", { text: "Previous", disabled: true });
    const next = overgo.action("secondary", { text: "Next", disabled: true });
    let position = 0;
    const show = overgo.read(body, (signal) => overgo.api.post("/training/preview", { ...request(), position, limit: 1 }, { signal }), (preview) => {
      status.textContent = preview.records ? "record " + (position + 1) + " of " + fmt.grouped(preview.records) : "no records";
      prev.disabled = position === 0;
      next.disabled = position + 1 >= preview.records;
      body.replaceChildren(...preview.page.flatMap((record) => [
        overgo.heading("section", record.id),
        ...record.sequences.map((sequence) => el("section", { class: "evidence-block", "data-sequence": sequence.label },
          el("div", { class: "note", text: sequence.label + " · " + sequence.tokens.filter((token) => token.trained).length + " trained of " + sequence.tokens.length + " tokens" }),
          el("div", { class: "token-run" }, ...sequence.tokens.map((token) => el("span", {
            class: token.trained ? "trained" : "masked", title: "id " + token.id + (token.trained ? " · trained" : " · masked prompt"), text: overgo.displayToken(token.piece),
          }))))),
      ]), lengthDistribution(overgo, preview.lengths) || "");
    }, { loading: "Encoding records…" });
    prev.addEventListener("click", () => { position--; show(); });
    next.addEventListener("click", () => { position++; show(); });
    const open = overgo.action("secondary", { text: "Preview as trained", onclick: () => { position = 0; show(); } });
    host.replaceChildren(el("div", { class: "row" }, open, prev, next, status), body);
  }

  // renderVerdict: a held-out verdict as the scorecard reads a trained model's quality: the base model's
  // score, the trained model's, and whether it beats the base, beside the trained model and the run.
  function renderVerdict(overgo, host, verdict, id, trained, run) {
    const { el, fmt } = overgo;
    const sign = { maximize: 1, minimize: -1 }[verdict.direction] || 0;
    // Below, level with, or beating the base, by the sign of the improvement in the metric's own direction.
    const outcome = ["below base", "level with base", "beats base"][Math.sign(sign * (verdict.candidate_value - verdict.baseline_value)) + 1];
    const metric = String(verdict.metric).replace(/[_-]/g, " ");
    // The label names the role; the short identity after it drops the kind the label already says.
    const link = (target, label) => overgo.artifactLink(target, label + " " + fmt.shortID(target).replace(/^[a-z]+:/, ""), true);
    host.replaceChildren(el("section", { class: "evidence-block", "aria-label": "Held-out verdict" },
      overgo.heading("section", "Held-out " + metric),
      el("div", { class: "statgrid" },
        overgo.stat("Base model", verdict.baseline_value.toFixed(3)),
        overgo.stat("Trained model", verdict.candidate_value.toFixed(3)),
        overgo.stat("Verdict", outcome)),
      el("div", { class: "row artifact-links" },
        link(run, "run"), trained ? link(trained, "trained model") : null, link(id, "verdict"))));
  }

  // renderSamples: what a run generated after the same held-out prompts, before it trained and as it went,
  // each prompt with the reply the conversation holds and the generations in step order beneath it.
  function renderSamples(overgo, host, samples) {
    const { el } = overgo;
    host.append(el("section", { class: "evidence-block", "aria-label": "Training samples" },
      overgo.heading("section", "Samples while training"),
      ...samples.strips.map((strip) => el("div", { "data-record": strip.record },
        el("div", { class: "note", text: "prompt" }),
        el("div", { class: "preview-text", text: strip.prompt }),
        el("div", { class: "note", text: "reply in the conversation" }),
        el("div", { class: "preview-text", text: strip.expected }),
        el("ol", {}, ...strip.samples.map((sample) => el("li", { "data-step": String(sample.step) },
          el("span", { class: "note", text: sample.step === 0 ? "before training " : "after " + sample.step + " updates " }),
          el("span", { class: "preview-text", text: sample.text }))))))));
  }

  window.overgo.trainingPreview = trainingPreview;
  window.overgo.trainingEvidence = {
    // renderLive: a running sampled run reports its strips so far as its text, and they stand on the page as each
    // round ends. The same text arrives on more than one event and is drawn once: the section that was drawn
    // remembers it, so a later run, which starts on an emptied host, is drawn afresh even when its first round
    // reads the same. A text that does not parse is left out: a throw here would end the page's event stream.
    renderLive(host, operation, overgo) {
      const text = operation.text, drawn = host.querySelector('[aria-label="Training samples"]');
      if (!text || (drawn && drawn.liveText === text)) return;
      let strips = null;
      try { strips = JSON.parse(text); } catch (_) { /* not strips: nothing to draw */ }
      if (!Array.isArray(strips)) return;
      host.replaceChildren();
      renderSamples(overgo, host, { strips });
      host.lastElementChild.liveText = text;
    },
    async renderOperation(host, operation, overgo) {
      const outputs = operation.outputs || [];
      const checkpoint = outputs.find((id) => String(id).startsWith("checkpoint:"));
      const verdictID = outputs.find((id) => String(id).startsWith("evaluation:"));
      if (verdictID) {
        // Both are read before the host is written, so the strip of the run that just ended stands until the
        // verdict and the published samples replace it together.
        const verdict = await overgo.api.get(overgo.contentURL(verdictID));
        // A sampled run also published what it generated as it trained, beside the verdict.
        const samplesID = outputs.find((id) => String(id).startsWith("evidence:"));
        const samples = samplesID ? await overgo.api.get(overgo.contentURL(samplesID)) : null;
        if (verdict && typeof verdict.baseline_value === "number" && typeof verdict.candidate_value === "number") renderVerdict(overgo, host, verdict, verdictID, checkpoint, operation.run);
        else host.replaceChildren();
        if (samples && Array.isArray(samples.strips)) renderSamples(overgo, host, samples);
        return;
      }
      const traceID = outputs.find((id) => String(id).startsWith("evidence:"));
      if (!traceID) return;
      const trace = await readTrace(overgo, traceID);
      if (trace) renderTrace(overgo, host, { id: traceID, trace, checkpoint, run: operation.run });
    },
  };

  window.overgo.registerTab({
    id: "runs",
    async mount(panel, overgo) {
      const { el, fmt } = overgo;
      const limit = 50;
      // shown is the page the table shows, asked the page the newest load reads: a page moves (cursor, offset, back
      // stack) only when its answer arrives, so a failed or superseded read leaves the shown page's place as it was.
      const top = { cursor: "", start: 0, prior: [] };
      let shown = top, asked = top;
      let nextCursor = "";
      let baseline = null;

      const status = el("span", { class: "note" });
      const prev = overgo.action("secondary", { onclick: () => {
        asked = { ...(shown.prior.at(-1) || top), prior: shown.prior.slice(0, -1) }; load();
      }}, "Previous");
      const next = overgo.action("secondary", { onclick: () => {
        asked = { cursor: nextCursor, start: shown.start + limit, prior: [...shown.prior, { cursor: shown.cursor, start: shown.start }] }; load();
      }}, "Next");
      panel.append(
        el("div", { class: "row mb-s3" }, prev, next, status));
      const host = el("div");
      const detail = el("div");
      panel.append(host, detail);

      // Select by identity even when a saved run has moved off the first page.
      let chosen, comparison;
      const saved = el("div");
      panel.prepend(saved);
      const showDetail = overgo.read(saved, async (signal) => {
        const query = chosen;
        if (!query?.get("run")) return null;
        const same = query.get("base") === query.get("run");
        const [current, base] = await Promise.all([
          savedRun(overgo, query.get("run"), query.get("output"), signal),
          query.get("base") && !same ? savedRun(overgo, query.get("base"), query.get("baseOutput"), signal) : null,
        ]);
        return { current, base: same ? current : base };
      }, result => {
        detail.replaceChildren();
        saved.replaceChildren();
        comparison = result?.base;
        if (!result) return;
        const { current, base } = result;
        const { run, found } = current;
        saved.appendChild(savedReview(overgo, current, base, generation));
        const checkpoint = (run.outputs || []).find((value) => String(value).startsWith("checkpoint:"));
        const record = found && { id: found.id, trace: found.trace, checkpoint, run: run.id };
        const evidence = el("div");
        const pin = record && overgo.action("secondary", { text: "Set comparison baseline", onclick: () => { baseline = record; pin.textContent = "Comparison baseline"; pin.disabled = true; } });
        detail.replaceChildren();
        overgo.sectionsInto(detail)(
          overgo.heading("section", "Run detail"),
          el("div", { class: "statgrid" },
            overgo.stat("Outcome", run.outcome),
            overgo.stat("Inputs", (run.inputs || []).length),
            overgo.stat("Outputs", (run.outputs || []).length)),
          el("div", { class: "row" }, overgo.artifactLink(run.id, null, true), pin), evidence);
        if (record) renderTrace(overgo, evidence, record, baseline && baseline.run !== record.run ? baseline : null);
      }, { loading: "Loading the run…" });

      function outcomeClass(outcome) { return outcome === "succeeded" ? "ok" : (outcome === "failed" ? "caution" : ""); }
      // A run is named by its recipe's model as the Generate and Train pages name it (a capability's name); the
      // recipe's identity is its detail (moss-page/names).
      let names = new Map(), generation = new Map();
      // A listing that fails leaves its runs named by their recipes, and says why beside the count.
      let unnamed = "";
      const load = overgo.read(host, async (signal) => {
        unnamed = "";
        const capabilities = (scope) => overgo.api.get("/" + scope + "/capabilities", { signal }).catch((err) => {
          unnamed = "models of " + scope + " runs unnamed: " + overgo.friendlyError(err);
          return [];
        });
        const runs = () => {
          const query = new URLSearchParams({ limit: String(limit) });
          if (asked.cursor) query.set("cursor", asked.cursor);
          return overgo.api.get("/runs?" + query, { signal });
        };
        const [data, ...listed] = await Promise.all([runs().catch((err) => {
          if (err.status === 501) throw new Error("Run browsing is not configured on this server.");
          // A page the server no longer continues (410 view_expired) is read again from the top.
          if (err.status !== 410 || !asked.cursor) throw err;
          asked = top;
          return runs();
        }), capabilities("generation"), capabilities("training")]);
        generation = new Map(listed[0].map(item => [item.recipe, item]));
        names = new Map(listed.flat().filter((capability) => capability.name).map((capability) => [capability.recipe, capability.name]));
        return data;
      }, (data) => {
        shown = asked;
        nextCursor = data.next || "";
        const first = data.count === 0 ? 0 : shown.start + 1;
        const last = shown.start + data.runs.length;
        status.textContent = first + "-" + last + " of " + fmt.grouped(data.count) + " runs" + (unnamed ? " · " + unnamed : "");
        prev.disabled = shown.prior.length === 0;
        next.disabled = !nextCursor;
        // One page needs no paging: the count says it all; no runs at all says so instead of empty headers.
        prev.hidden = next.hidden = prev.disabled && next.disabled;
        if (!data.count) {
          status.textContent = "No training runs yet. A run appears here once a training job finishes.";
          host.replaceChildren();
          return;
        }

        // A run reads as the model it ran, how it ended, how long it took and what it used and made; its recipe and
        // commit are reference (moss-page/names). The store records no time a run ended, so no date is shown.
        const took = (ms) => ms < 1000 ? ms.toFixed(0) + " ms" : fmt.duration(ms);
        const table = el("table", { class: "grid" }, overgo.headerRow(["model", "outcome", "took", "slowest phases", "inputs and outputs", "commit"]));
        for (const run of data.runs) {
          const phases = [...(run.phases || [])].sort((a, b) => b.ms - a.ms).slice(0, 3)
            .map((phase) => phase.phase + " " + took(phase.ms)).join(", ");
          const named = names.get(run.recipe);
          table.appendChild(overgo.tableRow([
            overgo.action("quiet", { class: named ? "" : "mono", title: "recipe " + run.recipe, text: named || fmt.shortID(run.recipe), "data-run": run.id, onclick: () => {
              location.hash = runAddress({ run }, comparison);
            } }),
            el("span", { class: "tag " + outcomeClass(run.outcome), text: run.outcome }),
            run.measured_ms ? took(run.measured_ms) : null, phases ? el("span", { class: "dim", text: phases }) : null,
            run.inputs + " in · " + run.outputs + " out", run.code_commit ? el("span", { class: "note mono", text: run.code_commit.slice(0, 10) }) : null]));
        }
        host.replaceChildren(table);
      }, { loading: "Loading runs…" });
      function followRun() {
        if (!location.hash.startsWith("#runs?") && location.hash !== "#runs") return;
        chosen = new URLSearchParams(location.hash.split("?")[1]);
        comparison = null;
        detail.replaceChildren();
        return showDetail();
      }
      await load();
      overgo.listen(window, "hashchange", followRun);
      if (location.hash.startsWith("#runs?")) await followRun();
    },
  });
})();
