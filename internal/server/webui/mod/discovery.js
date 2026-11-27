/* Library: model and dataset discovery. Three surfaces in one panel: the
   local catalog exactly as the store proves it servable, Hugging Face search
   over models and datasets, and verified download jobs with live progress.
   Downloads land under the server's configured root through the hub client's
   digest-verified path. */
(function () {
  "use strict";
  window.overgo.registerTab({
    id: "library",
    mount(panel, overgo) {
      const { el, fmt } = overgo;

      // ---- local catalog: the newest read wins ----
      const catalogBody = el("tbody"), catalogNote = el("div", { class: "note" });
      const refreshCatalog = overgo.read(catalogNote, (signal) => overgo.api.get("/catalog/models", { signal }), (catalog) => {
        overgo.clear(catalogBody);
        const models = catalog.models || [];
        const { profiles = {}, datasets = {} } = catalog.coverage || {};
        const verified = models.filter((entry) => entry.verification === "verified").length;
        const parts = [models.length && models.length + (models.length === 1 ? " model is here, " : " models are here, ") + verified + " verified",
          profiles.registered && profiles.published + " of " + profiles.registered + " architecture profiles published",
          datasets.registered && datasets.available + " of " + datasets.registered + " datasets on disk", catalog.truncated && "the listing is truncated, so not every model is shown"].filter(Boolean);
        catalogNote.textContent = parts.length ? parts.join(" · ") :
          "No model is here yet. Search Hugging Face or add a model from disk below.";
        // Verified is what the listing counts once; a tag names only a state that differs from it, and every model listed runs.
        const standing = (capability) => {
          if (capability.stale) return " · stale";
          return capability.tier && capability.tier !== "verified" ? " · " + capability.tier : "";
        };
        const names = overgo.modelNames(models);
        for (const entry of models) {
          const state = entry.verification === "verified" ? [] : [el("span", {
            class: "tag mr-s1", title: entry.verification_reason || "It runs from its own files, and nothing has measured it.", text: entry.verification })];
          const capabilities = el("span", {}, ...state, ...(entry.capabilities || []).map((capability) => el("span", {
            class: "tag mr-s1", title: capability.stale || capability.recipe, text: capability.task + standing(capability) })));
          // A hosted model retires from its row with the section's reason; the catalog relists without it.
          const retire = (entry.location || "").startsWith("remote://") ? overgo.action("danger", { text: "Retire", onclick: async () => {
            try { await overgo.api.post("/library/providers/retire", { location: entry.location, reason: providerReason.value.trim() || "retired from the Library tab" }); refreshCatalog(); } catch (err) { catalogNote.replaceChildren(overgo.failure(err)); }
          } }) : "";
          // A model reads by its file and what it does; its identity follows for reference.
          const line = overgo.tableRow([el("span", { title: entry.location || "", text: names.get(entry.model) }), capabilities,
            el("span", { class: "note mono nowrap", title: entry.model, text: fmt.shortID(entry.model) }), entry.present ? retire : el("span", { class: "tag", text: "missing bytes" })]);
          ["Model", "Capabilities", "Identity", "Status"].forEach((label, index) => { line.children[index].dataset.label = label; });
          catalogBody.appendChild(line);
        }
      }, { loading: "Loading the catalog…" });

      // ---- hub search ----
      // Each form of the Library is fields the one builder draws (page-forms/data-tabs): a label that stays as a person
      // types, where a placeholder had been the field's only name. The placeholders stand as they did, since the
      // browser tests and the model journeys find a field by its own.
      const line = (label, placeholder, more) => overgo.controlInput({ type: "string", label, placeholder, ...more });
      // fields: controls in one grid, each under a short name a person reads; the control keeps its full name for a reader.
      const fields = (...named) => el("div", { class: "control-grid" }, ...named.map(([name, control]) => overgo.field(name, control)));
      const query = line("Search the Hugging Face hub", "Search the Hugging Face hub");
      const kind = overgo.controlInput({ type: "pick", label: "search kind", options: [["models", "models"], ["datasets", "datasets"]] });
      const searchNote = el("span", { class: "note" });
      const resultsBody = el("tbody");
      const searchButton = overgo.action("primary", {}, "Search");
      const searchCancel = overgo.action("secondary", { hidden: true }, "Cancel");
      const runSearch = overgo.runner(searchButton, searchCancel, {
        onError: (err) => { searchNote.textContent = overgo.friendlyError(err); },
      });
      function search() {
        return runSearch(async (signal) => {
          searchNote.textContent = "Searching…";
          const path = "/hub/search?kind=" + kind.value + "&q=" + encodeURIComponent(query.value);
          const found = await overgo.api.get(path, { signal });
          overgo.clear(resultsBody);
          const results = found.results || [];
          const counted = results.length === 1 ? "1 result" : results.length + " results";
          searchNote.textContent = results.length ? counted : "No results";
          for (const listing of results) {
            const download = overgo.action("secondary", { onclick: () => startDownload(listing.id) }, "Add");
            resultsBody.appendChild(overgo.tableRow([listing.id, fmt.compact(listing.downloads || 0), fmt.compact(listing.likes || 0), listing.gated ? el("span", { class: "tag caution", text: "gated" }) : download]));
          }
        });
      }
      query.addEventListener("keydown", (event) => { if (event.key === "Enter") search(); }); searchButton.addEventListener("click", search);

      // ---- downloads ----
      const jobsBody = el("tbody");
      const localBody = el("tbody");
      const jobsNote = el("div", { class: "note" });
      // Adding a hub model downloads it, then registers and validates it once the download lands. The download is a
      // run the page follows to its end, heard on the stream with no request of its own open, so the page says it
      // awaits it (overgo.awaited) from the press until the download ends, either way, or the tab is left.
      const chained = new Map();
      const followed = (repository) => { if (!chained.has(repository)) chained.set(repository, overgo.awaited()); };
      const ended = (repository) => { const end = chained.get(repository); if (end) { chained.delete(repository); end(); } return !!end; };
      overgo.onRelease(() => { for (const repository of [...chained.keys()]) ended(repository); });
      async function startDownload(repository) {
        jobsNote.textContent = "starting " + repository + "…";
        followed(repository);
        try { await overgo.api.post("/hub/downloads", { kind: kind.value, repository: repository, revision: "", directory: "" }); jobsNote.textContent = ""; }
        catch (err) { ended(repository); jobsNote.textContent = overgo.friendlyError(err); }
      }
      // ---- the lifecycle after a download: register, then validate; a model validates as an operation the
      // strip shows, a dataset by preview. Adding runs both; each button shows its step and runs it again ----
      const lifecycles = new Map();
      function stageOf(job) {
        if (!lifecycles.has(job.id)) lifecycles.set(job.id, { host: el("span"), registered: null, pending: false });
        return lifecycles.get(job.id);
      }
      async function step(job, run) {
        const stage = stageOf(job);
        if (stage.pending) return false;
        stage.pending = true; redraw(job);
        try { await run(stage, job.repository.split("/").pop()); return true; }
        catch (err) { stage.host.replaceChildren(overgo.failure(err)); return false; }
        finally { stage.pending = false; redraw(job); }
      }
      // registration: a model by its file, a dataset file importing a common chat format, or a downloaded directory.
      function registration(job, name) {
        if (job.kind !== "datasets") return { kind: "model", path: job.destination, projector: job.projector || "" };
        return job.source ? { kind: "dataset", name, path: job.source } : { kind: "dataset", name, directory: job.destination };
      }
      const register = (job) => step(job, async (stage, name) => {
        if (stage.registered) return;
        stage.registered = await overgo.api.post("/library/register", registration(job, name));
        const imported = stage.imported = (stage.registered.formats || []).length ? " · " + stage.registered.files + " conversations from " + stage.registered.formats.join(", ") : "";
        stage.host.replaceChildren(el("span", { class: "note" }, "registered ", overgo.artifactLink(stage.registered.recipe || stage.registered.dataset),
          stage.registered.projector ? " with projector " + (stage.registered.media || []).join("/") : "", imported));
        refreshCatalog();
      });
      const validate = (job) => step(job, async (stage, name) => {
        if (job.kind === "datasets") {
          const preview = await overgo.api.post("/datasets/preview", { name, position: 0, limit: 1 });
          stage.host.replaceChildren(el("span", { class: "note", text: "validated: " + preview.examples.length + " example previewed" + (stage.imported || "") }));
          return;
        }
        const admitted = await overgo.api.post("/library/validate", { path: stage.registered.path, projector: stage.registered.projector || "" });
        stage.host.replaceChildren(el("span", { class: "note" }, "validating in operation ", overgo.artifactLink(admitted.operation), admitted.projector ? " · projector" : ""));
        if (!overgo.signal.aborted && panel.classList.contains('active')) overgo.showOperation(admitted.operation);
      });
      async function add(job) { if (await register(job) && stageOf(job).registered) await validate(job); }
      function redraw(job) { const stage = stageOf(job); if (!overgo.signal.aborted && stage.cell) stage.cell.replaceWith(lifecycle(job)); }
      function lifecycle(job) {
        const stage = stageOf(job);
        const cell = el("span", { class: "row" });
        stage.cell = cell;
        if (job.state !== "succeeded") return cell;
        cell.append(
          overgo.action("secondary", { text: stage.registered ? "registered" : "register", disabled: !!stage.registered || stage.pending, onclick: () => register(job) }),
          overgo.action("primary", { text: "validate", disabled: !stage.registered || stage.pending, onclick: () => validate(job) }),
          stage.host);
        return cell;
      }
      // Download jobs arrive on the runtime stream: every job at connect, then again whenever one reads
      // differently. A server with no download surface (the cold page) says why; the tab remounts when a model serves.
      let streamRefusal = false;
      overgo.subscribe((event, data) => {
        if (event === "stream.idle" || event === "stream.error") { jobsNote.textContent = overgo.friendlyError(data); streamRefusal = true; }
        if (event === "stream.ready" && streamRefusal) { jobsNote.textContent = ""; streamRefusal = false; }
        if (event !== "hub.downloads") return;
        jobsBody.replaceChildren(...(data || []).map((job) => {
          const progress = job.total > 0 ? Math.floor(job.received * 100 / job.total) + "%" : "";
          const state = job.state === "failed" ? el("span", { class: "tag caution", text: "failed" }) : job.state === "succeeded" ? el("span", { class: "tag ok", text: "done" }) : el("span", { class: "tag", text: progress || "running" });
          return overgo.tableRow([job.repository, state, job.file || (job.state === "failed" ? job.error : ""), job.total > 0 ? fmt.bytes(job.received) + " / " + fmt.bytes(job.total) : (job.files ? job.files + " files" : ""), lifecycle(job)]);
        }));
        for (const job of data || []) {
          if (job.state === "succeeded" && ended(job.repository)) add(job);
          else if (job.state === "failed") ended(job.repository);
        }
      }, { whileShown: true });


      // Each job of the Library is a section on its own surface: what is here, the hub, the two ways in from disk, what
      // they started, and the hosted providers.
      const downloads = overgo.section("Downloads", null,
        jobsNote,
        el("table", { class: "grid hide-empty" }, el("thead", null, overgo.headerRow(["repository", "state", "file", "progress", "register · validate"])), localBody, jobsBody),
        // The table hides while it holds no row, and this stands in its place (style.css).
        overgo.empty("Nothing has come in yet. A model added from the hub or from disk, and a dataset imported, show here with their progress."));
      panel.append(
        overgo.section("Local models", { actions: [overgo.action("quiet", { text: 'Refresh catalog', onclick: refreshCatalog })] },
          catalogNote,
          el("table", { class: "grid stack hide-empty" }, el("thead", null, overgo.headerRow(["Model", "Capabilities", "Identity", "Status"])), catalogBody)),
        overgo.section("Hugging Face", null,
          fields(["Kind", kind], ["Search", query]), el("div", { class: "row" }, searchButton, searchCancel, searchNote),
          el("table", { class: "grid hide-empty" }, el("thead", null, overgo.headerRow(["repository", "downloads", "likes", ""])), resultsBody)),
        downloads);

      // ---- a local model: a GGUF (or its directory) already on disk, with its projector, rides the same lifecycle ----
      const localModel = line("Model GGUF or directory on disk", "model GGUF or directory on disk");
      const localProjector = line("Projector GGUF (optional)", "projector GGUF (optional)");
      const localButton = overgo.action("secondary", { text: "Add a local model", onclick: () => {
        const path = localModel.value.trim(); if (!path) return;
        const job = { id: "local:" + path, kind: "models", state: "succeeded", repository: path, destination: path, projector: localProjector.value.trim() };
        localBody.replaceChildren(overgo.tableRow([path, el("span", { class: "tag ok", text: "local" }), job.projector, "", lifecycle(job)]));
        add(job);
      } });
      const fromDisk = overgo.section("Add a model from disk", null, fields(["Model", localModel], ["Projector", localProjector]), el("div", { class: "row" }, localButton));

      // ---- a dataset file in alpaca, ShareGPT or OpenAI messages form imports as conversations, one per record ----
      const datasetSource = line("Chat dataset file on disk", "alpaca, ShareGPT or OpenAI messages file (.json or .jsonl)");
      const datasetName = line("Dataset name", "dataset name");
      const datasetButton = overgo.action("secondary", { text: "Import a dataset file", onclick: () => {
        const path = datasetSource.value.trim(), name = datasetName.value.trim(); if (!path || !name) return;
        const job = { id: "import:" + path, kind: "datasets", state: "succeeded", repository: name, source: path };
        localBody.replaceChildren(overgo.tableRow([name, el("span", { class: "tag ok", text: "import" }), path, "", lifecycle(job)]));
        add(job);
      } });
      // Each way a model or dataset comes in is its own section; Downloads then follows what they started.
      downloads.before(fromDisk, overgo.section("Import a chat dataset", null,
        fields(["File", datasetSource], ["Name", datasetName]), el("div", { class: "row" }, datasetButton),
        el("p", { class: "note", text: "Imported conversations preview under Datasets; the workbench trains preference and rollout datasets." })));

      // ---- a hosted provider: the declaration the CLI file carries, committed through the library route; the catalog relists ----
      const providerFields = ["name", "endpoint", "key variable", "model ids (comma-separated)", "context length (optional)"].map((named) => line("provider " + named, named));
      // A key typed here lists a provider not declared yet: it goes to that endpoint for the one listing and is kept nowhere. A declared provider lists under its variable.
      const providerKey = line("provider key to list with", "key, to list before declaring", { secret: true });
      const providerNote = el("span", { class: "note", role: "status", "aria-label": "provider answer" });
      const providerListing = el("span", { class: "row" });
      const providerReason = line("retirement reason", "retirement reason (the endpoint gone, the key withdrawn)");
      const providerValues = () => providerFields.map((field) => field.value.trim());
      const providerButton = overgo.action("secondary", { text: "Declare a hosted provider", onclick: async () => {
        const [name, endpoint, keyEnvironment, models, contextLength] = providerValues();
        try {
          const declared = await overgo.api.post("/library/register", { kind: "provider", name, endpoint, key_environment: keyEnvironment, models: models.split(",").map((id) => id.trim()).filter(Boolean), context_length: Number(contextLength) || 0 });
          providerNote.replaceChildren(...(declared.declared || []).map((item) => el("span", { class: "tag", title: item.recipe, text: item.location + (item.refusal ? " · " + item.refusal : "") })));
          refreshCatalog();
        } catch (err) { providerNote.textContent = overgo.friendlyError(err); }
      } });
      // The provider's own listing (its key gates it): a listed model picked here fills the model ids and its declared context length.
      const listButton = overgo.action("secondary", { text: "list the provider's models", onclick: async () => {
        const [, endpoint, keyEnvironment] = providerValues();
        try {
          const listed = await overgo.api.post("/library/providers/models", providerKey.value ? { endpoint, key: providerKey.value } : { endpoint, key_environment: keyEnvironment });
          providerListing.replaceChildren(...(listed.models || []).map((model) => overgo.action("secondary", { text: model.id + (model.context_length ? " · " + model.context_length : ""), title: model.name || model.id, onclick: () => {
            providerFields[3].value = [...providerFields[3].value.split(",").map((id) => id.trim()).filter(Boolean), model.id].join(", "); if (model.context_length) providerFields[4].value = String(model.context_length);
          } })));
        } catch (err) { providerNote.textContent = overgo.friendlyError(err); }
      } });
      panel.append(overgo.section("Hosted providers", null, fields(...providerFields.map((control, index) => [["Name", "Endpoint", "Key variable", "Model ids", "Context length"][index], control]), ["Key", providerKey]), el("div", { class: "row" }, listButton, providerButton), providerListing, providerNote, fields(["Retirement reason", providerReason])));

      // The Library shows its models or, as a view the way Inspect's analyses are, the scorecard: one at a time, the
      // scorecard one choice away and with no navigation entry of its own.
      overgo.viewChooser(panel, "library", "Models", "Library views", (node, hidden) => { node.hidden = hidden; });

      // Each showing reads the catalog again.
      overgo.whileActive(refreshCatalog);
    },
  });
})();
