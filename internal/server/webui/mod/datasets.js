/* Datasets · active OvergoDB catalog. */
(function () {
  "use strict";
  window.overgo.registerTab({
    id: "datasets",
    async mount(panel, overgo) {
      const { el } = overgo;
      // The registry reads into a host of its own: a refresh renders the read's host again, and would wipe the
      // drafting section below it, with what a person typed there, if both lived in the panel.
      const registry = el("div");
      const load = overgo.read(registry, async (signal) => {
        try {
          return await overgo.api.get("/datasets", { signal });
        } catch (err) {
          // A store with no dataset catalog yet is empty, not failing; a server without the catalog says so.
          if (err.status === 404) return null;
          if (err.status === 501) throw new Error("Dataset browsing is not configured on this server.");
          throw err;
        }
      }, render, { loading: "Loading datasets…" });

      // demoSets: the small demonstration sets the server carries, by the name each registers under. One press registers
      // one, so a person with no data of their own yet can try Train; a set the catalog already holds is not offered again.
      const demoSets = [["demo-instruction", "Add the demo instruction set"], ["demo-identity", "Add the demo identity set"]];
      function demoRow(present) {
        const status = el("div", { class: "note", role: "status", "aria-label": "demo dataset status" });
        // The Library's change event refreshes no read of /datasets, so the tab reads its own catalog again.
        return el("div", { class: "row" }, ...demoSets.filter(([name]) => !present.includes(name)).map(([name, text]) =>
          overgo.action("secondary", { text, onclick: () => overgo.act(status, async (signal) => { await overgo.api.post("/library/register", { kind: "dataset", demo: name }, { signal }); await load(); }) })), status);
      }

      function render(data) {
        // No catalog yet: say so, and open the Library's import, where a chat dataset file comes in.
        if (!data) {
          registry.replaceChildren(el("div", { class: "section-title", text: "Datasets" }),
            el("p", { class: "note", text: "No datasets are catalogued yet. Import a chat dataset file (alpaca, ShareGPT or OpenAI messages) and its conversations list here." }),
            overgo.action("secondary", { text: "Import a chat dataset", onclick: () => overgo.openLibrary("input[aria-label='Chat dataset file on disk']") }),
            demoRow([]));
          return;
        }
        const search = overgo.controlInput({ type: "string", search: true, label: "Filter datasets", placeholder: "filter by name / source / modality / format…" });
        search.classList.add("mw-440", "my-s2");
        const host = el("div");
        const preview = el("div");
        registry.replaceChildren(
          el("div", { class: "section-title", text: "Dataset registry" }),
          el("div", { class: "lens-summary" },
            el("span", { class: "note", text: data.count + " datasets" }),
            el("span", { class: "note mono", title: data.catalog, text: overgo.fmt.shortID(data.catalog) })),
          demoRow((data.datasets || []).map((d) => d.name)), search, host, preview);

        // previewText: a record in the OpenAI messages form reads as its conversation, any other text as written.
        function previewText(text) {
          let record = null;
          try { record = JSON.parse(text); } catch (_) { /* not JSON: shown as written */ }
          const messages = record && Array.isArray(record.messages) ? record.messages : null;
          if (!messages) return el("pre", { class: "preview-text", text });
          return el("div", { class: "dataset-conversation" }, ...messages.map((message) =>
            el("div", { class: "dataset-turn" }, el("strong", { text: message.role }), el("span", { class: "preview-text", text: message.content }))));
        }
        // The newest chosen dataset owns the preview: choosing another aborts the earlier read.
        let chosen = "";
        const showPreview = overgo.read(preview, (signal) => overgo.api.post("/datasets/preview", { name: chosen, position: 0, limit: 1 }, { signal }), (result) => {
          preview.replaceChildren(
            el("div", { class: "section-title", text: chosen }),
            ...result.examples.map((example) => el("div", { class: "dataset-example" },
              el("div", { class: "mono", text: example.id }),
              ...example.values.map((value) => el("div", {},
                el("span", { class: "tag", text: value.role + " / " + value.modality }),
                value.text ? previewText(value.text) :
                  el("span", { class: "note", text: value.encoding + " / " + value.bytes + " bytes" }))))));
        }, { loading: null });

        function renderRows() {
          const query = search.value.trim().toLowerCase();
          const rows = (data.datasets || []).filter((d) =>
            !query || [d.name, d.source, d.modality, ...(d.formats || [])].some((v) => (v || "").toLowerCase().includes(query)));
          const table = el("table", { class: "grid" }, overgo.headerRow(["name", "source", "modality", "format", "files", "status"]));
          for (const d of rows) {
            table.appendChild(overgo.tableRow([overgo.action("quiet", { class: "mono", text: d.name, onclick: () => { chosen = d.name; showPreview(); } }),
              el("span", { class: "tag", text: d.source || "—" }), el("span", { text: d.modality || "—" }), el("span", { text: (d.formats || []).join(", ") || "—" }),
              String(d.files || 0), el("span", { class: "tag " + (d.available ? "ok" : "caution"), text: d.available ? "available" : "missing" })]));
          }
          host.replaceChildren(el("div", { class: "note", text: rows.length + " shown" }), table);
        }
        search.addEventListener("input", renderRows);
        renderRows();
      }

      // draftTemplates: the server's drafting templates, by the id a request names and the words a person picks one by.
      // The page never types an instruction: the server holds each template's.
      const draftTemplates = [["grounded-qa", "Questions and answers from the text"], ["text-to-sql", "Questions and SQL queries from a table"]];
      // draftSection: the served model drafts one question and answer from each passage of pasted text, or of a chosen
      // document, and the pairs register as a conversation dataset. A chosen document is stored through the artifact
      // intake and named to the server by its id; it is drafted from in place of the pasted text until it is removed.
      // The server says when its datasets changed, and the registry above reads them again.
      function draftSection() {
        const template = overgo.controlInput({ type: "pick", label: "Drafting template", options: draftTemplates });
        template.classList.add("w-auto");
        const name = overgo.controlInput({ type: "string", label: "Drafted dataset name", placeholder: "dataset name" });
        const text = overgo.controlInput({ type: "prose", label: "Text to draft from", rows: 6, placeholder: "Paste the text to draft questions and answers from, or choose a document." });
        text.classList.add("my-s2");
        const picker = overgo.controlInput({ type: "file", label: "Document to draft from", accept: "text/plain,text/markdown,text/csv,application/json,application/pdf,.txt,.md,.csv,.json,.pdf" });
        const source = el("span", { class: "note", role: "status" });
        const picked = () => { const file = picker.files[0]; source.textContent = file ? "Drafting from " + file.name + "." : ""; remove.hidden = !file; text.disabled = !!file; };
        const remove = overgo.action("quiet", { text: "Remove the document", hidden: true, onclick: () => { picker.value = ""; picked(); } });
        picker.addEventListener("change", picked);
        const result = el("div", { class: "artifact-links", role: "status", "aria-label": "drafting result" });
        const run = overgo.action("primary", { text: "Draft dataset" });
        const cancel = overgo.action("secondary", { text: "Cancel", hidden: true });
        // A refusal keeps what was typed: its recovery is the same request sent again, not a reload of the tab.
        const draft = overgo.runner(run, cancel, {
          onCancel: () => result.replaceChildren(el("span", { class: "note", text: "Drafting stopped; no dataset was made." })),
          onError: (err) => result.replaceChildren(overgo.failure(err, overgo.action("quiet", { text: "Draft again", onclick: () => run.click() }))),
        });
        run.addEventListener("click", () => draft(async (signal) => {
          result.replaceChildren(el("span", { class: "note", text: "Drafting with the served model…" }));
          const request = { name: name.value.trim(), template: template.value };
          const file = picker.files[0];
          if (file) request.document = (await overgo.api.upload("/artifacts/intake", file, { signal })).id;
          else request.text = text.value;
          const answer = await overgo.api.post("/datasets/draft", request, { signal });
          let said = "Drafted " + answer.files + (answer.files === 1 ? " conversation" : " conversations") + " into " + answer.name;
          if (answer.skipped) said += "; passages that gave no pair and were left out: " + answer.skipped;
          result.replaceChildren(el("span", { class: "note", text: said + ". " }), overgo.artifactLink(answer.dataset, "Stored dataset"));
        }));
        return el("div", {}, el("div", { class: "section-title", text: "Draft a dataset from a document" }),
          el("p", { class: "note", text: "The served model writes one question and its answer from each passage of the text, and the pairs become a conversation dataset." }),
          el("div", { class: "row" }, template, name), text,
          el("div", { class: "row" }, overgo.action("secondary", { text: "Choose a document", onclick: () => picker.click() }), picker, source, remove, run, cancel), result);
      }
      panel.replaceChildren(registry, draftSection());
      await load();
    },
  });
})();
