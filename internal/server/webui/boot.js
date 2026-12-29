/* overgo_gui boot: the thin-client core. Defines window.overgo (fetch helpers
   with bearer injection, a DOM helper, a tab registry), loads the libraries
   and the manifest's modules, and wires the shell; nothing here holds state
   a re-fetch cannot rebuild. */
(function () {
  "use strict";
  // The parts every tab is built from are parts.js's (page-parts/parts): the shell reads them here, and gives them the
  // two things they ask of it once it has them (bind, below artifactResource).
  const { el, clear, errorBanner, friendlyError, failure, runner, stat, fold, headerRow, tableRow, table, field, section, sectionsInto, heading, absent, empty: emptyState, refused, action, icon, latest } = window.overgoParts;
  const KEY_STORAGE = "overgo.apiKey";
  const errors = []; // every window error since boot; the browser lane asserts none
  window.addEventListener("error", (event) => errors.push(String(event.message)));
  window.addEventListener("unhandledrejection", (event) => errors.push(String(event.reason)));

  // The key lives in memory for the page session; browser storage is opt-in via the
  // "remember" control so a shared machine never keeps a key the operator did not ask it to keep.
  let sessionKey = "";
  try { sessionKey = localStorage.getItem(KEY_STORAGE) || ""; } catch (_) { /* storage unavailable */ }
  const keyWasPersisted = sessionKey !== "";

  function getKey() { return sessionKey; }
  function setKey(value, remember) {
    const changed = sessionKey !== (value || '');
    sessionKey = value || "";
    try {
      if (remember && sessionKey) localStorage.setItem(KEY_STORAGE, sessionKey);
      else localStorage.removeItem(KEY_STORAGE);
    } catch (_) { /* storage unavailable; the in-memory key still works */ }
    if (changed && window.overgo && window.overgo.runtimeEvents) window.overgo.runtimeEvents.restart();
  }

  function authHeaders(extra) {
    const headers = Object.assign({}, extra || {});
    const key = getKey();
    if (key) headers["Authorization"] = "Bearer " + key;
    return headers;
  }

  // Parse a JSON body; surface the server's error message on failure.
  async function readJSON(response) {
    const text = await response.text();
    let body = null, parsed = !text;
    try { if (text) { body = JSON.parse(text); parsed = true; } } catch (_) { /* non-JSON */ }
    if (!response.ok) {
      const message = (body && body.error && (body.error.message || body.error)) ||
        (body && body.message) || text || ("HTTP " + response.status);
      const error = new Error(message);
      error.status = response.status;
      error.code = body && body.error && body.error.code;
      error.type = body && body.error && body.error.type;
      throw error;
    }
    if (!parsed) throw new Error("The server answered with something other than JSON.");
    return body;
  }

  // A finite request stays in flight through its body. A live stream is ready once its headers arrive.
  let inFlight = 0;
  async function tracked(work) {
    inFlight++;
    try { return await work; } finally { inFlight--; }
  }
  function receive(request, consume, onHeaders) {
    // Only a failed fetch means no answer came. A body or callback can fail after the server answered.
    return tracked(request.catch((err) => {
      if (err instanceof TypeError) err.unanswered = true;
      throw err;
    }).then((response) => {
      if (onHeaders) onHeaders(response.headers);
      if (!response.ok) return readJSON(response);
      return consume ? consume(response) : response;
    }));
  }
  // requestNumbers: the number each submission whose last try went unanswered was sent under, by what it asked
  // for; newRequestNumber is a UUID where the browser makes one and 128 random bits in hex where it does not.
  const requestNumbers = new Map();
  const unansweredSubmissionLimit = 16;
  // gatewayStatuses are the answers a timeout or a gateway gives for a server that may have started the run: they leave
  // a submission unanswered, so its next try goes under the same number.
  const gatewayStatuses = [408, 502, 503, 504];
  const requestNumberBytes = 16;
  function newRequestNumber() {
    if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
    return Array.from(crypto.getRandomValues(new Uint8Array(requestNumberBytes)), (byte) => byte.toString(16).padStart(2, "0")).join("");
  }
  // readPaths: the paths each workspace read fetched, keyed by its signal, so a changed inventory refreshes it.
  const readPaths = new WeakMap();
  const api = {
    inFlight() { return inFlight; },
    async get(path, opts) {
      const paths = opts && opts.signal && readPaths.get(opts.signal);
      if (paths) paths.add(path);
      return receive(fetch(path, { headers: authHeaders(), signal: opts && opts.signal }), readJSON, opts?.onHeaders);
    },
    async post(path, body, opts) {
      return receive(fetch(path, { method: "POST", headers: authHeaders({ "Content-Type": "application/json" }), body: JSON.stringify(body), signal: opts && opts.signal }), readJSON);
    },
    // submit: a POST of a run the server numbers, so a response lost on its way back leaves the next try of the
    // same submission to find the operation the first started rather than start another. The number is kept only
    // while the last try got no answer from the server, or only a timeout's or a gateway's; any other answer, a
    // refusal too, settles it.
    async submit(path, body, opts) {
      const signature = (opts?.voiceTurn || '') + path + JSON.stringify(body);
      const request = requestNumbers.get(signature) || newRequestNumber();
      requestNumbers.delete(signature);
      requestNumbers.set(signature, request);
      if (requestNumbers.size > unansweredSubmissionLimit) requestNumbers.delete(requestNumbers.keys().next().value);
      try {
        const submit = opts?.events ? api.stream.bind(api) : api.post.bind(api);
        const answer = await submit(path, Object.assign({}, body, { request }), opts);
        if (!opts?.events || answer.headers.get('X-Overgo-Operation')) requestNumbers.delete(signature);
        return answer;
      } catch (err) {
        if (err.status && !gatewayStatuses.includes(err.status)) requestNumbers.delete(signature);
        throw err;
      }
    },
    // upload: a file's bytes under their own media type (opts.mediaType sends the body raw); the server answers the stored artifact.
    async upload(path, file, opts) { return tracked(readJSON(await this.stream(path, file, Object.assign({ mediaType: file.type || 'application/octet-stream' }, opts)))); },
    // form: a multipart form (files with their fields); the server answers JSON.
    async form(path, form, opts) { return tracked(readJSON(await this.stream(path, form, opts))); },
    // stream: a POST of JSON, raw bytes (opts.mediaType) or a multipart form (a FormData body names its own boundary).
    async stream(path, body, opts) {
      const method = (opts && opts.method) || "POST", raw = opts && opts.mediaType, form = body instanceof FormData;
      const contentType = raw ? { "Content-Type": raw } : form ? {} : { "Content-Type": "application/json" };
      if (opts?.events) contentType.Accept = 'text/event-stream';
      if (opts?.voiceTurn) contentType['X-Overgo-Voice-Turn'] = opts.voiceTurn;
      return receive(fetch(path, { method, headers: authHeaders(method === "POST" ? contentType : {}), body: method !== "POST" ? undefined : raw || form ? body : JSON.stringify(body), signal: opts && opts.signal }));
    },
    async events(path, handler, opts) {
      const response = await receive(fetch(path, { headers: authHeaders(), signal: opts && opts.signal }));
      for await (const { event, data } of sseEvents(response)) handler(event, data);
    },
    // delete: a DELETE with its inputs in the query; the server answers JSON.
    async delete(path, opts) { return tracked(readJSON(await this.stream(path, null, Object.assign({ method: "DELETE" }, opts)))); },
    // blob: an artifact's bytes (a media output taken back as input).
    async blob(path, opts) { return tracked((await this.stream(path, null, Object.assign({ method: "GET" }, opts))).blob()); },
  };

  // sseEvents: the one reader of a server-sent event stream; yields each
  // block's event name and parsed data (the stream adapters and api.events).
  async function* sseEvents(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffered = "";
    try {
    for (;;) {
      const chunk = await reader.read();
      buffered += decoder.decode(chunk.value || new Uint8Array(), { stream: !chunk.done });
      let boundary;
      while ((boundary = buffered.indexOf("\n\n")) >= 0) {
        const block = buffered.slice(0, boundary);
        buffered = buffered.slice(boundary + 2);
        let event = "message";
        const data = [];
        for (const line of block.split("\n")) { if (line.startsWith("event: ")) event = line.slice(7); else if (line.startsWith("data: ")) data.push(line.slice(6)); }
        if (!data.length) continue;
        const joined = data.join("\n");
        if (joined === "[DONE]") { yield { event: "done", data: null }; continue; }
        let parsed;
        try { parsed = JSON.parse(joined); } catch (_) { continue; }
        yield { event, data: parsed };
      }
      if (chunk.done) return;
    }
    } finally { try { await reader.cancel(); } finally { reader.releaseLock(); } }
  }

  // /analyze/model serves the Model tab and the lens; one cached promise per
  // page load, cleared on rejection and on a key change.
  let modelPromise = null;
  function modelInfo() { return modelPromise || (modelPromise = api.get("/analyze/model").catch((err) => { modelPromise = null; throw err; })); }
  // invalidateModel: what was read of the served model under the old key or the old model is read again, the status
  // line's catalog listing with it (status_line.js).
  function invalidateModel() { modelPromise = null; window.overgo.forgetCatalog(); }

  // Native media and links cannot send a bearer header. Fetch protected bytes
  // through the shared client and release their object URLs when removed. An
  // element's own load (its src) stops with it; a download the person asked
  // for by a link has no controller here and completes though a re-render
  // replaces the link (SQA-698: an operation's live events re-drew its detail
  // and dropped the result the person was downloading).
  const artifactResources = new Map();
  new MutationObserver(() => {
    for (const [node, resource] of artifactResources) {
      if (!node.isConnected) {
        if (node instanceof HTMLMediaElement) node.pause();
        if (resource.controller) resource.controller.abort();
        if (resource.url) URL.revokeObjectURL(resource.url);
        if (resource.failure) resource.failure.remove();
        artifactResources.delete(node);
      }
    }
  }).observe(document.documentElement, { childList: true, subtree: true });
  function resourceFor(node) {
    if (!artifactResources.has(node)) artifactResources.set(node, {});
    return artifactResources.get(node);
  }
  function resourceURL(node, body) {
    const resource = resourceFor(node);
    if (resource.url) URL.revokeObjectURL(resource.url);
    resource.url = URL.createObjectURL(body);
    return resource.url;
  }
  function downloadBlob(node, body, name) {
    el('a', { href: resourceURL(node, body), download: name }).click();
  }
  function artifactResource(node, attribute, path) {
    const load = async () => {
      const resource = resourceFor(node);
      if (resource.loading) return;
      if (resource.failure) {
        const restoreFocus = resource.failure.contains(document.activeElement);
        resource.failure.remove(); resource.failure = null;
        if (restoreFocus) node.focus();
      }
      resource.loading = true;
      const controller = attribute === 'src' ? (resource.controller = new AbortController()) : null;
      try {
        const body = await api.blob(path, controller ? { signal: controller.signal } : {});
        if (controller) {
          if (!node.isConnected || controller.signal.aborted) return;
          node.src = resourceURL(node, body);
          if (node.onartifact) await tracked(node.onartifact(body));
        } else {
          let name = node.getAttribute('download') || 'artifact';
          if (name === 'audio' && body.type === 'audio/wav') name += '.wav';
          downloadBlob(node, body, name);
        }
      } catch (err) {
        if (!node.isConnected || controller?.signal.aborted) return;
        // The artifact's own Retry recovers it, in place of the tab reload.
        resource.failure = el('div', { class: 'artifact-load-error' }, failure(err, action("quiet", { text: 'Retry', onclick: load })));
        node.after(resource.failure);
      } finally {
        resource.loading = false;
        if (resource.controller === controller) resource.controller = null;
      }
    };
    if (attribute === 'href') {
      node.setAttribute('href', path);
      node.addEventListener('click', event => { event.preventDefault(); load(); });
    } else load();
  }
  window.overgoParts.bind({ resource: artifactResource, reload: (tab) => remountActive(null, tab) });
  const pausePlayback = () => document.querySelectorAll('audio, video').forEach(player => player.pause());
  window.addEventListener('pagehide', pausePlayback);
  window.addEventListener('overgo-panel-change', pausePlayback);

  // cancelOperation: the one request that cancels a running operation.
  function cancelOperation(id) { return api.post("/operations/cancel", { id }); }

  // Number formatting helpers (grouping, byte sizes, compact counts).
  function grouped(n) { return Number(n).toLocaleString("en-US"); }
  function bytes(n) {
    n = Number(n);
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return (i === 0 ? n : n.toFixed(2)) + " " + units[i];
  }
  function compact(n) {
    n = Number(n);
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }
  // elapsed: a measured span in the unit that reads it: milliseconds under a second, seconds under ten
  // minutes (two decimals under a minute, whole after), then duration's minutes and hours.
  function elapsed(ms) {
    ms = Number(ms);
    if (ms < 1000) return ms.toFixed(1) + " ms";
    if (ms < 60000) return (ms / 1000).toFixed(2) + " s";
    return ms < 600000 ? Math.round(ms / 1000) + " s" : duration(ms);
  }
  // duration: milliseconds as whole seconds, minutes or hours and minutes.
  function duration(ms) {
    const seconds = Math.max(1, Math.round(Number(ms) / 1000));
    if (seconds < 60) return seconds + "s";
    const minutes = Math.round(seconds / 60);
    return minutes < 60 ? minutes + "m" : Math.floor(minutes / 60) + "h " + (minutes % 60) + "m";
  }
  function shortID(id) {
    id = String(id || "");
    const separator = id.indexOf(":");
    const hash = separator < 0 ? id : id.slice(id.lastIndexOf(":") + 1);
    return (separator < 0 ? "" : id.slice(0, separator) + ":") + hash.slice(0, 10);
  }

  // displayToken: an empty, whitespace or multiline token piece made visible.
  function displayToken(text) { if (text === "" || text == null) return "∅"; if (/^\s+$/.test(text)) return "␠".repeat(text.length); return text.replace(/\n/g, "⏎"); }

  // scriptRetryMS is the pause before a failed script is fetched again.
  const scriptRetryMS = 250;
  // A script whose fetch fails is fetched again this many times in all before the page reports it, so a
  // transient network failure, such as a host out of socket buffers, does not stop the shell.
  const scriptLoadAttempts = 3;

  // turnTrend: the recent finished turns' decode rate and tokens per forward, oldest first, each line with its
  // latest value; tokens per forward reads against one, a forward per token. A trend needs two turns.
  function turnTrend(recent) {
    if (!recent || recent.length < 2) return null;
    const line = (label, values, unit, reference) => el("div", { class: "turn-trend-line" },
      el("div", { class: "note", text: label + ": " + values[values.length - 1].toFixed(2) + unit + " latest over " + values.length + " turns" }),
      window.overgo.viz.sparkline(values, { height: 36, label, reference }));
    return el("div", { class: "turn-trend", role: "group", "aria-label": "recent turns" },
      line("Decode", recent.map((turn) => turn.predicted_per_second), " tok/s"),
      line("Tokens per forward", recent.map((turn) => turn.tokens_per_forward), "", 1));
  }

  const tabs = [];
  // views: registered tabs another tab shows (Inspect's analysis views); they have no navigation entry.
  const views = [];
  function registerTab(tab) { tabs.push(tab); }
  // routeOf: the tab a hash opens and the view it asks that tab to show.
  function routeOf(id) {
    if (id.startsWith("runs?") || id.startsWith("bookstudio?")) id = id.split("?", 1)[0];
    const view = views.find((v) => v.id === id);
    return view ? { tab: view.view_of, view: view.id } : { tab: tabs.some((t) => t.id === id) ? id : "", view: "" };
  }
  const requestedViews = new Map();
  function requestView(owner, id) { requestedViews.set(owner, id); window.dispatchEvent(new CustomEvent("overgo-view", { detail: { owner, view: id } })); }
  // viewsOf: the views a tab shows, each with whether it serves; embed shows a refused one's reason.
  function viewsOf(owner) { return views.filter((v) => v.view_of === owner).map((v) => ({ id: v.id, label: v.label, enabled: tabSupported(v) })); }
  function requestedView(owner) { return requestedViews.get(owner) || ""; }
  // showView: the hash names the view a tab shows while the hash names that tab. A tab whose mount ends after the page
  // was sent elsewhere (a hash set since, its tab's activation still reading the manifest) leaves the hash it was sent
  // to: the API tab's chooser, drawn once its route table answered, had written #api over #chat, with Chat open or with
  // Chat's activation dropped as superseded by a navigation (hardened-states-flake).
  function showView(owner, id) {
    if (routeOf(location.hash.slice(1)).tab === owner) history.replaceState(null, "", "#" + id);
  }

  // contentURL: a stored artifact's bytes; el() fetches them through the authenticated client.
  function contentURL(id) { return "/artifacts/content?id=" + encodeURIComponent(id); }
  // openArtifact: the Artifacts tab shows one entry (null: the whole gallery) until another is chosen,
  // across remounts. The hash opens the tab, now or once it registers; a mounted tab hears the event.
  let artifactFocus = null;
  function openArtifact(id) {
    artifactFocus = id || null;
    location.hash = "artifacts";
    window.dispatchEvent(new Event("overgo-artifact-focus"));
  }
  function focusedArtifact() { return artifactFocus; }
  function studioMedia(type) {
    return ["image/png", "image/jpeg", "video/mp4", "audio/wav", "audio/mpeg", "audio/flac", "audio/mp4"].includes(type);
  }
  function studioLink({ id, media_type }) {
    if (!studioMedia(media_type)) return null;
    const studio = tabs.find(t => t.id === "bookstudio" && tabSupported(t));
    if (!studio) return null;
    return el("a", { class: "btn alt", href: "#" + studio.id + "?" + new URLSearchParams({ asset: id }), text: "Open in " + studio.label });
  }
  // runLink keeps the run and its selected output together across a reload.
  function runLink(run, output, label) {
    const query = new URLSearchParams({ run });
    if (output) query.set("output", output);
    return el("a", { class: "mono run-link", href: "#runs?" + query, text: label || shortID(run), title: run });
  }
  // artifactLink: the one link to a stored artifact (its content, or its gallery entry in the Artifacts tab).
  function artifactLink(id, label, gallery) {
    const text = label || shortID(id);
    if (gallery) return el("a", { class: "mono", href: "#artifacts", text, onclick: (event) => { event.preventDefault(); openArtifact(id); } });
    return el("a", { class: "mono", href: contentURL(id), target: "_blank", rel: "noopener", text });
  }

  // workspace: the one lifecycle a mounted tab runs under. The shell opens one per mount and releases it
  // with the tab (a remount, a key change, a superseded or failed mount); the tab reads, subscribes and
  // listens through it, so everything it opened ends with it. It stands in for window.overgo, which it extends.
  const refreshing = Symbol("refreshing");
  function workspace(host, parent) {
    const lifetime = new AbortController();
    const releases = [];
    const shown = [];
    const reads = [];
    let active = false;
    const stopOf = (started) => typeof started === "function" ? started : null;
    const disposed = (surface) => { life.onRelease(() => surface.dispose()); return surface; };
    const life = Object.create(window.overgo);
    Object.assign(life, {
      signal: lifetime.signal,
      // load: the read a mount stands on; answers null after a failure, which the host shows with the tab's reload.
      async load(get, options) {
        const { loading = "Loading…" } = options || {};
        if (loading) host.replaceChildren(el("div", { class: "note", text: loading }));
        try {
          const value = await get(lifetime.signal);
          if (lifetime.signal.aborted) return null;
          host.replaceChildren();
          return value;
        } catch (err) {
          if (!lifetime.signal.aborted && !(err && err.name === "AbortError")) host.replaceChildren(failure(err));
          return null;
        }
      },
      // read: host shows one load's answer; the newest read wins, an empty answer shows options.empty's
      // words, and a failure offers to read again. A call that changes an inventory the read fetched
      // from (workspace.changed) reads it again, so no action refreshes what it changed by hand, and
      // a stream that fell behind (resync) reads again whatever has run, as it may have lost such a change.
      read(host, load, render, options) {
        const { loading = "Loading…", empty = null } = options || {};
        let current = null, fetched = new Set();
        if (!reads.length) life.subscribe((name, value) => {
          if (name === "resync") for (const entry of reads) if (entry.fetched().size) entry.run(refreshing);
          if (name !== "workspace.changed") return;
          const inventory = value.inventory;
          for (const entry of reads) if ([...entry.fetched()].some((path) => path === inventory || path.startsWith(inventory + "/") || path.startsWith(inventory + "?"))) entry.run(refreshing);
        });
        reads.push({ run, fetched: () => fetched });
        return run;
        // A refresh keeps the shown answer until the new one replaces it.
        async function run(how) {
          if (current) current.abort();
          const attempt = new AbortController();
          current = attempt;
          const signal = AbortSignal.any([lifetime.signal, attempt.signal]);
          const paths = new Set();
          readPaths.set(signal, paths);
          fetched = paths;
          if (loading && how !== refreshing) host.replaceChildren(el("div", { class: "note", text: loading }));
          try {
            const value = await load(signal);
            if (signal.aborted) return;
            const emptyWords = empty && empty(value);
            if (emptyWords) host.replaceChildren(emptyState(emptyWords));
            else render(value);
          } catch (err) {
            if (signal.aborted || (err && err.name === "AbortError")) return;
            host.replaceChildren(failure(err, action("quiet", { text: "Try again", onclick: run })));
          }
        }
      },
      // subscribe: runtime stream events until the workspace ends; options.whileShown: only while the tab shows.
      subscribe(handler, options) {
        if (options && options.whileShown) life.whileActive(() => window.overgo.runtimeEvents.subscribe(handler));
        else life.onRelease(window.overgo.runtimeEvents.subscribe(handler));
      },
      listen(target, type, handler) { target.addEventListener(type, handler); life.onRelease(() => target.removeEventListener(type, handler)); },
      // Forms, threads and composers are disposed with the workspace.
      schemaForm: (...args) => disposed(window.overgo.schemaForm(...args)),
      thread: (...args) => disposed(window.overgo.thread(...args)),
      composer: (...args) => disposed(window.overgo.composer(...args)),
      runner: (runButton, cancelButton, handlers) => runner(runButton, cancelButton, handlers, lifetime.signal),
      analysisSurface: (panel, seed, options) => analysisSurface(panel, seed, options, lifetime.signal),
      // whileActive: start runs each time the tab shows; the stop it answers runs when it hides or ends.
      whileActive(start) {
        const entry = { start, stop: null };
        shown.push(entry);
        if (active) entry.stop = stopOf(start());
      },
      setActive(on) {
        if (on === active || (on && lifetime.signal.aborted)) return;
        active = on;
        for (const entry of shown) {
          if (on) entry.stop = stopOf(entry.start());
          else if (entry.stop) { const stop = entry.stop; entry.stop = null; stop(); }
        }
      },
      // act: one user action; its failure shows in host, a workspace that ended says nothing.
      async act(host, action) {
        try { return await action(lifetime.signal); }
        catch (err) { if (!lifetime.signal.aborted && !(err && err.name === "AbortError")) host.replaceChildren(failure(err)); }
      },
      // onRelease: undone when the workspace ends, at once if it has.
      onRelease(release) { if (lifetime.signal.aborted) release(); else releases.push(release); },
      // embed: another tab mounted into host (the inspector); it ends with the next embed there or with this workspace.
      // A refused tab shows its refusal instead, after the one it replaces has ended, so nothing that one
      // started can paint over the refusal.
      embed(id, host, seed) {
        const tab = tabs.find((t) => t.id === id) || views.find((v) => v.id === id);
        if (!tab) throw new Error("no workspace tab " + id);
        if (host.workspace) host.workspace.release();
        host.workspace = null;
        if (!tabSupported(tab)) { renderRefusal(tab, host); return undefined; }
        host.workspace = workspace(host, life);
        host.workspace.title = tab.label;
        clear(host);
        return tab.mount(host, host.workspace, seed);
      },
      // viewChooser: the tab's own content in panel or, one at a time, a view it shows, each a chip of one row; base
      // labels the tab's own, label the row, and hide hides or shows each of the tab's own nodes. The choice follows
      // the hash and the views another tab asks for.
      viewChooser(panel, owner, base, label, hide) {
        const views = life.viewsOf(owner);
        const own = [...panel.children];
        const viewHost = el("div", { class: "view-host" });
        const chooser = el("div", { class: "row view-chooser", role: "tablist", "aria-label": label },
          ...[{ id: owner, label: base }, ...views].map((view) => action("chip", { role: "tab", "data-view": view.id, text: view.label, onclick: () => show(view.id) })));
        panel.prepend(chooser);
        panel.append(viewHost);
        function show(id) {
          const view = views.find((item) => item.id === id);
          for (const node of own) hide(node, !!view);
          for (const button of chooser.children) button.setAttribute("aria-selected", String(button.dataset.view === (view ? view.id : owner)));
          showView(owner, view ? view.id : owner);
          if (view) life.embed(view.id, viewHost);
          else {
            if (viewHost.workspace) viewHost.workspace.release();
            viewHost.workspace = null;
            viewHost.replaceChildren();
          }
        }
        life.listen(window, "overgo-view", (event) => { if (event.detail.owner === owner) show(event.detail.view); });
        show(life.requestedView(owner));
      },
      release() {
        if (lifetime.signal.aborted) return;
        life.setActive(false);
        lifetime.abort();
        for (const release of releases.splice(0).reverse()) {
          try { release(); } catch (err) { errors.push(String(err && err.message || err)); }
        }
      },
    });
    if (parent) parent.onRelease(() => life.release());
    return life;
  }

  // The front page: the workbench folds to a rail; the Workbench control or any other tab unfolds it.
  function setFront(on) {
    document.querySelector(".shell").classList.toggle("front", on);
    document.getElementById("workbench-toggle").setAttribute("aria-expanded", String(!on));
  }
  const phoneNavigation = matchMedia("(max-width: 860px)");
  function closeNavigation() {
    const nav = document.getElementById("navigation");
    const toggle = document.getElementById("navigation-toggle");
    const wasOpen = toggle.getAttribute("aria-expanded") === "true";
    document.querySelector(".shell").classList.remove("navigation-open");
    toggle.setAttribute("aria-expanded", "false");
    document.getElementById("navigation-backdrop").hidden = true;
    document.querySelector(".content").inert = false;
    nav.inert = phoneNavigation.matches;
    nav.removeAttribute("role"); nav.removeAttribute("aria-modal");
    if (wasOpen) toggle.focus();
  }
  function openNavigation() {
    const nav = document.getElementById("navigation");
    nav.inert = false;
    nav.setAttribute("role", "dialog"); nav.setAttribute("aria-modal", "true");
    document.querySelector(".shell").classList.add("navigation-open");
    document.getElementById("navigation-toggle").setAttribute("aria-expanded", "true");
    document.getElementById("navigation-backdrop").hidden = false;
    document.querySelector(".content").inert = true;
    document.getElementById("navigation-close").focus();
  }
  document.getElementById("navigation-toggle").addEventListener("click", openNavigation);
  document.getElementById("navigation-close").addEventListener("click", closeNavigation);
  document.getElementById("navigation-backdrop").addEventListener("click", closeNavigation);
  phoneNavigation.addEventListener("change", closeNavigation);
  closeNavigation();
  document.getElementById("navigation").addEventListener("keydown", (event) => {
    if (!phoneNavigation.matches) return;
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); closeNavigation(); }
    if (event.key !== "Tab") return;
    const controls = [...event.currentTarget.querySelectorAll("button:not(:disabled), a[href], input")].filter((node) => node.getClientRects().length);
    const first = controls[0], last = controls[controls.length - 1];
    if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
    else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
  });
  const settingsDialog = document.getElementById("settings-dialog");
  document.getElementById("settings-toggle").addEventListener("click", (event) => { event.currentTarget.focus(); settingsDialog.showModal(); });
  settingsDialog.querySelector("[data-close-dialog]").addEventListener("click", () => settingsDialog.close());
  // Follow the browser's visible height when its on-screen keyboard resizes only the visual viewport.
  if (window.visualViewport) {
    const resize = () => { if (window.visualViewport.scale === 1) document.documentElement.style.setProperty("--viewport-height", window.visualViewport.height + "px"); };
    window.visualViewport.addEventListener("resize", resize); resize();
    window.addEventListener("resize", resize);
  }
  // quiet: a promise whose failure is not acted on where it is made, answered as null where it fails; why says who
  // meets the failure, or why none need (quiet-failure/do). It is the one place the page swallows a failure: the
  // review of the page's scripts counts a bare catch anywhere else, and a call that gives no reason is refused, so
  // the reason is an argument and no comment a reviewer has to place.
  function quiet(promise, why) {
    if (typeof why !== "string" || !why.trim()) throw new Error("quiet: say why the failure is not acted on");
    return promise.catch(() => null) /* reviewed: the page's one swallowed failure, its reason given by each caller */;
  }
  window.overgo = {
    api, el, clear, errorBanner, friendlyError, failure, quiet, cancelOperation, registerTab, studioMedia, studioLink, runLink, artifactLink, contentURL, openArtifact, focusedArtifact, downloadBlob, headerRow, tableRow, table,
    sseEvents, errors,
    getKey, setKey, modelInfo,
    displayToken, stat, turnTrend, fold, field, section, sectionsInto, heading, absent, empty: emptyState, refused, action, icon, latest, workspace, viewsOf, requestedView, showView,
    fmt: { grouped, bytes, compact, duration, elapsed, shortID },
    // shell is what the shell's own files ask of it (rail.js, model_picker.js, status_line.js, offline.js). Each of
    // them adds what it defines to this object as it runs, after this file and before the shell starts.
    shell: { setFront, activate, reopen, remountActive, invalidateModel, enter: initShell },
  };

  // reopen: a tab is released, emptied and mounted again, as opening another conversation asks of the chat tab; a
  // mount that fails shows in the tab.
  function reopen(id) {
    const tab = tabs.find(tab => tab.id === id);
    if (tab) {
      releaseTab(tab);
      tab.mountAttempt = {};
      clear(tab.panel);
    }
    return remountActive(null, id).catch(err => {
      if (tab) renderMountError(tab, err);
      return false;
    });
  }

  // ---- shell wiring: the server manifest owns navigation order, labels and refusal; modules register only ----
  let workspaceManifest = null;
  let activeSection = null;
  const sectionButtons = [];

  function tabSection(tab) { return tab.section; }
  function sectionsPresent() { return workspaceManifest.sections.filter((s) => tabs.some((t) => tabSection(t) === s.id)); }

  // Sidebar navigation shows every section at once; the active section header highlights the active tab group.
  function syncSectionUI() { for (const sb of sectionButtons) sb.button.classList.toggle("active", sb.id === activeSection); fitRail(); }
  // fitRail: the rail's places fit its height, or the headings other than the current one fold to their names
  // (page-rail/fit). Where every place fits nothing folds; a folded heading opens at a press, which makes it the
  // current one. The rail had scrolled on a desktop window of 1280 by 800, its last places below the fold. It is read
  // again as the current place changes and as the window's size does.
  function fitRail() {
    const rail = document.getElementById("navigation"), sections = document.getElementById("sections");
    sections.classList.remove("folded");
    if (rail.scrollHeight > rail.clientHeight + 1) sections.classList.add("folded");
    for (const { button, id } of sectionButtons) button.setAttribute("aria-expanded", String(!sections.classList.contains("folded") || id === activeSection));
  }

  // remountActive: the active tab reloads under a new key, a newly served model or a
  // changed store, from the capability document re-read for it.
  // remounting counts the remounts that have not yet released their tabs and started the open one's activation: the
  // page's work, so no wait calls it idle while a remount reads the manifest, and what a test waits for after a key
  // change, so no tab it visits is released beneath the visit (SQA-713). The open tab's own mount is counted as every
  // mount's reads are, and a mount whose reads are held keeps no remount open.
  let remountAttempt = 0;
  window.overgo.remounting = 0;
  async function remountActive(manifest, target) {
    const attempt = ++remountAttempt;
    const targetTab = tabs.find(tab => tab.id === target);
    const targetAttempt = targetTab && targetTab.mountAttempt;
    let releasing = true;
    window.overgo.remounting++;
    const released = () => { if (releasing) { releasing = false; window.overgo.remounting--; } };
    try {
      const next = manifest || await api.get("/workspace/manifest");
      if (attempt !== remountAttempt || (targetTab && targetTab.mountAttempt !== targetAttempt)) return false;
      workspaceManifest = next;
      capabilityDocument = next.model || null;
      for (const tab of [...tabs, ...views]) {
        if (!tab.view_of && (!target || tab.id === target)) releaseTab(tab);
        // The newly served model's refusals replace the last one's, so the nav shows what works now.
        const declared = (workspaceManifest.tabs || []).find((declaration) => declaration.id === tab.id);
        if (declared) { tab.enabled = declared.enabled; tab.refusal = declared.refusal; tab.action = declared.action; }
      }
      applyCapabilities();
      const current = target || location.hash.slice(1) || (tabs[0] && tabs[0].id);
      if (current && (capabilityDocument || routeOf(location.hash.slice(1)).tab)) {
        const activation = activate(current, true);
        released();
        const ready = await activation;
        if (attempt !== remountAttempt) return false;
        if (!ready) throw new Error("The selected workspace could not load. Choose the model again to retry.");
      }
      syncColdStart();
      await window.overgo.refreshStatus();
      return true;
    } catch (err) {
      if (attempt !== remountAttempt || (targetTab && targetTab.mountAttempt !== targetAttempt)) return false;
      throw err;
    } finally {
      released();
    }
  }

  // syncColdStart: the landing while no model serves (no capability document: the proxy answers alone) and no tab
  // is open; the picker is the way on, and the Library, the one tab the cold page serves, is a hash away.
  function syncColdStart() {
    const existing = document.getElementById("cold-start");
    if (capabilityDocument || tabs.some((t) => t.panel.classList.contains("active"))) { if (existing) existing.remove(); return; }
    if (existing) return;
    document.getElementById("panels").appendChild(el("div", { class: "card front-empty", id: "cold-start" }, el("h2", { text: "no model serves" }),
      el("div", { class: "note", text: "choose a model from the model pill; the Library tab registers a local model or declares a hosted provider" }),
      el("div", { class: "starters" }, action("primary", { text: "Choose a model", onclick: () => document.getElementById("model-pill").click() }),
        action("secondary", { text: "Open the Library", onclick: () => activate("library") }))));
  }

  function activate(id, refreshed = false) {
    const address = id;
    const route = routeOf(id);
    if (route.view) requestView(route.tab, route.view);
    id = route.tab;
    const tab = tabs.find((t) => t.id === id);
    if (!tab) return;
    // The tab's title is drawn once, here, above the panels: every tab has one, a level above its sections, whatever
    // its own content draws. The conversation is a view of its own, whose title is read and not drawn.
    const title = document.getElementById("tab-title");
    title.textContent = tab.label;
    title.classList.toggle("sr-only", id === "chat");
    // Returning to the composer reads capabilities activated while another tab was open, and remounts it only where they
    // changed: otherwise its controls, focus and draft stay as the user left them.
    if (id === 'chat' && !refreshed && !tab.panel.classList.contains('active')) {
      // A navigation made while the document is read keeps its tab: activating another tab replaces the attempt, and a
      // hash set whose hashchange is still queued has only moved the hash, which activating Chat would overwrite.
      const attempt = tab.mountAttempt, hash = location.hash;
      return api.get("/workspace/manifest").then((next) => {
        if (tab.mountAttempt !== attempt || location.hash !== hash) return false;
        return JSON.stringify(next) === JSON.stringify(workspaceManifest) ? activate(id, true) : remountActive(next, id);
      }).catch(async (err) => {
        // The tab opens on the manifest it has, saying the fresh one could not be read.
        if (tab.mountAttempt !== attempt || location.hash !== hash) return false;
        await activate(id, true);
        tab.panel.prepend(failure(err));
        return false;
      });
    }
    window.dispatchEvent(new Event("overgo-panel-change"));
    closeNavigation();
    document.querySelector(".shell").classList.toggle("conversation-view", id === "chat");
    activeSection = tabSection(tab);
    if (id !== "chat") setFront(false);
    for (const t of tabs) {
      const on = t.id === id;
      const wasActive = t.panel.classList.contains("active");
      if (!on && t.id === "chat") t.mountAttempt = {};
      if (!on && wasActive && t.life) t.life.setActive(false);
      t.button.classList.toggle("active", on);
      if (on) t.button.setAttribute("aria-current", "page"); else t.button.removeAttribute("aria-current");
      t.panel.classList.toggle("active", on);
      if (on && !tabSupported(t)) { renderRefusal(t); continue; }
      if (on && !t.mounted) { t.mounted = true; safeMount(t); }
      if (on && t.life) t.life.setActive(true);
    }
    syncSectionUI();
    syncColdStart();
    window.overgo.renderModelSelection();
    if (location.hash.slice(1) !== address) history.replaceState(null, "", "#" + address);
    return tab.ready || Promise.resolve(true);
  }

  // selectSection: switch to a section, keeping the current tab if it already
  // belongs there, otherwise activating the section's first (supported) tab.
  function selectSection(id) {
    const current = tabs.find((t) => t.button.classList.contains("active"));
    if (current && tabSection(current) === id) { activeSection = id; syncSectionUI(); return; }
    const first = tabs.find((t) => tabSection(t) === id && tabSupported(t)) ||
      tabs.find((t) => tabSection(t) === id);
    if (first) activate(first.id);
  }

  // analysisSurface: the shared inspector head (seeded prompt, labelled fields, run/cancel, output host).
  function analysisSurface(panel, seed, options, lifetime) {
    const prompt = el("textarea", { "aria-label": "Prompt to analyze", class: "text", placeholder: "prompt to analyze…" });
    prompt.value = (seed && seed.prompt) || options.defaultPrompt;
    const run = action("primary", { onclick: () => surface.execute() }, options.runLabel);
    const cancel = action("secondary", { hidden: true }, "cancel");
    const out = el("div");
    panel.append(prompt, el("div", { class: "row my-s3" }, ...options.fields.map(([label, input]) => el("label", { class: "inline-field" }, el("span", { class: "note", text: label }), input)), run, cancel),
      ...(options.note ? [el("div", { class: "note", text: options.note })] : []), out);
    const runAction = runner(run, cancel, {
      // The surface also stands in the inspector, outside any tab; running again recovers either.
      onError: (err) => out.replaceChildren(failure(err, action("quiet", { text: "Run again", onclick: () => surface.execute() }))),
      onCancel: () => out.replaceChildren(el("div", { class: "note", text: "[cancelled]" })),
    }, lifetime);
    const surface = { prompt, out, execute() { out.replaceChildren(el("div", { class: "note", text: options.busy })); runAction(options.execute); } };
    return surface;
  }
  // safeMount: the tab mounts under a workspace of its own; releasing the tab releases it, and whatever a
  // superseded mount opens after its release ends at once. The panel says it is busy (aria-busy) from the mount's
  // start to its end, so a screen reader, and a test that walks the tabs, tells a panel still being built from a
  // built one: a tab's mount asks the server more than once, with nothing in flight between two asks.
  function safeMount(tab) {
    const attempt = {};
    tab.mountAttempt = attempt;
    tab.building = attempt;
    tab.life = workspace(tab.panel);
    tab.life.title = tab.label;
    tab.panel.replaceChildren();
    tab.panel.setAttribute("aria-busy", "true");
    const failed = (err) => { if (tab.mountAttempt === attempt) renderMountError(tab, err); return false; };
    const built = (mounted) => { if (tab.building === attempt) tab.panel.removeAttribute("aria-busy"); return mounted; };
    try {
      tab.ready = Promise.resolve(tab.mount(tab.panel, tab.life)).then(() => tab.mountAttempt === attempt, failed).then(built);
    } catch (err) { tab.ready = Promise.resolve(built(failed(err))); }
  }
  // releaseTab: the tab's workspace ends and its panel empties, so a released tab never shows a workspace
  // that no longer listens; its next activation mounts it again.
  function releaseTab(tab) {
    const life = tab.life;
    tab.life = null;
    tab.mounted = false;
    tab.building = null;
    tab.mountAttempt = {};
    if (life) life.release();
    tab.panel.replaceChildren();
    tab.panel.removeAttribute("aria-busy");
  }
  function renderMountError(tab, err) { tab.panel.replaceChildren(failure(err)); }
  // refusalLine: the reason as a sentence, then the action that enables the workspace.
  function refusalLine(tab) {
    const reason = String(tab.refusal || "").trim();
    const sentence = !reason || reason.endsWith(".") ? reason : reason + ".";
    return sentence + (tab.action ? " " + tab.action : "");
  }
  // renderRefusal: a refused workspace answers a click or a fragment with what is missing and how to turn it on.
  function renderRefusal(tab, host) {
    (host || tab.panel).replaceChildren(el("section", { class: "workspace-refusal", role: "status" },
      el("h3", { text: tab.label + " isn't available on this server" }),
      tab.refusal ? el("p", { text: tab.refusal }) : null,
      tab.action ? el("p", { class: "note", text: tab.action }) : null));
  }

  function tabSupported(tab) { return tab.enabled; }

  function applyCapabilities() {
    for (const tab of tabs) {
      const ok = tabSupported(tab);
      // A refused workspace stays listed and marked; opening it shows the reason and the enabling action.
      tab.button.classList.toggle("refused", !ok);
      tab.button.setAttribute("aria-disabled", String(!ok));
      tab.button.title = ok ? "" : refusalLine(tab);
    }
    const active = tabs.find((t) => t.button.classList.contains("active"));
    if (active && !tabSupported(active)) { const firstOk = tabs.find(tabSupported); if (firstOk) activate(firstOk.id); }
  }

  function bindWorkspaceManifest(manifest) {
    if (!manifest || !Array.isArray(manifest.sections) || !Array.isArray(manifest.tabs)) throw new Error("Workspace manifest is invalid");
    const implementations = new Map(tabs.map((tab) => [tab.id, tab]));
    for (const id of implementations.keys()) if (!manifest.tabs.some((tab) => tab.id === id)) throw new Error("Undeclared workspace tab " + id);
    const ordered = [];
    for (const declaration of manifest.tabs) {
      const implementation = implementations.get(declaration.id);
      if (!implementation) { errors.push("Workspace tab " + declaration.id + " did not register from its module"); continue; }
      ordered.push(Object.assign(implementation, declaration));
    }
    tabs.splice(0, tabs.length, ...ordered.filter((tab) => !tab.view_of));
    views.splice(0, views.length, ...ordered.filter((tab) => tab.view_of));
  }

  // ---- one loader: the manifest names each tab's module (default: the tab id); the libraries load in
  // order, then every distinct module, then the shell wires. Same-origin scripts, so the strict CSP holds. ----
  const libraries = ["/viz.js", "/md.js", "/media_capture.js", "/composer.js", "/workflow.js", "/operations_shell.js", "/forms.js"];
  const loadedScripts = new Set();
  // A loading script is work in flight like a request: the shell is not
  // idle until its libraries and modules have executed.
  function loadScript(src) {
    if (loadedScripts.has(src)) return Promise.resolve(src);
    return tracked(new Promise((resolve, reject) => {
      const attempt = (remaining) => {
        const script = document.createElement("script");
        script.src = src;
        script.async = false; // insertion order is execution order
        script.onload = () => { loadedScripts.add(src); resolve(src); };
        script.onerror = () => {
          script.remove();
          if (remaining > 1) setTimeout(() => attempt(remaining - 1), scriptRetryMS);
          else reject(new Error("failed to load " + src));
        };
        document.head.appendChild(script);
      };
      attempt(scriptLoadAttempts);
    }));
  }
  async function loadWorkspaceModules(manifest) {
    for (const src of libraries) await loadScript(src);
    const modules = [...new Set(manifest.tabs.map((declaration) => declaration.module || declaration.id))];
    await Promise.all(modules.map((module) => loadScript("/mod/" + module + ".js")));
  }

  // The served model's capability document rides the manifest; every client capability decision reads capabilities().
  let capabilityDocument = null;
  function capabilities() { return capabilityDocument; }
  window.overgo.capabilities = capabilities;

  let shellLoading = null;
  let keyGeneration = 0;
  function initShell() {
    if (!shellLoading) shellLoading = initializeShell().finally(() => { shellLoading = null; });
    return shellLoading;
  }
  async function initializeShell() {
    const sectionBar = document.getElementById("sections");
    const panels = document.getElementById("panels");
    // A key entered while the initial manifest or modules are in flight restarts
    // bootstrap under the new key before mounting any tab, avoiding a second
    // remount racing the first tab mount.
    for (;;) {
      const startedKey = keyGeneration;
      try {
        workspaceManifest = await api.get("/workspace/manifest");
        capabilityDocument = workspaceManifest.model || null;
      } catch (err) {
        if (keyGeneration !== startedKey) continue;
        if (err.status === 401) {
          clear(panels);
          panels.appendChild(el("div", { class: "center tall" }, failure(err,
            action("quiet", { text: "Open Settings", onclick: () => document.getElementById("settings-toggle").click() }))));
        } else window.overgo.offlineCard(panels, "no server at " + location.origin + " (" + friendlyError(err) + ")");
        return;
      }
      if (keyGeneration !== startedKey) continue;
      window.overgo.offlineEnded();
      clear(panels);
      clear(sectionBar);
      sectionButtons.length = 0;
      try {
        await loadWorkspaceModules(workspaceManifest);
        if (keyGeneration !== startedKey) continue;
        bindWorkspaceManifest(workspaceManifest);
      } catch (err) {
        if (keyGeneration !== startedKey) continue;
        // No tab stands yet, so the page itself is what reloads.
        panels.appendChild(failure(err, action("quiet", { text: "Reload the page", onclick: () => location.reload() })));
        return;
      }
      break;
    }
    for (const section of sectionsPresent()) {
      const button = action("plain", { class: "section", onclick: () => selectSection(section.id) }, section.label);
      const group = el("div", { class: "nav-group" }, button);
      sectionButtons.push({ id: section.id, button: button });
      for (const tab of tabs) {
        if (tabSection(tab) !== section.id) continue;
        tab.button = action("tab", { "aria-controls": "panel-" + tab.id, onclick: () => activate(tab.id) }, tab.label);
        tab.panel = el("div", { class: "panel", id: "panel-" + tab.id });
        group.appendChild(tab.button);
        panels.appendChild(tab.panel);
      }
      sectionBar.appendChild(group);
    }
    fitRail();
    // Hash routing and the health re-probe are wired once; the shell may initialise
    // again after an offline card and must not stack a second listener.
    if (!shellWired) {
      shellWired = true;
      document.getElementById("workbench-toggle").addEventListener("click", () =>
        setFront(!document.querySelector(".shell").classList.contains("front")));
      window.addEventListener("hashchange", () => { const id = location.hash.slice(1); if (id && routeOf(id).tab) activate(id); });
      window.addEventListener("resize", fitRail);
      // The status line follows the server's events from here on (status_line.js).
      window.overgo.followStatus();
    }
    const start = location.hash.slice(1);
    applyCapabilities();
    // A hash names a tab or one of a tab's views: opening the page at a view lands on it, not on the first tab.
    // workspaceManifest was just read under the current key, so activation uses it directly without a second fetch.
    const named = !!routeOf(start).tab;
    if (named || capabilityDocument) activate(named ? start : (tabs[0] && tabs[0].id), true);
    syncColdStart();
    window.overgo.refreshStatus();
    window.overgo.refreshConversations();
  }
  let shellWired = false;

  // boot.js is deferred: the document is parsed, and the loader brings in
  // every library and module itself, so the shell starts at once.
  // Connection controls work while workspace modules are still loading.
  const keyInput = document.getElementById("api-key");
  const keyRemember = document.getElementById("api-key-remember");
  keyInput.value = getKey();
  keyRemember.checked = keyWasPersisted;
  keyRemember.addEventListener("change", () => { setKey(keyInput.value.trim(), keyRemember.checked); });
  keyInput.addEventListener("change", () => {
    keyGeneration++;
    setKey(keyInput.value.trim(), keyRemember.checked);
    invalidateModel(); // the cached model was fetched under the old key
    const refresh = shellWired ? remountActive() : initShell();
    refresh.catch(err => {
      document.getElementById("connection-alert").hidden = false;
      // One key-change failure shows at a time; the next attempt replaces it.
      const settings = document.getElementById("conversation-settings"), banner = failure(err,
        action("quiet", { text: "Try again", onclick: () => document.getElementById("api-key").dispatchEvent(new Event("change")) }));
      banner.dataset.keyFailure = "";
      const previous = settings.querySelector("[data-key-failure]");
      if (previous) previous.replaceWith(banner); else settings.appendChild(banner);
    });
  });
  // The shell starts once every script the page lists has run. The rail, the picker, the status line and the offline
  // card are files of their own, listed after this one, and the document says it is parsed only when they have run.
  document.addEventListener("DOMContentLoaded", initShell, { once: true });
})();
