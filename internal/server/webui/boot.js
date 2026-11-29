/* overgo_gui boot: the thin-client core. Defines window.overgo (fetch helpers
   with bearer injection, a DOM helper, a tab registry), loads the libraries
   and the manifest's modules, and wires the shell; nothing here holds state
   a re-fetch cannot rebuild. */
(function () {
  "use strict";
  const KEY_STORAGE = "overgo.apiKey";
  const MODEL_STORAGE = "overgo.model"; // the last model this browser chose to serve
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

  // inFlight counts the shell's requests still awaiting a response; a page
  // with none has settled, whatever the work behind them costs.
  let inFlight = 0;
  async function tracked(request) {
    inFlight++;
    // fetch rejects with a TypeError only when no answer came; marked here, a TypeError in the page's own code is not it.
    try { return await request; } catch (err) {
      if (err instanceof TypeError) err.unanswered = true;
      throw err;
    } finally { inFlight--; }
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
      const response = await tracked(fetch(path, { headers: authHeaders(), signal: opts && opts.signal }));
      if (opts && opts.onHeaders) opts.onHeaders(response.headers);
      return readJSON(response);
    },
    async post(path, body, opts) {
      return readJSON(await tracked(fetch(path, { method: "POST", headers: authHeaders({ "Content-Type": "application/json" }), body: JSON.stringify(body), signal: opts && opts.signal })));
    },
    // submit: a POST of a run the server numbers, so a response lost on its way back leaves the next try of the
    // same submission to find the operation the first started rather than start another. The number is kept only
    // while the last try got no answer from the server, or only a timeout's or a gateway's; any other answer, a
    // refusal too, settles it.
    async submit(path, body, opts) {
      const signature = path + JSON.stringify(body);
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
    async upload(path, file, opts) { return readJSON(await this.stream(path, file, Object.assign({ mediaType: file.type || 'application/octet-stream' }, opts))); },
    // form: a multipart form (files with their fields); the server answers JSON.
    async form(path, form, opts) { return readJSON(await this.stream(path, form, opts)); },
    // stream: a POST of JSON, raw bytes (opts.mediaType) or a multipart form (a FormData body names its own boundary).
    async stream(path, body, opts) {
      const method = (opts && opts.method) || "POST", raw = opts && opts.mediaType, form = body instanceof FormData;
      const contentType = raw ? { "Content-Type": raw } : form ? {} : { "Content-Type": "application/json" };
      if (opts?.events) contentType.Accept = 'text/event-stream';
      const response = await tracked(fetch(path, { method, headers: authHeaders(method === "POST" ? contentType : {}), body: method !== "POST" ? undefined : raw || form ? body : JSON.stringify(body), signal: opts && opts.signal }));
      if (!response.ok) await readJSON(response);
      return response;
    },
    async events(path, handler, opts) {
      const response = await tracked(fetch(path, { headers: authHeaders(), signal: opts && opts.signal }));
      if (!response.ok) await readJSON(response);
      for await (const { event, data } of sseEvents(response)) handler(event, data);
    },
    // delete: a DELETE with its inputs in the query; the server answers JSON.
    async delete(path, opts) { return readJSON(await this.stream(path, null, Object.assign({ method: "DELETE" }, opts))); },
    // blob: an artifact's bytes (a media output taken back as input).
    async blob(path, opts) { return (await this.stream(path, null, Object.assign({ method: "GET" }, opts))).blob(); },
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
  let servedCatalog = null; // the catalog listing read for the served model; a key change or model change reads it again
  function modelInfo() { return modelPromise || (modelPromise = api.get("/analyze/model").catch((err) => { modelPromise = null; throw err; })); }
  function invalidateModel() { modelPromise = null; servedCatalog = null; }

  // Minimal hyperscript: el("div", {class:"x"}, child, child...).
  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [name, value] of Object.entries(attrs)) {
        if (value == null || value === false) continue;
        if (name === "class") node.className = value;
        else if (name === "text") node.textContent = value;
        else if (name.startsWith("on") && typeof value === "function") node.addEventListener(name.slice(2), value);
        else if ((name === "src" || name === "href") && String(value).startsWith("/artifacts/content?")) artifactResource(node, name, value);
        else node.setAttribute(name, value);
      }
    }
    for (const child of children.flat()) { if (child == null || child === false) continue; node.appendChild(typeof child === "string" ? document.createTextNode(child) : child); }
    return node;
  }

  // Native media and links cannot send a bearer header. Fetch protected bytes
  // through the shared client and release their object URLs when removed.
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
      if (resource.controller) return;
      if (resource.failure) {
        const restoreFocus = resource.failure.contains(document.activeElement);
        resource.failure.remove(); resource.failure = null;
        if (restoreFocus) node.focus();
      }
      const controller = resource.controller = new AbortController();
      try {
        const body = await api.blob(path, { signal: controller.signal });
        if (!node.isConnected || controller.signal.aborted) return;
        const url = resourceURL(node, body);
        if (attribute === 'src') node.src = url;
        else {
          let name = node.getAttribute('download') || 'artifact';
          if (name === 'audio' && body.type === 'audio/wav') name += '.wav';
          el('a', { href: url, download: name }).click();
        }
      } catch (err) {
        if (!node.isConnected || controller.signal.aborted) return;
        // The artifact's own Retry recovers it, in place of the tab reload.
        resource.failure = el('div', { class: 'artifact-load-error' }, failure(err, el('button', { class: 'link-button', text: 'Retry', onclick: load })));
        node.after(resource.failure);
      } finally { if (resource.controller === controller) resource.controller = null; }
    };
    if (attribute === 'href') {
      node.setAttribute('href', path);
      node.addEventListener('click', event => { event.preventDefault(); load(); });
    } else load();
  }
  const pausePlayback = () => document.querySelectorAll('audio, video').forEach(player => player.pause());
  window.addEventListener('pagehide', pausePlayback);
  window.addEventListener('overgo-panel-change', pausePlayback);

  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  function errorBanner(message) { return el("div", { class: "err-banner", role: "alert", text: message }); }

  // friendlyError: the page's words for a failed request. A 401 names the key; an internal fault (500)
  // or an unreachable server says which, never the server's internal text; a refusal, an unavailable
  // service (503) among them, keeps its own words.
  function friendlyError(err) {
    if (err && err.status === 401) return "API key required — open Settings and enter it under Connection.";
    if (err && err.status === 500) return "The server could not complete this request (HTTP 500).";
    if (err && err.unanswered) return "The server could not be reached. Check that it is running.";
    return String((err && err.message) || err);
  }
  // failure: the one banner for a failed request: friendlyError's words, the server's own text
  // folded under Details, and the recovery: the caller's own control, else a reload of the tab it stands in.
  function failure(err, recovery) {
    const banner = errorBanner(friendlyError(err)), detail = String((err && err.message) || err);
    if (detail !== banner.textContent) banner.append(" ", el("details", { class: "failure-detail" }, el("summary", { text: "Details" }), el("span", { class: "mono", text: detail })));
    banner.append(" ", recovery || el("button", { class: "link-button", text: "Reload this tab", onclick: () => {
      const panel = banner.closest(".panel");
      if (panel) remountActive(null, panel.id.slice("panel-".length));
    } }));
    return banner;
  }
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

  // The shell's timers, named in one place: a library field's focus retry, the swap button's loading
  // tick, the offline probe, the status re-probe, and the pause before a failed script is fetched again.
  const focusRetryMS = 50, loadingTickMS = 1000, offlineProbeMS = 4000, statusRefreshMS = 10000, scriptRetryMS = 250;
  // A script whose fetch fails is fetched again this many times in all before the page reports it, so a
  // transient network failure, such as a host out of socket buffers, does not stop the shell.
  const scriptLoadAttempts = 3;
  // runner: one exclusive, cancelable async action bound to a run and a cancel button, ended too by the
  // lifetime of the workspace it runs in; an abort goes to onCancel, any other failure to onError.
  function runner(runButton, cancelButton, handlers, lifetime) {
    handlers = handlers || {};
    let controller = null;
    cancelButton.addEventListener("click", () => controller && controller.abort());
    return async function run(task) {
      if (controller) return; // a run is already in flight
      runButton.disabled = true;
      cancelButton.hidden = false;
      controller = new AbortController();
      try {
        await task(AbortSignal.any([controller.signal, lifetime]));
      } catch (err) {
        if (err && err.name === "AbortError") { if (handlers.onCancel) handlers.onCancel(); }
        else if (handlers.onError) handlers.onError(err);
      } finally { runButton.disabled = false; cancelButton.hidden = true; controller = null; }
    };
  }

  // stat: one labelled figure; a value the page was not given reads "not recorded", where it had read "undefined"
  // (Runtime's requested residency, moss-page/audit), and carries no unit.
  function stat(label, value, unit) {
    const recorded = value !== undefined && value !== null;
    return el("div", { class: "stat" }, el("div", { class: "k", text: label }), el("div", { class: "v" }, recorded ? String(value) : "not recorded", recorded && unit ? el("small", { text: " " + unit }) : null));
  }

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

  // fold: a collapsible section, closed unless open is passed.
  function fold(title, open, ...children) {
    const details = el("details", { class: "fold" }, el("summary", { class: "section-title", text: title }), ...children);
    if (open) details.setAttribute("open", "");
    return details;
  }

  const tabs = [];
  // views: registered tabs another tab shows (Inspect's analysis views); they have no navigation entry.
  const views = [];
  function registerTab(tab) { tabs.push(tab); }
  // routeOf: the tab a hash opens and the view it asks that tab to show.
  function routeOf(id) {
    const view = views.find((v) => v.id === id);
    return view ? { tab: view.view_of, view: view.id } : { tab: tabs.some((t) => t.id === id) ? id : "", view: "" };
  }
  const requestedViews = new Map();
  function requestView(owner, id) { requestedViews.set(owner, id); window.dispatchEvent(new CustomEvent("overgo-view", { detail: { owner, view: id } })); }
  // viewsOf: the views a tab shows, each with whether it serves; embed shows a refused one's reason.
  function viewsOf(owner) { return views.filter((v) => v.view_of === owner).map((v) => ({ id: v.id, label: v.label, enabled: tabSupported(v) })); }
  function requestedView(owner) { return requestedViews.get(owner) || ""; }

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
  // artifactLink: the one link to a stored artifact (its content, or its gallery entry in the Artifacts tab).
  function artifactLink(id, label, gallery) {
    const text = label || shortID(id);
    if (gallery) return el("a", { class: "mono", href: "#artifacts", text, onclick: (event) => { event.preventDefault(); openArtifact(id); } });
    return el("a", { class: "mono", href: contentURL(id), target: "_blank", rel: "noopener", text });
  }

  // headerRow, tableRow, table: a header row from labels, a row of cells (a
  // node, or text shown mono after the first column), a grid table from both.
  function headerRow(labels) { return el("tr", {}, ...labels.map((text) => el("th", { text }))); }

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
            if (emptyWords) host.replaceChildren(el("div", { class: "note", text: emptyWords }));
            else render(value);
          } catch (err) {
            if (signal.aborted || (err && err.name === "AbortError")) return;
            host.replaceChildren(failure(err, el("button", { class: "link-button", text: "Try again", onclick: run })));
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
          ...[{ id: owner, label: base }, ...views].map((view) => el("button", { class: "chip", role: "tab", "data-view": view.id, text: view.label, onclick: () => show(view.id) })));
        panel.prepend(chooser);
        panel.append(viewHost);
        function show(id) {
          const view = views.find((item) => item.id === id);
          for (const node of own) hide(node, !!view);
          for (const button of chooser.children) button.setAttribute("aria-selected", String(button.dataset.view === (view ? view.id : owner)));
          history.replaceState(null, "", "#" + (view ? view.id : owner));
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
  function tableRow(cells, attrs) {
    return el("tr", attrs || {}, ...cells.map((cell, index) => cell instanceof Node ? el("td", {}, cell) : el("td", { class: index ? "mono" : "", text: String(cell == null ? "" : cell) })));
  }
  // table: a grid of rows under their headers; each cell carries its header, so a phone stacks a row as
  // label and value. With no rows it says so in words (options.empty) rather than showing bare headers.
  function table(headers, rows, cls, empty) {
    if (!rows.length) return el("p", { class: "note empty-table", text: empty || "Nothing recorded yet." });
    return el("table", { class: "grid stack " + (cls || "") }, headerRow(headers), ...rows.map((row) => {
      const line = tableRow(row);
      [...line.children].forEach((cell, index) => { cell.dataset.label = headers[index] || ""; });
      return line;
    }));
  }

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
  document.getElementById("new-chat").addEventListener("click", () => openConversation(null));
  // Follow the browser's visible height when its on-screen keyboard resizes only the visual viewport.
  if (window.visualViewport) {
    const resize = () => { if (window.visualViewport.scale === 1) document.documentElement.style.setProperty("--viewport-height", window.visualViewport.height + "px"); };
    window.visualViewport.addEventListener("resize", resize); resize();
    window.addEventListener("resize", resize);
  }
  let servedEntry = null;
  let taskModel = null;
  let servedName = 'Choose a model';
  let servedEvidence = '';
  const taskModelHost = el('span', { class: 'task-model-selector', hidden: true });
  document.getElementById('model-pill').after(taskModelHost);
  function renderModelSelection() {
    const pill = document.getElementById('model-pill');
    const active = taskModel && tabs.some(tab => tab.id === 'chat' && tab.panel.classList.contains('active'));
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

  // ---- conversations: the server lists stored-response chains; the rail opens, renames or archives one ----
  let selectedConversation = null;
  try { selectedConversation = JSON.parse(sessionStorage.getItem("overgo.conversation") || "null"); } catch (_) { /* storage unavailable */ }
  function conversation() { return selectedConversation; }
  function rememberConversation(item) {
    selectedConversation = item;
    try { sessionStorage.setItem("overgo.conversation", JSON.stringify(item)); } catch (_) { /* storage unavailable */ }
    markConversation();
  }
  function markConversation() {
    for (const button of document.querySelectorAll('.conversation-open')) {
      const active = !!selectedConversation && button.dataset.latest === selectedConversation.latest;
      button.classList.toggle('active', active);
      if (active) button.setAttribute('aria-current', 'true'); else button.removeAttribute('aria-current');
    }
  }
  function openConversation(item) {
    setFront(true);
    rememberConversation(item);
    const tab = tabs.find(tab => tab.id === "chat");
    if (tab) {
      releaseTab(tab);
      tab.mountAttempt = {};
      clear(tab.panel);
    }
    return remountActive(null, "chat").catch(err => {
      if (tab) renderMountError(tab, err);
      return false;
    });
  }
  const historyHost = document.getElementById("conversation-list");
  const historyRows = el('div', { id: 'history-rows' });
  const historyStatus = el('div', { class: 'note', role: 'status', hidden: true });
  const historyError = el('div', { class: 'note', role: 'alert', hidden: true });
  const historySearch = el('input', { class: 'text', type: 'search', placeholder: 'Search titles', 'aria-label': 'Search conversation titles' });
  let historyQuery = '', historyArchived = false, historyNext = '', historyPaged = false, historyAttempt = 0, historyController = null;
  const historyReload = el('button', { class: 'link-button', text: 'Reload history', hidden: true, onclick: () => refreshConversations({ force: true }) });
  const historyMore = el('button', { class: 'tab', text: 'Load older conversations', hidden: true, onclick: () => refreshConversations({ more: true }) });
  const historyArchive = el('button', { class: 'chip', text: 'Archived', 'aria-pressed': 'false', onclick: () => {
    historyArchived = !historyArchived; historyArchive.setAttribute('aria-pressed', String(historyArchived)); searchHistory();
  } });
  function searchHistory() { historyQuery = historySearch.value.trim(); refreshConversations({ force: true }); }
  historyHost.append(el('button', { class: 'tab', text: 'New conversation', onclick: () => openConversation(null) }),
    el('form', { class: 'history-search', role: 'search', onsubmit: event => { event.preventDefault(); searchHistory(); } }, historySearch,
      el('button', { class: 'icon-button', type: 'submit', 'aria-label': 'Search', title: 'Search titles' }, icon('search'))),
    el('div', { class: 'row' }, historyArchive, historyReload), historyStatus, historyError, historyRows, historyMore);

  // icon: one drawn stroke icon from the shell's set, the same weight as the header's.
  function icon(name) {
    const iconPaths = { more: 'M6 12h.01M12 12h.01M18 12h.01', search: 'M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM20 20l-4-4' };
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'ui-icon'); svg.setAttribute('viewBox', '0 0 24 24'); svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', iconPaths[name]);
    svg.append(path);
    return svg;
  }
  function historyRow(item) {
    const row = el('div', { class: 'conversation', 'data-latest': item.latest });
    const open = el('button', { class: 'tab conversation-open', 'data-latest': item.latest,
      title: item.title + '\nConversation: ' + item.root + '\nResponse: ' + item.latest + '\nModel: ' + item.model + '\nRecipe: ' + (item.recipe || ''),
      onclick: () => openConversation(item) }, el('span', { class: 'conversation-title', text: item.title }),
      el('span', { class: 'note', text: item.turns + ' turn' + (item.turns === 1 ? '' : 's') }));
    const failure = el('div', { class: 'note', role: 'alert', hidden: true });
    const actions = el('div', { class: 'history-actions', hidden: true, id: 'history-actions-' + crypto.randomUUID() });
    const more = el('button', { class: 'icon-button history-options', 'aria-label': 'Actions for ' + item.title, title: 'Rename or archive',
      'aria-expanded': 'false', 'aria-controls': actions.id, onclick: () => { actions.hidden = !actions.hidden; more.setAttribute('aria-expanded', String(!actions.hidden)); } }, icon('more'));
    let saving = false;
    const label = async (patch) => {
      if (saving) return false;
      saving = true; failure.hidden = true;
      const focused = document.activeElement;
      const controls = [...row.querySelectorAll('button, input')].map(node => [node, node.disabled]); controls.forEach(([node]) => { node.disabled = true; });
      try {
        await api.post("/interactions/label", { root: item.root, title: item.title, archived: !!item.archived, ...patch });
        Object.assign(item, patch);
        if (selectedConversation && selectedConversation.root === item.root) rememberConversation({ ...selectedConversation, title: item.title, archived: !!item.archived });
        await refreshConversations({ force: true });
        if (!historyHost.closest('[inert]') && (document.activeElement === document.body || row.contains(document.activeElement))) {
          const updated = [...historyRows.querySelectorAll('.conversation-open')].find(node => node.dataset.latest === item.latest);
          (updated || historyArchive).focus();
        }
        return true;
      } catch (err) { failure.textContent = friendlyError(err) + ' Try again.'; failure.hidden = false; return false; }
      finally {
        saving = false; controls.forEach(([node, disabled]) => { node.disabled = disabled; });
        if (row.isConnected && !historyHost.closest('[inert]') && document.activeElement === document.body && row.contains(focused)) focused.focus();
      }
    };
    const rename = el('button', { class: 'link-button', text: 'Rename', 'aria-label': 'rename conversation', onclick: () => {
      actions.hidden = false;
      const field = el('input', { class: 'text', value: item.title, required: true, 'aria-label': 'conversation title' });
      const cancel = () => { if (saving) return; editor.replaceWith(open); actions.replaceChildren(rename, archive); more.disabled = false; rename.focus(); };
      const editor = el('form', { class: 'history-editor', onsubmit: event => {
        event.preventDefault(); if (field.value.trim()) label({ title: field.value.trim() });
      } }, field, el('div', { class: 'row' }, el('button', { class: 'link-button', type: 'submit', text: 'Save' }),
        el('button', { class: 'link-button', type: 'button', text: 'Cancel', onclick: cancel })));
      editor.addEventListener('keydown', event => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); cancel(); } });
      open.replaceWith(editor); actions.replaceChildren(); more.disabled = true; field.focus(); field.select();
    } });
    const archive = el('button', { class: 'link-button', text: item.archived ? 'Restore' : 'Archive',
      'aria-label': item.archived ? 'restore conversation' : 'archive conversation', onclick: () => label({ archived: !item.archived }) });
    actions.append(rename, archive);
    row.append(el('div', { class: 'history-row' }, open, more), actions, failure);
    return row;
  }

  async function refreshConversations({ force = false, more = false } = {}) {
    // Automatic refresh must not replace an editor, a keyboard target, or a
    // deliberately paged list. The selected transcript is never remounted here.
    if (!force && !more && (historyPaged || historyRows.querySelector('form') || historyRows.contains(document.activeElement))) {
      historyStatus.textContent = 'History may have changed.'; historyStatus.hidden = false; historyReload.hidden = false; return;
    }
    const attempt = ++historyAttempt;
    if (historyController) historyController.abort();
    historyController = new AbortController();
    historyError.hidden = true; historyStatus.hidden = false; historyStatus.textContent = 'Loading conversations…'; historyMore.disabled = true;
    const query = new URLSearchParams({ view: historyArchived ? 'archived' : 'active', q: historyQuery });
    if (more && historyNext) query.set('cursor', historyNext);
    try {
      const listing = await api.get("/interactions" + '?' + query, { signal: historyController.signal });
      if (attempt !== historyAttempt) return;
      if (!force && !more && (historyRows.querySelector('form') || historyRows.contains(document.activeElement))) {
        historyStatus.textContent = 'History may have changed.'; historyReload.hidden = false; return;
      }
      if (!more) { historyRows.replaceChildren(); historyPaged = false; }
      else historyPaged = true;
      const present = new Set([...historyRows.querySelectorAll('.conversation')].map(node => node.dataset.latest));
      for (const item of listing.conversations || []) if (!present.has(item.latest)) { historyRows.appendChild(historyRow(item)); present.add(item.latest); }
      historyNext = listing.next || ''; historyMore.hidden = !historyNext; historyReload.hidden = true;
      const empty = !historyRows.querySelector('.conversation');
      historyStatus.hidden = !empty;
      historyStatus.textContent = historyQuery ? 'No matching titles. Try another search.' : historyArchived ? 'No archived conversations.' : 'Your conversations will appear here.';
      markConversation();
    } catch (err) {
      if (attempt !== historyAttempt) return;
      historyStatus.hidden = true; historyError.textContent = friendlyError(err); historyError.hidden = false; historyReload.hidden = false;
    } finally { if (attempt === historyAttempt) historyMore.disabled = false; }
  }

  window.overgo = {
    api, el, clear, errorBanner, friendlyError, failure, cancelOperation, registerTab, artifactLink, contentURL, openArtifact, focusedArtifact, downloadBlob, headerRow, tableRow, table, servedModel, supportTag, supportRungs, modelNames, modelSwitching, bindTaskModel,
    conversation, rememberConversation, openConversation, refreshConversations, sseEvents, errors,
    getKey, setKey, modelInfo,
    displayToken, stat, turnTrend, fold, openLibrary, workspace, viewsOf, requestedView,
    fmt: { grouped, bytes, compact, duration, elapsed, shortID },
  };

  // ---- shell wiring: the server manifest owns navigation order, labels and refusal; modules register only ----
  let workspaceManifest = null;
  let activeSection = null;
  const sectionButtons = [];

  function tabSection(tab) { return tab.section; }
  function sectionsPresent() { return workspaceManifest.sections.filter((s) => tabs.some((t) => tabSection(t) === s.id)); }

  // Sidebar navigation shows every section at once; the active section header highlights the active tab group.
  function syncSectionUI() { for (const sb of sectionButtons) sb.button.classList.toggle("active", sb.id === activeSection); }

  // remountActive: the active tab reloads under a new key, a newly served model or a
  // changed store, from the capability document re-read for it.
  let remountAttempt = 0;
  async function remountActive(manifest, target) {
    const attempt = ++remountAttempt;
    const targetTab = tabs.find(tab => tab.id === target);
    const targetAttempt = targetTab && targetTab.mountAttempt;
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
        const ready = await activate(current, true);
        if (attempt !== remountAttempt) return false;
        if (!ready) throw new Error("The selected workspace could not load. Choose the model again to retry.");
      }
      syncColdStart();
      await refreshStatus();
      return true;
    } catch (err) {
      if (attempt !== remountAttempt || (targetTab && targetTab.mountAttempt !== targetAttempt)) return false;
      throw err;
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
      el("div", { class: "starters" }, el("button", { class: "btn", text: "Choose a model", onclick: () => document.getElementById("model-pill").click() }),
        el("button", { class: "btn alt", text: "Open the Library", onclick: () => activate("library") }))));
  }

  function activate(id, refreshed = false) {
    const route = routeOf(id);
    if (route.view) requestView(route.tab, route.view);
    id = route.tab;
    const tab = tabs.find((t) => t.id === id);
    if (!tab) return;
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
      t.panel.classList.toggle("active", on);
      if (on && !tabSupported(t)) { renderRefusal(t); continue; }
      if (on && !t.mounted) { t.mounted = true; safeMount(t); }
      if (on && t.life) t.life.setActive(true);
    }
    syncSectionUI();
    syncColdStart();
    renderModelSelection();
    if (location.hash.slice(1) !== id) history.replaceState(null, "", "#" + id);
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
    const run = el("button", { class: "btn", onclick: () => surface.execute() }, options.runLabel);
    const cancel = el("button", { class: "btn alt", hidden: true }, "cancel");
    const out = el("div");
    panel.append(prompt, el("div", { class: "row my-s3" }, ...options.fields.map(([label, input]) => el("label", { class: "inline-field" }, el("span", { class: "note", text: label }), input)), run, cancel),
      ...(options.note ? [el("div", { class: "note", text: options.note })] : []), out);
    const runAction = runner(run, cancel, {
      // The surface also stands in the inspector, outside any tab; running again recovers either.
      onError: (err) => out.replaceChildren(failure(err, el("button", { class: "link-button", text: "Run again", onclick: () => surface.execute() }))),
      onCancel: () => out.replaceChildren(el("div", { class: "note", text: "[cancelled]" })),
    }, lifetime);
    const surface = { prompt, out, execute() { out.replaceChildren(el("div", { class: "note", text: options.busy })); runAction(options.execute); } };
    return surface;
  }
  // safeMount: the tab mounts under a workspace of its own; releasing the tab releases it, and whatever a
  // superseded mount opens after its release ends at once.
  function safeMount(tab) {
    const attempt = {};
    tab.mountAttempt = attempt;
    tab.life = workspace(tab.panel);
    tab.life.title = tab.label;
    tab.panel.replaceChildren();
    const failed = (err) => { if (tab.mountAttempt === attempt) renderMountError(tab, err); return false; };
    try {
      tab.ready = Promise.resolve(tab.mount(tab.panel, tab.life)).then(() => tab.mountAttempt === attempt, failed);
    } catch (err) { tab.ready = Promise.resolve(failed(err)); }
  }
  // releaseTab: the tab's workspace ends and its panel empties, so a released tab never shows a workspace
  // that no longer listens; its next activation mounts it again.
  function releaseTab(tab) {
    const life = tab.life;
    tab.life = null;
    tab.mounted = false;
    if (life) life.release();
    tab.panel.replaceChildren();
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
      el("h2", { text: tab.label + " isn't available on this server" }),
      tab.refusal ? el("p", { text: tab.refusal }) : null,
      tab.action ? el("p", { class: "note", text: tab.action }) : null));
  }

  // dot: one header status dot (server, swap proxy, device) with its state and its fact as the title.
  function dot(id, state, title) {
    const node = document.getElementById(id);
    // The dot speaks its state; its colour and tooltip show it.
    if (node) { node.className = "dot " + state; node.title = title; node.setAttribute("aria-label", title); }
  }
  // memoryBar: the device's memory beside the pill, as a share of its total: the served model's bytes by
  // owner, largest first, then other processes; the track is free. A device that reports no total hides it.
  function memoryBar(device) {
    const bar = document.getElementById("memory-bar"), label = document.getElementById("memory-label");
    const total = device && device.total_bytes;
    bar.hidden = label.hidden = !total;
    if (!total) return;
    const owners = device.owners || [];
    const model = owners.reduce((sum, owner) => sum + owner.bytes, 0);
    const others = Math.max(0, total - device.free_bytes - model);
    // The label reads the model's share at a glance, where a small model is a sliver of the bar.
    label.textContent = window.overgo.fmt.bytes(model) + " of " + window.overgo.fmt.bytes(total);
    const parts = owners.map((owner, index) => ({ name: owner.name, bytes: owner.bytes, tone: "owner-" + Math.min(index, 3) }))
      .concat([{ name: "other processes", bytes: others, tone: "other" }]).filter((part) => part.bytes > 0);
    bar.replaceChildren(...parts.map((part) => {
      const node = el("span", { class: "memory-part " + part.tone, "data-owner": part.name });
      node.style.width = (100 * part.bytes / total).toFixed(2) + "%";
      return node;
    }));
    const fmt = window.overgo.fmt.bytes;
    const facts = parts.map((part) => part.name + " " + fmt(part.bytes)).concat(["free " + fmt(device.free_bytes) + " of " + fmt(total)]).join(" · ");
    bar.title = facts;
    bar.setAttribute("aria-label", "device memory: " + facts);
  }
  let statusAttempt = 0;
  async function refreshStatus() {
    const attempt = ++statusAttempt;
    const statusPill = document.getElementById("status-pill");
    const modelPill = document.getElementById("model-pill");
    try {
      // The proxy names its child in the header; an empty name is the proxy with no child (the cold start).
      let proxied = false;
      const health = await api.get("/health", { onHeaders: (headers) => { if (attempt !== statusAttempt) return; const via = headers.get("X-Overgo-Swap-Proxy");
        proxied = via != null;
        dot("proxy-dot", via == null ? "off" : "ok", via ? "swap proxy serving " + via : via == null ? "no swap proxy: served directly" : "swap proxy running; no model serves"); } });
      if (attempt !== statusAttempt) return;
      statusPill.textContent = "online";
      document.getElementById("connection-alert").hidden = true;
      statusPill.className = "pill ok";
      dot("server-dot", "ok", "server online");
      dot("device-dot", health.device ? "ok" : "off", health.device ? "device peak " + window.overgo.fmt.bytes(health.device.peak_bytes) + " · current " + window.overgo.fmt.bytes(health.device.current_bytes) : "no device");
      memoryBar(health.device);
      // The pill names the served file, which the swap proxy reports; a model served directly reports its
      // API identifier ("overgo"), which names no model, so there the manifest's name stands in for it.
      const apiIdentifier = !proxied && capabilityDocument && health.model === capabilityDocument.id;
      servedName = (apiIdentifier && capabilityDocument.name) || health.model || 'Choose a model';
      servedEntry = null;
      servedEvidence = '';
      renderModelSelection();
      if (health && health.model) {
        // The catalog is read when the served model changes, not on every status probe; a catalog that
        // fails to list says so under the pill instead of an empty evidence line, and is read again next time.
        if (!servedCatalog || servedCatalog.model !== health.model) {
          const listing = await api.get("/catalog/models").catch((err) => ({ models: [], refusal: "catalog: " + friendlyError(err) }));
          servedCatalog = { model: health.model, listing };
        }
        const catalog = servedCatalog.listing;
        if (catalog.refusal) servedCatalog = null;
        if (attempt !== statusAttempt) return;
        servedEntry = catalog.models.find((item) => (item.location || "").split(/[\\/]/).pop() === health.model || item.model === health.model) || null;
        servedEvidence = servedEntry ? evidenceLine(servedEntry) : catalog.refusal || '';
        renderModelSelection();
      }
    } catch (err) { if (attempt !== statusAttempt) return; statusPill.textContent = "offline"; statusPill.className = "pill err"; dot("server-dot", "err", "server offline"); document.getElementById("connection-alert").hidden = false; }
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
    return [el("button", { class: "btn alt", text: "Add a local model", onclick: () => openLibrary("input[placeholder='model GGUF or directory on disk']") }),
      el("button", { class: "btn alt", text: "Declare a hosted provider", onclick: () => openLibrary("input[aria-label='provider name']") })];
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
      const before = capabilityDocument;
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
        invalidateModel();
        const manifest = await api.get("/workspace/manifest");
        if (manifest.model && manifest.model.model === item.model && (!item.recipe || manifest.model.recipe === item.recipe)) {
          try { localStorage.setItem(MODEL_STORAGE, name); } catch (_) { /* storage unavailable */ }
          // Reopening history can request its original model; other switches start a fresh chain.
          if (!selectedConversation || selectedConversation.model !== manifest.model.model) rememberConversation(null);
          await remountActive(manifest);
          setModelSwitchBlocked(false);
          // The served swap is the operation chip's receipt; the picker has done its work and leaves.
          const elapsed = Math.round((Date.now() - started) / 1000);
          window.overgo.localOperation(Object.assign(chip, { state: "completed", detail: "served " + modelPill.textContent + " after " + elapsed + "s" + (phases ? " (" + phases + ")" : "") +
            (capabilityDocument ? " · context " + capabilityDocument.context_length + " · " + Object.keys(capabilityDocument.modalities || {}).filter((kind) => capabilityDocument.modalities[kind]).join(", ") : "") }));
          if (panel === currentPanel) close();
          return;
        }
        if (via == null) {
          // Served directly: nothing swaps children, so the original model stays usable and a relaunch is the way.
          if (before && manifest.model && before.model === manifest.model.model && before.recipe === manifest.model.recipe) setModelSwitchBlocked(false);
          window.overgo.localOperation(Object.assign(chip, { state: "failed", failure: "the requested model was not served" }));
          const command = 'overgo_gui.bat "' + (item.location || name) + '"';
          const copy = el("button", { class: "btn alt", text: "copy launch" });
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
            await remountActive(current);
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
          el('button', { class: 'btn', text: 'Retry loading model', onclick: event => swapModel(item, name, event.currentTarget) }),
          el("button", { class: "btn alt", text: "Choose model again", onclick: () => { close(); modelPill.click(); } }), el("button", { class: "btn alt", text: "Close", onclick: close }));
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
                facts.append(key, el("button", { class: "btn alt", text: "Use key", onclick: async () => {
                  try { await api.post("/providers/key", { location: item.location, key: key.value }); if (panel === currentPanel) { close(); modelPill.click(); } } catch (err) { if (panel === currentPanel) panel.textContent = friendlyError(err); }
                } }));
              }
              return row;
            }
            // The model already serving says so in place of an offer to serve it again.
            // It is the served entry when the catalog names it, and the pill's name only when the catalog does not: a repository's weights all share one file name.
            if (servedEntry ? item.model === servedEntry.model : name === modelPill.textContent) { row.appendChild(el("span", { class: "tag ok", text: "Serving" })); return row; }
            row.appendChild(el("button", { class: "btn alt", text: "Serve", "data-serve": "", disabled: modelSwitchPending, onclick: (event) => swapModel(item, name, event.currentTarget) })); return row;
          }));
        const first = panel.querySelector(".row"); if (first) first.focus();
      } catch (err) { if (panel === currentPanel) panel.textContent = friendlyError(err); }
      finally {
        if (panel === currentPanel) panel.prepend(el("div", { class: "dialog-heading" }, el("h2", { text: "Choose a model" }), el("button", { class: "btn alt", text: "Close", onclick: close })));
      }
    });
    // Alt+M opens the picker from anywhere on the page; the first row takes focus.
    modelPill.setAttribute("aria-keyshortcuts", "Alt+M");
    document.addEventListener("keydown", (event) => { if (event.altKey && !event.ctrlKey && event.key.toLowerCase() === "m") { event.preventDefault(); modelPill.click(); } });
  }
  wireModelPicker();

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
  const libraries = ["/viz.js", "/md.js", "/media_capture.js", "/composer.js", "/workflow.js", "/operations_shell.js", "/schema_form.js"];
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

  // offlineCard: the landing state while the server does not answer; it
  // probes /health until it does, then initialises the shell in place.
  let offlineTimer = null;
  function offlineCard(panels, message) {
    clear(panels);
    const dot = el("span", { class: "dot err" });
    const text = el("span", { text: message });
    const retry = el("button", { class: "btn alt", text: "probe again" });
    const card = el("div", { class: "card" }, el("div", { class: "probe" }, dot, text),
      el("p", { class: "note mt-s4", text: "Start the server (overgo_gui.bat, or cmd/server with a model) and this page enters on its own." }),
      el("div", { class: "actions" }, retry));
    panels.appendChild(el("div", { class: "center tall" }, card));
    async function probe() {
      dot.className = "dot scan";
      try {
        await api.get("/health");
        dot.className = "dot ok";
        text.textContent = "server online, entering…";
        clearInterval(offlineTimer);
        offlineTimer = null;
        initShell();
      } catch (err) { dot.className = "dot err"; text.textContent = "no server at " + location.origin + " (" + friendlyError(err) + ")"; }
    }
    retry.addEventListener("click", probe);
    if (offlineTimer == null) offlineTimer = setInterval(probe, offlineProbeMS);
  }

  // The served model's capability document rides the manifest; every client capability decision reads capabilities().
  let capabilityDocument = null;
  function capabilities() { return capabilityDocument; }
  window.overgo.capabilities = capabilities;

  let shellLoading = null;
  function initShell() {
    if (!shellLoading) shellLoading = initializeShell().finally(() => { shellLoading = null; });
    return shellLoading;
  }
  async function initializeShell() {
    const sectionBar = document.getElementById("sections");
    const panels = document.getElementById("panels");
    try {
      workspaceManifest = await api.get("/workspace/manifest");
      capabilityDocument = workspaceManifest.model || null;
    } catch (err) {
      if (err.status === 401) {
        clear(panels);
        panels.appendChild(el("div", { class: "center tall" }, failure(err,
          el("button", { class: "link-button", text: "Open Settings", onclick: () => document.getElementById("settings-toggle").click() }))));
      } else offlineCard(panels, "no server at " + location.origin + " (" + friendlyError(err) + ")");
      return;
    }
    if (offlineTimer != null) { clearInterval(offlineTimer); offlineTimer = null; }
    clear(panels);
    clear(sectionBar);
    sectionButtons.length = 0;
    try {
      await loadWorkspaceModules(workspaceManifest);
      bindWorkspaceManifest(workspaceManifest);
    } catch (err) {
      // No tab stands yet, so the page itself is what reloads.
      panels.appendChild(failure(err, el("button", { class: "link-button", text: "Reload the page", onclick: () => location.reload() })));
      return;
    }
    for (const section of sectionsPresent()) {
      const button = el("button", { class: "section", onclick: () => selectSection(section.id) }, section.label);
      const group = el("div", { class: "nav-group" }, button);
      sectionButtons.push({ id: section.id, button: button });
      for (const tab of tabs) {
        if (tabSection(tab) !== section.id) continue;
        tab.button = el("button", { class: "tab", onclick: () => activate(tab.id) }, tab.label);
        tab.panel = el("div", { class: "panel", id: "panel-" + tab.id });
        group.appendChild(tab.button);
        panels.appendChild(tab.panel);
      }
      sectionBar.appendChild(group);
    }
    // Hash routing and the health re-probe are wired once; the shell may initialise
    // again after an offline card and must not stack a second listener.
    if (!shellWired) {
      shellWired = true;
      document.getElementById("workbench-toggle").addEventListener("click", () =>
        setFront(!document.querySelector(".shell").classList.contains("front")));
      window.addEventListener("hashchange", () => { const id = location.hash.slice(1); if (id && routeOf(id).tab) activate(id); });
      // Re-probe health so a server that drops (or comes back) is reflected in the
      // status pill instead of showing a stale "online" until the next key change.
      // A hidden page does not probe; it probes once when shown again.
      const probeVisible = () => { if (!document.hidden) refreshStatus(); };
      setInterval(probeVisible, statusRefreshMS);
      document.addEventListener("visibilitychange", probeVisible);
    }
    const start = location.hash.slice(1);
    applyCapabilities();
    // A hash names a tab or one of a tab's views: opening the page at a view lands on it, not on the first tab.
    // A hash names a tab or one of a tab's views: opening the page at a view lands on it, not on the first tab.
    const named = !!routeOf(start).tab;
    if (named || capabilityDocument) activate(named ? start : (tabs[0] && tabs[0].id));
    syncColdStart();
    refreshStatus();
    refreshConversations();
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
    setKey(keyInput.value.trim(), keyRemember.checked);
    invalidateModel(); // the cached model was fetched under the old key
    const refresh = shellWired ? remountActive() : initShell().then(() => shellWired ? remountActive() : initShell());
    refresh.catch(err => {
      document.getElementById("connection-alert").hidden = false;
      // One key-change failure shows at a time; the next attempt replaces it.
      const settings = document.getElementById("conversation-settings"), banner = failure(err,
        el("button", { class: "link-button", text: "Try again", onclick: () => document.getElementById("api-key").dispatchEvent(new Event("change")) }));
      banner.dataset.keyFailure = "";
      const previous = settings.querySelector("[data-key-failure]");
      if (previous) previous.replaceWith(banner); else settings.appendChild(banner);
    });
  });
  initShell();
})();
