/* The status line: the header's dots for the server, the swap proxy and the device, the device's memory bar, the tag of
   a served model parked for a device run, and the read of the server's health that fills them and says which model
   serves. It is the shell's, a file of its own that
   the page lists after boot.js, and it adds what other files call to window.overgo as it runs. */
(function () {
  "use strict";
  const { el, friendlyError, latest } = window.overgoParts;
  const { api } = window.overgo;
  // statusEvents are the stream's events the status line reads the server's state again on.
  const statusEvents = ["stream.ready", "stream.idle", "stream.error", "runtime.sessions"];
  // servedCatalog is the catalog listing read for the served model; a key change or a model change reads it again
  // (forgetCatalog, which the shell's invalidateModel calls).
  let servedCatalog = null;
  function forgetCatalog() { servedCatalog = null; }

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
  // parkedTag: the served model off the card for a device run (the server's park), and what it is parked for; requests
  // to it wait for its return.
  function parkedTag(purpose) {
    const tag = document.getElementById("model-parked");
    tag.hidden = !purpose;
    tag.textContent = purpose ? "parked for " + purpose : "";
    tag.title = purpose ? "The served model is off the device for a " + purpose + "; requests to it wait until it is back" : "";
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
      parkedTag(health.parked || "");
      // The pill names the served file, which the swap proxy reports; a model served directly reports its
      // API identifier ("overgo"), which names no model, so there the manifest's name stands in for it.
      const capabilityDocument = window.overgo.capabilities();
      const apiIdentifier = !proxied && capabilityDocument && health.model === capabilityDocument.id;
      const servedName = (apiIdentifier && capabilityDocument.name) || health.model || 'Choose a model';
      window.overgo.showServed(servedName, null, '');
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
        const servedEntry = catalog.models.find((item) => (item.location || "").split(/[\\/]/).pop() === health.model || item.model === health.model) || null;
        window.overgo.showServed(servedName, servedEntry, servedEntry ? window.overgo.evidenceLine(servedEntry) : catalog.refusal || '');
      }
    } catch (err) { if (attempt !== statusAttempt) return; statusPill.textContent = "offline"; statusPill.className = "pill err"; dot("server-dot", "err", "server offline"); document.getElementById("connection-alert").hidden = false; }
  }

  // followStatus: the status line follows the server's events, so a server that drops or comes back, and a model that
  // loads or leaves, show without a stale "online": the stream coming up, going idle or going down says whether the
  // server answers, and its sessions say what it serves. It had asked every ten seconds. One read is out at a time
  // (latest). A hidden page does not read; it reads once when shown again. The shell calls it once, when the stream's
  // library has loaded.
  function followStatus() {
    const follow = latest(() => document.hidden ? null : refreshStatus());
    window.overgo.runtimeEvents.subscribe((name) => { if (statusEvents.includes(name)) follow(); });
    document.addEventListener("visibilitychange", follow);
  }

  Object.assign(window.overgo, { refreshStatus, followStatus, forgetCatalog });
})();
