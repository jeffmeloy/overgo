/* The offline card: what the page shows while the server does not answer. It is the shell's, a file of its own that
   the page lists after boot.js, since it must stand when no script can be fetched, and it adds what the shell calls
   to window.overgo as it runs. */
(function () {
  "use strict";
  const { el, clear, action, friendlyError } = window.overgoParts;
  const { api, shell } = window.overgo;
  // offlineProbeMS is how often the card asks a server that answers nothing whether it has come back.
  const offlineProbeMS = 4000;

  // offlineCard: the landing state while the server does not answer; it
  // probes /health until it does, then initialises the shell in place.
  let offlineTimer = null;
  function offlineCard(panels, message) {
    clear(panels);
    const dot = el("span", { class: "dot err" });
    const text = el("span", { text: message });
    const retry = action("secondary", { text: "probe again" });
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
        shell.enter();
      } catch (err) { dot.className = "dot err"; text.textContent = "no server at " + location.origin + " (" + friendlyError(err) + ")"; }
    }
    retry.addEventListener("click", probe);
    if (offlineTimer == null) offlineTimer = setInterval(probe, offlineProbeMS);
  }
  // offlineEnded: the server answered, so the probe stops.
  function offlineEnded() {
    if (offlineTimer != null) { clearInterval(offlineTimer); offlineTimer = null; }
  }

  Object.assign(window.overgo, { offlineCard, offlineEnded });
})();
