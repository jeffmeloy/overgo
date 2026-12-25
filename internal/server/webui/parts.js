/* overgo parts: what every tab is built from, each defined once, here (page-parts/parts): an element, a failed
   request's banner, a run with its cancel, a labelled figure, a fold, a table, a field, a section and an action. A part asks two
   things of the shell, which gives them once it has them (bind): the bytes of a protected artifact, and a tab's
   reload. boot.js reads the parts from window.overgoParts and publishes them on window.overgo as before. */
(function () {
  "use strict";
  const shell = { resource: null, reload: null };
  function bind(given) { Object.assign(shell, given); }

  // Minimal hyperscript: el("div", {class:"x"}, child, child...).
  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [name, value] of Object.entries(attrs)) {
        if (value == null || value === false) continue;
        if (name === "class") node.className = value;
        else if (name === "text") node.textContent = value;
        else if (name.startsWith("on") && typeof value === "function") node.addEventListener(name.slice(2), value);
        else if ((name === "src" || name === "href") && /^\/(artifacts\/content|bookstudio\/file)\?/.test(value)) shell.resource(node, name, value);
        else node.setAttribute(name, value);
      }
    }
    for (const child of children.flat()) { if (child == null || child === false) continue; node.appendChild(typeof child === "string" ? document.createTextNode(child) : child); }
    return node;
  }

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
    banner.append(" ", recovery || action("quiet", { text: "Reload this tab", onclick: () => {
      const panel = banner.closest(".panel");
      if (panel) shell.reload(panel.id.slice("panel-".length));
    } }));
    return banner;
  }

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

  // absent: a value the page was not given reads one way wherever it would have stood (page-parts/states): a dash to
  // the eye, and to a reader of the page and on hover the reason, "not recorded" where none is given. It had read
  // five ways, a long dash, a short one, "unknown", "not recorded" and, once, "undefined".
  function absent(reason) {
    const why = reason || "not recorded";
    return el("span", { class: "absent", title: why }, "—", el("span", { class: "sr-only", text: why }));
  }

  // empty: what stands where a list has nothing to show (page-parts/states): what would be here, in words, and the
  // action that puts something here, where there is one. An empty table, a read that answered nothing and a tab's
  // own sentence had each said it their own way, or shown a heading with nothing under it.
  function empty(text, ...actions) {
    return el("div", { class: "empty-state" }, el("p", { class: "note empty-table", text }), ...actions);
  }

  // refused: what the server will not do here and why, said as a state of things and not as a failure: a refusal
  // had been drawn as an error's banner, in an error's red, with no way to recover offered because none is owed.
  function refused(reason) {
    return el("p", { class: "refusal", role: "status", text: reason });
  }

  // stat: one labelled figure, with its unit where it has a value; one the page was not given is absent.
  function stat(label, value, unit) {
    const recorded = value !== undefined && value !== null && value !== "";
    return el("div", { class: "stat" }, el("div", { class: "k", text: label }), el("div", { class: "v" }, recorded ? String(value) : absent(), recorded && unit ? el("small", { text: " " + unit }) : null));
  }

  // fold: a collapsible section, closed unless open is passed.
  function fold(title, open, ...children) {
    const details = el("details", { class: "fold" }, el("summary", { class: "fold-title" }, heading("sub", title)), ...children);
    if (open) details.setAttribute("open", "");
    return details;
  }

  // headerRow, tableRow, table: a header row from labels, a row of cells (a
  // node, or text shown mono after the first column, or absent where the cell is given no value), a grid table from both.
  function headerRow(labels) { return el("tr", {}, ...labels.map((text) => el("th", { text }))); }
  function tableRow(cells, attrs) {
    return el("tr", attrs || {}, ...cells.map((cell, index) => cell instanceof Node ? el("td", {}, cell) : cell == null ? el("td", {}, absent()) : el("td", { class: index ? "mono" : "", text: String(cell) })));
  }
  // table: a grid of rows under their headers; each cell carries its header, so a phone stacks a row as
  // label and value. With no rows it says so in words (options.empty) rather than showing bare headers.
  function table(headers, rows, cls, emptyWords) {
    if (!rows.length) return empty(emptyWords || "Nothing recorded yet.");
    return el("table", { class: "grid stack " + (cls || "") }, headerRow(headers), ...rows.map((row) => {
      const line = tableRow(row);
      [...line.children].forEach((cell, index) => { cell.dataset.label = headers[index] || ""; });
      return line;
    }));
  }

  // field: a control under its name, as one label: the part every form's field is (page-forms/builder). What stands
  // beside the control, a slot's chooser or a picker's list, follows it.
  function field(label, control, ...beside) {
    return el("label", { class: "control", "data-part": "field" }, el("span", { text: label }), control, ...beside);
  }

  // actionLooks: what each kind of action looks like. A view's one main action is primary; what stands beside it is
  // secondary; an action said in a line of text is quiet; one that removes something is danger. A chip and a tab choose
  // among things, and a plain one keeps the look its own class gives it (a thumbnail, an icon).
  const actionLooks = { primary: "btn", secondary: "btn alt", quiet: "link-button", danger: "btn alt danger", chip: "chip", tab: "tab", plain: "" };

  // action: a button of one kind (page-parts/actions): its kind gives its look, and says on the element what it is,
  // so the page's rule for buttons is read where they stand.
  function action(kind, attrs, ...children) {
    if (!Object.hasOwn(actionLooks, kind)) throw new Error("action: no kind " + kind);
    attrs = attrs || {};
    const look = [actionLooks[kind], attrs.class].filter(Boolean).join(" ");
    return el("button", { ...attrs, class: look || null, "data-action-kind": kind }, ...children);
  }

  // heading: a section's head and a lesser head, a fold's, are heading elements a level under the tab's title, which
  // the shell draws (boot.js), so the page has an outline a reader moves by with no level skipped: a fold stands
  // straight under a title as often as inside a section. Each keeps the class its look hangs on.
  const headings = { section: ["h3", "section-title"], sub: ["h3", "sub-title"] };
  function heading(kind, text) {
    if (!Object.hasOwn(headings, kind)) throw new Error("heading: no kind " + kind);
    return el(headings[kind][0], { class: headings[kind][1], text });
  }

  // section: one job of a tab: a heading element, its summary and its actions on the heading's line, then its body.
  function section(title, head, ...children) {
    head = head || {};
    return el("section", { class: "part-section" },
      el("div", { class: "section-head" }, heading("section", title),
        head.summary ? el("span", { class: "note", text: head.summary }) : null, ...(head.actions || [])),
      ...children);
  }

  // sectionsInto: a tab that lists its content in order, a heading and then what belongs under it, hands the list
  // here, and each heading with what follows it up to the next is gathered into a section on its surface. A row that
  // opens with a heading is the section's head, the rest of the row the actions on its line. What comes before the
  // first heading stands as it is. The place is kept on the host between calls, for a tab that adds a piece at a
  // time, and is forgotten once the host is emptied.
  const sectionPlaces = new WeakMap();
  function sectionsInto(host) {
    let current = sectionPlaces.get(host) || null;
    if (current && current.parentNode !== host) current = null;
    const heads = (node) => node instanceof Element && (node.matches("h3.section-title") ||
      (node.matches(".row") && !!node.firstElementChild && node.firstElementChild.matches("h3.section-title")));
    return function add(...nodes) {
      for (const node of nodes.flat()) {
        if (node == null || node === false) continue;
        if (heads(node)) {
          const head = el("div", { class: "section-head" });
          if (node.matches(".row")) head.append(...node.childNodes); else head.append(node);
          current = el("section", { class: "part-section" }, head);
          sectionPlaces.set(host, current);
          host.append(current);
        } else (current || host).append(node);
      }
      return host;
    };
  }

  // icon: one drawn stroke icon from the page's set, each the weight of the header's: a control whose only mark is a
  // picture has a drawn one, never a text glyph.
  const iconPaths = {
    more: "M6 12h.01M12 12h.01M18 12h.01", search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM20 20l-4-4",
    mic: "M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3zM6 11a6 6 0 0 0 12 0M12 17v4",
    speaker: "M5 9v6h3l5 4V5L8 9H5zM16 9a4 4 0 0 1 0 6", stop: "M7 7h10v10H7z",
  };
  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "ui-icon"); svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", iconPaths[name]);
    svg.append(path);
    return svg;
  }

  // latest: a read that follows events runs one at a time. A call made while one is out asks for one more when it
  // ends, however many calls came, so the last change is always read and a burst of events costs two reads, not one
  // an event: a read started for each event ended the one before it, and showed nothing until the events stopped.
  function latest(read) {
    let out = false, owed = false;
    return async function again() {
      if (out) { owed = true; return; }
      out = true;
      try { await read(); } finally {
        out = false;
        if (owed) { owed = false; again(); }
      }
    };
  }

  window.overgoParts = { bind, el, clear, errorBanner, friendlyError, failure, runner, stat, fold, headerRow, tableRow, table, field, section, sectionsInto, heading, absent, empty, refused, action, icon, latest };
})();
