/* The conversation rail: the server lists stored-response chains, and the rail opens, renames or archives one. It is
   the shell's, a file of its own that the page lists after boot.js, and it adds what other files call to
   window.overgo as it runs. */
(function () {
  "use strict";
  const { el, action, icon, friendlyError } = window.overgoParts;
  const { api, shell } = window.overgo;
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
    shell.setFront(true);
    rememberConversation(item);
    return shell.reopen("chat");
  }
  const historyHost = document.getElementById("conversation-list");
  const historyRows = el('div', { id: 'history-rows' });
  const historyStatus = el('div', { class: 'note', role: 'status', hidden: true });
  const historyError = el('div', { class: 'note', role: 'alert', hidden: true });
  const historySearch = el('input', { class: 'text', type: 'search', placeholder: 'Search titles', 'aria-label': 'Search conversation titles' });
  let historyQuery = '', historyArchived = false, historyNext = '', historyPaged = false, historyAttempt = 0, historyController = null;
  // Reload history hides itself once the list loads: focus it held goes to the title being edited,
  // else the newest conversation, else the search field.
  const historyReload = action("quiet", { text: 'Reload history', hidden: true, onclick: async () => {
    await refreshConversations({ force: true });
    if (document.activeElement === document.body && !historyHost.closest('[inert]')) {
      (historyRows.querySelector('.history-editor input') || historyRows.querySelector('.conversation-open') || historySearch).focus();
    }
  } });
  const historyMore = action("tab", { text: 'Load older conversations', hidden: true, onclick: () => refreshConversations({ more: true }) });
  const historyArchive = action("chip", { text: 'Archived', 'aria-pressed': 'false', onclick: () => {
    historyArchived = !historyArchived; historyArchive.setAttribute('aria-pressed', String(historyArchived)); searchHistory();
  } });
  function searchHistory() { historyQuery = historySearch.value.trim(); refreshConversations({ force: true }); }
  historyHost.append(action("tab", { text: 'New conversation', onclick: () => openConversation(null) }),
    el('form', { class: 'history-search', role: 'search', onsubmit: event => { event.preventDefault(); searchHistory(); } }, historySearch,
      action("plain", { class: 'icon-button', type: 'submit', 'aria-label': 'Search', title: 'Search titles' }, icon('search'))),
    el('div', { class: 'row' }, historyArchive, historyReload), historyStatus, historyError, historyRows, historyMore);

  function historyRow(item) {
    const row = el('div', { class: 'conversation', 'data-latest': item.latest });
    const open = action("tab", { class: 'conversation-open', 'data-latest': item.latest,
      title: item.title + '\nConversation: ' + item.root + '\nResponse: ' + item.latest + '\nModel: ' + item.model + '\nRecipe: ' + (item.recipe || ''),
      onclick: () => openConversation(item) }, el('span', { class: 'conversation-title', text: item.title }),
      el('span', { class: 'note', text: item.turns + ' turn' + (item.turns === 1 ? '' : 's') }));
    const failure = el('div', { class: 'note', role: 'alert', hidden: true });
    const actions = el('div', { class: 'history-actions', hidden: true, id: 'history-actions-' + crypto.randomUUID() });
    const more = action("plain", { class: 'icon-button history-options', 'aria-label': 'Actions for ' + item.title, title: 'Rename or archive',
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
    const rename = action("quiet", { text: 'Rename', 'aria-label': 'rename conversation', onclick: () => {
      actions.hidden = false;
      const field = el('input', { class: 'text', value: item.title, required: true, 'aria-label': 'conversation title' });
      const cancel = () => { if (saving) return; editor.replaceWith(open); actions.replaceChildren(rename, archive); more.disabled = false; rename.focus(); };
      const editor = el('form', { class: 'history-editor', onsubmit: event => {
        event.preventDefault(); if (field.value.trim()) label({ title: field.value.trim() });
      } }, field, el('div', { class: 'row' }, action("quiet", { type: 'submit', text: 'Save' }),
        action("quiet", { type: 'button', text: 'Cancel', onclick: cancel })));
      editor.addEventListener('keydown', event => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); cancel(); } });
      open.replaceWith(editor); actions.replaceChildren(); more.disabled = true; field.focus(); field.select();
    } });
    const archive = action("quiet", { text: item.archived ? 'Restore' : 'Archive',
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
      // A title being edited (its editor open and not saving) survives a reload when its
      // conversation is still listed, and so does the focus within it.
      const editing = more ? [] : [...historyRows.querySelectorAll('.conversation')].filter(row => row.querySelector('.history-editor input:not(:disabled)'));
      const focused = document.activeElement;
      if (!more) { historyRows.replaceChildren(); historyPaged = false; }
      else historyPaged = true;
      const present = new Set([...historyRows.querySelectorAll('.conversation')].map(node => node.dataset.latest));
      for (const item of listing.conversations || []) if (!present.has(item.latest)) {
        historyRows.appendChild(editing.find(row => row.dataset.latest === item.latest) || historyRow(item)); present.add(item.latest);
      }
      if (focused !== document.activeElement && historyRows.contains(focused)) focused.focus();
      historyNext = listing.next || ''; historyMore.hidden = !historyNext; historyReload.hidden = true;
      const empty = !historyRows.querySelector('.conversation');
      historyStatus.hidden = !empty;
      historyStatus.textContent = historyQuery ? 'No matching titles. Try another search.' : historyArchived ? 'No archived conversations.' : 'Your conversations will appear here.';
      markConversation();
    } catch (err) {
      if (attempt !== historyAttempt) return;
      // A page the server no longer continues (410 view_expired: its head is gone or too far
      // behind) restarts the list from the newest conversations, as an automatic refresh does:
      // postponed behind Reload history while a title is being edited or a row holds focus.
      if (more && err.status === 410) {
        historyNext = ''; historyMore.hidden = true; historyPaged = false;
        return refreshConversations();
      }
      historyStatus.hidden = true; historyError.textContent = friendlyError(err); historyError.hidden = false; historyReload.hidden = false;
    } finally { if (attempt === historyAttempt) historyMore.disabled = false; }
  }
  document.getElementById("new-chat").addEventListener("click", () => openConversation(null));

  Object.assign(window.overgo, { conversation, rememberConversation, openConversation, refreshConversations });
})();
