/* Chat: the conversation the server owns. Every turn is a stored response
   chained through previous_response_id; the rail's selection resumes a
   chain from its record, a turn cut off mid-stream reattaches through
   /interactions/follow, and defaults come from the capability document. */
(function () {
  "use strict";
  const INFLIGHT_STORAGE = "overgo.inflight"; // the response id of a turn this page was streaming
  const DRAFT_STORAGE = "overgo.draft:";
  const drafts = new Map();
  let saveChat = () => {};
  let inspector = null; // the open inspector's workspace
  window.addEventListener("pagehide", () => saveChat());

  // inspectTurn: the side panel over one assistant turn: its run record, then any inspector embedded over it.
  document.addEventListener("keydown", (event) => { // Escape closes the inspector and stops a running turn from anywhere on the page
    const aside = document.getElementById("inspector");
    if (event.key !== "Escape") return;
    if (event.defaultPrevented || document.querySelector("dialog[open]")) return;
    if (aside && !aside.hidden) { closeInspector(); return; }
    if (window.overgo.stopTurn) window.overgo.stopTurn();
  });
  // closeInspector: the side panel closes and whatever it embedded ends with it.
  function closeInspector() {
    const aside = document.getElementById("inspector");
    if (inspector) inspector.release();
    inspector = null;
    aside.hidden = true;
    aside.replaceChildren();
  }
  window.overgo.inspectTurn = async function (responseID) {
    const aside = document.getElementById("inspector");
    if (inspector) inspector.release();
    const overgo = inspector = window.overgo.workspace(aside);
    const { el } = overgo;
    const body = el("div");
    aside.hidden = false;
    const close = overgo.action("secondary", { text: "Close", "aria-label": "close the inspector", onclick: closeInspector });
    aside.replaceChildren(el("div", { class: "row" }, el("strong", { text: "Inspect turn" }), el("span", { class: "grow" }), close), body);
    close.focus();
    let record;
    try { record = await overgo.api.get("/interactions/inspect?response=" + encodeURIComponent(responseID), { signal: overgo.signal }); }
    catch (err) { if (!overgo.signal.aborted) body.appendChild(overgo.failure(err)); return; }
    const cards = [overgo.stat("Status", record.status, record.statuses.join(" · "))];
    if (record.incomplete_details?.reason === "max_output_tokens") cards.push(overgo.stat("Output limit reached", "Partial answer saved"));
    if (record.failure) cards.push(overgo.stat("Failure", record.failure));
    if (record.timings) cards.push(overgo.stat("Prefill", Number(record.timings.prompt_per_second).toFixed(2), "tok/s"), overgo.stat("Decode", Number(record.timings.predicted_per_second).toFixed(2), "tok/s"));
    if (record.timings && record.timings.tokens_per_forward) cards.push(overgo.stat("Per forward", Number(record.timings.tokens_per_forward).toFixed(2), "tokens"));
    if (record.timings && record.timings.draft_n) cards.push(overgo.stat("Drafts accepted", (record.timings.draft_n_accepted || 0) + " / " + record.timings.draft_n,
      Math.round(100 * (record.timings.draft_n_accepted || 0) / record.timings.draft_n) + "% speculative"));
    if (record.sampling) cards.push(overgo.stat("Sampling", "T " + record.sampling.temperature, record.sampling.samplers.join(" › ") || "no stage"));
    const links = ["model", "recipe", "trace", "receipt", "operation", "run"].filter((name) => record[name]).map((name) => el("span", {}, name + " ", overgo.artifactLink(record[name])));
    const host = el("div");
    const seed = { prompt: (record.prompt || "") + (record.completion ? "\n" + record.completion : "") };
    const inspectors = [["lens", "Logits", seed], ["states", "States", seed], ["attention", "Attention", seed], ["model", "Model"], ["vocab", "Vocabulary"], ["tensors", "Tensors"]];
    const support = el("div", { class: "turn-support" });
    body.append(el("div", { class: "statgrid" }, ...cards), ...[overgo.turnTrend(record.recent)].filter(Boolean), el("div", { class: "row artifact-links" }, ...links), support,
      el("div", { class: "row" }, ...inspectors.map(([id, label, given]) => overgo.action("secondary", { text: label, onclick: () => overgo.embed(id, host, given) }))), host);
    // The model that ran the turn, graded now by the catalog's evidence.
    if (!record.model) return;
    try {
      const catalog = await overgo.api.get("/catalog/models", { signal: overgo.signal });
      const entry = (catalog.models || []).find((item) => item.model === record.model);
      support.replaceChildren(el("strong", { text: "Model support now" }), entry ? overgo.supportRungs(entry.support) : el("p", { class: "note", text: "the catalog no longer lists this model" }));
    } catch (err) { if (!overgo.signal.aborted) support.replaceChildren(overgo.failure(err)); }
  };

  window.overgo.registerTab({
    id: "chat",
    async mount(panel, overgo) {
      // The draft saves whenever the conversation stops showing.
      overgo.whileActive(() => () => saveChat());
      let saveDraft = () => {};
      let updateSwitch = () => {};
      let disposeGeneration = () => {};
      let releaseTaskModel = () => {};
      let controller = null;
      let activeTurn = null;
      let activeOperation = null;
      let avatar, spoken;
      const microphone = crypto.getRandomValues(new Uint32Array(4)).join("-");
      function endSpeech() { spoken?.abort(); }
      overgo.whileActive(() => endSpeech);
      overgo.listen(window, "pagehide", endSpeech);
      // The subscription spans text generation, speech and the last scheduled
      // picture. Closing either end stops playback and rejects late producers.
      async function beginSpeech() {
        const turn = spoken = new AbortController();
        turn.signal.addEventListener("abort", () => { if (spoken === turn) spoken = null; }, { once: true });
        try {
          const response = await overgo.api.stream("/interactions/voice", { session_id: microphone }, { signal: turn.signal, events: true });
          const events = overgo.sseEvents(response);
          const { value } = await events.next();
          if (value?.event !== "voice.ready" || !value.data?.turn_id) throw new Error("Voice session unavailable.");
          turn.id = value.data.turn_id;
          events.next().then(() => turn.abort(), () => turn.abort());
          turn.signal.throwIfAborted();
          return turn;
        } catch (err) { turn.abort(); throw err; }
      }
      let recoveryRow = null;
      let actionPending = false;
      const selected = overgo.conversation();
      let conversationRoot = selected ? selected.root : "";
      overgo.onRelease(() => {
        disposeGeneration();
        releaseTaskModel();
        // A queued explicit Stop still needs the incoming ID. Keep only that
        // acknowledgement alive across navigation, then cancel its execution.
        if (controller && !(activeTurn && activeTurn.stopRequested && !activeTurn.response) && !(activeOperation && activeOperation.stopRequested && !activeOperation.id)) controller.abort();
      });
      const { el, fmt } = overgo;
      const capabilities = overgo.capabilities();
      if (!capabilities) { panel.appendChild(overgo.refused("The served model declares no capabilities yet.")); return; }
      // The panel says it is loading until the agent reads it waits on return.
      const loading = el("p", { class: "note", role: "status", text: "Loading the conversation…" });
      panel.appendChild(loading);
      const modelID = capabilities.id;
      const served = overgo.servedModel();
      const servedModel = capabilities.model || (served && served.model);
      const mismatchedModel = item => item && ((item.model && servedModel && item.model !== servedModel) || (item.recipe && capabilities.recipe && item.recipe !== capabilities.recipe));
      let otherModel = mismatchedModel(selected);
      const params = capabilities.generation;
      const contextLength = capabilities.context_length;
      const tokenLimit = capabilities.max_output_tokens;
      // A chat reply may run to the output the server accepts, within the context; the API's default
      // budget is for a request that names none, and would cut a reply off mid-sentence.
      const chatTokens = Math.min(tokenLimit || params.max_tokens, contextLength || Infinity);
      // Unassigned drafts have their own scope and never replace a recipe's draft.
      const draftScope = capabilities.recipe || 'unassigned';
      const draftKey = () => DRAFT_STORAGE + JSON.stringify([draftScope, conversationRoot]);
      let storageUnavailable = false;
      let draft = drafts.get(draftKey());
      if (!draft) {
        try { draft = JSON.parse(sessionStorage.getItem(draftKey()) || "null"); }
        catch (_) { storageUnavailable = true; }
      }
      if (!draft || typeof draft !== "object") draft = {};
      let uncertainPrevious = typeof draft.uncertainPrevious === 'string' ? draft.uncertainPrevious : null;
      let uncertainText = typeof draft.uncertainText === 'string' ? draft.uncertainText : '';
      let uncertainKind = draft.uncertainKind === 'operation' ? 'operation' : 'response';
      let lastResponseID = "";

      // Agent mode: the active definitions the store holds; a turn runs the same thread through /agents/chat
      // and the shared tool-step surface runs the session's tool steps inline.
      let agents = [];
      let tools = [];
      try { agents = (await overgo.api.get("/agents")).filter((item) => item.state === "active"); } catch (_) { /* no agent runtime */ }
      if (agents.length) tools = (await overgo.api.get("/agents/tools")).tools || [];
      if (overgo.signal.aborted) return;
      loading.remove();
      const agentPicker = overgo.controlInput({ type: "pick", label: "agent", attrs: { class: "text w-auto" } }, ...agents.map((item) => el("option", { value: item.name, text: "agent " + item.name })));
      const agentHost = el("div", { class: "agent-session" });
      agentHost.hidden = true;
      // The agent session outlives a reload: its id is kept for this tab, and its thread reads back from the store.
      const AGENT_SESSION_STORAGE = "overgo.agent.front-session";
      let agentSession = "";
      try { agentSession = sessionStorage.getItem(AGENT_SESSION_STORAGE) || ""; } catch (_) { /* storage unavailable */ }
      if (!agentSession) {
        agentSession = "front-" + new Date().toISOString().slice(0, 19).replace(/[T:]/g, "-");
        try { sessionStorage.setItem(AGENT_SESSION_STORAGE, agentSession); } catch (_) { /* storage unavailable */ }
      }
      const histories = new Map();
      // reads holds each agent's read of its stored turns, and a turn sent to the agent waits for it, so the turn carries
      // the agent's memory whichever answers first: a turn sent while the picked agent's read was in flight had gone
      // without it (agent-switch-flake).
      const reads = new Map();
      let agentRestored = false;
      // readAgent reads an agent's stored turns, replayed into target where one is given, into its history.
      function readAgent(agent, target) {
        const read = overgo.restoreAgentThread(target, agent, agentSession).then((restored) => {
          if (restored.history.length && !histories.has(agent) && !overgo.signal.aborted) histories.set(agent, restored.history);
          return restored;
        }, () => null);
        reads.set(agent, read);
        return read;
      }
      // restorePickedAgent reads a picked agent's stored turns, so it answers with its memory; a thread already in use keeps
      // what it shows.
      function restorePickedAgent() {
        const agent = agentPicker.value;
        if (!histories.has(agent) && !reads.has(agent)) readAgent(agent, null);
      }
      // restoreAgentSession replays the session's turns and steps into an empty thread, once per mount, as the turns of the
      // agent picked when it began: an agent picked while it read had been given that one's turns (agent-switch-flake).
      async function restoreAgentSession() {
        if (agentRestored || !agents.length || thread.messages.length) return;
        agentRestored = true;
        const restored = await readAgent(agentPicker.value, thread);
        if (!restored || overgo.signal.aborted) return;
        if (restored.history.length) welcome.remove();
        if (restored.steps && toolSurface) toolSurface.guard.textContent = "steps " + restored.steps + " / " + restored.bound + " · " + (restored.bound - restored.steps) + " remaining";
        // A thread longer than the bound restores its first entries only, and says so.
        if (restored.truncated) composer.extras.appendChild(el("div", { class: "note", role: "status", text: "Only the first " + restored.bound + " turns and steps of this session were restored; replies continue from them." }));
      }

      const system = overgo.controlInput({ type: "prose", label: "System prompt", attrs: { class: "text system-prompt", placeholder: "system prompt (optional)" } });
      const facts = el("div", { class: "statgrid", role: "group", "aria-label": "Context meter" });
      const temperature = overgo.controlInput({ type: "number", label: "temperature", attrs: { class: "keyfield w-80", type: "number", min: 0, step: "any", value: params.temperature, "data-draft-setting": "temperature" } });
      const maxTokens = overgo.controlInput({ type: "number", label: "max tokens", attrs: { class: "keyfield w-90", type: "number", min: 1, step: 1, value: chatTokens, max: tokenLimit, "data-draft-setting": "tokens" } });
      // Top-p starts empty: an empty field sends none and leaves the server's default, which the placeholder shows, standing.
      const topP = overgo.controlInput({ type: "number", label: "top-p", attrs: { class: "keyfield w-80", type: "number", min: 0, max: 1, step: "any", placeholder: params.top_p, "data-draft-setting": "topP" } });
      system.dataset.draftSetting = "system";
      system.value = typeof draft.system === "string" ? draft.system : "";
      if (draft.temperature !== "" && Number.isFinite(Math.fround(Number(draft.temperature))) && Number(draft.temperature) >= 0) temperature.value = draft.temperature;
      if (draft.tokens !== "" && Number.isFinite(Number(draft.tokens)) && Number(draft.tokens) >= 1) maxTokens.value = Math.min(Math.floor(Number(draft.tokens)), tokenLimit);
      if (draft.topP && Number(draft.topP) >= 0 && Number(draft.topP) <= 1) topP.value = draft.topP;
      // Speculation is offered only when the served model declares a draft head; its drafts verify greedily.
      // It starts as the model speculates by default, on for a model served with a draft.
      const speculative = capabilities.speculative ? overgo.controlInput({ type: "check", label: "speculative decoding", attrs: { type: "checkbox", "data-draft-setting": "speculative" } }) : null;
      if (speculative) speculative.checked = typeof draft.speculative === "boolean" ? draft.speculative : capabilities.speculative.default === true;
      const vector = capabilities.control_vectors && (await import("/control_vector.js")).controlVector(overgo, { speculative });
      if (overgo.signal.aborted) return;
      // A reasoning level is offered only when the chat template reads one, with the settings that change its prompt.
      function reasoningChoices(declared) {
        if (!declared) return [];
        const choices = [["", "model default"]];
        if (declared.off) choices.push(["off", "off"]);
        return choices.concat((declared.levels || []).map((level) => [level, level]));
      }
      const reasoningOptions = reasoningChoices(capabilities.reasoning);
      const reasoning = reasoningOptions.length ? overgo.controlInput({ type: "pick", label: "reasoning level", attrs: { class: "keyfield", "data-draft-setting": "reasoning" } }, ...reasoningOptions.map(([value, label]) => el("option", { value, text: label }))) : null;
      if (reasoning && reasoningOptions.some(([value]) => value === draft.reasoning)) reasoning.value = draft.reasoning;

      const settings = document.getElementById("conversation-settings");
      const focusedSetting = settings.contains(document.activeElement) && document.activeElement.dataset.draftSetting;
      settings.replaceChildren(el("section", { class: "settings-section" }, el("h3", { text: "Conversation" }),
        el("label", { class: "setting-field" }, "System prompt", system),
        el("div", { class: "settings-fields" }, el("label", { class: "setting-field" }, "Temperature", temperature), el("label", { class: "setting-field" }, "Top-p", topP), el("label", { class: "setting-field" }, "Maximum output tokens", maxTokens)),
        reasoning ? el("label", { class: "setting-field" }, "Reasoning level", reasoning) : null,
        speculative ? el("label", { class: "setting-check" }, speculative, "Speculative decoding: draft " + capabilities.speculative.draft_tokens + " tokens a step from the model's draft head, decoding greedily (temperature 0)") : null,
        vector?.host, el("details", {}, el("summary", { text: "Last response usage" }), facts)));
      const exportStatus = el('div', { class: 'note', role: 'status', hidden: true });
      settings.firstChild.append(el('details', {}, el('summary', { text: 'Copy or export conversation' }),
        el('div', { class: 'row' }, overgo.action("quiet", { class: 'conversation-read-action', text: 'Copy conversation', onclick: () => exportConversation(true) }),
          overgo.action("quiet", { class: 'conversation-read-action', text: 'Export Markdown', onclick: () => exportConversation(false) })), exportStatus));
      async function exportConversation(copy) {
        if (overgo.signal.aborted || controller || activeTurn || actionPending) return;
        actionPending = true; updateBusy(); exportStatus.hidden = false; exportStatus.textContent = 'Preparing conversation…'; exportStatus.setAttribute('role', 'status');
        try {
          const selected = overgo.conversation();
          let messages = thread.messages;
          if (selected) messages = (await overgo.api.get('/interactions/messages?response=' + encodeURIComponent(selected.latest))).messages;
          if (overgo.signal.aborted) return;
          const visible = messages.filter(message => ['user', 'assistant'].includes(message.role));
          if (!visible.length) throw new Error('There are no conversation messages to export yet.');
          const title = selected && selected.title || 'Conversation';
          const markdown = '# ' + title.replace(/[\r\n]/g, ' ') + '\n\n' + visible.map(message => {
            let source = '';
            if (message.response) source = new URL('/interactions/inspect?response=' + encodeURIComponent(message.response), location.origin).href;
            const media = (message.media || []).map(item => '\n\nAttachment: ' + item.type + ' — [stored turn](' + source + ')').join('');
            return '## ' + (message.role === 'user' ? 'User' : 'Assistant') + '\n\n' + message.content + media;
          }).join('\n\n') + '\n';
          if (copy) await navigator.clipboard.writeText(markdown);
          else {
            overgo.downloadBlob(exportStatus, new Blob([markdown], { type: 'text/markdown;charset=utf-8' }), 'conversation-' + (selected && selected.latest || 'draft') + '.md');
          }
          exportStatus.textContent = copy ? 'Conversation copied.' : 'Markdown download started.';
        } catch (err) { if (!overgo.signal.aborted) { exportStatus.setAttribute('role', 'alert'); exportStatus.textContent = overgo.friendlyError(err) + ' Try again.'; } }
        finally { actionPending = false; if (!overgo.signal.aborted) updateBusy(); }
      }
      // artifactField: the mode's artifact-typed control, if any. A media card re-enters the composer as the next
      // turn's attachment (refused or accepted by the served capability) or, in such a mode, as the control's stored id;
      // a fresh attachment in such a mode stores through the intake route and fills the control.
      // A file goes to the slot of its kind (the slot's declared media), else to the first slot.
      const generation = { capabilities: null, capability: null, fields: new Map(), loading: null };
      disposeGeneration = () => { if (generation.loading) generation.loading.abort(); };
      const artifactField = (file) => { const slots = [...generation.fields.values()].filter((field) => field.control.type === "artifact");
        return slots.find((field) => file && field.control.media && file.type.startsWith(field.control.media + "/")) || slots[0]; };
      const fieldUploads = new WeakMap();
      const thread = overgo.thread(panel, { reuse: (file, artifact, source) => { const field = artifactField(file); if (field && artifact) field.input.value = artifact; else composer.addFile(file, source); },
        replay: replayRecord, lineage: showLineage, actions: messageActions, marker: capabilities.remote ? "remote" : "",
        voiceTurnHeard: () => composer.listen(),
        stopped: (note) => { if (activeTurn) offerContinue(note, activeTurn.response, activeTurn.assistant); } });
      const branchNotice = el('div', { class: 'note', role: 'status', hidden: true });
      function actionsBlocked() { return overgo.signal.aborted || !!controller || !!activeTurn || actionPending || uncertainPrevious !== null || otherModel || overgo.modelSwitching(); }
      // readsBlocked: an action that reads a conversation and runs no model waits only for what runs here, so it
      // stands in a conversation another model made, where nothing can be run again.
      function readsBlocked() { return overgo.signal.aborted || !!controller || !!activeTurn || actionPending; }
      function messageActions(message) {
        if (!['user', 'assistant'].includes(message.role)) return [];
        const actions = [overgo.action("quiet", { class: 'turn-action', title: 'Create a new branch using current settings', text: message.role === 'user' ? 'Edit and resend' : 'Regenerate',
          disabled: actionsBlocked(), onclick: () => prepareBranch(message) })];
        if (message.role === 'assistant' && message.response && capabilities.adapters.length) actions.push(overgo.action("quiet", { class: 'turn-action', title: 'Run this turn on the base model and each loaded adapter with one prompt, sampling and seed',
          text: 'Compare adapter', disabled: actionsBlocked(), onclick: () => compareAdapters(message) }));
        if (message.role === 'assistant' && message.response) actions.push(overgo.action("quiet", { class: 'turn-action', title: 'Keep this reply, as it stands or corrected, as an example in a dataset',
          text: 'Add to dataset', 'data-reads': 'turn', disabled: readsBlocked(), onclick: () => keepExample(message) }));
        return actions;
      }
      // keepExample: the reply becomes one example of a conversation dataset, as it stands or as the person corrects
      // it here; asked for again, the form closes. The person picks a dataset the server keeps examples in or names a
      // new one. The server reads the conversation it stored up to the reply, so the page sends the response, the name
      // and the corrected words, and no messages.
      async function keepExample(message) {
        const open = message.node.querySelector('[role=group][aria-label="Add to dataset"]');
        if (open) { open.remove(); return; }
        const form = el('div', { class: 'my-s2', role: 'group', 'aria-label': 'Add to dataset' });
        message.node.appendChild(form);
        // A store that holds no dataset yet lists none, and the reply is kept under a new name.
        let held = [];
        try { held = (await overgo.api.get('/datasets', { signal: overgo.signal })).datasets.filter(entry => entry.keeps); }
        catch (err) { if (overgo.signal.aborted) return; }
        const examples = (count) => count + (count === 1 ? ' example' : ' examples');
        const dataset = overgo.controlInput({ type: 'pick', label: 'Dataset to add to', options: [...held.map(entry => [entry.name, entry.name + ' · ' + examples(entry.files)]), ['', 'A new dataset']] });
        dataset.classList.add('w-auto');
        const name = overgo.controlInput({ type: 'string', label: 'New dataset name', placeholder: 'dataset name' });
        const named = () => { name.hidden = dataset.value !== ''; };
        dataset.addEventListener('change', named);
        named();
        const reply = overgo.controlInput({ type: 'prose', label: 'Reply to keep', rows: 4 });
        reply.value = message.content;
        const result = el('div', { class: 'artifact-links', role: 'status', 'aria-label': 'kept example' });
        const run = overgo.action('secondary', { text: 'Keep example' });
        const cancel = overgo.action('quiet', { text: 'Cancel', hidden: true });
        // A refusal keeps what was typed: its recovery is the same request sent again under another name or other words.
        const keep = overgo.runner(run, cancel, { onError: (err) => result.replaceChildren(overgo.failure(err)) });
        run.addEventListener('click', () => keep(async (signal) => {
          const request = { name: dataset.value || name.value.trim(), response: message.response };
          if (reply.value !== message.content) request.reply = reply.value;
          const answer = await overgo.api.post('/datasets/keep', request, { signal });
          result.replaceChildren(el('span', { class: 'note', text: (answer.changed ? 'Kept in ' : 'Already kept in ') + answer.name + ', which holds ' + examples(answer.files) + '. ' }),
            overgo.artifactLink(answer.dataset, 'Stored dataset'));
        }));
        form.append(el('p', { class: 'note', text: 'Keep this reply as an example to train or test on. Correct it first if it is wrong.' }),
          reply, el('div', { class: 'row' }, dataset, name, run, cancel), result);
      }
      // storedTurn: an assistant turn's stored prompt: its user input and the response it follows.
      async function storedTurn(message) {
        const chain = await overgo.api.get('/interactions/messages?response=' + encodeURIComponent(message.response));
        if (mismatchedModel(chain)) throw new Error('Choose this conversation’s original model to resend it.');
        if (chain.status === 'in_progress') throw new Error('This response is still running. Open it to resume or stop it.');
        const turn = chain.messages.filter(item => item.response === message.response);
        const users = turn.filter(item => item.role === 'user');
        if (!users.length || turn.some(item => item.role === 'tool' || (item.tool_calls || []).length)) throw new Error('This turn includes tool execution. Start a new message to continue it.');
        return { chain, users };
      }
      // compareAdapters: the turn's prompt under the current settings and one seed, run on the base model
      // and on each loaded adapter, side by side under the turn; the runs are not stored.
      async function compareAdapters(message) {
        if (actionsBlocked()) return;
        message.node.querySelectorAll('.adapter-compare').forEach(node => node.remove());
        const columns = [{ title: 'Base model', lora: [] }, ...capabilities.adapters.map(adapter => ({ title: adapter.name, lora: [{ id: adapter.id, scale: adapter.scale || 1 }] }))];
        const texts = columns.map(() => el('div', { class: 'compare-text', text: 'Waiting…' }));
        const grid = el('div', { class: 'adapter-compare', role: 'group', 'aria-label': 'Adapter comparison' },
          ...columns.map((column, index) => el('div', { class: 'compare-column' }, el('strong', { text: column.title }), texts[index])));
        message.node.appendChild(grid); actionPending = true; updateBusy();
        try {
          const { chain, users } = await storedTurn(message);
          const request = turnSettings({ model: modelID, input: users.map(item => branchInput(item)), store: false, seed: crypto.getRandomValues(new Uint32Array(1))[0] });
          if (chain.previous) request.previous_response_id = chain.previous;
          for (const [index, column] of columns.entries()) {
            texts[index].textContent = 'Running…';
            const result = await overgo.api.post('/v1/responses', { ...request, lora: column.lora }, { signal: overgo.signal });
            texts[index].textContent = (result.output || []).flatMap(item => item.content || []).map(part => part.text || '').join('');
          }
        } catch (err) { if (!overgo.signal.aborted) grid.replaceChildren(overgo.failure(err)); }
        finally { actionPending = false; if (!overgo.signal.aborted) updateBusy(); }
      }
      function renderConversation(messages) {
        thread.reset();
        for (const message of messages) if (['user', 'assistant'].includes(message.role)) {
          const shown = thread.add(message.role, message.content);
          Object.assign(shown, { response: message.response, media: message.media, tool_calls: message.tool_calls });
          thread.renderMessage(shown, false);
        }
      }
      function restoreBranch(branch, failure) {
        conversationRoot = branch.root; lastResponseID = branch.previousSelection;
        overgo.rememberConversation(branch.source); renderConversation(branch.original);
        branchNotice.hidden = true; saveDraft();
        thread.errorRow(failure + ' Original conversation restored.');
        thread.node.appendChild(overgo.action("quiet", { class: 'turn-action', text: 'Retry branch', disabled: actionsBlocked(), onclick: () => submit(branch.text, [], 'chat', branch) }));
      }
      // Preserve the stored media positions when regenerating. An edited prompt
      // keeps its attachments after the new text, as the inline editor states.
      function branchInput(message, edited) {
        const content = [], bytes = new TextEncoder().encode(message.content), decoder = new TextDecoder();
        let offset = 0;
        if (edited !== undefined) content.push({ type: 'input_text', text: edited });
        for (const media of message.media || []) {
          if (edited === undefined) {
            content.push({ type: 'input_text', text: decoder.decode(bytes.slice(offset, media.text_offset)) });
            offset = media.text_offset;
          }
          if (media.type === 'image') content.push({ type: 'input_image', image_url: media.data });
          else if (media.type === 'audio') content.push({ type: 'input_audio', input_audio: media.format ? { data: media.data, format: media.format } : { url: media.data } });
          else if (media.type === 'video') content.push({ type: 'input_video', input_video: { data: media.data, fps: media.fps || 0 } });
          else throw new Error('This attachment cannot be resent. Start a new conversation and reattach it.');
        }
        if (edited === undefined) content.push({ type: 'input_text', text: decoder.decode(bytes.slice(offset)) });
        return { role: 'user', content };
      }
      async function prepareBranch(message) {
        if (actionsBlocked()) return;
        const editor = el('form', { class: 'turn-editor' }, el('div', { class: 'note', role: 'status', text: 'Loading the stored turn…' }));
        panel.querySelectorAll('.turn-editor').forEach(node => node.remove());
        message.node.appendChild(editor); actionPending = true; updateBusy();
        try {
          const { chain, users } = await storedTurn(message);
          if (overgo.signal.aborted) return;
          const editIndex = message.role === 'user' ? thread.messages.filter(item => item.role === 'user' && item.response === message.response).indexOf(message) : users.length - 1;
          if (editIndex < 0 || !users[editIndex]) throw new Error('The stored turn changed. Reopen the conversation and try again.');
          const branch = { prefix: chain.messages.filter(item => item.response !== message.response), previous: chain.previous || '', text: users[editIndex].content,
            users: users.map(item => ({ ...item })), input: users.map(item => branchInput(item)) };
          const run = () => { if (!validateSettings()) return; editor.remove(); return submit(branch.text, [], 'chat', branch); };
          if (message.role === 'assistant') { actionPending = false; updateBusy(); await run(); return; }
          const field = overgo.controlInput({ type: "prose", label: 'Edit message', attrs: { class: 'text', value: branch.text, required: true } });
          const cancel = () => { editor.remove(); message.node.querySelector('.turn-action')?.focus(); };
          editor.replaceChildren(field, el('div', { class: 'note', text: 'Creates a new branch using current settings. Existing attachments follow the edited text.' }),
            el('div', { class: 'row' }, overgo.action("primary", { type: 'submit', text: 'Send edited message' }), overgo.action("quiet", { type: 'button', text: 'Cancel edit', onclick: cancel })));
          editor.addEventListener('submit', event => { event.preventDefault(); if (!field.value.trim() || actionsBlocked()) return;
            branch.text = field.value.trim(); branch.users[editIndex].content = branch.text; branch.input[editIndex] = branchInput(users[editIndex], branch.text); run(); });
          editor.addEventListener('keydown', event => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); cancel(); } });
          field.focus();
        } catch (err) { if (!overgo.signal.aborted) editor.replaceChildren(overgo.failure(err)); }
        finally { actionPending = false; if (!overgo.signal.aborted) updateBusy(); }
      }
      // showLineage: what the store records around a card's artifact (the runs that made it, with their
      // request and inputs; the runs that used it, with their outputs) and, as next steps, every active
      // capability whose declared slot takes the artifact's kind, one click opening that mode with it.
      async function showLineage(event, card) {
        let lineage;
        try { lineage = await overgo.api.get("/artifacts/lineage?id=" + encodeURIComponent(event.artifact)); }
        catch (err) { card.appendChild(overgo.failure(err)); return; }
        const runLine = (verb, run, items) => el("div", {}, verb + " ", overgo.artifactLink(run.run, "run " + fmt.shortID(run.run)), " " + run.outcome + " · ",
          ...items.map((item) => el("span", {}, item.name, overgo.artifactLink(item.id), " ")));
        const inputName = (input) => { const schema = input.schema || ""; if (schema.endsWith("-input.v1")) return "request "; return schema.startsWith("overgo/prompt-enhancement/") ? "prompt " : ""; };
        const block = el("div", { class: "record lineage" },
          ...lineage.producers.map((run) => runLine("made by", run, run.inputs.map((input) => ({ id: input.id, name: inputName(input) })))),
          ...lineage.consumers.map((run) => runLine("used by", run, run.outputs.map((id) => ({ id, name: "" })))),
          lineage.producers.length + lineage.consumers.length ? null : el("span", { class: "note", text: "no run recorded around it" }),
          el("div", { class: "row", role: "group", "aria-label": "Next steps" }, ...lineage.next.map((step) => overgo.action("chip", { text: step.name + " · " + step.label, onclick: () => openStep(step, event.artifact) }))));
        card.querySelector(".lineage") ? card.querySelector(".lineage").replaceWith(block) : card.appendChild(block);
      }
      // Only a retained media request for this exact output is replayable.
      // An output can have several producers and several inputs of one type.
      async function requestOf(artifact, run, signal, lineage) {
        if (!run.request) return null;
        lineage ??= await overgo.api.get("/artifacts/lineage?id=" + encodeURIComponent(artifact), { signal });
        const made = lineage.producers.find((item) => item.run === run.id);
        const input = made?.inputs.find((item) => item.id === run.request);
        if (!input?.schema?.endsWith("-input.v1")) return null;
        return overgo.recordedRequest(run.request, signal);
      }
      // openStep: the composer in the step's mode with its model picked and the artifact in the declared slot.
      async function openStep(step, artifact) {
        await composer.setMode(step.task);
        if (generation.picker) { generation.picker.value = step.recipe; generation.picker.dispatchEvent(new Event("change")); }
        const field = generation.fields.get(step.control);
        if (field) { field.input.value = artifact; field.input.dispatchEvent(new Event("change", { bubbles: true })); }
        composer.input.focus();
      }
      // replayRecord: a card's stored request (the run's input document) resubmitted to the capability
      // that made it, unchanged or with a fresh seed; page state plays no part in the request.
      async function replayRecord(event, label) {
        if (actionsBlocked()) return;
        controller = new AbortController();
        updateBusy();
        try {
          const options = { signal: controller.signal };
          if (!generation.capabilities) generation.capabilities = await overgo.api.get("/generation/capabilities", options);
          const run = await overgo.api.get("/runs?id=" + encodeURIComponent(event.run), options);
          const capability = generation.capabilities.find((item) => item.recipe === run.recipe && !item.refusal);
          if (!capability) throw new Error("the capability that made it is no longer active");
          const request = await requestOf(event.artifact, run, controller.signal);
          if (!request) throw new Error("The original request is unavailable for replay.");
          controller.signal.throwIfAborted();
          if (label === "vary") {
            if (!capability.controls.some((control) => control.name === "seed")) throw new Error("the request declares no seed to vary");
            request.seed = crypto.getRandomValues(new Uint32Array(1))[0];
          }
          thread.add("user", label + " " + fmt.shortID(event.artifact));
          const work = trackOperation();
          await thread.consume(overgo.streams.replay(capability, request, controller.signal, event.artifact, label, work.lifecycle));
        } catch (err) {
          if (overgo.signal.aborted) return;
          thread.errorRow(err.name === "AbortError" ? "Request disconnected; check Activity for its result." : overgo.friendlyError(err));
          if (err.operationUnconfirmed) { uncertainKind = 'operation'; uncertainPrevious = lastResponseID; uncertainText = label + ' ' + event.artifact; saveDraft(); showUncertainty(); }
        }
        finally { if (activeOperation && !activeOperation.id) activeOperation.row.remove(); activeOperation = null; controller = null; if (!overgo.signal.aborted) updateBusy(); }
      }
      function updateBusy() {
        composer.setBusy(!!controller || !!activeTurn, (activeTurn && activeTurn.stopRequested) || (activeOperation && activeOperation.stopRequested));
        composer.setSendBlocked(actionPending || uncertainPrevious !== null || overgo.modelSwitching());
        panel.querySelectorAll('.turn-action, .media-replay, .turn-editor button[type=submit]').forEach(button => { button.disabled = button.dataset.reads ? readsBlocked() : actionsBlocked(); });
        settings.querySelectorAll('.conversation-read-action').forEach(button => { button.disabled = readsBlocked(); });
      }
      function forgetTurn(turn) {
        try {
          const saved = JSON.parse(sessionStorage.getItem(INFLIGHT_STORAGE) || "null");
          if (saved && saved.response === turn.response && (!saved.model || saved.model === turn.model)) sessionStorage.removeItem(INFLIGHT_STORAGE);
        } catch (_) { /* storage unavailable */ }
      }
      function restorePrompt(prompt) {
        if (!prompt || overgo.signal.aborted || composer.input.value || composer.attachments.length) return;
        composer.input.value = prompt.text;
        composer.restoreAttachments(prompt.attachments || []);
        saveDraft();
      }
      function showRecovery(err, turn) {
        if (recoveryRow) recoveryRow.remove();
        recoveryRow = el("div", { class: "note", role: "status" },
          overgo.friendlyError(err) + " ",
          overgo.action("secondary", { text: "Resume response", onclick: () => resumeTurn(turn) }));
        thread.node.appendChild(recoveryRow);
      }
      async function cancelTurn(turn) {
        if (!turn.response || turn.cancelSent) return;
        turn.cancelSent = true;
        try {
          await overgo.api.post("/interactions/cancel", { response: turn.response, model: turn.model });
          if (!overgo.signal.aborted && activeTurn === turn && !controller && !turn.stopFollowed) {
            turn.stopFollowed = true;
            await resumeTurn(turn);
          }
        } catch (err) {
          turn.cancelSent = turn.stopRequested = false;
          if (!overgo.signal.aborted && activeTurn === turn) {
            thread.errorRow("Could not stop the response: " + overgo.friendlyError(err) + ". Try Stop again.");
            updateBusy();
          }
        }
      }
      // The page's Escape stops this mount's turn; the page forgets it when the mount ends.
      const stopTurn = window.overgo.stopTurn = (keepMic = false) => {
        if (overgo.signal.aborted) return;
        if (!keepMic) avatar?.end();
        endSpeech();
        if (activeTurn) {
          activeTurn.stopRequested = true;
          updateBusy();
          cancelTurn(activeTurn);
        } else if (activeOperation) { activeOperation.stopRequested = true; activeOperation.stopPlayback?.(); updateBusy(); cancelBackgroundOperation(activeOperation); }
        else if (controller) controller.abort();
      };
      overgo.onRelease(() => { if (window.overgo.stopTurn === stopTurn) window.overgo.stopTurn = null; });
      async function cancelBackgroundOperation(work) {
        if (!work.id || work.cancelSent) return;
        work.cancelSent = true; work.failure = '';
        try { await overgo.cancelOperation(work.id); }
        catch (err) {
          work.cancelSent = work.stopRequested = false;
          if (!overgo.signal.aborted && activeOperation === work) { work.failure = 'Could not stop: ' + overgo.friendlyError(err) + '. Try Stop again.'; work.status.textContent = work.failure; updateBusy(); }
        }
      }
      function trackOperation() {
        const status = el('span', { text: 'Starting operation…' }), row = el('div', { class: 'note', role: 'status' }, status);
        const work = activeOperation = { id: '', status, row };
        thread.node.appendChild(row);
        work.lifecycle = {
          streaming: stop => { work.stopPlayback = stop; if (work.stopRequested) stop?.(); },
          audio: () => { if (!overgo.signal.aborted) status.textContent = 'Playing speech…'; },
          accepted: async id => {
            work.id = id;
            if (!overgo.signal.aborted) row.append(' ', overgo.action("quiet", { text: 'View activity', onclick: () => overgo.showOperation(id) }));
            if (work.stopRequested) await cancelBackgroundOperation(work);
            if (overgo.signal.aborted && controller) controller.abort();
          },
          observe: current => { if (!overgo.signal.aborted) status.textContent = work.failure && !['completed', 'failed', 'cancelled'].includes(current.state) ? work.failure : (current.text || current.state) + (current.progress && current.progress.total != null ? ' · ' + current.progress.completed + ' / ' + current.progress.total : ''); },
        };
        return work;
      }
      const composer = overgo.composer(panel, {
        onSubmit: submit,
        interrupt: () => {
          const playing = avatar?.interrupt();
          if ((playing || spoken) && activeTurn) stopTurn(true);
          else endSpeech();
        },
        onStop: stopTurn,
        onChange: () => { composer.input.setCustomValidity(''); saveDraft(); },
        takesAny: () => composer.mode() === 'speech' || !!artifactField(),
        captureAudio: () => [...generation.fields.values()].find(field => field.control.type === "artifact" && field.control.media === "audio")?.control.audio,
        captureAccept: () => {
          if (composer.mode() === 'speech') return ['text/plain'];
          const slots = [...generation.fields.values()].filter(field => field.control.type === "artifact");
          return slots.length ? (capabilities.media.intake_accept || []).filter(mime => slots.some(field => !field.control.media || mime.startsWith(field.control.media + "/"))) : capabilities.media.accept || [];
        },
        // While a task's models load, its inputs are not known and intake has only the chat model's rule to fall
        // back on: a file chosen then waits for them (renderMode says when they are in).
        intakeLoading: () => !!generation.loading,
        intake: (file, { signal }) => {
          if (composer.mode() === 'speech' && !(file.type === 'text/plain' || !file.type && /\.txt$/i.test(file.name)) && !artifactField(file)) throw new Error('Choose a text file.');
          if (composer.mode() === 'speech' && (file.type === 'text/plain' || !file.type && /\.txt$/i.test(file.name))) {
            const recipe = generation.capability?.recipe;
            return (async () => {
              if (!file.size) throw new Error('File is empty.');
              if (file.size > capabilities.media.max_media_bytes) throw new Error('Text file exceeds the attachment limit.');
              const bytes = await file.arrayBuffer(); signal.throwIfAborted();
              let text;
              try { text = new TextDecoder('utf-8', { fatal: true }).decode(bytes); }
              catch (_) { throw new Error('Choose a UTF-8 text file.'); }
              if (!text.trim() || text.includes('\u0000')) throw new Error('Choose a nonempty text file.');
              const stored = await overgo.api.upload('/artifacts/intake', new File([bytes], file.name, { type: 'text/plain' }), { signal });
              signal.throwIfAborted();
              if (overgo.signal.aborted || composer.mode() !== 'speech' || generation.capability?.recipe !== recipe) throw new Error('Model input changed. Retry to use the file here.');
              if (!stored?.id) throw new Error('File upload failed. Retry.');
              return { id: stored.id, text };
            })();
          }
          const field = artifactField(file);
          if (!field) return null;
          const attempt = {}, previousValue = field.input.value; fieldUploads.set(field, attempt);
          return overgo.api.upload('/artifacts/intake', file, { signal }).then(stored => {
            signal.throwIfAborted();
            if (!stored || typeof stored.id !== 'string' || !stored.id) throw new Error('Upload returned no stored file identity. Retry or remove the file.');
            if (overgo.signal.aborted || !field.input.isConnected || ![...generation.fields.values()].includes(field)) throw new Error('Model input changed. Retry to use the file here.');
            if (fieldUploads.get(field) !== attempt) throw new Error('A newer file was selected for this input. Retry or remove this file.');
            if (field.input.value !== previousValue) throw new Error('The input was changed while uploading. Retry or remove this file.');
            field.input.value = stored.id; field.input.dispatchEvent(new Event('intake'));
            return { id: stored.id, target: field.input, remove: () => { if (field.input.value === stored.id) { field.input.value = ''; field.input.dispatchEvent(new Event('input', { bubbles: true })); } } };
          });
        },
        modes: (capabilities.modes || []).filter((mode) => mode.enabled), // the served recipe declares agent mode with the rest
        onMode: (mode) => { agentHost.hidden = mode !== "agent"; if (mode === "agent") restoreAgentSession(); saveDraft(); return renderMode(mode); },
        controls: [],
      });
      if (!capabilities.remote && capabilities.live_avatars?.length && capabilities.modes.some(m => m.id === "speech" && m.enabled)) {
        const { chatAvatar } = await import("/avatar.js");
        if (overgo.signal.aborted) return;
        avatar = chatAvatar(overgo, composer, thread, capabilities.live_avatars[0], stopTurn);
      }
      composer.input.addEventListener("keydown", endSpeech);
      composer.input.value = typeof draft.text === "string" ? draft.text : "";
      if (Array.isArray(draft.attachments)) composer.restoreAttachments(draft.attachments.filter(item => item && typeof item.name === "string" && typeof item.mime === "string" && Number.isFinite(item.size) && item.size >= 0).map(item => ({ name: item.name, mime: item.mime, size: item.size, kind: overgo.mediaKind(item.mime), needsReattach: true,
        sourceArtifact: typeof item.sourceArtifact === 'string' ? item.sourceArtifact : undefined, sourceRun: typeof item.sourceRun === 'string' ? item.sourceRun : undefined, document: item.document === true, textApplied: item.textApplied === true })));
      const draftNotice = el("div", { class: "note", role: "status", hidden: true });
      composer.extras.appendChild(draftNotice);
      const uncertaintyNotice = el('div', { class: 'note', role: 'alert', hidden: true });
      composer.extras.appendChild(uncertaintyNotice);
      function showUncertainty() {
        uncertaintyNotice.hidden = uncertainPrevious === null;
        if (uncertaintyNotice.hidden) { uncertaintyNotice.replaceChildren(); return; }
        uncertaintyNotice.replaceChildren('The request outcome is unknown. Check ' + (uncertainKind === 'operation' ? 'activity' : 'conversation history') + ' before sending again. ',
          overgo.action("quiet", { text: uncertainKind === 'operation' ? 'Review activity' : 'Review history', onclick: () => { if (uncertainKind === 'operation') overgo.showOperation(''); else { overgo.refreshConversations(); document.getElementById('navigation-toggle').click(); } } }),
          overgo.action("quiet", { text: 'Allow sending again', onclick: () => { uncertainPrevious = null; uncertainText = ''; saveDraft(); showUncertainty(); updateBusy(); composer.input.focus(); } }),
          el('details', {}, el('summary', { text: 'Unconfirmed message' }), el('div', { class: 'message-text', text: uncertainText })));
      }
      showUncertainty();
      const modelNotice = el("div", { class: "note", role: "status", hidden: true }, "Confirming the selected model… Choose a model again if loading fails.");
      composer.extras.appendChild(modelNotice);
      composer.extras.appendChild(branchNotice);
      function persistDraft(key, value) {
        drafts.set(key, value);
        try { sessionStorage.setItem(key, JSON.stringify(value)); storageUnavailable = false; }
        catch (_) { storageUnavailable = true; }
        draftNotice.hidden = !storageUnavailable || !(value.text || value.system || value.attachments.length || value.temperature !== String(params.temperature) || value.tokens !== String(chatTokens) || value.topP);
        draftNotice.textContent = "Couldn't save draft. Copy it before reloading.";
      }
      saveDraft = () => {
        if (overgo.signal.aborted) return;
        persistDraft(draftKey(), { text: composer.input.value, system: system.value, temperature: temperature.value, tokens: maxTokens.value, topP: topP.value, speculative: speculative ? speculative.checked : undefined, reasoning: reasoning ? reasoning.value : undefined, mode: composer.mode(),
          uncertainPrevious: uncertainPrevious === null ? undefined : uncertainPrevious, uncertainText: uncertainPrevious === null ? undefined : uncertainText, uncertainKind: uncertainPrevious === null ? undefined : uncertainKind,
          attachments: composer.attachments.map(item => ({ name: item.name, mime: item.mime, size: item.size, sourceArtifact: item.sourceArtifact, sourceRun: item.sourceRun, document: item.document === true, textApplied: item.textApplied === true })) });
      };
      saveChat = saveDraft;
      for (const field of [system, temperature, maxTokens, topP, speculative, reasoning].filter(Boolean)) { field.addEventListener("input", saveDraft); field.addEventListener("change", saveDraft); }
      updateSwitch = () => { modelNotice.hidden = !overgo.modelSwitching(); updateBusy(); };
      overgo.listen(document, "overgo-model-switch", updateSwitch);
      updateSwitch();
      saveDraft();
      function moveDraft(root) {
        if (conversationRoot === root) return;
        saveDraft();
        persistDraft(draftKey(), { ...drafts.get(draftKey()), text: "", attachments: [] });
        conversationRoot = root;
        saveDraft();
      }
      settings.firstChild.appendChild(overgo.action("secondary", { text: "Enhance current prompt", onclick: () => { document.getElementById("settings-dialog").close(); enhancePrompt(); } }));
      panel.insertBefore(agentHost, composer.element);
      // Prompt enhancement: the served model rewrites the typed prompt under the server's fixed
      // instruction; the rewrite stands beside the original until accepted, and an accepted rewrite
      // makes the stored enhancement record the next generation run's source.
      const enhancement = { record: "", enhanced: "" };
      const enhanceHost = el("div", { class: "enhancement" });
      panel.insertBefore(enhanceHost, composer.element);
      async function enhancePrompt() {
        const prompt = composer.input.value.trim();
        if (!prompt) { thread.errorRow("type a prompt to enhance"); return; }
        enhanceHost.replaceChildren(el("span", { class: "note", text: "rewriting through " + modelID }));
        try {
          const answer = await overgo.api.post("/generation/enhance", vector ? vector.bind({ prompt }) : { prompt });
          const accept = overgo.action("primary", { text: "accept", onclick: () => {
            composer.input.value = answer.enhanced; enhancement.record = answer.record || ""; enhancement.enhanced = answer.enhanced; enhanceHost.replaceChildren(); composer.input.focus(); } });
          const keep = overgo.action("secondary", { text: "keep original", onclick: () => { enhanceHost.replaceChildren(); composer.input.focus(); } });
          enhanceHost.replaceChildren(el("div", { class: "card" }, el("div", { class: "note", text: "original: " + answer.original }),
            el("div", { class: "rewrite", text: answer.enhanced }), el("div", { class: "row" }, accept, keep)));
        } catch (err) { enhanceHost.replaceChildren(overgo.failure(err)); }
      }

      // Generation modes project declared capabilities; transitions discard old slots.
      const speechSettings = el('section', { class: 'settings-section', hidden: true, 'aria-label': 'Speech options' });
      settings.appendChild(speechSettings);
      const transcriptionSettings = el('section', { class: 'settings-section', hidden: true, 'aria-label': 'Transcription options' });
      settings.appendChild(transcriptionSettings);
      const transcriptionNote = el('details', { class: 'transcription-note' }, el('summary', { text: 'Add a note' }));
      let speechSelection = '';
      // retainGenerationValues: the capability's entries as they stand, kept for its next selection and visit.
      function retainGenerationValues() {
        if (generation.capability) overgo.rememberedControls.remember(generation.capability.recipe, overgo.rememberedControls.values(generation.fields));
      }
      function openSpeechOptions(field) {
        const dialog = document.getElementById('settings-dialog');
        if (!dialog.open) dialog.showModal();
        dialog.scrollTop = 0;
        if (field) field.focus();
      }
      const galleryLimit = 12; // the newest outputs a mode's gallery rail lists
      // renderMode: the mode's controls, loaded; the files that waited for its inputs are then prepared. One prepared
      // while a later choice of mode is still loading waits again, for that one.
      async function renderMode(mode) {
        try { await loadMode(mode); }
        finally { composer.intakeReady(); }
      }
      async function loadMode(mode) {
        avatar?.mode(mode);
        welcomeInput.hidden = mode === 'transcription';
        welcomeInput.textContent = mode === 'speech' ? 'Enter text' : 'Ask a question';
        welcomeTitle.textContent = mode === 'transcription' ? 'Transcribe audio' : mode === 'speech' ? 'Read text aloud' : 'What would you like to work on?';
        retainGenerationValues();
        releaseTaskModel();
        if (generation.loading) generation.loading.abort();
        generation.loading = null;
        transcriptionSettings.hidden = mode !== 'transcription';
        transcriptionSettings.replaceChildren();
        const taskLabels = { speech: ['Read aloud', 'Text to read…'], transcription: ['Transcribe', 'Optional note…'] };
        const [actionLabel, placeholder] = taskLabels[mode] || ['Send', 'Message…'];
        composer.setLabels(actionLabel, placeholder);
        composer.element.classList.toggle('transcription-mode', mode === 'transcription');
        if (mode === 'transcription') {
          if (!transcriptionNote.isConnected) { composer.input.before(transcriptionNote); transcriptionNote.appendChild(composer.input); }
          if (composer.input.value) transcriptionNote.open = true;
        } else if (transcriptionNote.isConnected) { transcriptionNote.before(composer.input); transcriptionNote.remove(); }
        speechSettings.hidden = mode !== 'speech';
        speechSettings.replaceChildren();
        settings.firstElementChild.hidden = mode === 'speech' || mode === 'transcription';
        composer.modeHost.classList.toggle('speech-mode', mode === 'speech');
        if (mode === 'speech' || mode === 'transcription') composer.element.insertBefore(composer.modeHost, composer.extras);
        else composer.extras.prepend(composer.modeHost);
        composer.invalidateIntake();
        generation.capability = null;
        generation.fields.clear(); generation.picker = null;
        composer.modeHost.replaceChildren();
        if (!mode || mode === "chat" || mode === "agent") return;
        const taskLabel = capabilities.modes.find(item => item.id === mode)?.label || mode;
        const pendingPicker = overgo.controlInput({ type: "pick", label: 'generation model', attrs: { class: 'text w-auto', disabled: true } }, el('option', { text: taskLabel }));
        releaseTaskModel = overgo.bindTaskModel(pendingPicker, () => ({ task: mode }));
        const request = new AbortController();
        composer.modeHost.appendChild(el('span', { class: 'note', role: 'status', text: 'Loading models…' }));
        generation.loading = request;
        let available;
        try {
          available = await overgo.api.get("/generation/capabilities", { signal: request.signal });
        } catch (err) {
          if (!overgo.signal.aborted && generation.loading === request && !request.signal.aborted) composer.modeHost.replaceChildren(overgo.failure(err), overgo.action("quiet", { text: 'Retry model list', onclick: () => renderMode(mode) }));
          return;
        } finally { if (generation.loading === request) generation.loading = null; }
        if (overgo.signal.aborted || request.signal.aborted || composer.mode() !== mode) return;
        generation.capabilities = available;
        composer.modeHost.replaceChildren();
        // Each is offered as the page can show it: one with an output it cannot show is listed, refused.
        const declared = generation.capabilities.filter((capability) => capability.task === mode).map(overgo.offered);
        const kind = overgo.outputKind(declared.find((capability) => overgo.outputKind(capability)));
        if (!declared.length) { composer.modeHost.replaceChildren(el('span', { class: 'note', role: 'status', text: 'No model is available for this task. Check Library, then retry.' }), overgo.action("quiet", { text: 'Retry model list', onclick: () => renderMode(mode) })); return; }
        const controlsHost = el("span", { class: mode === 'speech' ? 'row speech-primary-controls' : 'row' });
        const selectionNote = el('span', { class: 'note', role: 'status', hidden: true });
        const speechFields = el('div', { class: 'row' });
        if (mode === 'speech') speechSettings.append(el('h3', { text: 'Speech options' }), speechFields);
        const picker = overgo.controlInput({ type: "pick", label: "generation model", attrs: { class: "text w-auto" } }, ...declared.map((capability) => el("option", {
          value: capability.recipe || capability.model, text: (capability.name || fmt.shortID(capability.recipe || capability.model)) + overgo.unverified(capability), disabled: !!capability.refusal, title: capability.refusal || "" })));
        // The gallery rail: the store's outputs of the mode's kind newest first, each thumb named by the
        // capability that made it; "this model" keeps the picked one's. A thumb opens the record.
        const rail = el("div", { class: "intake-strip gallery", role: "group", "aria-label": "Recent " + (kind || "stored") + " outputs" });
        const only = overgo.controlInput({ type: "check", label: "this model only", attrs: { type: "checkbox" } });
        const filterRail = () => {
          for (const source of rail.querySelectorAll("[data-recipe]")) source.hidden = only.checked && source.dataset.recipe !== picker.value;
          for (const group of rail.querySelectorAll(".gallery-sources")) {
            const count = group.querySelectorAll("[data-recipe]:not([hidden])").length;
            group.hidden = only.checked && !count;
            group.querySelector("summary span").textContent = "Choose a run · " + count;
          }
        };
        const select = () => {
          retainGenerationValues();
          if (mode === 'speech') speechSelection = picker.value;
          composer.invalidateIntake();
          generation.capability = declared.find((capability) => (capability.recipe || capability.model) === picker.value && !capability.refusal) || null;
          // Speech reads a text whole: the frame limit, which cuts a reading to a preview, is not offered there, so
          // none is sent, a remembered one included.
          const typed = generation.capability ? generation.capability.controls.filter((control) => control !== overgo.bodyControl(generation.capability.controls) &&
            !(mode === 'speech' && control.name === 'max_frames')) : [];
          generation.fields = overgo.controlInputs(controlsHost, typed);
          selectionNote.hidden = !!generation.capability;
          selectionNote.textContent = generation.capability ? '' : (declared.find((capability) => (capability.recipe || capability.model) === picker.value)?.refusal || 'The selected model is unavailable').replace(/\.$/, '') + '. Choose another model for this task.';
          // The capability's last entries return with it; its presets sit beside its controls.
          if (generation.capability) {
            overgo.rememberedControls.apply(generation.fields, overgo.rememberedControls.last(generation.capability.recipe));
            if (generation.fields.size && mode !== 'speech') controlsHost.appendChild(overgo.presetControls(generation.capability.recipe, generation.fields));
          }
          if (mode === 'speech') {
            speechFields.replaceChildren();
            for (const [name, field] of generation.fields) if (name !== 'voice') speechFields.appendChild(field.input.closest('label'));
            const sources = ['voice', 'prepared_voice', 'reference_audio'];
            for (const name of sources) {
              const field = generation.fields.get(name);
              if (!field) continue;
              const selectVoice = () => {
                if (!field.input.value) return;
                for (const other of sources) if (other !== name && generation.fields.has(other)) generation.fields.get(other).input.value = '';
                if (name !== 'reference_audio') for (const bound of ['reference_start_sample', 'reference_end_sample', 'voice_memory_bytes']) {
                  if (generation.fields.has(bound)) generation.fields.get(bound).input.value = '';
                }
              };
              for (const event of ['input', 'change', 'intake']) field.input.addEventListener(event, selectVoice);
            }
            if (generation.capability) controlsHost.appendChild(overgo.action("quiet", { text: 'Options', 'aria-label': 'Open speech options', onclick: () => openSpeechOptions() }));
          }
          filterRail();
        };
        if (mode === 'speech' && speechSelection) {
          const previous = speechSelection;
          if (!declared.some(capability => capability.recipe === previous)) picker.prepend(el('option', { value: previous, text: 'Unavailable model', disabled: true }));
          picker.value = previous;
        }
        picker.addEventListener("change", select);
        generation.picker = picker;
        only.addEventListener("change", filterRail);
        if (mode === 'speech') {
          composer.modeHost.append(picker, selectionNote, controlsHost);
          speechSettings.appendChild(el('details', {}, el('summary', { text: 'Recent speech' }), el('label', { class: 'chip' }, only, ' This model'), rail));
        } else if (mode === 'transcription') {
          composer.modeHost.append(selectionNote, overgo.action("quiet", { text: 'Options', 'aria-label': 'Open transcription options', onclick: () => openSpeechOptions() }));
          transcriptionSettings.append(el('h3', { text: 'Transcription options' }), controlsHost,
            el('details', {}, el('summary', { text: 'Recent transcripts' }), el('label', { class: 'chip' }, only, ' This model'), rail));
        } else composer.modeHost.append(picker, selectionNote, controlsHost, el("label", { class: "chip" }, only, " this model"), rail);
        select();
        releaseTaskModel();
        releaseTaskModel = overgo.bindTaskModel(picker, () => generation.capability);
        if (kind) galleryRail(rail, kind, filterRail);
      }
      async function galleryRail(rail, kind, filterRail) {
        const signal = overgo.signal;
        const readRun = id => overgo.api.get("/runs?id=" + encodeURIComponent(id), { signal });
        const modelName = recipe => generation.capabilities.find(model => model.recipe === recipe)?.name || fmt.shortID(recipe);
        try {
          const listed = await overgo.api.get("/artifacts?kind=output&newest=1&media=" + encodeURIComponent(kind + "/") + "&limit=" + galleryLimit, { signal });
          for (const item of (listed.artifacts || []).filter((item) => item.payload && (item.producers || []).length)) {
            const id = item.descriptor.id, url = overgo.contentURL(id);
            if (item.producers.length > 1) {
              // One lineage read supplies every recipe for filtering. Read only the selected run's request.
              const lineage = await overgo.api.get("/artifacts/lineage?id=" + encodeURIComponent(id), { signal });
              const choices = lineage.producers.map(({ run, recipe }) => {
                const name = modelName(recipe);
                const open = overgo.action("secondary", { type: "button", text: "Open", "data-run": run,
                  "aria-label": "Open " + fmt.shortID(run) + " in composer", onclick: async () => {
                    open.disabled = true;
                    try { await openRecord(item, await readRun(run), name, url, lineage); }
                    catch (err) { if (!signal.aborted) thread.errorRow(overgo.friendlyError(err)); }
                    finally { open.disabled = false; }
                  } });
                return el("div", { class: "row", "data-recipe": recipe }, name, overgo.runLink(run, id), open);
              });
              rail.appendChild(el("details", { class: "gallery-sources", "data-id": id },
                el("summary", {}, kind === "image" ? el("img", { src: url, alt: "" }) : null, el("span")), ...choices));
            } else {
              const run = await readRun(item.producers[0]);
              const name = modelName(run.recipe);
              rail.appendChild(overgo.action("plain", { class: "intake-thumb", type: "button", "data-id": id, "data-recipe": run.recipe, "data-run": run.id, title: name,
                "aria-label": "open " + fmt.shortID(id), onclick: () => openRecord(item, run, name, url) },
                kind === "image" ? el("img", { src: url, alt: "" }) : el("span", { class: "mono", text: item.descriptor.media_type })));
            }
            filterRail();
          }
        } catch (err) { rail.replaceChildren(el("span", { class: "note", text: overgo.friendlyError(err) })); }
      }
      // openRecord: a gallery output as a media card (use as input, stored-as) with the record that made
      // it: the run's request document as control/value rows, the run, and a download of the bytes.
      async function openRecord(item, run, name, url, lineage) {
        let request, error;
        try { request = await requestOf(item.descriptor.id, run, overgo.signal, lineage); } catch (err) { error = err; }
        if (overgo.signal.aborted) return;
        const card = thread.mediaCard({ kind: overgo.mediaKind(item.descriptor.media_type), url, artifact: item.descriptor.id, mime: item.descriptor.media_type, bytes: item.descriptor.size, caption: name, run: request && run.id });
        // A new run starts from this one's settings: its capability chosen and its entries filled.
        const offered = generation.picker && [...generation.picker.options].some((option) => option.value === run.recipe && !option.disabled);
        const reuse = offered && request && Object.keys(request).length ? overgo.action("secondary", { text: "Use these settings", onclick: () => useSettings(run.recipe, request) }) : null;
        const settings = request ? overgo.table(["control", "value"], Object.entries(request).map(([control, value]) => [control, String(value)])) :
          error ? overgo.failure(error) : el("p", { class: "note", text: "A replayable request was not retained for this output." });
        card.appendChild(el("div", { class: "record" }, settings,
          el("div", { class: "row" }, overgo.runLink(run.id, item.descriptor.id, "run " + fmt.shortID(run.id)), overgo.studioLink(item.descriptor), reuse, el("a", { class: "btn alt", href: url, download: "", text: "download" }))));
      }
      // useSettings: a past run's capability and entries in the composer, its body text as the message.
      function useSettings(recipe, request) {
        generation.picker.value = recipe;
        generation.picker.dispatchEvent(new Event("change"));
        overgo.rememberedControls.apply(generation.fields, request);
        const body = generation.capability && overgo.bodyControl(generation.capability.controls);
        if (body && typeof request[body.name] === "string") { composer.input.value = request[body.name]; composer.input.dispatchEvent(new Event("input", { bubbles: true })); }
        composer.input.focus();
      }
      const toolSurface = agents.length ? overgo.toolStep(agentHost, {
        agent: () => agentPicker.value, session: () => agentSession, thread: () => thread, controls: [agentPicker], subscribe: overgo.subscribe,
        onError: (err) => thread.errorRow(overgo.friendlyError(err)),
      }) : null;
      agentPicker.addEventListener("change", restorePickedAgent);
      if (toolSurface) { toolSurface.setAgent(agents[0], tools); agentPicker.addEventListener("change", () => toolSurface.setAgent(agents.find((item) => item.name === agentPicker.value), tools)); }

      // The empty conversation offers direct starting actions.
      const welcomeTitle = el("h3", { text: "What would you like to work on?" });
      const welcomeInput = overgo.action("primary", { text: "Ask a question", onclick: () => composer.input.focus() });
      const welcome = el("div", { class: "card front-empty" }, welcomeTitle,
        el("div", { class: "starters" }, welcomeInput, overgo.action("secondary", { text: "Attach a file", onclick: () => composer.openPicker() }),
          // With nothing catalogued the same control reads as the way in; the picker names the two paths.
          overgo.action("secondary", { text: 'Choose a model', onclick: () => {
            if (composer.mode() && !['chat', 'agent'].includes(composer.mode())) document.querySelector('.task-model-selector select')?.focus();
            else document.getElementById('model-pill').click();
          } })));
      thread.node.prepend(welcome);

      function renderFacts(inputTokens, usage, timings, firstToken) {
        const cards = [];
        // The time from the turn's send, the entry of submit or the Continue click, to its first token's arrival: it takes in the token count or the stored turn, the request, admission, the stream's headers and prefill. The token's drawing is not in it.
        if (firstToken != null) cards.push(overgo.stat("First token", Math.round(firstToken), "ms"));
        if (inputTokens == null && usage && usage.prompt_tokens) inputTokens = usage.prompt_tokens; // a hosted turn: the provider's count, the count route having refused
        if (inputTokens != null) { cards.push(overgo.stat("Input", fmt.grouped(inputTokens), "tokens")); if (contextLength != null) cards.push(overgo.stat("Available", fmt.grouped(Number(contextLength) - Number(inputTokens)), "tokens"), overgo.stat("Context ratio", inputTokens + " / " + contextLength)); }
        if (usage && usage.completion_tokens != null) cards.push(overgo.stat("Completion", fmt.grouped(usage.completion_tokens), "tokens"));
        if (timings) {
          cards.push(overgo.stat("Cached", fmt.grouped(timings.cache_n), "tokens"));
          if (timings.prompt_n && timings.prompt_ms > 0) cards.push(overgo.stat("Prefill", Number(timings.prompt_per_second).toFixed(2), "tok/s"));
          if (timings.predicted_n && timings.predicted_ms > 0) cards.push(overgo.stat("Decode", Number(timings.predicted_per_second).toFixed(2), "tok/s"));
          if (timings.tokens_per_forward) cards.push(overgo.stat("Per forward", Number(timings.tokens_per_forward).toFixed(2), "tokens"));
          if (Number(timings.prompt_ms) + Number(timings.predicted_ms) > 0) cards.push(overgo.stat("Elapsed", (Number(timings.prompt_ms) + Number(timings.predicted_ms)).toFixed(2), "ms"));
        }
        facts.replaceChildren(...cards);
      }

      // The composer's protocol parts become Responses input parts.
      function responsesInput(text, parts) {
        const content = [];
        for (const part of parts) {
          if (part.type === "image_url") content.push({ type: "input_image", image_url: part.image_url.url });
          else if (part.type === "input_audio") content.push({ type: "input_audio", input_audio: part.input_audio });
          else if (part.type === "input_video") content.push({ type: "input_video", input_video: part.input_video });
          else if (part.type === "input_file") content.push(part);
        }
        content.push({ type: "input_text", text });
        return [{ role: "user", content: parts.length ? content : text }];
      }

      // turnSampling: the settings' temperature, top-p and output limit on a request, each only when its field holds a value,
      // for a turn sent and for a turn continued alike: a continuation asked under other sampling than its turn's is refused.
      function turnSampling(request) {
        if (temperature.value !== "") request.temperature = Number(temperature.value);
        if (topP.value !== "") request.top_p = Number(topP.value);
        if (maxTokens.value !== "") request.max_output_tokens = Number(maxTokens.value);
        vector?.bind(request);
        return request;
      }

      // turnSettings: the settings' instructions, sampling and output limit on a Responses request.
      function turnSettings(request) {
        if (system.value.trim()) request.instructions = system.value.trim();
        turnSampling(request);
        if (reasoning && reasoning.value) request.reasoning = { effort: reasoning.value === "off" ? "none" : reasoning.value };
        // The toggle's state is sent either way, so a turn with it off decodes a token a step even at temperature 0.
        if (speculative) request.speculative = speculative.checked;
        if (speculative && speculative.checked) request.temperature = 0;
        return request;
      }

      function streamTurn(path, body, method, voiceTurn) { return overgo.api.stream(path, body, { signal: controller.signal, method, voiceTurn }); }

      // A recovery handle belongs to this mounted conversation and model.
      // Terminal events alone clear it; connection loss keeps Resume available.
      async function consumeTurn(response, assistant, inputTokens) {
        const turn = activeTurn;
        let latest = turn.response || "";
        async function* noting(events) {
          for await (const event of events) {
            if (overgo.signal.aborted) {
              if (event.type === "created" && turn.stopRequested) {
                turn.response = event.id;
                await cancelTurn(turn);
                if (controller) controller.abort();
              }
              return;
            }
            if (event.id && (event.type === "created" || event.status)) {
              if (turn.response && turn.response !== event.id) throw new Error("Recovery returned a different response.");
              latest = turn.response = event.id;
            }
            if (event.type === "created") {
              if (turn.branch && !turn.previous) { saveDraft(); conversationRoot = event.id; saveDraft(); }
              else if (!conversationRoot) moveDraft(event.id);
              const root = conversationRoot;
              overgo.rememberConversation({ root, latest: event.id, model: servedModel, recipe: capabilities.recipe });
              for (const user of turn.users || []) { user.response = event.id; thread.renderMessage(user, false); }
              try { sessionStorage.setItem(INFLIGHT_STORAGE, JSON.stringify({ root, response: event.id, model: turn.model })); } catch (_) { /* storage unavailable */ }
              if (turn.stopRequested) cancelTurn(turn);
            }
            if (event.type === "token" && turn.avatar) await turn.avatar.token(event.text);
            yield event;
          }
        }
        const terminal = await thread.consume(noting(overgo.streams.responses(response)), assistant, turn.submitted);
        if (overgo.signal.aborted) return;
        if (!terminal.status) throw new Error("The response has no confirmed result. Resume to check it.");
        turn.avatar?.finish(terminal.status);
        lastResponseID = terminal.status === "failed" ? turn.previous : latest;
        if (terminal.status === "failed" && !turn.previous && !turn.branch) { moveDraft(""); overgo.rememberConversation(null); }
        if (latest && assistant) { assistant.response = latest; thread.renderMessage(assistant, false); }
        if (turn.voice && !turn.avatar) {
          const reader = assistant?.node.querySelector(".read-aloud");
          if (terminal.status === "completed" && reader && !turn.voice.signal.aborted) {
            assistant.voiceTurn = turn.voice;
            reader.click();
          } else turn.voice.abort();
        }
        forgetTurn(turn);
        activeTurn = null;
        if (recoveryRow) { recoveryRow.remove(); recoveryRow = null; }
        if (terminal.status === "failed") {
          if (turn.branch) restoreBranch(turn.branch, 'The branch failed.'); else restorePrompt(turn.prompt);
        }
        renderFacts(inputTokens, terminal.usage, terminal.timings, terminal.firstToken);
        overgo.refreshConversations();
      }

      function turnFailure(err, turn) {
        turn?.avatar?.finish("failed");
        turn?.voice?.abort();
        if (overgo.signal.aborted) return;
        if (turn && turn.response && err.status !== 404) {
          showRecovery(err, turn);
          return;
        }
        const unknown = turn && !turn.response && !err.status;
        if (unknown) { uncertainKind = 'response'; uncertainPrevious = turn.branch ? turn.branch.previousSelection : turn.previous; uncertainText = turn.branch ? turn.branch.text : turn.prompt.text; }
        if (turn) {
          forgetTurn(turn);
          activeTurn = null;
          lastResponseID = turn.previous;
          if (!turn.branch) {
            if (!lastResponseID) { moveDraft(""); overgo.rememberConversation(null); }
            restorePrompt(turn.prompt);
          }
        }
        if (turn && turn.branch) restoreBranch(turn.branch, unknown ? 'The branch outcome is unknown.' : overgo.friendlyError(err));
        else if (!unknown) thread.errorRow(overgo.friendlyError(err));
        if (unknown) { saveDraft(); showUncertainty(); }
        overgo.refreshConversations();
      }

      async function resumeTurn(turn) {
        if (overgo.signal.aborted || controller || activeTurn !== turn) return;
        controller = new AbortController();
        updateBusy();
        try {
          const response = await streamTurn("/interactions/follow?response=" + encodeURIComponent(turn.response) + "&model=" + encodeURIComponent(turn.model), null, "GET");
          // Follow replays from the beginning. Replace this assistant's partial
          // text only after connection succeeds, so deltas are never doubled.
          turn.assistant.content = "";
          thread.renderMessage(turn.assistant, true);
          await consumeTurn(response, turn.assistant, null);
        } catch (err) { turnFailure(err, turn); }
        finally { controller = null; if (!overgo.signal.aborted) updateBusy(); }
      }

      // offerContinue: a stopped turn's note offers to resume it where it stopped.
      function offerContinue(note, stoppedID, assistant) {
        if (!stoppedID || !assistant || capabilities.remote) return;
        note.append(" ", overgo.action("quiet", { text: "Continue", "data-continue": stoppedID, onclick: () => continueTurn(stoppedID, assistant, note) }));
      }

      // continueTurn resumes a stopped turn from its stored token context: the stored partial first, with
      // any text the stop held back, then the continuation streamed into the same assistant message. A
      // refusal (another model, another temperature or top-p) stays beside the note with its reason.
      async function continueTurn(stoppedID, assistant, note) {
        if (actionsBlocked()) return;
        const sent = performance.now();
        controller = new AbortController();
        updateBusy();
        const users = thread.messages.filter(message => message.role === "user" && message.response === stoppedID);
        try {
          const request = turnSampling({ model: modelID, previous_response_id: stoppedID, continue: true, stream: true, store: true });
          const stored = await overgo.api.get("/interactions/messages?response=" + encodeURIComponent(stoppedID), { signal: controller.signal });
          const partial = (stored.messages || []).findLast(message => message.role === "assistant");
          const response = await streamTurn("/v1/responses", request, "POST");
          note.remove();
          if (partial) { assistant.content = partial.content; thread.renderMessage(assistant, true); }
          activeTurn = { response: "", model: modelID, previous: stoppedID, assistant, users, prompt: null, submitted: sent };
          await consumeTurn(response, assistant, null);
        } catch (err) {
          if (overgo.signal.aborted) return;
          if (activeTurn) turnFailure(err, activeTurn);
          else note.after(el("div", { class: "note", role: "alert", text: overgo.friendlyError(err) }));
        } finally { controller = null; if (!overgo.signal.aborted) updateBusy(); }
      }

      function validateSettings() {
        const invalid = [temperature, maxTokens, topP].find(field => !field.checkValidity()) || vector?.invalid();
        if (!invalid) return true;
        if (!document.getElementById('settings-dialog').open) document.getElementById('settings-toggle').click();
        if (vector?.host.contains(invalid)) vector.host.open = true;
        invalid.focus(); invalid.reportValidity(); return false;
      }
      async function submit(text, attachments, mode, branch) {
        if (actionsBlocked() || ((!mode || mode === 'chat' || mode === 'agent') && !validateSettings())) return;
        const sent = performance.now();
        if (mode && !['chat', 'agent', 'embeddings', 'rerank'].includes(mode)) {
          if (!generation.capability) { thread.errorRow('Choose a model for this mode before sending.'); return; }
          const invalid = [...generation.fields.values()].find(field => !field.input.checkValidity());
          if (invalid) { if (settings.contains(invalid.input)) openSpeechOptions(invalid.input); invalid.input.scrollIntoView({ block: 'nearest' }); invalid.input.focus(); invalid.input.reportValidity(); return; }
          const body = overgo.bodyControl(generation.capability.controls);
          if (body && body.required && !text.trim()) { composer.input.setCustomValidity('Enter ' + (body.label || body.name) + '.'); composer.input.reportValidity(); return; }
        }
        welcome.remove();
        // A new turn moves on from a stopped one; its offer to continue goes.
        avatar?.interrupt();
        endSpeech();
        const byVoice = (!mode || mode === "chat") && composer.takeVoiceTurn();
        panel.querySelectorAll("[data-continue]").forEach(button => button.remove());
        const parts = branch ? [] : composer.attachmentParts();
        if (branch) {
          // The reader may have sent another message while this editor was
          // open. Capture the return point at submission, not at edit start.
          branch = { ...branch, source: { ...overgo.conversation() }, root: conversationRoot, previousSelection: lastResponseID,
            original: thread.messages.map(item => ({ role: item.role, content: item.content, response: item.response, media: item.media, tool_calls: item.tool_calls })) };
          renderConversation(branch.prefix); lastResponseID = branch.previous;
          branchNotice.replaceChildren('New branch. ', overgo.action("quiet", { text: 'Return to original', onclick: () => overgo.openConversation(branch.source) }));
          branchNotice.hidden = false;
        } else { composer.clearInput(); composer.clearAttachments(); }
        const users = (branch ? branch.users : [{ content: overgo.userLine(text, attachments) }]).map(item => {
          const shown = thread.add('user', item.content); shown.media = item.media; return shown;
        });
        controller = new AbortController();
        updateBusy();
        if (branch) composer.element.querySelector('.stop-button').focus();
        let assistant = null;
        try {
          // A mode beyond chat is one generation over the shared dispatch; its
          // media lands in this thread as artifacts with their provenance.
          if (mode === "agent") {
            // The turn belongs to the agent it was sent to, whichever is picked when the reply lands.
            const turnAgent = agentPicker.value;
            await reads.get(turnAgent);
            const history = (histories.get(turnAgent) || []).concat([{ role: "user", content: parts.length ? [...parts, { type: "text", text }] : text }]);
            const result = await overgo.api.post("/agents/chat", { agent: turnAgent, session: agentSession, messages: history }, { signal: controller.signal });
            assistant = thread.add("assistant", "");
            await thread.consume(overgo.streams.reply(result), assistant);
            if (assistant.content) history.push({ role: "assistant", content: assistant.content });
            histories.set(turnAgent, history);
            return;
          }
          if (mode && mode !== "chat") {
            // An accepted rewrite sent unchanged cites its enhancement record as the run's source.
            const sources = enhancement.record && text === enhancement.enhanced ? [enhancement.record] : [];
            if (mode === 'speech') for (const item of attachments) if (item.textApplied && item.sourceArtifact && !sources.includes(item.sourceArtifact)) sources.push(item.sourceArtifact);
            enhancement.record = enhancement.enhanced = "";
            retainGenerationValues();
            const work = generation.capability ? trackOperation() : null;
            const selection = generation.capability ? { capability: generation.capability, fields: generation.fields, sources, lifecycle: work.lifecycle } : null;
            const terminal = await thread.consume(overgo.generate(mode, text, parts, controller.signal, selection));
            if (!overgo.signal.aborted && terminal.status !== 'completed') {
              restorePrompt({ text, attachments });
              if (terminal.status === 'unknown') { uncertainKind = 'operation'; uncertainPrevious = lastResponseID; uncertainText = text; saveDraft(); showUncertainty(); }
            }
            if (work && !work.id) work.row.remove();
            return;
          }
          assistant = thread.add("assistant", "");
          const request = { model: modelID, input: branch ? branch.input : responsesInput(text, parts), stream: true, store: true };
          if (lastResponseID) request.previous_response_id = lastResponseID;
          turnSettings(request);
          const count = await overgo.quiet(overgo.api.post("/v1/responses/input_tokens", request, { signal: controller.signal }),
            "a hosted model's provider tokenizes, the count route refuses, and the meter stays empty by design");
          controller.signal.throwIfAborted();
          const voice = byVoice ? await beginSpeech() : null;
          controller.signal.throwIfAborted();
          activeTurn = { response: "", model: modelID, previous: lastResponseID, assistant, users, branch, prompt: { text, attachments }, submitted: sent, voice };
          activeTurn.avatar = avatar?.begin(activeTurn.voice);
          renderFacts(count ? count.input_tokens : null, null, null);
          await consumeTurn(await streamTurn("/v1/responses", request, "POST", activeTurn.voice?.id), assistant, count ? count.input_tokens : null);
        } catch (err) {
          if (overgo.signal.aborted) return;
          if (!mode || mode === "chat") {
            if (err.name === "AbortError" && !activeTurn) thread.errorRow("Stopped before sending.");
            else turnFailure(err, activeTurn);
            if (!activeTurn && !branch) restorePrompt({ text, attachments });
            if (branch && !activeTurn && err.name === 'AbortError') restoreBranch(branch, 'Stopped before sending.');
          } else { thread.errorRow(err.name === "AbortError" ? "Request disconnected; check Activity for its result." : overgo.friendlyError(err)); restorePrompt({ text, attachments }); }
        } finally {
          activeOperation = null;
          controller = null;
          if (!overgo.signal.aborted) {
            updateBusy();
            // Stop can interrupt the original socket to release a stalled
            // server write. Reattach once to read its terminal state.
            if (activeTurn && activeTurn.response && activeTurn.stopRequested && activeTurn.cancelSent && !activeTurn.stopFollowed) {
              activeTurn.stopFollowed = true;
              await resumeTurn(activeTurn);
            }
          }
        }
      }

      // Server state can recover a running conversation even when another
      // conversation has replaced the tab's optional storage handle.
      const initialMode = (capabilities.modes || []).some(mode => mode.enabled && mode.id === draft.mode) ? draft.mode : composer.mode();
      if (initialMode) await composer.setMode(initialMode);
      if (overgo.signal.aborted) return;
      let saved = null;
      try { saved = JSON.parse(sessionStorage.getItem(INFLIGHT_STORAGE) || "null"); } catch (_) { /* storage unavailable */ }
      let inflight = selected && saved && selected.root === saved.root && (!saved.model || saved.model === modelID) ? saved.response : "";
      let chain = null;
      if (selected) {
        composer.setBusy(true);
        try {
          chain = await overgo.api.get("/interactions/messages?response=" + encodeURIComponent(selected.latest));
          if (overgo.signal.aborted) return;
          otherModel = mismatchedModel({ ...selected, ...chain });
          if (chain.status === "in_progress") inflight = chain.response;
          welcome.remove();
          for (const message of chain.messages || []) {
            if (message.role !== "user" && message.role !== "assistant") continue;
            if (inflight && message.role === "assistant" && message.response === inflight) continue;
            thread.add(message.role, message.content, {
              response: message.response, media: message.media, tool_calls: message.tool_calls,
              incompleteReason: message.incomplete_details?.reason,
            });
          }
          lastResponseID = chain.status === "failed" ? (chain.previous || "") : chain.response;
          if (uncertainPrevious !== null && uncertainKind !== 'operation' && chain.response !== uncertainPrevious) { uncertainPrevious = null; uncertainText = ''; saveDraft(); showUncertainty(); }
          if (chain.status === "failed" && !lastResponseID) { moveDraft(""); overgo.rememberConversation(null); }
          // A stopped turn, or one cut at its output limit, reopens with Continue.
          const last = thread.messages.findLast(message => message.role === 'assistant' && message.response === chain.response);
          const limited = chain.status === 'incomplete' && last && last.incompleteReason === 'max_output_tokens';
          if (!inflight && (chain.status === 'cancelled' || limited)) {
            const note = el('div', { class: 'note', role: 'status', text: limited ? 'Output limit reached.' : 'Stopped' });
            thread.node.appendChild(note);
            offerContinue(note, chain.response, last);
          } else if (!inflight && chain.failure) thread.errorRow(chain.failure);
        } catch (err) {
          if (overgo.signal.aborted) return;
          if (err.status === 404) forgetTurn({ response: selected.latest, model: modelID });
          welcome.remove(); composer.setBusy(false); composer.setReadOnly(true);
          thread.errorRow(overgo.friendlyError(err));
          thread.node.appendChild(el('div', { class: 'row' },
            overgo.action("secondary", { text: 'Retry loading', onclick: () => overgo.openConversation(selected) }),
            overgo.action("secondary", { text: 'New conversation', onclick: () => overgo.openConversation(null) })));
          return;
        }
      }
      if (inflight && !overgo.signal.aborted && !otherModel) {
        welcome.remove();
        const prompt = chain && (chain.messages || []).findLast(message => message.role === "user" && message.response === inflight);
        activeTurn = { response: inflight, model: modelID, previous: chain && chain.previous || "", assistant: thread.add("assistant", ""),
          prompt: prompt ? { text: prompt.content, attachments: [] } : null };
        resumeTurn(activeTurn);
      }
      if (!overgo.signal.aborted) updateBusy();
      if (otherModel && !overgo.signal.aborted) {
        composer.setReadOnly(true);
        thread.node.appendChild(el("div", { class: "note", role: "status" }, "This conversation belongs to another model. Choose its original model to continue, or start a new conversation. ",
          overgo.action("secondary", { text: "Choose model", onclick: () => document.getElementById("model-pill").click() }),
          overgo.action("secondary", { text: "New conversation", onclick: () => overgo.openConversation(null) })));
      }
      if (!overgo.signal.aborted && focusedSetting && document.querySelector('#settings-dialog[open]') && document.activeElement === document.body) {
        settings.querySelector('[data-draft-setting="' + focusedSetting + '"]').focus();
      }
    },
  });
})();
