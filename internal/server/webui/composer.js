/* composer.js: one composer and one stream renderer for every surface that
   asks the served model for something; the renderer consumes the server's
   event vocabulary (stream_events.go) through the adapters below. */
(function () {
  "use strict";
  const overgo = window.overgo;
  const { el, clear, fmt } = overgo;

  // ---- adapters: served protocols to the event vocabulary ----

  // reply: a complete (non-streamed) chat response, rendered as one token.
  async function* reply(result) {
    const answer = result && result.choices && result.choices[0] && result.choices[0].message;
    if (!answer || typeof answer.content !== "string") {
      yield { type: "error", message: "response omitted visible content" };
      return;
    }
    yield { type: "token", text: answer.content };
    if (result.usage) yield { type: "usage", usage: result.usage, timings: result.timings || null };
    yield { type: "done" };
  }

  // artifactOf: the artifact identity an artifact content URL names, for provenance.
  function artifactOf(url) { return new URL(url, location.origin).searchParams.get("id") || ""; }

  // media: a generation result whose data[] carries artifact URLs; record names the run and
  // capability behind them so a card can replay the stored request. Each output is shown as its stored
  // type: a GIF as a picture, which a video element does not play, and an MP4 as a video. A document
  // beside the media, such as the prompt a picture was drawn from, makes no card.
  async function* media(kind, result, caption, record) {
    for (const item of (result && result.data) || []) {
      const artifact = artifactOf(item.url);
      const mime = await overgo.api.get("/artifacts?id=" + encodeURIComponent(artifact)).then((listed) => listed.artifacts?.[0]?.descriptor?.media_type || "", () => "");
      const shown = mime ? mediaKind(mime) : kind;
      if (shown === "document") continue;
      yield { type: "media", kind: shown, mime, url: item.url, caption, artifact, ...record };
    }
    yield { type: "done" };
  }

  // run: one request of a declared capability through the generic run route, answered as the
  // operation's outputs (artifact URLs) once it completes, or thrown as its failure. It goes under a
  // request number, as a Run button's does: the same request sent again after an answer was lost is
  // answered with the run the server already started, where it was a second run.
  async function run(capability, input, signal, sources, lifecycle) {
    if (capability.task === 'speech') return runSpeech(capability, input, signal, sources, lifecycle);
    let accepted;
    try { accepted = await overgo.api.submit("/generation/run", { task: capability.task, recipe: capability.recipe, input, sources: sources || [] }, { signal }); }
    catch (err) { err.operationUnconfirmed = !err.status && err.name !== 'AbortError'; throw err; }
    if (!accepted || typeof accepted.operation !== 'string' || !accepted.operation) { const err = new Error('The operation was submitted without a receipt. Check Activity before trying again.'); err.operationUnconfirmed = true; throw err; }
    if (lifecycle && lifecycle.accepted) await lifecycle.accepted(accepted.operation);
    const completed = await overgo.waitOperation(accepted.operation, lifecycle && lifecycle.observe, signal);
    if (completed.state !== "completed") { const err = new Error(completed.failure || completed.state); err.operationState = completed.state; throw err; }
    return { run: completed.run, data: (completed.outputs || []).map((id) => ({ url: overgo.contentURL(id) })) };
  }

  function decodeBase64(encoded) {
    if (typeof encoded !== 'string') throw new Error('Expected base64 media data.');
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(encoded);
    return Uint8Array.from(atob(encoded), ch => ch.charCodeAt(0));
  }

  // speechPlayer keeps only the playing chunk and its successor scheduled.
  // Completion drains both buffers; cancellation stops them before closing the context.
  function speechPlayer(signal) {
    const context = new AudioContext(), ready = context.resume(), pending = new Set();
    let end = 0, played = false, stopped = false;
    // Sources end on the rendering clock, which can run several pictures
    // ahead of the speakers. Release them independently of presentation.
    const pictures = [];
    let frame, wake, video = false;
    function outputTime() {
      return context.getOutputTimestamp?.().contextTime ?? context.currentTime - (context.outputLatency || 0);
    }
    // Animation frames pause in hidden tabs. Schedule the next clock read
    // for the remaining audio interval so startup and drain still progress.
    function waitForOutput(at) {
      return new Promise(resolve => {
        let timer;
        wake = () => { clearTimeout(timer); resolve(); };
        function read() {
          const remaining = at - outputTime();
          if (remaining > 0) timer = setTimeout(read, remaining * 1000);
          else { wake = null; resolve(); }
        }
        read();
      });
    }
    // Schedule against the same output clock as drain. A busy page can
    // skip a refresh even though the next two audio buffers are on time.
    // Recheck on wake since the device reports output in discrete blocks.
    function schedulePicture() {
      if (pictures.length && frame == null) {
        frame = setTimeout(present, Math.max(0, pictures[0].start - outputTime()) * 1000);
      }
    }
    function present() {
      frame = null;
      const output = outputTime();
      // After a stall show only the picture now due.
      let due;
      while (pictures.length && pictures[0].start <= output) due = pictures.shift();
      due?.picture();
      schedulePicture();
    }
    const stop = () => {
      stopped = true;
      clearTimeout(frame);
      pictures.length = 0;
      wake?.();
      for (const item of pending) { item.source.stop(); item.finish(); }
    };
    signal.addEventListener('abort', stop, { once: true });
    function check() { signal.throwIfAborted(); if (stopped) throw new DOMException('Speech playback stopped', 'AbortError'); }
    // Two buffers permit one to play while its immediate successor is prepared.
    const scheduledChunks = 2;
    return {
      get played() { return played; },
      async append(chunk, picture) {
        await ready; check();
        const bytes = chunk.pcm_f32le, width = Float32Array.BYTES_PER_ELEMENT;
        if (![1, 2].includes(chunk.channels) || !Number.isInteger(chunk.sample_rate) || chunk.sample_rate <= 0 || !bytes.length) throw new Error('Speech stream returned invalid provisional audio.');
        while (pending.size >= scheduledChunks) { await pending.values().next().value.ended; check(); }
        const length = bytes.length / (width * chunk.channels);
        if (!Number.isInteger(length) || picture && length !== chunk.sample_end - chunk.sample_start) throw new Error('Speech stream returned a partial sample interval.');
        const buffer = context.createBuffer(chunk.channels, length, chunk.sample_rate), view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        for (let channel = 0; channel < chunk.channels; channel++) {
          const samples = buffer.getChannelData(channel);
          for (let i = 0; i < length; i++) {
            const value = view.getFloat32((i * chunk.channels + channel) * width, true);
            if (!Number.isFinite(value)) throw new Error('Speech stream returned a non-finite sample.');
            samples[i] = value;
          }
        }
        if (picture && !video) {
          // A starting device can report a near-zero timestamp repeatedly
          // while its latency grows. Let one interval reach output first.
          await waitForOutput(buffer.duration); check();
          video = true;
        }
        this.schedule(buffer, picture);
      },
      async fallback(blob) {
        check();
        const buffer = await context.decodeAudioData(await blob.arrayBuffer());
        await ready; check();
        this.schedule(buffer);
      },
      schedule(buffer, picture) {
        const source = context.createBufferSource(); source.buffer = buffer; source.connect(context.destination);
        let finish, finished = false;
        const ended = new Promise(resolve => { finish = () => { if (finished) return; finished = true; source.disconnect(); pending.delete(item); resolve(); }; });
        const item = { source, ended, finish }; pending.add(item); source.onended = finish;
        const start = Math.max(context.currentTime, end); end = start + buffer.duration;
        source.start(start); played = true;
        if (picture) {
          if (document.hidden) pictures.length = 0;
          pictures.push({ start, picture });
          schedulePicture();
        }
      },
      async drain() {
        await Promise.all([...pending].map(item => item.ended)); check();
        if (video) {
          await waitForOutput(end); check();
          // A short final interval can fit between two screen refreshes.
          if (frame != null) { clearTimeout(frame); present(); }
          check();
        }
      },
      async close() { signal.removeEventListener('abort', stop); stop(); await context.close(); },
    };
  }

  async function runSpeech(capability, input, parent, sources, lifecycle) {
    const halt = new AbortController(), signal = parent ? AbortSignal.any([parent, halt.signal]) : halt.signal;
    const player = lifecycle?.deferPlayback ? null : speechPlayer(signal);
    if (lifecycle?.streaming) lifecycle.streaming(() => halt.abort());
    let accepted = false, completed, sequence = 0;
    try {
      const response = await overgo.api.submit('/generation/run', { task: capability.task, recipe: capability.recipe, input, sources: sources || [] }, { signal, events: true, voiceTurn: lifecycle?.voiceTurn });
      const id = response.headers.get('X-Overgo-Operation');
      if (!id) throw new Error('The speech operation was submitted without a receipt. Check Activity before trying again.');
      accepted = true;
      if (lifecycle?.accepted) await lifecycle.accepted(id);
      for await (const { event, data } of overgo.sseEvents(response)) {
        signal.throwIfAborted();
        if (event === 'created' && data?.operation !== id) throw new Error('Speech operation identity changed.');
        if (event === 'audio') {
          if (data.sequence !== sequence++) throw new Error('Speech chunks arrived out of order.');
          await player?.append({ ...data, pcm_f32le: decodeBase64(data.pcm_f32le) });
          if (lifecycle?.audio) lifecycle.audio();
        } else if (['completed', 'failed', 'cancelled'].includes(event)) {
          if (data?.id !== id || data.state !== event) throw new Error('Speech completion identity changed.');
          completed = data;
          if (lifecycle?.observe) lifecycle.observe(data);
          break;
        }
      }
      signal.throwIfAborted();
      if (!completed) throw new Error('The connection ended before speech completion was confirmed. Check Activity for its result.');
      if (completed.state !== 'completed') { const err = new Error(completed.failure || completed.state); err.operationState = completed.state; throw err; }
      await player?.drain();
      return { run: completed.run, played: player?.played, data: (completed.outputs || []).map(id => ({ url: overgo.contentURL(id) })) };
    } catch (err) {
      if (!err.status && err.name !== 'AbortError' && !err.operationState) err.operationUnconfirmed = true;
      if (!accepted && err.status) err.operationUnconfirmed = false;
      throw err;
    } finally { halt.abort(); await player?.close(); if (lifecycle?.streaming) lifecycle.streaming(null); }
  }

  // replay: the stored request of a record resubmitted (unchanged, or varied by the page) as a new
  // run; each output names its parent, and one identical to the parent says the store memoized it.
  async function* replay(capability, input, signal, parent, label, lifecycle) {
    let completed;
    try { completed = await run(capability, input, signal, null, lifecycle); }
    catch (err) { if (err.operationState === 'cancelled') { yield { type: 'cancelled' }; return; } throw err; }
    for await (const event of media(outputKind(capability), completed, label + " of " + fmt.shortID(parent), { run: completed.run, recipe: capability.recipe, autoplay: completed.played === false })) {
      if (event.type === "media" && event.artifact === parent) event.caption += " — the same output: the store memoized the unchanged request";
      yield event;
    }
  }

  // generation: one run of a declared capability through the generic run route:
  // the operation's outputs land as media events, each an artifact with provenance,
  // or as the assistant's text when the task answers in text; the output's kind
  // follows the capability's declared output, not its task name or a model list.
  const outputSurfaces = { image: "image", video: "video", audio: "audio", text: "text", transcription: "text" };
  const declaredOutput = (capability) => ((capability && capability.outputs) || [])[0]?.data || "";
  const outputKind = (capability) => outputSurfaces[declaredOutput(capability)] || null;
  // offered: the capability as the page lists it; one whose output the page cannot show is listed
  // with that refusal instead of being run and shown as something it is not.
  const offered = (capability) => capability.refusal || outputKind(capability) ? capability :
    { ...capability, refusal: "The workbench cannot show " + (declaredOutput(capability) || "undeclared") + " output yet" };
  // unverified: a listed capability's state beside its name when nothing has verified it; it runs all the same.
  const unverified = (capability) => capability.verification && capability.verification !== "verified" ? " · " + capability.verification : "";
  // bodyControl: the declared text control the message body feeds (a prompt, a text, a question).
  const bodyControl = (controls) => (controls || []).find((control) => control.type === "text" && ["prompt", "text", "question"].includes(control.name));
  async function* generation(selection, text, signal) {
    const { capability, fields } = selection;
    const { input, missing, refusal } = overgo.controlValues(fields);
    const textControl = bodyControl(capability.controls);
    if (textControl) { input[textControl.name] = text; missing.delete(textControl.name); }
    if (missing.size) { yield { type: "error", message: [...missing].join(", ") + " required" }; return; }
    if (refusal) { yield { type: "error", message: refusal }; return; }
    let completed;
    try { completed = await run(capability, input, signal, selection.sources, selection.lifecycle); } catch (err) {
      if (err.name === "AbortError") { if (capability.task === 'speech') { yield { type: 'cancelled' }; return; } throw err; }
      if (err.operationState === 'cancelled') yield { type: 'cancelled' };
      else yield { type: "error", message: err.message, status: err.operationUnconfirmed ? 'unknown' : 'failed' };
      return;
    }
    if (outputKind(capability) !== "text") { yield* media(outputKind(capability), completed, text, { run: completed.run, recipe: capability.recipe, autoplay: completed.played === false }); return; }
    // Text outputs only: a run's document outputs (a transcription record) stay stored beside them.
    for (const output of completed.data) { const blob = await overgo.api.blob(output.url); if (blob.type.startsWith("text/")) yield { type: "token", text: await blob.text() }; }
    yield { type: "done" };
  }

  // responses: the Responses API SSE events (follow replays them too): deltas, function-call items, usage, failures.
  async function* responses(response) {
    let id = "";
    for await (const { event, data: parsed } of overgo.sseEvents(response)) {
      if (!parsed) continue;
      if (parsed.response && parsed.response.id) id = parsed.response.id;
      else if (parsed.response_id) id = parsed.response_id;
      if (event === "response.created") yield { type: "created", id };
      else if (event === "response.output_text.delta") yield { type: "token", text: parsed.delta || "" };
      else if (event === "response.output_item.added" && parsed.item && parsed.item.type === "function_call") yield { type: "tool_start", id: parsed.item.id, name: parsed.item.name, arguments: parsed.item.arguments };
      else if (event === "response.output_item.done" && parsed.item && parsed.item.type === "function_call") yield { type: "tool_end", id: parsed.item.id, name: parsed.item.name, arguments: parsed.item.arguments };
      else if (event === "response.failed") {
        yield { type: "error", id, status: "failed", message: String(parsed.delta || (parsed.error && parsed.error.message) || "The turn failed.") };
        return;
      } else if (event === "response.cancelled") {
        yield { type: "cancelled", id, status: "cancelled" };
        return;
      }
      else if (event === "response.completed" || event === "response.incomplete") {
        const usage = parsed.response && parsed.response.usage;
        yield { type: "usage", usage: usage ? { prompt_tokens: usage.input_tokens, completion_tokens: usage.output_tokens } : null, timings: (parsed.response && parsed.response.timings) || null };
        yield { type: "done", id, status: event === "response.incomplete" ? "incomplete" : "completed", reason: parsed.response?.incomplete_details?.reason };
        return;
      }
    }
    throw new Error("The connection ended before the response was confirmed. Resume to recover its result.");
  }

  // ---- thread: the stream renderer (messages, tool cards, media cards, a thinking row, error rows);
  // options.reuse(file): media output -> next turn's input; options.marker: tag on every assistant turn ("remote"). ----
  // options.stopped(note): a stopped turn's note, where the page offers to continue it.
  // options.voiceTurnHeard(): a voice turn's reply was read aloud to its end, where the page opens the microphone again.
  // toolOutputTail is the characters of a running tool's output the page keeps.
  const toolOutputTail = 1 << 20;

  // toolCard: a tool call's card in a thread's log, open while its output arrives. place is what it reads of the
  // thread it stands in (thread's place).
  function toolCard(call, place) {
    const { log, scroll, scrollSoon } = place;
    const status = el("span", { class: "tag", text: "running" });
    const arrow = el("span", { class: "chevron", "aria-hidden": "true" });
    const input = el("pre", { class: "mono", text: JSON.stringify(call.arguments == null ? {} : call.arguments, null, 2) });
    const bodyNode = el("div", { class: "tool-body", hidden: true }, el("div", { class: "note", text: "input" }), input);
    bodyNode.id = "tool-" + crypto.randomUUID();
    const header = overgo.action("plain", { class: "tool-header row", type: "button", "aria-expanded": "false", "aria-controls": bodyNode.id }, arrow, el("span", { class: "mono", text: call.name }), status);
    header.addEventListener("click", () => { bodyNode.hidden = !bodyNode.hidden; header.setAttribute("aria-expanded", String(!bodyNode.hidden)); arrow.classList.toggle("open", !bodyNode.hidden); });
    const card = el("div", { class: "card tool-call" }, header, bodyNode);
    log.appendChild(card);
    scroll();
    const started = Date.now();
    let streamed = null, streamedSize = 0, trimmed = null;
    return {
      // output: a running tool's output as it arrives, shown open until its result replaces it. Each piece is a text node
      // of its own and shares its frame's scroll, and the page keeps a tail: rewriting the whole text with a layout for
      // each piece took 32.9 seconds over 4 MiB, measured, and a tool may write 64 MiB.
      output(text) {
        if (!streamed) {
          streamed = el("pre", { class: "mono tool-output" });
          bodyNode.append(streamed);
          bodyNode.hidden = false; header.setAttribute("aria-expanded", "true"); arrow.classList.add("open");
        }
        const trim = () => { if (!trimmed) { trimmed = el("div", { class: "note", text: "Showing the end of this tool's output." }); streamed.before(trimmed); } };
        // A piece longer than the tail keeps the tail's end of it, from a whole code point.
        if (text.length > toolOutputTail) {
          let from = text.length - toolOutputTail;
          if (text.codePointAt(from - 1) > 0xffff) from++;
          text = text.slice(from);
          trim();
        }
        streamed.append(text);
        streamedSize += text.length;
        while (streamedSize > toolOutputTail && streamed.childNodes.length > 1) {
          streamedSize -= streamed.firstChild.length;
          streamed.firstChild.remove();
          trim();
        }
        scrollSoon();
      },
      // end: a tool run's result, or a model's completed call (final arguments, no result). A card
      // restored from the store reads its outcome alone: its wall is not this page's.
      end(result, finalArguments) {
        if (streamed) { streamed.remove(); streamed = null; }
        if (trimmed) { trimmed.remove(); trimmed = null; }
        const elapsed = call.restored ? "" : " · " + ((Date.now() - started) / 1000).toFixed(1) + "s";
        if (finalArguments !== undefined) input.textContent = typeof finalArguments === "string" ? finalArguments : JSON.stringify(finalArguments, null, 2);
        if (result === undefined) {
          status.textContent = "requested" + elapsed;
          scroll();
          return;
        }
        const failed = !!(result && result.error);
        status.className = failed ? "tag caution" : "tag";
        status.textContent = (failed ? "error" : "done") + elapsed;
        bodyNode.append(el("div", { class: "note", text: failed ? "error" : "result" }),
          el("pre", { class: "mono", text: typeof result === "string" ? result : JSON.stringify(result == null ? null : result, null, 2) }));
        scroll();
      },
    };
  }

  // mediaCard: a media output's card in a thread's log, with what it offers: its bytes as the next turn's input, a
  // replay of its stored request, and its lineage. place is what it reads of the thread it stands in.
  function mediaCard(event, place) {
    const { log, scroll, reuse, replay, errorRow } = place;
    const player = mediaPlayer(event.kind, event.url, event.caption);
    if (event.kind === 'audio' && event.autoplay) player.autoplay = true;
    player.addEventListener("load", scroll, true);
    player.addEventListener("loadedmetadata", scroll, true);
    const facts = [];
    if (event.mime) facts.push(event.mime);
    if (event.bytes) facts.push(fmt.bytes(event.bytes));
    // A media output offers itself back as input: its bytes come from the
    // artifact the store holds and re-enter the composer as its own kind.
    const again = reuse && event.url ? overgo.action("secondary", { text: "use as input", onclick: async () => {
      try {
        const body = await overgo.api.blob(event.url);
        reuse(new File([body], (event.artifact || "output").replace(/[^A-Za-z0-9]+/g, "-").slice(0, 40) + "." + (body.type.split("/").pop() || "bin"), { type: body.type }), event.artifact, event);
      } catch (err) { errorRow(overgo.friendlyError(err)); }
    } }) : null;
    // A card behind a run replays its stored request: unchanged, or with a fresh seed.
    const replays = replay && event.run ? ["regenerate", "vary"].map((label) => overgo.action("secondary", { class: "media-replay", text: label, onclick: () => replay(event, label) })) : [];
    const lineage = place.lineage && event.artifact ? overgo.action("secondary", { text: "lineage", onclick: () => place.lineage(event, card) }) : null;
    const card = el("div", { class: "artifact msg media", "data-run": event.run }, player,
      el("div", { class: "note" }, [event.caption, facts.join(" · ")].filter(Boolean).join(" — "),
        event.artifact ? el("span", {}, " — stored as ", overgo.artifactLink(event.artifact)) : null, again, ...replays, lineage));
    if (event.kind === 'audio') {
      card.classList.add('audio-result');
      player.setAttribute('aria-label', event.caption || 'Generated audio');
      const details = el('details', { class: 'audio-details' }, el('summary', { text: 'Details' }),
        el('div', { class: 'note', text: [event.caption, facts.join(' · ')].filter(Boolean).join(' — ') }),
        event.artifact ? overgo.artifactLink(event.artifact) : null, lineage);
      let actions = null;
      if (again || replays.length) actions = el('details', { class: 'audio-actions' }, el('summary', { text: 'More actions' }), el('div', { class: 'row' }, again, ...replays));
      card.replaceChildren(player, el('div', { class: 'row audio-output-actions' },
        event.url ? el('a', { class: 'link-button audio-download', href: event.url, download: 'audio', text: 'Download audio' }) : null,
        actions), details);
    }
    log.appendChild(card);
    scroll();
    return card;
  }

  // ---- reading a reply aloud (page-voice/read-aloud): a speaker button on a reply plays it through a registered
  // speech model, and a second press stops it. Speech had been a mode of the message box alone: words typed there
  // were spoken, and a reply could not be heard. The button shows where speech is on and a model for it is
  // available, which the thread it stands in reads once (place.speech); a block of code is named and not read out.
  // place.heard is what follows a voice turn's reply heard to its end.
  const spokenText = (content) => content.replace(/```[^]*?```/g, " (a block of code) ").replace(/[*_`#>]+/g, "").trim();
  function speechCapability(place) {
    if (!place.speech) {
      place.speech = overgo.api.get("/generation/capabilities").then(
        (choices) => (Array.isArray(choices) ? choices : []).find((choice) => choice.task === "speech" && !choice.refusal) || null,
        () => { place.speech = null; return null; });
    }
    return place.speech;
  }
  function readAloud(message, place) {
    const reading = () => !!message.reading;
    const button = overgo.action("plain", { class: "icon-button read-aloud", hidden: true, "aria-label": reading() ? "Stop reading" : "Read aloud", "aria-pressed": String(reading()), title: "Read this reply aloud" }, overgo.icon("speaker"));
    button.addEventListener("click", async () => {
      if (message.reading) { message.reading.abort(); return; }
      const turn = message.voiceTurn;
      message.voiceTurn = null;
      const capability = await speechCapability(place);
      if (!capability || message.reading || turn?.signal?.aborted) { turn?.abort?.(); return; }
      const named = (capability.controls || []).find((control) => control.type === "text");
      const halt = message.reading = turn?.signal ? turn : new AbortController();
      if (turn) voice.reading = halt;
      const shown = () => message.node.querySelector(".read-aloud") || button;
      shown().setAttribute("aria-pressed", "true"); shown().setAttribute("aria-label", "Stop reading");
      let heard = false;
      try { await run(capability, { [named ? named.name : "input"]: spokenText(message.content) }, halt.signal, [], { voiceTurn: halt.id }); heard = !halt.signal.aborted; }
      catch (err) { if (err.name !== "AbortError") shown().title = overgo.friendlyError(err); }
      finally {
        if (message.reading === halt) message.reading = null;
        if (voice.reading === halt) voice.reading = null;
        halt.abort();
        shown().setAttribute("aria-pressed", "false"); shown().setAttribute("aria-label", "Read aloud");
      }
      // A voice turn's reply heard to its end opens the microphone for the next turn (page-voice/converse). A reading
      // the person stopped, by its button or by a key in the message box, or one that failed, ends the turns there.
      if (heard && turn && voice.turns && place.heard) place.heard();
    });
    if (speechModeOn()) speechCapability(place).then((capability) => {
      button.hidden = !capability;
      // A voice turn's reply is read aloud as it stands finished, once (page-voice/turns).
      if (capability && voice.turns && voice.owed) { voice.owed = false; message.voiceTurn = true; button.click(); }
    });
    return button;
  }

  function thread(host, options) {
    const reuse = options && options.reuse;
    const replay = options && options.replay; // replay(event, "regenerate" | "vary"): the page resubmits the card's stored request
    const log = el("div", { class: "chat-log", role: "log", "aria-label": "Conversation", "aria-live": "off", tabindex: "0" });
    const announcement = el("div", { class: "sr-only", role: "status", "aria-atomic": "true" });
    const latest = overgo.action("quiet", { class: "jump-latest", text: "Jump to latest", hidden: true, onclick: () => { following = true; scroll(); log.focus({ preventScroll: true }); } });
    host.append(log, latest, announcement);
    const messages = [];
    let thinkingRow = null;

    let following = true;
    let scrollHeight = log.scrollHeight, clientHeight = log.clientHeight;
    log.addEventListener("scroll", () => {
      if (scrollHeight !== log.scrollHeight || clientHeight !== log.clientHeight) { scroll(); return; }
      following = Math.ceil(log.scrollTop + log.clientHeight) >= log.scrollHeight;
      latest.hidden = following;
    });
    function scroll() {
      scrollHeight = log.scrollHeight; clientHeight = log.clientHeight;
      latest.hidden = following || log.scrollHeight <= log.clientHeight;
      if (!following) return;
      log.scrollTop = log.scrollHeight;
    }
    // Observe the message area after layout, including keyboard and composer changes.
    const resizeObserver = new ResizeObserver(scroll);
    resizeObserver.observe(log);
    // scrollSoon follows the bottom once per frame: following reads the log's layout, which a long answer
    // makes dearer with every token (94% of an 8000-token answer's main thread, measured), so the tokens
    // of a frame share one layout.
    let frame = 0;
    function scrollSoon() { if (!frame) frame = requestAnimationFrame(() => { frame = 0; scroll(); }); }
    function dispose() { cancelAnimationFrame(frame); frame = 0; resizeObserver.disconnect(); for (const message of messages) if (message.reading) message.reading.abort(); }

    function renderMessage(message, streaming) {
      const position = log.scrollTop;
      if (!message.node) { message.node = el("div", { class: "msg " + message.role }, el("div", { class: "role" }), el("div", { class: "body" })); log.appendChild(message.node); }
      const body = message.node.querySelector(".body");
      if (message.role === "assistant" && !streaming && message.content) {
        body.replaceChildren(overgo.md(message.content));
        message.streamText = null;
      } else if (streaming) {
        if (!message.streamText) {
          message.streamText = document.createTextNode(message.content);
          body.replaceChildren(message.streamText, el("span", { class: "cursor", text: "|", "aria-hidden": "true" }));
        } else message.streamText.data = message.content;
      } else {
        body.replaceChildren(document.createTextNode(message.content));
        message.streamText = null;
      }
      const head = el("div", { class: "role" }, message.role);
      if (message.role === "assistant" && options && options.marker) head.appendChild(el("span", { class: "tag", text: options.marker }));
      if (message.role === "assistant" && message.incompleteReason === "max_output_tokens") head.appendChild(el("span", { class: "tag", text: "Output limit reached", title: "The partial answer is saved. You can continue the conversation or raise the output limit." }));
      if (!streaming && message.content) {
        head.appendChild(overgo.copyButton(message.content, "copy"));
        if (message.response && overgo.inspectTurn) head.appendChild(overgo.action("quiet", { text: "inspect", onclick: () => overgo.inspectTurn(message.response) }));
        if (message.role === "assistant") head.appendChild(readAloud(message, place));
      }
      if (!streaming && message.response && options && options.actions) head.append(...options.actions(message));
      message.node.querySelector(".role").replaceWith(head);
      if (!following) log.scrollTop = position;
      scroll();
    }

    // stream grows a streaming message by one received delta: its first render built the node, the role
    // header and the cursor, so a delta only appends its text and asks for the frame's scroll.
    function stream(message, text) {
      if (!message.streamText) { renderMessage(message, true); return; }
      message.streamText.appendData(text);
      scrollSoon();
    }

    // add appends a message, fields being what its first render reads besides its text, so a restored one renders once.
    function add(role, content, fields) {
      if (role === "user") following = true;
      const message = { ...fields, role, content: content || "" };
      messages.push(message);
      renderMessage(message, false);
      return message;
    }

    function thinking(on) {
      if (on && !thinkingRow) {
        announcement.textContent = "Waiting for a response.";
        thinkingRow = el("div", { class: "msg thinking", text: "thinking…" });
        log.appendChild(thinkingRow);
        scroll();
      } else if (!on && thinkingRow) { thinkingRow.remove(); thinkingRow = null; }
    }

    // place is what a card reads of the thread it stands in (toolCard, mediaCard).
    const place = { log, scroll, scrollSoon, reuse, replay, lineage: options && options.lineage, errorRow, speech: null, heard: options && options.voiceTurnHeard };

    function errorRow(message) {
      const row = el("div", { class: "msg error", role: "alert" }, el("div", { class: "role", text: "error" }),
        el("div", { class: "body", text: message }));
      log.appendChild(row);
      scroll();
      return row;
    }

    // consume drives one turn from an event source: tokens land in the message (markdown at done),
    // tool and media events become cards, usage is returned as the terminal facts. submitted, when given, is the
    // performance.now() the turn was sent at: the terminal facts then carry firstToken, the milliseconds to the first token.
    async function consume(events, assistant, submitted) {
      const terminal = {};
      const open = new Map();
      thinking(true);
      try {
        for await (const event of events) {
          switch (event.type) {
            case "token":
              thinking(false);
              if (submitted !== undefined && terminal.firstToken === undefined) terminal.firstToken = performance.now() - submitted;
              if (!assistant || !assistant.content) announcement.textContent = "Receiving a response.";
              if (!assistant) assistant = add("assistant", "");
              assistant.content += event.text;
              stream(assistant, event.text);
              break;
            case "tool_start": { thinking(false); const id = event.id || event.name + ":" + open.size; open.set(id, toolCard(event, place)); break; }
            case "tool_end": {
              const id = event.id || event.name + ":" + (open.size - 1);
              const card = open.get(id) || toolCard(event, place);
              card.end(event.error ? { error: event.error } : event.result, event.arguments);
              open.delete(id);
              thinking(true);
              break;
            }
            case "media":
              thinking(false);
              mediaCard(event, place);
              break;
            case "usage":
              terminal.usage = event.usage;
              terminal.timings = event.timings;
              break;
            case "error":
              thinking(false);
              errorRow(event.message);
              terminal.status = event.status || "failed";
              announcement.textContent = "Response failed.";
              break;
            case "cancelled": {
              thinking(false);
              const note = el("div", { class: "note", role: "status", text: "Stopped" });
              log.appendChild(note);
              if (options && options.stopped) options.stopped(note);
              terminal.status = "cancelled";
              announcement.textContent = "Response stopped.";
              break;
            }
            case "done":
              terminal.status = event.status || "completed";
              if (event.status === "incomplete") {
                if (!assistant) assistant = add("assistant", "");
                assistant.incompleteReason = event.reason;
                // A reply cut at its output limit continues as a stopped one does.
                if (event.reason === "max_output_tokens" && options && options.stopped) {
                  const note = el("div", { class: "note", role: "status", text: "Output limit reached." });
                  log.appendChild(note);
                  options.stopped(note);
                }
              }
              announcement.textContent = event.status === "incomplete" ? "Output limit reached. Partial answer saved." : "Response ready.";
              break;
            case "created":
              break;
          }
        }
      } finally { thinking(false); if (assistant) renderMessage(assistant, false); }
      return terminal;
    }

    function reset() { messages.length = 0; clear(log); thinkingRow = null; following = true; latest.hidden = true; announcement.textContent = ""; }

    return { add, consume, speech: () => speechCapability(place), toolCard: (call) => toolCard(call, place), mediaCard: (event) => mediaCard(event, place), errorRow, thinking, reset, dispose, messages, node: log, renderMessage };
  }

  // mediaPlayer: the element that shows a media artifact as what it is (image, video, audio).
  function mediaPlayer(kind, url, caption) {
    if (kind === "image") return el("img", { src: url, alt: caption || "" });
    if (kind === "video") return el("video", { src: url, controls: "", class: "mw-420" });
    return el("audio", { controls: "", src: url });
  }

  function mediaKind(mime) { return mime.startsWith("image/") ? "image" : mime.startsWith("audio/") ? "audio" : mime.startsWith("video/") ? "video" : "document"; }

  // attachmentURL, attachmentPreview: where an attached file's bytes are read from, and its small preview in the row.
  const attachmentURL = item => item.dataURL || (item.kind === 'audio' && item.artifact && overgo.contentURL(item.artifact));
  function attachmentPreview(item) {
    const url = attachmentURL(item);
    if (!url || item.pending || item.refusal) return null;
    if (item.kind === "image") return el("img", { src: url, alt: item.name, class: "thumb-preview" });
    if (item.kind === "video") return el("video", { src: url, class: "thumb-preview" });
    if (item.kind === "audio") return el("audio", { src: url, controls: "" });
    return null;
  }

  // voice: a conversation taken by voice (page-voice/turns). turns says the choice is on; owed says a dictated
  // message was sent and its reply is still to be read aloud; reading is the stop of a voice turn's reply while it
  // is being read. speechModeOn says the served capabilities speak.
  const voice = { turns: false, owed: false, reading: null };
  // turnPause is how long a silence ends a voice turn that is heard to its end (page-voice/hears-stop): a second of the
  // recording's own samples after the last speech the model heard. The model's own policy divides speech into spans at
  // a fifth of a second of silence, which a speaker leaves inside a sentence, so the length that ends a turn is chosen
  // here, once, and counted in recorded samples from where the model says speech ended: no clock is read.
  const turnPause = 1;
  // turnWait is how long such a turn waits for speech before the microphone is given back: ten seconds of recorded
  // sound in which the model heard none. Each recorded second is a run of the model, so a turn nobody speaks in ends.
  const turnWait = 10;
  const speechModeOn = () => ((overgo.capabilities() || {}).modes || []).some((mode) => mode.id === "speech" && mode.enabled);
  // noLiveStream: the transcription models the server said have no stream, by recipe; a dictation with one of them
  // sends no chunk and is transcribed when it ends.
  const noLiveStream = new Set();

  // dictationControl: the message box's microphone (page-voice/dictate). A press records the microphone and the next
  // stops it; what was said is transcribed by the chosen speech-recognition model, recipe's, and stands in the draft,
  // input's, where the cursor is, a space before it where the draft does not end in one, and nothing is sent. The same
  // words had taken an attachment, a recording in the capture dialog, a transcript's offer and its insertion. It
  // answers the button, the line that says what it is doing, sync, which shows the button where dictation is offered
  // and a model for it is available, and end, which gives the microphone back.
  //
  // With a model that transcribes a stream the words stand in the draft while the person is still speaking
  // (page-voice/live): sound, the chosen model's declared sound, gives the rate a chunk is recorded at, and each chunk
  // goes to the server as it is recorded (liveStream). Whatever stops the stream, a model with none or a chunk the
  // server refuses, leaves the recording whole, and it is transcribed when it ends, as before.
  function dictationControl(input, media, recipe, blocked, send, sound, interrupt) {
    let dictation = null;
    const note = el("span", { class: "note", role: "status" });
    // Voice turns: a conversation taken by voice. With it on, what is dictated is sent when the speaker stops, and
    // the reply it gets is read aloud. It is offered where a model hears and a model speaks.
    const turns = overgo.action("chip", { hidden: true, "aria-pressed": "false",
      title: "Voice turns: what you dictate is sent when you stop, and the reply is read aloud",
      onclick: () => { voice.turns = !voice.turns; voice.owed = false; turns.setAttribute("aria-pressed", String(voice.turns)); } }, "Voice turns");
    const button = overgo.action("secondary", { class: "icon-button dictate-button", hidden: true, "aria-label": "Dictate", "aria-pressed": "false",
      title: "Dictate: press, speak, then press again", onclick: toggle }, overgo.icon("mic"));
    // dictated puts words into the draft and answers where they stand: over range, where a stream's words of the same
    // dictation already stand, else where the cursor is.
    function dictated(spoken, range) {
      const start = range ? range.from : input.selectionStart ?? input.value.length, end = range ? range.to : input.selectionEnd ?? start;
      const before = input.value.slice(0, start), after = input.value.slice(end);
      const lead = before && !/\s$/.test(before) ? " " : "";
      input.value = before + lead + spoken + after;
      const caret = (before + lead + spoken).length;
      input.setSelectionRange(caret, caret);
      input.dispatchEvent(new Event("input"));
      input.focus();
      return { from: start, to: caret };
    }
    // liveStream: one dictation's stream. chunk asks the server for a stored chunk's
    // words, one request a chunk, each naming the stream's source and the checkpoint the one before answered with; the
    // first words stand as dictated words do and the rest follow them as the model wrote them. finish sends the flush
    // that ends the stream and says whether the stream carried the whole recording. The chunks go in the order
    // recorded, one at a time; the first failure ends the stream, and a model that says it has none is asked no more.
    function liveStream(taking, model) {
      const live = { carried: true, range: null };
      let sequence = 0, source = null, resume = null, heard = 0, queue = Promise.resolve();
      const post = async (chunk) => {
        const answer = await overgo.api.post("/v1/audio/transcriptions/live", source ? { model, source, resume, chunk } : { model, chunk }, { signal: taking.request.signal });
        source = answer.source; resume = answer.checkpoint; sequence++;
        if (!answer.text || dictation !== taking) return;
        if (!live.range) { live.range = dictated(answer.text.replace(/^\s+/, "")); return; }
        const to = Math.min(live.range.to, input.value.length);
        input.value = input.value.slice(0, to) + answer.text + input.value.slice(to);
        live.range.to = to + answer.text.length;
        input.setSelectionRange(live.range.to, live.range.to);
        input.dispatchEvent(new Event("input"));
      };
      const next = (work) => queue = queue.then(async () => {
        if (!live.carried || dictation !== taking) return;
        try { await work(); } catch (err) { live.carried = false; if (err.status === 501) noLiveStream.add(model); }
      });
      live.chunk = ({ start, end }, stored) => next(async () => {
        await post({ sequence, span: { start, end }, audio: await stored });
        heard = end;
      });
      live.finish = async () => { await next(async () => { if (source) await post({ sequence, span: { start: heard, end: heard }, final: true }); }); return live.carried && !!source; };
      return live;
    }
    // hearer: the store's model that hears speech in a recording, where one is listed, found once
    // (page-voice/hears-stop); its recording control names the rate of sound it reads.
    let hearerFound = null;
    const hearer = () => hearerFound || (hearerFound = overgo.api.get("/generation/capabilities").then(
      (choices) => (Array.isArray(choices) ? choices : []).find((choice) => choice.task === "activity-detection" && !choice.refusal) || null,
      () => { hearerFound = null; return null; }));
    const hearerRate = (found) => { const slot = found && (found.controls || []).find((control) => control.media === "audio"); return (slot && slot.audio && slot.audio.format.sample_rate) || 0; };
    // hearing: one voice turn's listening for the speaker to stop. Each recorded second is asked of the model that
    // hears speech, in the order recorded, and what it answers is the spans of speech in that second. The turn ends, as
    // a press of the microphone ends it, when the sound after the last span heard is turnPause long. A turn in which
    // no speech is heard gives the microphone back, with nothing sent, once it is turnWait long. The first asking that
    // fails ends the hearing, and the press ends the turn as before.
    function hearing(taking, listener, rate) {
      let heard = false, silent = 0, on = true, queue = Promise.resolve();
      const chunk = (recorded, stored) => queue = queue.then(async () => {
        if (!on || dictation !== taking || !taking.recorder) return;
        let spans = [];
        // Only the asking is tried: a fault in what follows it is the page's own, and is not taken for a model that
        // did not answer.
        try {
          const completed = await run(listener, { recording: await stored }, taking.request.signal);
          for (const output of completed.data) { const blob = await overgo.api.blob(output.url); if (blob.type.startsWith("application/json")) spans = JSON.parse(await blob.text()); }
        } catch (_) { on = false; return; }
        const length = recorded.end - recorded.start;
        if (dictation !== taking || !taking.recorder) return;
        if (Array.isArray(spans) && spans.length) {
          if (!heard && voice.turns) interrupt?.();
          heard = true; silent = length - Math.max(...spans.map((each) => each.span.end));
        }
        else silent += length;
        if (heard && silent >= rate * turnPause) toggle();
        else if (!heard && silent >= rate * turnWait) end("Nothing was heard.");
      });
      return { chunk, on: () => on };
    }
    function end(said) {
      if (dictation && dictation.recorder) dictation.recorder.cancel();
      if (dictation && dictation.request) dictation.request.abort();
      dictation = null;
      button.setAttribute("aria-pressed", "false"); button.setAttribute("aria-label", "Dictate"); button.disabled = false;
      note.textContent = said || "";
    }
    // A key in the message box is the person typing: it stops a voice turn's reply being read, and gives back a
    // microphone the turns opened themselves, so the turns end there and the draft is the typist's (page-voice/converse).
    input.addEventListener("keydown", () => {
      if (voice.reading) voice.reading.abort();
      if (dictation && dictation.opened) end("");
    });
    async function toggle(opened) {
      if (blocked() || !recipe()) return;
      if (opened !== true && !dictation) interrupt?.();
      if (!dictation) {
        // A press of the microphone while a voice turn's reply is read takes the next turn: the reading stops.
        if (voice.reading) voice.reading.abort();
        const taking = dictation = { request: new AbortController(), opened: opened === true };
        button.setAttribute("aria-pressed", "true"); button.setAttribute("aria-label", "Stop dictating");
        note.textContent = "Starting the microphone…";
        try {
          // A model that declares its sound is recorded at its rate, the one a chunk of a stream must have.
          const model = recipe(), declared = sound(), said = (declared && declared.format && declared.format.sample_rate) || 0;
          // A voice turn is heard to its end by the model that hears speech, where one is listed and reads sound of the
          // rate recorded: the transcription model's where it declares one, else the hearer's own.
          const listener = voice.turns ? await hearer() : null, rate = said || hearerRate(listener);
          if (dictation !== taking) return;
          if (said && !noLiveStream.has(model)) taking.live = liveStream(taking, model);
          if (listener && hearerRate(listener) === rate) taking.hears = hearing(taking, listener, rate);
          // A recorded chunk is stored once through the intake, for the stream's words and for the hearing alike, while
          // either still takes chunks.
          const chunk = (recorded) => {
            if (!(taking.live && taking.live.carried) && !(taking.hears && taking.hears.on())) return;
            const stored = overgo.api.upload("/artifacts/intake", new File([recorded.wav], "dictation.wav", { type: "audio/wav" }), { signal: taking.request.signal }).then((kept) => kept.id);
            overgo.quiet(stored, "each that awaits the stored chunk meets its failure itself");
            if (taking.live) taking.live.chunk(recorded, stored);
            if (taking.hears) taking.hears.chunk(recorded, stored);
          };
          const recorder = await overgo.soundRecorder({ maxBytes: media.max_media_bytes, sampleRate: rate || undefined, onChunk: (taking.live || taking.hears) && chunk,
            onSeconds: (seconds) => { if (dictation === taking) note.textContent = "Listening · " + seconds + "s" + (taking.hears && taking.hears.on() ? " · sent when you stop speaking" : ""); } });
          if (dictation !== taking) { recorder.cancel(); return; }
          taking.recorder = recorder;
          note.textContent = "Listening…";
        } catch (err) { if (dictation === taking) end(overgo.friendlyError(err)); }
        return;
      }
      if (!dictation.recorder) return; // the microphone is still starting, or the words are being read
      const taking = dictation, recorder = taking.recorder;
      taking.recorder = null;
      button.setAttribute("aria-pressed", "false"); button.disabled = true;
      note.textContent = "Transcribing…";
      try {
        const wav = await recorder.stop();
        // A stream that carried every chunk has its words in the draft already, and its flush brings the last of
        // them. Otherwise the whole recording is transcribed, over what words the stream had put there.
        const partial = () => (taking.live && taking.live.range ? input.value.slice(taking.live.range.from, taking.live.range.to).trim() : "");
        let spoken;
        if (taking.live && await taking.live.finish()) spoken = partial();
        else {
          const form = new FormData();
          form.append("file", new File([wav], "dictation.wav", { type: "audio/wav" }));
          form.append("model", recipe());
          const result = await overgo.api.form("/v1/audio/transcriptions", form, { signal: taking.request.signal });
          if (dictation !== taking) return;
          const whole = String(result.text || "").trim();
          if (whole) dictated(whole, taking.live && taking.live.range);
          spoken = whole || partial();
        }
        if (dictation !== taking) return;
        end(spoken ? "" : "Nothing was heard. Press to try again.");
        if (spoken) input.focus();
        if (spoken && voice.turns) send();
      } catch (err) { if (dictation === taking) end(err.name === "AbortError" ? "" : overgo.friendlyError(err)); }
    }
    // listen opens the microphone for the next voice turn, where it is offered and free.
    const listen = () => { if (!dictation && !button.hidden && voice.turns) toggle(true); };
    return { button, turns, note, end, listen, sync(offered) {
      button.hidden = !offered || !recipe(); if (button.hidden && dictation) end();
      turns.hidden = button.hidden || !speechModeOn();
      if (turns.hidden && voice.turns) { voice.turns = false; turns.setAttribute("aria-pressed", "false"); }
    } };
  }

  // ---- composer: the input surface: one prompt box (Enter sends, Shift+Enter newline), attach, drop or
  // paste the kinds the capability document accepts, an attachment strip with previews and refusals, send
  // and stop, optional modes; attachments become the served protocol's own content parts. ----
  function composer(host, options) {
    options = options || {};
    // c is what the composer's parts share, the functions after this one: the composer's state here, and what it
    // builds once that stands (below).
    const c = { options, busy: false, readOnly: false, sendBlocked: false, disposed: false, paused: false,
      transcriptionLoaded: false, transcriptionLoading: null, transcriptionChoices: [], transcriptionSelected: '' };
    const input = el("textarea", { class: "text", "aria-label": "Message", placeholder: options.placeholder || "Message…", title: "Enter to send · Shift+Enter for a new line" });
    const attachments = [];
    const attachmentHost = el("div", { class: "row attachment-strip" });
    // Accepted media and its bounds come from the capability document, never
    // from a list typed into a surface; a surface may narrow it to kinds.
    const media = (overgo.capabilities() || {}).media || { accept: [] };
    const accept = (media.accept || []).filter((mime) => !options.kinds || options.kinds.includes(mediaKind(mime)) || (options.kinds.includes("video") && mime === "image/gif"));
    const picker = overgo.controlInput({ type: "file", label: "attach", attrs: { type: "file", hidden: true, multiple: options.multiple !== false, accept: accept.join(",") } });
    const send = overgo.action("primary", {}, options.sendLabel || "send");
    const stop = overgo.action("secondary", { hidden: true }, "stop");
    // openPicker: the dialog filters to the served model's types unless the surface takes any file (options.takesAny).
    function openPicker() { if (c.disposed || c.readOnly || c.paused) return; picker.multiple = selectedMode() !== 'transcription' && options.multiple !== false; picker.accept = selectedMode() === 'speech' ? '.txt,text/plain' : options.takesAny && options.takesAny() ? "" : accept.join(","); picker.click(); }
    const capture = overgo.mediaCapture({ media, audio: () => options.captureAudio?.(), accept: () => options.captureAccept ? options.captureAccept() : accept, files: openPicker, addFile: (file, source) => addFile(c, file, source) });
    const attach = accept.length || options.takesAny ? overgo.action("secondary", { class: "attach-button", onclick: () => { if (!c.disposed && !c.readOnly && !c.paused) capture.open(); } }, options.attachLabel || "attach") : null;
    const modeSelect = options.modes && options.modes.length > 1 ? overgo.controlInput({ type: "pick", label: "mode", attrs: { class: "text w-auto" } }, ...options.modes.map((mode) => el("option", { value: mode.id, text: mode.label }))) : null;
    const selectedMode = () => modeSelect ? modeSelect.value : options.modes?.[0]?.id || '';
    // modeHost: what a generation mode declares (its model, its controls) rendered by the page.
    const modeHost = el("span", { class: "row mode-controls" });
    const dictation = dictationControl(input, media, () => transcriptionRecipe(), () => c.disposed || c.readOnly || c.paused, () => submit(c, true),
      () => c.transcriptionChoices.find(choice => choice.recipe === transcriptionRecipe())?.controls?.find(control => control.media === "audio")?.audio, options.interrupt);
    const controls = el("div", { class: "chat-controls" }, send, stop, attach, dictation.button, dictation.turns, dictation.note, picker, modeSelect, ...((options.controls) || []), el("span", { class: "grow" }));
    const transcriptionPicker = overgo.controlInput({ type: "pick", label: 'Transcription model', attrs: { class: 'text' } });
    const transcriptionNote = el('span', { class: 'note', role: 'status' });
    const transcriptionRetry = overgo.action("quiet", { text: 'Retry model list', hidden: true, onclick: () => { c.transcriptionLoaded = false; renderAttachments(c); } });
    const transcriptionHost = el('div', { class: 'transcription-controls', hidden: true }, el('label', {}, 'Transcription model', transcriptionPicker), transcriptionNote, transcriptionRetry);
    const extras = el("div", { class: "composer-extras" }, modeHost, transcriptionHost, attachmentHost);
    const guidanceText = el('div', { class: 'note' });
    const guidance = el('details', { class: 'attachment-guidance', hidden: true }, el('summary', { text: 'Accepted files' }), guidanceText);
    extras.appendChild(guidance);
    const element = el("div", { class: "composer" }, extras, input, controls);
    send.classList.add("send-button"); stop.classList.add("stop-button");
    host.appendChild(element);

    // ---- transcription: a recorded or attached audio file transcribes through the served model's own
    // route on explicit action; the transcript is an offer to insert or replace, never a send. ----
    const transcribable = () => selectedMode() !== 'transcription' && ((overgo.capabilities() || {}).modes || []).some((mode) => mode.id === 'transcription' && mode.enabled);
    const transcriptionRecipe = () => c.transcriptionChoices.find(choice => choice.recipe === transcriptionPicker.value && !choice.refusal)?.recipe;
    Object.assign(c, { input, attachments, attachmentHost, media, accept, picker, send, stop, attach, modeSelect, selectedMode, transcriptionPicker,
      transcriptionNote, transcriptionRetry, transcriptionHost, guidance, guidanceText, dictation, transcribable, transcriptionRecipe });
    transcriptionPicker.addEventListener('change', () => {
      c.transcriptionSelected = transcriptionPicker.value;
      transcriptionNote.textContent = transcriptionRecipe() ? '' : 'Choose an available transcription model.';
      transcriptionRetry.hidden = !!transcriptionRecipe();
      for (const item of attachments) if (item.kind === 'audio') {
        clearTranscript(item, 'Transcription model changed. Transcribe when ready.');
      }
      renderAttachments(c);
    });
    function pagehide() {
      c.paused = true;
      for (const item of attachments) pausePreview(item);
      if (c.transcriptionLoading) c.transcriptionLoading.abort();
      c.transcriptionLoading = null; c.transcriptionLoaded = false;
      pauseFiles(c, 'Transcription stopped when leaving this page. Transcribe again when ready.');
    }
    function pageshow() { c.paused = false; renderAttachments(c); }
    window.addEventListener('pagehide', pagehide);
    window.addEventListener('pageshow', pageshow);
    picker.addEventListener("change", () => { addFiles(c, picker.files); picker.value = ""; });
    // Files also arrive by drop anywhere on the composer and by paste into the prompt.
    element.addEventListener("dragover", (event) => { event.preventDefault(); element.classList.add("drop"); });
    element.addEventListener("dragleave", () => element.classList.remove("drop"));
    element.addEventListener("drop", (event) => { event.preventDefault(); element.classList.remove("drop"); addFiles(c, event.dataTransfer.files); });
    input.addEventListener("paste", (event) => { if (event.clipboardData.files.length) { event.preventDefault(); addFiles(c, event.clipboardData.files); } });
    send.addEventListener("click", () => submit(c));
    stop.addEventListener("click", () => { if (options.onStop) options.onStop(); });
    if (modeSelect && options.onMode) modeSelect.addEventListener("change", () => { capture.close(); options.onMode(modeSelect.value); });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) { event.preventDefault(); submit(c); }
    });
    input.addEventListener("input", () => { if (options.onChange) options.onChange(); });
    return {
      element, input, attachments, modeHost, extras,
      attachmentParts: () => attachmentParts(c),
      setBusy: (value, stopping) => setBusy(c, value, stopping),
      addFile: (file, source) => addFile(c, file, source),
      // listen: the microphone opens for the next voice turn (page-voice/converse).
      listen: () => dictation.listen(),
      takeVoiceTurn() { const owed = voice.owed; voice.owed = false; return owed && voice.turns; },
      endListening: () => dictation.end(),
      setLabels(label, placeholder) { send.textContent = label; input.placeholder = placeholder; },
      setSendBlocked(value) { c.sendBlocked = value; setBusy(c, c.busy); },
      setReadOnly(value) { c.readOnly = value; if (value) { capture.close(); pauseFiles(c, 'Transcription stopped: this conversation became read-only.'); } else renderAttachments(c); },
      clearAttachments() { for (const item of attachments) invalidate(item); attachments.length = 0; attachmentHost.replaceChildren(); renderAttachments(c); },
      restoreAttachments(items) { attachments.push(...items); renderAttachments(c); },
      dispose() { dictation.end(); c.disposed = true; window.removeEventListener('pagehide', pagehide); window.removeEventListener('pageshow', pageshow); if (c.transcriptionLoading) c.transcriptionLoading.abort(); capture.dispose(); for (const item of attachments) invalidate(item); },
      closeCapture: capture.close,
      invalidateIntake() {
        capture.close();
        for (const item of attachments) {
          clearTranscript(item, item.transcribing || item.transcriptOffer ? 'Model input changed. Transcribe again when ready.' : '');
          if (item.storing || item.artifact) { invalidate(item); stage(item, 'error', 'Model input changed. Retry to use this file here, or remove it.'); }
        }
        renderAttachments(c);
      },
      // intakeReady: the page can say where a file goes again; each file that waited for that is prepared.
      intakeReady() { for (const item of [...attachments]) if (item.phase === 'waiting') prepareFile(c, item); },
      openPicker,
      clearInput() { input.value = ""; },
      mode: selectedMode,
      setMode(id) {
        if (!options.modes?.some(mode => mode.id === id)) return null;
        capture.close();
        if (modeSelect) modeSelect.value = id;
        return options.onMode ? options.onMode(id) : null;
      },
    };
  }

  // Stable flat file rows keep keyboard targets and playing previews intact
  // while read/upload state changes elsewhere in the list.
  function stage(item, phase, reason = '') {
    item.phase = phase; item.pending = ['reading', 'validating', 'fetching', 'waiting'].includes(phase); item.storing = phase === 'uploading'; item.refusal = reason;
  }
  function pausePreview(item) { for (const player of item.preview?.querySelectorAll('audio, video') || []) player.pause(); }
  function invalidate(item) {
    pausePreview(item);
    item.attempt = null; if (item.cancel) item.cancel();
    clearTranscript(item);
  }
  function releaseFile(c, item) {
    if (item.release && !c.attachments.some(other => other !== item && other.target === item.target && other.artifact === item.artifact)) item.release();
    item.artifact = ''; item.target = item.release = null;
    if (item.infoLink) item.infoLink.remove(); item.infoLink = item.link = null;
  }
  function removeFile(c, item) {
    if (c.disposed || c.readOnly || c.paused) return;
    const index = c.attachments.indexOf(item);
    if (index < 0) return;
    const focused = item.row && item.row.contains(document.activeElement);
    c.attachments.splice(index, 1); invalidate(item);
    releaseFile(c, item);
    if (item.row) item.row.remove(); renderAttachments(c);
    if (focused) (c.attachments[index]?.remove || c.attachments[index - 1]?.remove || c.attach || c.input).focus();
  }
  function stopFile(c, item) {
    if (c.disposed || c.readOnly || c.paused) return;
    if (item.transcribing) { stopTranscription(c, item, 'Transcription stopped. Transcribe again or send the recording.'); return; }
    if (!item.file && item.sourceArtifact) item.needsReattach = true;
    invalidate(item); stage(item, 'cancelled', 'File preparation stopped. Retry or remove it.'); renderAttachments(c); item.retry.focus();
  }

  function loadTranscriptionChoices(c) {
    if (c.transcriptionLoaded || c.transcriptionLoading || c.disposed) return;
    const controller = new AbortController(); c.transcriptionLoading = controller;
    c.transcriptionNote.textContent = 'Loading transcription models…'; c.transcriptionRetry.hidden = true;
    overgo.api.get('/generation/capabilities', { signal: controller.signal }).then(choices => {
      if (c.disposed || c.transcriptionLoading !== controller) return;
      if (!Array.isArray(choices)) throw new Error('The server returned an invalid transcription model list.');
      c.transcriptionChoices = choices.filter(choice => choice.task === 'transcription');
      c.transcriptionPicker.replaceChildren(...c.transcriptionChoices.map(choice => el('option', {
        value: choice.recipe, text: choice.name || fmt.shortID(choice.recipe), disabled: !!choice.refusal, title: choice.refusal || ''
      })));
      if (c.transcriptionSelected && !c.transcriptionChoices.some(choice => choice.recipe === c.transcriptionSelected)) {
        c.transcriptionPicker.prepend(el('option', { value: c.transcriptionSelected, text: 'Unavailable model', disabled: true }));
      }
      c.transcriptionPicker.value = c.transcriptionSelected || c.transcriptionChoices.find(choice => !choice.refusal)?.recipe || '';
      c.transcriptionSelected = c.transcriptionPicker.value;
      c.transcriptionNote.textContent = c.transcriptionRecipe() ? '' : c.transcriptionChoices.some(choice => !choice.refusal) ? 'The selected model is unavailable. Choose another transcription model.' : 'No transcription model is available. Check models, then retry.';
      c.transcriptionRetry.hidden = !!c.transcriptionRecipe();
    }).catch(err => {
      if (c.disposed || c.transcriptionLoading !== controller) return;
      c.transcriptionChoices = []; c.transcriptionPicker.replaceChildren();
      c.transcriptionNote.textContent = overgo.friendlyError(err); c.transcriptionRetry.hidden = false;
    }).finally(() => {
      if (c.disposed || c.transcriptionLoading !== controller) return;
      c.transcriptionLoading = null; c.transcriptionLoaded = true; renderAttachments(c);
    });
  }
  function clearTranscript(item, note = '') {
    if (item.textPending) { item.textPending = false; stage(item, 'cancelled', 'Text import stopped. Retry or remove the file.'); note = ''; }
    if (item.transcription) item.transcription.abort();
    item.transcription = null; item.transcribing = false; item.transcriptOffer = null;
    item.transcriptNote = note; item.transcriptAlert = false;
    if (item.offer) { item.offer.replaceChildren(); item.offer.hidden = true; }
  }
  function stopTranscription(c, item, note) { clearTranscript(item, note); renderAttachments(c); }
  function pauseFiles(c, note) {
    for (const item of c.attachments) {
      const hadTranscript = item.transcribing || item.transcriptOffer;
      if (item.pending || item.storing) {
        invalidate(item); stage(item, 'cancelled', 'File preparation stopped. Retry or remove the file.');
      }
      if (hadTranscript) clearTranscript(item, note);
    }
    renderAttachments(c);
  }
  function transcribeFile(c, item) {
    if (c.disposed || c.readOnly || c.paused || !c.attachments.includes(item) || !item.file || item.transcribing || !c.transcriptionRecipe()) return;
    clearTranscript(item);
    const controller = new AbortController();
    item.transcription = controller; item.transcribing = true;
    renderAttachments(c);
    const current = () => !c.disposed && c.attachments.includes(item) && item.transcription === controller;
    const form = new FormData();
    form.append('file', item.file, item.name);
    form.append('model', c.transcriptionRecipe());
    overgo.api.form('/v1/audio/transcriptions', form, { signal: controller.signal }).then((result) => {
      if (!current()) return;
      item.transcription = null; item.transcribing = false;
      offerTranscript(c, item, String(result.text || ''));
    }, (err) => {
      if (!current()) return;
      item.transcription = null; item.transcribing = false;
      item.transcriptNote = err.name === 'AbortError' ? 'Transcription stopped. Transcribe again or send the recording.' : overgo.friendlyError(err) + ' Transcribe again or send the recording.';
      item.transcriptAlert = err.name !== 'AbortError';
      renderAttachments(c);
    });
  }
  function offerTranscript(c, item, text, document = false) {
    const offer = {}; item.transcriptOffer = offer;
    const current = () => !c.disposed && !c.readOnly && !c.paused && c.attachments.includes(item) && item.transcriptOffer === offer;
    const apply = (replace) => {
      if (!current()) return;
      c.input.value = replace || !c.input.value ? text : c.input.value + '\n' + text;
      if (document) { item.textPending = false; item.textApplied = true; }
      clearTranscript(item, document ? '' : replace ? 'Draft replaced by the transcript.' : 'Transcript inserted into the draft.');
      c.input.dispatchEvent(new Event('input')); renderAttachments(c); c.input.focus();
    };
    item.transcriptNote = document ? '' : 'Transcript ready. Insert it after the draft, replace the draft, or discard it.';
    item.offer.replaceChildren(document ? el('details', {}, el('summary', { text: 'Preview text' }), el('div', { class: 'transcript-text', text })) : el('span', { class: 'note transcript-text', text: text }),
      overgo.action("quiet", { text: 'Insert', 'aria-label': document ? 'Insert file text after the draft' : 'Insert the transcript after the draft', onclick: () => apply(false) }),
      overgo.action("quiet", { text: 'Replace', 'aria-label': document ? 'Replace the draft with file text' : 'Replace the draft with the transcript', onclick: () => apply(true) }),
      overgo.action("quiet", { text: 'Discard', 'aria-label': 'Discard the transcript', onclick: () => { if (current()) { if (document) removeFile(c, item); else { clearTranscript(item); renderAttachments(c); } } } }));
    if (document) { const preview = item.offer.firstElementChild; preview.classList.add('transcript-text'); item.offer.append(preview); }
    item.offer.hidden = false;
    renderAttachments(c);
    item.offer.scrollIntoView({ block: 'nearest' });
  }
  function renderAttachments(c) {
    if (c.disposed) return;
    // Dictation is offered where transcription is on and a model for it is available: the models are read once.
    const dictationOffered = c.transcribable() && typeof overgo.soundRecorder === "function";
    if (dictationOffered && !c.paused) loadTranscriptionChoices(c);
    c.dictation.sync(dictationOffered);
    c.transcriptionHost.hidden = !c.transcribable() || !c.attachments.some(item => item.kind === 'audio' && item.file);
    if (!c.paused && !c.transcriptionHost.hidden) loadTranscriptionChoices(c);
    c.transcriptionPicker.disabled = c.readOnly || c.paused || !!c.transcriptionLoading || !c.transcriptionChoices.some(choice => !choice.refusal);
    c.transcriptionRetry.disabled = c.readOnly || c.paused;
    c.transcriptionPicker.parentElement.hidden = !c.transcriptionChoices.length;
    for (const item of c.attachments) {
      if (!item.row) {
        item.preview = el('span', { class: 'attachment-preview' }); item.status = el('span', { class: 'note', role: 'status' });
        item.remove = overgo.action("quiet", { text: 'Remove', 'aria-label': 'Remove ' + item.name, onclick: () => removeFile(c, item) });
        item.retry = overgo.action("quiet", { text: 'Retry', 'aria-label': 'Retry ' + item.name, onclick: () => { if (!item.file && item.sourceArtifact) reloadStored(c, item); else prepareFile(c, item); } });
        item.stop = overgo.action("quiet", { text: 'Cancel', 'aria-label': 'Cancel ' + item.name, onclick: () => stopFile(c, item) });
        item.transcribe = overgo.action("quiet", { text: 'Transcribe', 'aria-label': 'Transcribe ' + item.name, onclick: () => transcribeFile(c, item) });
        item.offer = el('span', { class: 'transcript-offer', hidden: true });
        item.sizeInfo = el('span', { class: 'note', text: overgo.fmt.bytes(item.size) });
        item.metadata = el('details', { class: 'attachment-details' }, el('summary', { text: 'Details' }));
        item.row = el('span', { class: 'attachment-row' }, item.preview, el('span', { class: 'attachment-info' },
          el('span', { class: 'attachment-name', text: item.name }), item.sizeInfo, item.status, item.offer),
          el('span', { class: 'attachment-actions' }, item.transcribe, item.retry, item.stop, item.remove));
      }
      if (item.row.parentNode !== c.attachmentHost) c.attachmentHost.appendChild(item.row);
      item.row.dataset.state = item.phase || 'reattach';
      item.row.dataset.size = item.size;
      let status = 'Ready';
      if (item.refusal) status = item.refusal;
      else if (item.needsReattach) status = 'Reattach this file, or remove it to continue.';
      else if (item.storing) status = 'Uploading…';
      else if (item.phase === 'fetching') status = 'Loading stored file…';
      else if (item.phase === 'validating') status = 'Checking image…';
      else if (item.phase === 'waiting') status = 'Waiting for the models to load…';
      else if (item.pending) { status = 'Reading…'; if (item.loaded != null) status += ' ' + overgo.fmt.bytes(item.loaded) + ' of ' + overgo.fmt.bytes(item.size); }
      else if (item.transcribing) status = 'Transcribing…';
      else if (item.transcriptNote) status = item.transcriptNote;
      else if (item.artifact) status = 'Stored';
      if (item.status.textContent !== status) item.status.textContent = status;
      item.status.setAttribute('role', item.refusal || item.transcriptAlert ? 'alert' : 'status');
      const focused = document.activeElement;
      item.retry.hidden = (!item.file || !['error', 'cancelled'].includes(item.phase)) && !(item.sourceArtifact && item.needsReattach);
      item.retry.textContent = item.file ? 'Retry' : 'Reload stored file';
      item.stop.hidden = !item.pending && !item.storing && !item.transcribing;
      item.transcribe.hidden = item.kind !== 'audio' || !item.file || item.phase !== 'ready' || item.transcribing || !c.transcribable();
      item.remove.hidden = item.document && item.textPending;
      item.remove.disabled = item.retry.disabled = item.stop.disabled = c.readOnly || c.paused;
      item.transcribe.disabled = c.readOnly || c.paused || !!c.transcriptionLoading || !c.transcriptionRecipe();
      if (focused === item.retry && item.retry.hidden) (item.stop.hidden ? item.remove : item.stop).focus();
      else if (focused === item.stop && item.stop.hidden) (item.retry.hidden ? item.remove : item.retry).focus();
      const previewKey = !item.pending && !item.refusal && attachmentURL(item);
      if (item.previewKey !== previewKey) { item.previewKey = previewKey; const preview = attachmentPreview(item); item.preview.replaceChildren(...(preview ? [preview] : [])); }
      if (item.artifact && !item.link) { item.link = overgo.artifactLink(item.artifact, 'Stored file'); item.infoLink = el('span', {}, item.link); item.row.querySelector('.attachment-info').appendChild(item.infoLink); }
      if (item.sourceLink && item.sourceArtifact === item.artifact) { item.sourceLink.remove(); item.sourceLink = null; }
      if (item.sourceArtifact && item.sourceArtifact !== item.artifact && !item.sourceLink) { item.sourceLink = overgo.artifactLink(item.sourceArtifact, 'Source file'); item.row.querySelector('.attachment-info').appendChild(item.sourceLink); }
      const standalone = c.selectedMode() === 'transcription' || c.selectedMode() === 'speech' && item.document;
      const info = item.row.querySelector('.attachment-info');
      const facts = standalone ? item.metadata : info;
      for (const node of [item.sizeInfo, item.infoLink, item.sourceLink].filter(Boolean)) if (node.parentNode !== facts) facts.appendChild(node);
      if (standalone && item.metadata.parentNode !== info) info.appendChild(item.metadata);
      else if (!standalone) item.metadata.remove();
      item.status.hidden = standalone && ['Ready', 'Stored'].includes(status);
    }
    c.guidance.hidden = !c.attachments.length;
    c.guidanceText.textContent = c.options.takesAny && c.options.takesAny() ? 'Files fill the selected model input. The server checks supported types and sizes.' :
      'Supported types: ' + c.accept.join(', ') + '. Image limit: ' + overgo.fmt.bytes(c.media.max_image_bytes || 0) + '; other files: ' + overgo.fmt.bytes(c.media.max_media_bytes || 0) + '.';
    setBusy(c, c.busy);
    if (c.options.onChange) c.options.onChange();
  }
  function refusal(c, file, kind) {
    if (file.size === 0) return 'File is empty.';
    const refusals = c.media.refusals || {};
    if (!c.accept.includes(file.type)) return refusals[file.type] || refusals[kind] || "the served model does not accept " + (file.type || "this file");
    const limit = kind === "image" ? c.media.max_image_bytes : c.media.max_media_bytes;
    return limit && file.size > limit ? "exceeds the " + overgo.fmt.bytes(limit) + " limit" : "";
  }
  function addFile(c, file, source = {}) {
    if (c.disposed || c.readOnly || c.paused) return;
    const kind = mediaKind(file.type);
    if (c.selectedMode() === 'transcription' && kind === 'audio') {
      for (const previous of [...c.attachments]) if (previous.kind === 'audio') removeFile(c, previous);
    }
    const item = { file, kind, name: file.name, mime: file.type, size: file.size, sourceArtifact: source.artifact, sourceRun: source.run };
    const missing = c.attachments.findIndex(saved => saved.needsReattach && saved.name === item.name && saved.size === item.size && saved.mime === item.mime);
    if (missing < 0) c.attachments.push(item); else { removeFile(c, c.attachments[missing]); c.attachments.splice(missing, 0, item); }
    prepareFile(c, item);
  }
  function reloadStored(c, item) {
    if (c.disposed || c.readOnly || c.paused || !c.attachments.includes(item)) return;
    invalidate(item);
    const attempt = Symbol(), controller = new AbortController();
    item.attempt = attempt; item.cancel = () => controller.abort(); item.needsReattach = false;
    const current = () => !c.disposed && c.attachments.includes(item) && item.attempt === attempt;
    stage(item, 'fetching'); renderAttachments(c);
    overgo.api.blob(overgo.contentURL(item.sourceArtifact), { signal: controller.signal }).then(blob => {
      if (!current()) return;
      item.file = new File([blob], item.name, { type: blob.type || item.mime });
      item.mime = item.file.type; item.kind = mediaKind(item.mime); item.size = item.file.size;
      prepareFile(c, item);
    }, err => { if (current()) { item.needsReattach = true; stage(item, 'error', overgo.friendlyError(err)); renderAttachments(c); } });
  }
  function prepareFile(c, item) {
    if (c.disposed || c.readOnly || c.paused || !c.attachments.includes(item)) return;
    invalidate(item);
    releaseFile(c, item);
    // The page cannot say yet where a file goes (options.intakeLoading: the mode's models are still loading), and the
    // served model's own rule is not that mode's: the file waits, and intakeReady prepares it.
    if (c.options.intakeLoading && c.options.intakeLoading()) { item.cancel = null; stage(item, 'waiting'); renderAttachments(c); return; }
    const attempt = Symbol(), controller = new AbortController();
    item.attempt = attempt; item.loaded = null;
    const current = () => !c.disposed && c.attachments.includes(item) && item.attempt === attempt;
    let reader, probe;
    item.cancel = () => { controller.abort(); if (reader && reader.readyState === FileReader.LOADING) reader.abort(); if (probe) { probe.onload = probe.onerror = null; probe.src = ''; } };
    const fail = err => { if (current()) { stage(item, [400, 413, 415, 422].includes(err.status) ? 'refused' : 'error', overgo.friendlyError(err)); renderAttachments(c); } };
    let stored;
    try { stored = c.options.intake ? c.options.intake(item.file, { signal: controller.signal }) : null; }
    catch (err) { fail(err); return; }
    if (stored) {
      stage(item, 'uploading'); renderAttachments(c);
      Promise.resolve(stored).then(result => {
        if (!current()) return;
        item.artifact = result.id; item.release = result.remove; item.target = result.target;
        if (!item.sourceArtifact) item.sourceArtifact = result.id;
        stage(item, 'ready'); renderAttachments(c);
        if (typeof result.text === 'string') { item.document = true; item.textPending = true; item.textApplied = false; offerTranscript(c, item, result.text, true); }
      }, fail);
      return;
    }
    const reason = refusal(c, item.file, item.kind);
    if (reason) { stage(item, 'refused', reason); renderAttachments(c); return; }
    stage(item, 'reading'); renderAttachments(c);
    reader = new FileReader();
    reader.onprogress = event => { if (current() && event.lengthComputable) { item.loaded = event.loaded; renderAttachments(c); } };
    reader.onerror = () => fail(new Error('Could not read ' + item.name + '. Retry or remove it.'));
    reader.onabort = () => fail(new Error('Reading stopped. Retry or remove the file.'));
    reader.onload = () => {
      if (!current()) return;
      item.dataURL = reader.result;
      if (item.kind === 'image') {
        stage(item, 'validating'); renderAttachments(c); probe = new Image();
        probe.onload = () => {
          if (!current()) return;
          let reason = '';
          if (probe.width > c.media.max_image_dimension || probe.height > c.media.max_image_dimension) reason = 'Exceeds ' + c.media.max_image_dimension + ' pixels on a side.';
          else if (probe.width * probe.height > c.media.max_image_pixels) reason = 'Exceeds ' + c.media.max_image_pixels + ' pixels.';
          stage(item, reason ? 'refused' : 'ready', reason); renderAttachments(c);
        };
        probe.onerror = () => fail(new Error('Could not decode ' + item.name + '. Retry or choose another file.'));
        probe.src = item.dataURL;
      } else { stage(item, 'ready'); renderAttachments(c); }
    };
    try { reader.readAsDataURL(item.file); } catch (err) { fail(err); }
  }
  function addFiles(c, files) { for (const file of files || []) addFile(c, file); }
  function attachmentParts(c) {
    return c.attachments.filter((item) => item.dataURL && !item.refusal && !item.artifact && !item.storing).map((item) => {
      if (item.kind === "image") return { type: "image_url", image_url: { url: item.dataURL } };
      if (item.kind === "audio") return { type: "input_audio", input_audio: { data: item.dataURL.split(",").pop(), format: "wav" } };
      if (item.kind === "video") return { type: "input_video", input_video: { data: item.dataURL } };
      return { type: "input_file", filename: item.name, file_data: item.dataURL };
    });
  }
  function setBusy(c, value, stopping = c.stop.disabled) {
    const focused = document.activeElement;
    c.busy = value; c.stop.disabled = !!(c.busy && stopping); c.stop.textContent = c.stop.disabled ? "Stopping…" : "Stop";
    c.input.readOnly = c.readOnly || c.paused;
    if (c.attach) c.attach.disabled = c.readOnly || c.paused;
    if (c.modeSelect) c.modeSelect.disabled = c.readOnly || c.paused;
    c.send.disabled = c.readOnly || c.paused || c.sendBlocked || c.busy || c.attachments.some((item) => item.needsReattach || item.pending || item.refusal || item.storing || item.textPending);
    c.send.hidden = c.busy; c.stop.hidden = !c.busy;
    if (focused === c.send && c.busy) c.stop.focus();
    else if (focused === c.stop && !c.busy) c.send.focus();
  }
  async function submit(c, dictated = false) {
    // The prompt goes as typed: its outer spaces are part of what a model conditions on. Only a blank one is no message.
    const text = c.input.value;
    if (!text.trim() && !c.attachments.length) return;
    if (c.send.disabled) return;
    if (c.options.onSubmit) {
      voice.owed = dictated;
      try { await c.options.onSubmit(text, c.attachments.slice(), c.selectedMode()); }
      finally { voice.owed = false; }
    }
  }

  // userLine: the user's turn as the thread shows it, attachments named.
  function userLine(text, attachments) { return attachments.length ? text + "\n[" + attachments.map((item) => item.kind + ": " + item.name).join(", ") + "]" : text; }

  // generate: one request per composer mode beyond chat, answered in the event
  // vocabulary; the front page's modes and the generation tabs share it. A
  // generation mode carries the declared capability the page selected and the
  // controls it typed; nothing about a task's request lives here.
  async function* generate(mode, text, parts, signal, selection) {
    const api = overgo.api;
    if (selection && selection.capability) { yield* generation(selection, text, signal); return; }
    if (mode === "embeddings") {
      const result = await api.post("/v1/embeddings", { input: text }, { signal });
      const vector = ((result.data || [])[0] || {}).embedding || [];
      const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
      yield { type: "token", text: "embedding · " + vector.length + " dimensions · norm " + norm.toFixed(4) + "\n\n`[" + vector.slice(0, 8).map((value) => Number(value).toFixed(4)).join(", ") + (vector.length > 8 ? ", …" : "") + "]`" };
      yield { type: "usage", usage: result.usage || null, timings: null };
      yield { type: "done" };
      return;
    }
    if (mode === "rerank") {
      const [query, ...documents] = text.split("\n").map((line) => line.trim()).filter(Boolean);
      const result = await api.post("/v1/rerank", { query, documents, return_text: true }, { signal });
      const rows = (result.results || []).map((item, rank) => "| " + (rank + 1) + " | " + Number(item.relevance_score != null ? item.relevance_score : item.score).toFixed(4) + " | " + (item.text || documents[item.index] || "") + " |");
      yield { type: "token", text: "| rank | score | document |\n|---|---|---|\n" + rows.join("\n") };
      yield { type: "usage", usage: result.usage || null, timings: null };
      yield { type: "done" };
      return;
    }
    yield { type: "error", message: "the served model declares no mode " + mode };
  }

  // toolStep: the manual tool-step surface the agent tab and the front page share: pick an allowed tool and
  // its exact arguments, review what a grant binds (manual identity, argument bytes, any committed decision),
  // execute an inspection or approve a mutation bound to the previewed operation identity, watch steps against
  // the bound; results are the thread's tool cards and a refusal re-renders the decision.
  function toolStep(host, options) {
    const api = overgo.api;
    const select = overgo.controlInput({ type: "pick", label: "tool", attrs: { class: "text" } });
    const args = overgo.controlInput({ type: "prose", label: "Tool arguments (JSON)", attrs: { class: "text", rows: "2", placeholder: "Strict JSON arguments" } });
    const decisionHost = el("div");
    const guard = el("span", { class: "note", role: "status", "aria-label": "Guardrails" });
    const review = overgo.action("secondary", { text: "Review decision" });
    const execute = overgo.action("secondary", { text: "Execute inspection" });
    const approve = overgo.action("primary", { text: "Approve and execute", disabled: true });
    let previewed = null;
    function setAgent(agent, tools) {
      const allowed = new Set((agent && agent.tools) || []);
      select.replaceChildren(...tools.filter((item) => allowed.has(item.manual)).map((tool) => el("option", { value: tool.name, text: tool.name + " / " + tool.effect })));
      review.disabled = execute.disabled = !agent;
    }
    function body() { return { agent: options.agent(), session: options.session(), tool: select.value, arguments: JSON.parse(args.value || "{}") }; }
    function renderDecision(preview) {
      previewed = preview;
      const rows = [
        el("div", {}, el("span", { class: preview.effect === "mutation" ? "tag caution" : "tag", text: preview.effect }), " ", preview.tool, " / manual ", overgo.artifactLink(preview.manual)),
        el("div", { class: "mono", text: "grant binds: " + preview.arguments.join(" ") + " / operation " + preview.operation }),
      ];
      if (!preview.decision) rows.push(el("div", { class: "note", text: preview.effect === "mutation" ? "No committed decision yet: approving records a durable grant for exactly these bytes." : "Inspections are effect-free and need no decision." }));
      else if (preview.binds) rows.push(el("div", {}, el("span", { class: "tag", text: preview.decision.answer }), " committed decision ", overgo.artifactLink(preview.decision.id), " binds these exact facts"));
      else rows.push(el("div", {}, el("span", { class: "tag caution", text: "does not bind" }), " committed decision ", overgo.artifactLink(preview.decision.id), " (" + preview.decision.answer + ")"),
        el("div", { class: "mono", text: "approved: " + preview.decision.arguments.join(" ") }), el("div", { class: "mono", text: "proposed: " + preview.arguments.join(" ") }));
      decisionHost.replaceChildren(el("div", { class: "card approval" }, ...rows));
      approve.disabled = preview.effect !== "mutation";
      execute.disabled = preview.effect === "mutation";
    }
    async function preview() { renderDecision(await api.post("/agents/approval", body())); }
    // running: the card of the step in flight, which the session's output pieces fill as they arrive.
    let running = null;
    if (options.subscribe) options.subscribe((name, value) => {
      if (name === "stream.ready") host.dataset.live = "true";
      if (name === "agent.output" && running && value.session === (options.agent() ? options.agent() + ":" : "") + options.session()) running.output(value.text);
    });
    async function step(approving) {
      let request;
      try { request = body(); } catch (err) { options.onError(new Error("The tool's arguments are not valid JSON: " + err.message)); return; }
      if (approving) request.approval = previewed && previewed.operation;
      const card = options.thread().toolCard({ name: request.tool, arguments: request.arguments });
      running = card;
      try {
        const result = await api.post("/agents/step", request);
        running = null;
        card.end(result.result);
        guard.textContent = "steps " + result.steps + " / " + result.bound + " · " + (result.bound - result.steps) + " remaining";
        decisionHost.replaceChildren();
        previewed = null;
        if (options.onStep) options.onStep(result);
      } catch (err) {
        running = null;
        card.end({ error: overgo.friendlyError(err) });
        try { await preview(); } catch (_) { /* the refusal stands on its own */ }
      }
    }
    review.addEventListener("click", () => preview().catch(options.onError));
    execute.addEventListener("click", () => step(false).catch(options.onError));
    approve.addEventListener("click", () => step(true).catch(options.onError));
    host.append(el("div", { class: "row" }, select, review, execute, approve, guard, ...(options.controls || [])), args, decisionHost);
    return { setAgent, guard };
  }

  // restoreAgentThread replays an agent session's stored turns and tool steps into a thread, or reads them alone with none, in the order
  // they happened, and answers the chat history to continue from with the session's step count.
  async function restoreAgentThread(target, agent, session) {
    const stored = await overgo.api.get("/agents/thread?agent=" + encodeURIComponent(agent) + "&session=" + encodeURIComponent(session));
    const history = [];
    for (const entry of stored.entries || []) {
      if (entry.kind === "turn") {
        if (target) target.add("user", entry.user);
        if (target) target.add("assistant", entry.assistant);
        history.push({ role: "user", content: entry.user }, { role: "assistant", content: entry.assistant });
        continue;
      }
      if (!target) continue;
      let result = entry.result;
      try { result = JSON.parse(entry.result); } catch (_) { /* a plain-text result */ }
      target.toolCard({ name: entry.tool, arguments: entry.arguments, restored: true }).end(entry.error ? { error: entry.result } : result);
    }
    return { history, steps: stored.steps || 0, bound: stored.bound, truncated: stored.truncated === true };
  }


  overgo.thread = thread;
  overgo.composer = composer;
  // answered: one run of a capability whose output is text, answered as that text: a picture's description, written
  // by a model that reads pictures (page-pictures/describe).
  overgo.answered = async function (capability, input, signal) {
    const completed = await run(capability, input, signal);
    let text = "";
    for (const output of completed.data) { const blob = await overgo.api.blob(output.url); if (blob.type.startsWith("text/")) text += await blob.text(); }
    return text.trim();
  };
  overgo.streams = { reply, media, responses, replay };
  overgo.decodeBase64 = decodeBase64;
  overgo.speechPlayer = speechPlayer;
  overgo.speechInput = (capability, text, voice) => ({ [overgo.bodyControl(capability.controls)?.name || "input"]: spokenText(text), ...voice });
  overgo.synthesize = async (capability, text, signal, voice, voiceTurn) => {
    const input = overgo.speechInput(capability, text, voice);
    const result = await runSpeech(capability, input, signal, [], { deferPlayback: true, voiceTurn });
    return artifactOf(result.data[0].url);
  };
  overgo.userLine = userLine;
  overgo.generate = generate;
  overgo.bodyControl = bodyControl;
  overgo.outputKind = outputKind;
  overgo.offered = offered;
  overgo.unverified = unverified;
  overgo.toolStep = toolStep;
  overgo.restoreAgentThread = restoreAgentThread;
  overgo.mediaPlayer = mediaPlayer;
  overgo.mediaKind = mediaKind;
})();
