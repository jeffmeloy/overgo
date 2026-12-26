// A browser session owns one cancellable timed stream. The speech player
// schedules each picture with its PCM, including the final short interval.
function bytes(encoded) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(encoded);
  return Uint8Array.from(atob(encoded), ch => ch.charCodeAt(0));
}

function microphoneWAV(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

export function avatarMonitor(overgo) {
  const { el, api } = overgo;
  const session = crypto.getRandomValues(new Uint32Array(4)).join("-");
  const canvas = el("canvas", { class: "live-avatar", "aria-label": "Live presenter", hidden: true });
  const brush = canvas.getContext("2d");
  function clear() {
    canvas.hidden = true;
    brush.clearRect(0, 0, canvas.width, canvas.height);
  }
  async function play(model, portrait, sound, signal, record, note) {
    signal.throwIfAborted();
    const done = overgo.awaited();
    // A device left silent through model startup can change output latency
    // during the first word. Open it only when we have audio to play.
    let player;
    let clock, clip, next = 0, sample = 0;
    // Video arrives in bursts. Read ahead while the player schedules only
    // two audio buffers. Measure the producer before starting the clock,
    // then cover the predicted shortfall and one more inter-burst gap.
    // Cap unscheduled pictures at three seconds (31 MiB at 288x384).
    let begin, failure, first, last, interval = 0, cost = 0;
    const waiting = [];
    let scheduled = new Promise(resolve => { begin = resolve; });
    function buffer(frame, picture) {
      const now = performance.now() / 1000, fps = clock.fps;
      first ??= now;
      if (last !== undefined && now - last > 1 / fps) {
        interval = Math.max(interval, now - last);
        cost = (now - first) / frame.index;
      }
      last = now;
      const deficit = (clock.frames-next) * Math.max(0, cost - 1/fps);
      if (next === clock.frames || next >= Math.min(3*fps, Math.max(fps, (interval+deficit)*fps))) begin();
      scheduled = scheduled.then(async () => {
        if (failure) return;
        signal.throwIfAborted();
        player ??= overgo.speechPlayer(signal);
        await player.append(frame, () => {
          canvas.hidden = false;
          brush.putImageData(picture, 0, 0);
        });
      }).catch(err => { failure = err; });
      waiting.push(scheduled);
      return waiting.length >= 3*fps ? waiting.shift() : null;
    }
    try {
      const response = await api.stream("/v1/videos/generations", {
        session_id: session, model, reference_1: portrait, record,
        ...(sound instanceof Blob ? { microphone_wav: await microphoneWAV(sound) } : { driving_audio: sound }),
        width: 288, height: 384, prompt: "A front-facing portrait.", motion: "The presenter speaks to the camera."
      }, { signal, events: true });
      const id = response.headers.get("X-Overgo-Operation");
      for await (const { event, data } of overgo.sseEvents(response)) {
        signal.throwIfAborted();
        if (event === "created") {
          if (!id || clock || data.turn_id !== id || data.fps !== 24 || data.width !== 288 || data.height !== 384 ||
              ![data.frames, data.fps, data.sample_rate, data.samples].every(n => Number.isSafeInteger(n) && n > 0) ||
              data.frames !== Math.ceil(data.samples * data.fps / data.sample_rate)) throw new Error("Invalid avatar clock.");
          clock = data;
          canvas.width = clock.width; canvas.height = clock.height;
        } else if (event === "frame") {
          if (!clock || data.turn_id !== id || data.index !== next || next >= clock.frames ||
              data.sample_start !== sample || data.sample_end !== (next + 1 === clock.frames ? clock.samples :
                Math.floor((next + 1) * clock.sample_rate / clock.fps))) throw new Error("Avatar frame out of sequence.");
          const rgb = bytes(data.rgb24);
          if (rgb.length !== clock.width * clock.height * 3) throw new Error("Incomplete avatar picture.");
          const picture = brush.createImageData(clock.width, clock.height);
          for (let i = 0, j = 0; i < rgb.length;) {
            picture.data[j++] = rgb[i++]; picture.data[j++] = rgb[i++]; picture.data[j++] = rgb[i++]; picture.data[j++] = 255;
          }
          next++; sample = data.sample_end;
          await buffer({ index: data.index, sample_start: data.sample_start, sample_end: data.sample_end,
            pcm_f32le: data.pcm_f32le, channels: clock.channels, sample_rate: clock.sample_rate }, picture);
          if (failure) throw failure;
        } else if (event === "take" && record && data.turn_id === id && !clip) {
          clip = new Blob([bytes(data.mp4)], { type: "video/mp4" });
        } else if (event === "completed" && clock && data.id === id && data.state === event &&
                   next === clock.frames && (!record || clip?.size)) {
          await scheduled;
          if (failure) throw failure;
          await player.drain();
          return { clock, clip, sound };
        } else throw new Error(data?.failure || "Avatar playback did not finish.");
      }
      throw new Error("Avatar stream disconnected.");
    } catch (err) {
      failure = err;
      begin();
      signal.throwIfAborted();
      // A failed draw must never restart speech that already played.
      if (player?.played || record) throw err;
      clear();
      note.textContent = "Video unavailable · playing speech only";
      // A pending first append can still be waiting for device output.
      // Discard that queue before starting the fallback on a fresh clock.
      await player?.close();
      signal.throwIfAborted();
      player = overgo.speechPlayer(signal);
      await player.fallback(sound instanceof Blob ? sound : await api.blob(overgo.contentURL(sound), { signal }));
      await player.drain();
    } finally { done(); await player?.close(); }
  }
  return { canvas, play, clear };
}

export function chatAvatar(overgo, composer, thread, model, stopTurn) {
  const { el, action } = overgo;
  const monitor = avatarMonitor(overgo);
  const file = overgo.controlInput({ type: "file", label: "Avatar portrait", accept: "image/png,image/jpeg" });
  const note = el("span", { class: "note", role: "status" });
  const stop = action("secondary", { text: "Stop avatar", hidden: true, onclick: () => stopTurn() });
  const enable = action("chip", { "aria-pressed": "false", text: "Live avatar", onclick: () => {
    if (enabled) end();
    enabled = !enabled;
    change.hidden = !enabled || !portrait;
    enable.setAttribute("aria-pressed", String(enabled));
    if (enabled && !portrait) file.click();
  } });
  const change = action("quiet", { text: "Change portrait", hidden: true, onclick: () => file.click() });
  const host = el("div", { class: "row" }, monitor.canvas, enable, change, file, stop, note);
  composer.element.prepend(host);
  let enabled = false, showing = false, portrait, active;
  function interrupt() {
    if (!active) return false;
    active.abort(); active = null;
    monitor.clear(); stop.hidden = true; note.textContent = "Avatar stopped";
    return true;
  }
  function end() {
    interrupt(); monitor.clear();
    if (enabled) composer.endListening();
    note.textContent = "";
  }
  file.onchange = () => {
    if (!file.files[0]) return;
    interrupt(); monitor.clear();
    portrait = { file: file.files[0] };
    change.hidden = false;
    note.textContent = "Ready · use a portrait you have permission to animate";
  };
  file.oncancel = () => { if (!portrait) enable.click(); };
  overgo.whileActive(() => {
    showing = true;
    return () => { showing = false; end(); };
  });
  overgo.listen(window, "pagehide", end);
  composer.input.addEventListener("keydown", interrupt);
  function begin() {
    interrupt();
    if (!showing || !enabled || !portrait || host.hidden) return;
    monitor.clear();
    const selection = portrait, spoken = composer.takeVoiceTurn();
    const controller = active = new AbortController(), { signal } = controller;
    let queue = Promise.resolve(), pending = "", listening = false;
    stop.hidden = false;
    note.textContent = "Waiting for reply…";
    function enqueue(text) {
      if (!text.trim()) return;
      // A long response can already be speaking while later tokens arrive.
      if (spoken && !listening) { listening = true; composer.listen(); }
      queue = queue.then(async () => {
        signal.throwIfAborted();
        const speech = await thread.speech();
        signal.throwIfAborted();
        if (!speech) throw new Error("No local speech recipe is available.");
        if (!selection.id) selection.id = (await overgo.api.upload("/artifacts/intake", selection.file, { signal })).id;
        signal.throwIfAborted();
        note.textContent = "Preparing speech…";
        const sound = await overgo.synthesize(speech, text, signal);
        signal.throwIfAborted();
        note.textContent = "Live avatar · speaking";
        await monitor.play(model, selection.id, sound, signal, false, note);
      }).catch(err => {
        if (signal.aborted) return;
        interrupt(); note.textContent = overgo.friendlyError(err);
      });
    }
    return {
      token(delta) {
        if (signal.aborted) return;
        pending += delta;
        // An unfinished token may still become a decimal or continue a word.
        // Keep fenced code together for the composer's spoken-text conversion.
        let start = 0;
        for (const boundary of pending.matchAll(/\n|[.!?](?=\s)/g)) {
          const end = boundary.index + 1;
          const line = pending.slice(start, end);
          if (line.split("```").length % 2 === 0) continue;
          enqueue(line);
          start = end;
        }
        pending = pending.slice(start);
      },
      finish(status) {
        if (signal.aborted) return;
        if (status !== "completed") { end(); return; }
        enqueue(pending);
        queue.then(() => {
          if (signal.aborted) return;
          active = null; stop.hidden = true;
          if (!monitor.canvas.hidden) note.textContent = "Ready";
        });
      },
    };
  }
  return { begin, interrupt, end, mode(mode) { host.hidden = mode !== "chat"; if (host.hidden) end(); } };
}
