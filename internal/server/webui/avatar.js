// A browser session owns one cancellable timed stream. The speech player
// schedules each picture with its PCM, including the final short interval.
function microphoneWAV(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

export function avatarMonitor(overgo) {
  const { el, api, decodeBase64 } = overgo;
  const session = crypto.getRandomValues(new Uint32Array(4)).join("-");
  const canvas = el("canvas", { class: "live-avatar", "aria-label": "Live presenter", hidden: true });
  const brush = canvas.getContext("2d");
  function clear() {
    canvas.hidden = true;
    brush.clearRect(0, 0, canvas.width, canvas.height);
  }
  let lastLive;
  async function play(model, portrait, sound, signal, record, note, preview = false, voiceTurn) {
    const [width, height] = preview ? [192, 256] : [288, 384];
    signal.throwIfAborted();
    const done = overgo.awaited();
    // On consecutive live speech turns start the output clock as soon as
    // synthesis has begun. Never leave a cold device silent through model load.
    let player;
    const live = !!sound?.recipe;
    let pending = live, clock, clip, next = 0, sample = 0;
    // Queue only packed RGB and PCM, never slices of the SSE text.
    // 128 MiB holds the deficit of a 20 s reply at 8 fps plus a decoder
    // window, including stereo PCM at 96 kHz. Don't start a clock we
    // already know we cannot feed if a larger deficit won't fit.
    const budget = 128 * 1024 * 1024;
    let begin, failure, first, last, interval = 0, cost = 0, capacity, limit;
    const waiting = [];
    let scheduled = new Promise(resolve => { begin = resolve; });
    function buffer(frame, rgb) {
      if (!limit) {
        const now = performance.now() / 1000, fps = clock.fps;
        first ??= now;
        // Measure between burst starts, not across the rapid delivery of
        // pictures within a burst. Cover the remaining production deficit
        // plus the longest observed gap, with a second to sample cadence.
        if (last !== undefined && now - last > 1 / fps) {
          interval = Math.max(interval, now - last);
          cost = (now - first) / frame.index;
        }
        last = now;
        const deficit = (clock.frames - next) * Math.max(0, cost - 1 / fps);
        if (next === clock.frames || (live && preview ? next >= 17 : next >= Math.max(fps, (interval + deficit) * fps))) {
          // A fast producer gets the normal three seconds of read-ahead.
          // For a slower one allow exactly the lead needed at startup.
          limit = Math.min(capacity, Math.max(3 * fps, next));
          begin();
        } else if (next >= capacity) throw new Error("Avatar read-ahead exceeds the playback buffer.");
      }
      scheduled = scheduled.then(async () => {
        if (failure) return;
        signal.throwIfAborted();
        const picture = brush.createImageData(clock.width, clock.height);
        for (let i = 0, j = 0; i < rgb.length;) {
          picture.data[j++] = rgb[i++]; picture.data[j++] = rgb[i++]; picture.data[j++] = rgb[i++]; picture.data[j++] = 255;
        }
        player ??= overgo.speechPlayer(signal);
        await player.append(frame, () => {
          canvas.hidden = false;
          brush.putImageData(picture, 0, 0);
        });
      }).catch(err => { failure = err; });
      waiting.push(scheduled);
      return limit && waiting.length >= limit ? waiting.shift() : null;
    }
    try {
      const response = await api.stream("/v1/videos/generations", {
        session_id: session, model, reference_1: portrait, record,
        ...(live ? { speech: { recipe: sound.recipe, input: sound.input } } : sound instanceof Blob ? { microphone_wav: await microphoneWAV(sound) } : { driving_audio: sound }),
        width, height, prompt: "A front-facing portrait.", motion: "The presenter speaks to the camera."
      }, { signal, events: true, voiceTurn });
      const id = response.headers.get("X-Overgo-Operation");
      for await (const { event, data } of overgo.sseEvents(response)) {
        signal.throwIfAborted();
        if (event === (live ? "pending" : "created")) {
          if (!id || clock || data.turn_id !== id || data.fps !== 24 || data.width !== width || data.height !== height || ![1, 2].includes(data.channels) ||
              ![data.frames, data.fps, data.sample_rate, data.samples].every(n => Number.isSafeInteger(n) && n > 0) ||
              data.frames !== Math.ceil(data.samples * data.fps / data.sample_rate)) throw new Error("Invalid avatar clock.");
          clock = data;
          if (live && lastLive === portrait) player = overgo.speechPlayer(signal);
          const audioBytes = Math.ceil(clock.sample_rate / clock.fps) * clock.channels * Float32Array.BYTES_PER_ELEMENT;
          capacity = Math.floor(budget / (clock.width * clock.height * 3 + audioBytes));
          if (!capacity) throw new Error("Avatar frame exceeds the playback buffer.");
          canvas.width = clock.width; canvas.height = clock.height;
        } else if (event === "duration" && clock && pending) {
          if (!Number.isSafeInteger(data.samples) || data.samples <= sample || data.samples > clock.samples ||
              data.frames !== Math.ceil(data.samples * clock.fps / clock.sample_rate)) throw new Error("Invalid final speech duration.");
          clock.samples = data.samples;
          clock.frames = data.frames;
          pending = false;
        } else if (event === "frame") {
          if (!clock || data.turn_id !== id || data.index !== next || next >= clock.frames ||
              data.sample_start !== sample || data.sample_end !== (next + 1 === clock.frames ? clock.samples :
                Math.floor((next + 1) * clock.sample_rate / clock.fps))) throw new Error("Avatar frame out of sequence.");
          const rgb = decodeBase64(data.rgb24), pcm = decodeBase64(data.pcm_f32le);
          if (rgb.length !== clock.width * clock.height * 3) throw new Error("Incomplete avatar picture.");
          if (pcm.byteLength !== (data.sample_end - sample) * clock.channels * Float32Array.BYTES_PER_ELEMENT) throw new Error("Incomplete avatar audio.");
          next++; sample = data.sample_end;
          await buffer({ index: data.index, sample_start: data.sample_start, sample_end: data.sample_end,
            pcm_f32le: pcm, channels: clock.channels, sample_rate: clock.sample_rate }, rgb);
          if (failure) throw failure;
        } else if (event === "take" && record && data.turn_id === id && !clip) {
          clip = new Blob([decodeBase64(data.mp4)], { type: "video/mp4" });
        } else if (event === "completed" && clock && !pending && data.id === id && data.state === event &&
                   next === clock.frames && (!record || clip?.size)) {
          await scheduled;
          if (failure) throw failure;
          await player.drain();
          lastLive = live ? portrait : undefined;
          return { clock, clip, sound };
        } else throw new Error(data?.failure || "Avatar playback did not finish.");
      }
      throw new Error("Avatar stream disconnected.");
    } catch (err) {
      failure = err;
      begin();
      signal.throwIfAborted();
      // A failed draw must never restart speech that already played.
      if (player?.played || record || (live && !sound.fallback)) throw err;
      clear();
      note.textContent = "Video unavailable · playing speech only";
      // A pending first append can still be waiting for device output.
      // Discard that queue before starting the fallback on a fresh clock.
      await player?.close();
      signal.throwIfAborted();
      player = overgo.speechPlayer(signal);
      const recording = live ? await sound.fallback() : sound;
      await player.fallback(recording instanceof Blob ? recording : await api.blob(overgo.contentURL(recording), { signal }));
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
    change.hidden = preview.hidden = !enabled || !portrait;
    enable.setAttribute("aria-pressed", String(enabled));
    if (enabled && !portrait) file.click();
  } });
  const change = action("quiet", { text: "Change portrait", hidden: true, onclick: () => file.click() });
  const preview = action("chip", { text: "Fast preview · 192 × 256", hidden: true, "aria-pressed": "false", onclick: () => {
    preview.setAttribute("aria-pressed", String(preview.getAttribute("aria-pressed") !== "true"));
  } });
  const host = el("div", { class: "row" }, monitor.canvas, enable, change, preview, file, stop, note);
  composer.element.prepend(host);
  let enabled = false, showing = false, portrait, active;
  function interrupt() {
    if (!active) return false;
    const turn = active;
    active = null; turn.abort();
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
    change.hidden = preview.hidden = false;
    note.textContent = "Ready · use a portrait you have permission to animate";
  };
  file.oncancel = () => { if (!portrait) enable.click(); };
  overgo.whileActive(() => {
    showing = true;
    return () => { showing = false; end(); };
  });
  overgo.listen(window, "pagehide", end);
  composer.input.addEventListener("keydown", interrupt);
  function begin(spoken) {
    interrupt();
    if (!showing || !enabled || !portrait || host.hidden) return;
    monitor.clear();
    const selection = portrait;
    const fast = preview.getAttribute("aria-pressed") === "true";
    const controller = active = spoken || new AbortController(), { signal } = controller;
    signal.addEventListener("abort", () => { if (active === controller) interrupt(); }, { once: true });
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
        const synthesize = () => overgo.synthesize(speech, text, signal, undefined, spoken?.id);
        const sound = fast ? { recipe: speech.recipe, input: overgo.speechInput(speech, text), fallback: synthesize } : await synthesize();
        signal.throwIfAborted();
        note.textContent = "Live avatar · speaking";
        await monitor.play(model, selection.id, sound, signal, false, note, fast, spoken?.id);
      }).catch(err => {
        if (signal.aborted) return;
        interrupt(); note.textContent = overgo.friendlyError(err);
      });
    }
    return {
      async token(delta) {
        if (signal.aborted) return;
        pending += delta;
        // An unfinished token may still become a decimal or continue a word.
        // Keep fenced code together for the composer's spoken-text conversion.
        let start = 0;
        for (const boundary of pending.matchAll(/\n|[.!?](?=\s)/g)) {
          const end = boundary.index + 1;
          const line = pending.slice(start, end);
          if (line.split("```").length % 2 === 0) continue;
          if (!line.trim()) { start = end; continue; }
          // Keep one sentence in playback. Backpressure the response
          // reader before retaining another synthesis or portrait job.
          await queue;
          if (signal.aborted) return;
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
          active = null; spoken?.abort(); stop.hidden = true;
          if (!monitor.canvas.hidden) note.textContent = "Ready";
        });
      },
    };
  }
  return { begin, interrupt, end, mode(mode) { host.hidden = mode !== "chat"; if (host.hidden) end(); } };
}
