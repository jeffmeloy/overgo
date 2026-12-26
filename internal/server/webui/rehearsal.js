import { avatarMonitor } from "/avatar.js";

// One owner per presenter card. A retake drops the provisional clip before
// starting another stream. Only Insert sends a video to artifact intake.
export function rehearsals(overgo, act) {
  const { el, api, field, action } = overgo;
  const monitor = avatarMonitor(overgo);
  let release = () => {};
  const reset = () => release();
  overgo.whileActive(() => reset);
  overgo.listen(window, "pagehide", reset);
  function card(film, saved, presenter, portrait, speech, offline) {
    reset();
    const caps = overgo.capabilities();
    if (!portrait) return null;
    if (!caps?.live_avatars?.includes(saved.avatar)) {
      return el("p", { class: "note", role: "status", "aria-label": "Offline rehearsal",
        text: "Live playback is unavailable for this presenter. " }, offline());
    }
    const local = !caps.remote && caps.modes.some(m => m.id === "chat" && m.enabled);
    const prompt = overgo.controlInput({ type: "string", label: "Rehearsal question" });
    const reply = el("p", { "aria-label": "Rehearsal reply" });
    const status = el("p", { class: "note", role: "status", "aria-label": "Rehearsal status" });
    const button = (text, onclick) => action("secondary", { text, onclick });
    const listen = button("Rehearse microphone", () => start("mic", false));
    const mic = button("Record microphone", () => start("mic", true));
    const rehearse = button("Rehearse reply", () => start("reply", false));
    const record = button("Record reply", () => start("reply", true));
    const recordedReply = overgo.controlInput({ label: "Recorded reply", attrs: { type: "file", accept: "audio/*" } });
    const use = button("Record from file", () => start("file", true));
    const stop = button("Stop rehearsal", () => {
      if (recorder) {
        const capture = recorder; recorder = null;
        finishMic(capture.stop());
      } else cancel();
    });
    const retry = button("Retake", () => start(take.source, true));
    const discard = button("Discard take", () => { take = null; cancel(); });
    const trim = label => overgo.controlInput({ label, type: "number", attrs: { class: "text", type: "number", min: 0, step: 1 } });
    const from = trim("First sample"), to = trim("End sample");
    const insert = button("Insert take", async () => {
      const current = take;
      if (!current || inserting) return;
      const start = from.valueAsNumber, end = to.valueAsNumber;
      if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || start >= end || end > current.clock.samples) {
        status.textContent = "Choose a sample range within this take."; return;
      }
      inserting = true; sync("Inserting take…");
      const done = await act(async signal => {
        const clip = await api.upload("/artifacts/intake", current.clip, { signal });
        const sound = current.sound instanceof Blob ? (await api.upload("/artifacts/intake", current.sound, { signal })).id : current.sound;
        const entry = { id: current.clock.turn_id, mode: saved.mode, speaker: presenter.id, caption: current.caption,
          clip: clip.id, sound, rate: current.clock.sample_rate, from: start, to: end };
        return api.post("/bookstudio/edit", { film, at: ["production", "rehearsals"], was: saved.rehearsals ?? null,
          to: [...(saved.rehearsals || []), entry] }, { signal });
      });
      inserting = false;
      if (done) take = null;
      sync(done ? "Take inserted." : "Insert failed. The take is still available.");
    });
    const review = el("div", {}, el("div", { class: "control-grid" }, field("First sample", from), field("End sample (exclusive)", to)),
      el("div", { class: "row" }, insert, retry, discard));
    const controls = el("div", {}, local && speech && field("Rehearsal question", prompt),
      el("div", { class: "row" }, listen, mic, local && speech && rehearse, local && speech && record),
      field("Recorded reply", recordedReply), el("div", { class: "row" }, use, offline()));
    const host = el("details", {}, el("summary", { text: "Rehearse with " + presenter.id }),
      controls, status, reply, monitor.canvas, stop, review);
    let active, recorder, finishMic, take, inserting;
    function sync(text) {
      status.textContent = text;
      controls.hidden = !!active || !!take;
      stop.hidden = !active; review.hidden = !take;
      for (const input of review.querySelectorAll("input, button")) input.disabled = !!inserting;
    }
    function cancel() {
      active?.abort(); active = null;
      recorder?.cancel(); recorder = null;
      finishMic?.(null); finishMic = null;
      monitor.clear(); sync("Mic off · not recording");
    }
    release = cancel;
    host.ontoggle = () => { if (!host.open) cancel(); };
    async function start(source, recording) {
      if (active) return;
      if (source === "reply" && !prompt.value.trim()) { prompt.focus(); sync("Enter a question first."); return; }
      const file = recordedReply.files[0];
      if (source === "file" && (!file?.size || file.size > caps.media.max_media_bytes)) {
        sync("Choose a nonempty recorded reply within the media limit."); recordedReply.focus(); return;
      }
      take = null; reply.textContent = ""; monitor.clear();
      const controller = active = new AbortController(), { signal } = controller;
      try {
        let sound;
        if (source === "file") {
          sound = file;
        } else if (source === "mic") {
          sync("Opening microphone…");
          const state = recording ? "Mic on · recording" : "Mic on · rehearsal only";
          const capture = await overgo.soundRecorder({ maxBytes: caps.media.max_media_bytes,
            onSeconds: n => { if (!signal.aborted) sync(state + " · " + n + " s"); } });
          if (signal.aborted) { capture.cancel(); return; }
          recorder = capture;
          sync(state + " · press Stop rehearsal to play");
          sound = await new Promise(resolve => { finishMic = resolve; });
          if (active === controller) finishMic = null;
        } else {
          sync(recording ? "Mic off · recording reply" : "Mic off · rehearsing without recording");
          const result = await api.post("/v1/chat/completions", { model: caps.id, max_tokens: Math.min(caps.max_output_tokens, caps.context_length || Infinity), messages: [{ role: "user", content: prompt.value }] }, { signal });
          signal.throwIfAborted();
          const text = result.choices?.[0]?.message?.content;
          if (!text) throw new Error("The model returned no spoken reply.");
          reply.textContent = text;
          const voice = {};
          if (presenter.preset) voice.voice = presenter.preset;
          if (presenter.sample) voice.reference_audio = presenter.sample;
          if (presenter.transcript && speech.controls.some(c => c.name === "reference_text")) voice.reference_text = presenter.transcript;
          sound = await overgo.synthesize(speech, text, signal, voice);
        }
        signal.throwIfAborted();
        sync(recording ? "Mic off · recording take" : "Mic off · not recording");
        const played = await monitor.play(saved.avatar, portrait, sound, signal, recording, status);
        signal.throwIfAborted();
        active = null;
        if (recording) {
          take = { ...played, source, caption: reply.textContent };
          from.value = 0; to.value = from.max = to.max = played.clock.samples;
          sync("Mic off · take ready · " + played.clock.sample_rate + " samples/s");
        } else if (played) sync("Mic off · rehearsal finished · no take recorded");
        else sync(status.textContent);
      } catch (err) {
        if (!signal.aborted) {
          cancel();
          const denied = source === "mic" && err.name === "NotAllowedError";
          sync(denied ? "Microphone access denied. Choose a recorded reply or render offline." :
            "Mic off · " + overgo.friendlyError(err));
        }
      }
    }
    sync("Mic off · not recording");
    return host;
  }
  return { reset, card };
}
