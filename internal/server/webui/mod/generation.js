(function () {
  "use strict";
  // The generation tab is MOSS's workbench as it is every media model's page: a model's controls and presets, a depth
  // section's preview before its run, and a run's pictures shown and compared.

  // depthPreview: a depth section's map as its run makes it, as the MOSS Ultra workflow's PreviewImage shows it, before
  // any run; offered while the page shows a depth control whose picture is chosen, the one the map is made from
  // (moss-page/faults). The estimate runs once per press, never again on its own. A map is shown only while the form
  // still asks what it was made from, the control's picture and the request's size: a change to them clears it, and an
  // answer that comes after one is not shown (SQA-493: picture A's map had stayed beside a picture B the run reads).
  function depthPreview(host, composed, overgo) {
    const { el, api } = overgo;
    const shown = el("div", { class: "depth-preview" });
    const open = overgo.action("secondary", { type: "button", text: "Preview depth map" });
    const madeFrom = () => {
      const asked = composed().input || {};
      return JSON.stringify([(asked.control || {}).picture || "", asked.width || 0, asked.height || 0, asked.canvas || null]);
    };
    let showing = null;
    open.addEventListener("click", async () => {
      open.disabled = true;
      const asked = madeFrom();
      showing = asked;
      shown.replaceChildren(el("div", { class: "note", role: "status", text: "Estimating depth…" }));
      try {
        const preview = await api.post("/generation/preview", { ...composed(), position: 0, limit: 1 });
        if (madeFrom() === asked) shown.replaceChildren(el("img", { src: overgo.contentURL(preview.output), alt: "Depth map", class: "depth-preview-image" }));
      } catch (err) {
        if (madeFrom() === asked) shown.replaceChildren(overgo.failure(err));
      } finally { open.disabled = false; }
    });
    host.replaceChildren(el("div", { class: "row" }, open), shown);
    const panel = host.parentElement;
    const picked = (control) => { try { return !!(JSON.parse(control.value || "null") || {}).picture; } catch (_) { return false; } };
    // Set only when it changes: a set queues a record for the observer below even where the value stays, which would
    // call offer again without end.
    const offer = () => {
      const control = panel.querySelector('fieldset[data-control="control"]');
      const hide = !control || !!control.closest("[hidden]") || !picked(control);
      if (host.hidden !== hide) host.hidden = hide;
      if (showing !== null && madeFrom() !== showing) {
        showing = null;
        shown.replaceChildren();
      }
    };
    new MutationObserver(offer).observe(panel, { childList: true, subtree: true, attributes: true, attributeFilter: ["hidden"] });
    for (const name of ["input", "change"]) panel.addEventListener(name, offer);
    panel.addEventListener("intake", (event) => {
      const detail = event.detail;
      if (detail && detail.media === "video" && detail.id) {
        remember(detail.id, "uploaded · " + overgo.fmt.shortID(detail.id), "video", { mime: detail.mime || "" });
      }
    });
    offer();
  }

  // heldMedia are the pictures and clips this tab's runs produced or started from, newest first, each once,
  // shared by the picture/clip workbench, A/B compare, and reuse controls.
  const heldMedia = [];
  function remember(id, label, kind, meta) {
    const mediaKind = kind || "image";
    const held = heldMedia.findIndex((item) => item.id === id);
    const existing = held >= 0 ? heldMedia.splice(held, 1)[0] : {};
    heldMedia.unshift({ ...existing, id, label, kind: mediaKind, ...(meta || {}) });
  }
  function heldByKind(kind) { return heldMedia.filter((item) => item.kind === kind); }
  window.overgo.heldMedia = () => heldMedia.map((item) => ({ ...item }));

  // abCompare: two pictures (B over A to a divide a slider moves) or two clips (side by side, in step, under one scrub
  // bar and play/pause control), sharing one component across pictures and clips (video-page/compare).
  function abCompare(overgo, a, b, kind, fixed, alignedFrom, interval) {
    const { el, contentURL } = overgo;
    const mediaKind = kind || "image";
    const items = fixed ? [] : heldByKind(mediaKind);
    const noun = mediaKind === "video" ? "clip" : "picture";
    const choose = (label, chosen) => overgo.controlInput({ type: "pick", label: label, attrs: { class: "text w-auto" } },
      ...items.map((item) => el("option", { value: item.id, text: item.label, selected: item.id === chosen })));
    const under = !fixed && choose("A " + noun, a), over = !fixed && choose("B " + noun, b);
    const selectors = fixed ? null : el("div", { class: "row" }, el("span", { class: "tag", text: "A" }), under, el("span", { class: "tag", text: "B" }), over);
    if (mediaKind !== "video") {
      const divide = overgo.controlInput({ type: "range", label: "A/B divide", attrs: { type: "range", min: "0", max: "100", value: "50", class: "ab-divide" } });
      const frame = el("div", { class: "ab-frame" });
      const cut = () => { const top = frame.querySelector(".ab-b"); if (top) top.style.clipPath = "inset(0 0 0 " + divide.value + "%)"; };
      const draw = () => {
        frame.replaceChildren(el("img", { src: contentURL(fixed ? a : under.value), alt: "A", class: "ab-a" }), el("img", { src: contentURL(fixed ? b : over.value), alt: "B", class: "ab-b" }));
        cut();
      };
      if (!fixed) { under.addEventListener("change", draw); over.addEventListener("change", draw); }
      divide.addEventListener("input", cut);
      draw();
      return el("section", { class: "ab-compare", "aria-label": "A/B compare" },
        selectors, frame, divide);
    }
    const pair = el("div", { class: "ab-clip-pair" });
    const scrub = overgo.controlInput({ type: "range", label: "Clip scrub", attrs: { type: "range", min: "0", max: "1000", value: "0", class: "ab-divide ab-scrub" } });
    const toggle = overgo.action("secondary", { type: "button", text: "Play", "aria-label": "Play or pause A/B clips" });
    let videos = [];
    // Aligned edits share a frame clock. A fragmented MP4 can start at a
    // nonzero presentation time and report a changing duration as it seeks.
    // Use elapsed time from each first frame and the composite's duration.
    const aligned = alignedFrom != null;
    const origins = new Map();
    const origin = video => origins.get(video) || 0;
    const duration = video => interval ? interval.seconds : aligned ? videos[1].duration : video.duration;
    const elapsed = video => video.currentTime - origin(video);
    const syncButton = () => {
      const playing = videos.some((video) => !video.paused);
      toggle.textContent = playing ? "Pause" : "Play";
    };
    const seekAll = fraction => {
      for (const video of videos) {
        const length = duration(video);
        if (Number.isFinite(length) && length > 0) video.currentTime = origin(video) + fraction * length;
      }
    };
    toggle.addEventListener("click", async () => {
      const playing = videos.some((video) => !video.paused);
      if (playing) {
        for (const video of videos) video.pause();
        if (aligned) videos[1].currentTime = origin(videos[1]) + elapsed(videos[0]);
      } else {
        let anchor = videos[0] ? elapsed(videos[0]) : 0;
        if (interval && (anchor >= interval.seconds || videos[1].ended)) anchor = 0;
        await Promise.all(videos.map(async video => {
          const length = duration(video);
          if (Number.isFinite(length) && length > 0) video.currentTime = origin(video) + Math.min(anchor, length);
          try { await video.play(); }
          catch (err) { if (err.name !== "NotAllowedError" && err.name !== "AbortError") throw err; }
        }));
      }
      syncButton();
    });
    scrub.addEventListener("input", () => seekAll(Number(scrub.value) / 1000));
    const makePane = (slot, id) => {
      const meta = items.find((item) => item.id === id);
      const isImage = meta && meta.mime && meta.mime.startsWith("image/");
      if (isImage) {
        return el("div", { class: "ab-clip-pane" }, el("img", { src: contentURL(id), alt: slot + " clip", class: "ab-clip-image" }));
      }
      const video = el("video", { src: contentURL(id), class: "ab-clip-video", "aria-label": slot + " clip", "data-output": id, muted: "", loop: "", playsinline: "" });
      video.muted = true; video.loop = !interval; video.playsInline = true;
      if (interval) video.addEventListener("ended", () => {
        for (const v of videos) v.pause();
        seekAll(0);
      });
      const done = overgo.awaited();
      video.addEventListener("loadeddata", () => {
        done();
        if (!aligned) return;
        origins.set(video, video.currentTime + (interval && slot === "A" ? interval.start : 0));
        if (origins.size === videos.length) {
          toggle.disabled = scrub.disabled = false;
          scrub.value = String(Math.round(alignedFrom * 1000));
          seekAll(alignedFrom);
        }
      }, { once: true });
      video.addEventListener("error", done, { once: true });
      video.addEventListener("abort", done, { once: true });
      video.addEventListener("play", syncButton);
      video.addEventListener("pause", syncButton);
      videos.push(video);
      return el("div", { class: "ab-clip-pane" }, video);
    };
    const draw = () => {
      videos = [];
      pair.replaceChildren(makePane("A", fixed ? a : under.value), makePane("B", fixed ? b : over.value));
      toggle.disabled = scrub.disabled = aligned;
      scrub.value = "0";
      if (videos[0]) {
        videos[0].addEventListener("timeupdate", () => {
          const length = duration(videos[0]);
          if (Number.isFinite(length) && length > 0) {
            scrub.value = String(Math.round(elapsed(videos[0]) / length * 1000));
          }
        });
      }
      syncButton();
    };
    if (!fixed) { under.addEventListener("change", draw); over.addEventListener("change", draw); }
    draw();
    return el("section", { class: "ab-compare", "aria-label": "A/B compare" },
      selectors, pair,
      el("div", { class: "row ab-clip-controls" }, toggle, scrub));
  }

  // Saved comparisons have exactly two slots. A live preview cannot replace either run.
  window.overgo.compareResults = (left, right, kind, alignedFrom) => abCompare(window.overgo, left, right, kind, true, alignedFrom);

  window.overgo.rtxQualities = ["clean-high", "clean-ultra", "clean-medium", "clean-low",
    "high", "ultra", "medium", "low", "bicubic"].map(q => [q, q === "bicubic" ? "Bicubic" :
      q.startsWith("clean-") ? "Clean · " + q.slice(6) : "Compressed · " + q]);

  // Defer both the editor module and source metadata until a user
  // expands a finish panel. Gallery pages can contain many thumbnails.
  window.overgo.finishPictures = function (ids) {
    const panel = this.fold(ids.length > 1 ? "Finish images" : "Finish image", false);
    panel.addEventListener("toggle", async () => {
      if (!panel.open || panel.childElementCount > 1) return;
      const loading = this.el("p", { class: "note", text: "Loading image controls…" });
      panel.append(loading);
      try {
        const { finishPictures } = await import("/still_finish.js");
        loading.remove();
        finishPictures(this, panel, ids);
      } catch (err) { loading.replaceWith(this.failure(err)); }
    });
    return panel;
  };

  // A gallery can hold many clips. Create the controls on first open and
  // bind every action to this exact take, independent of the current draft.
  window.overgo.finishClip = function (source, frames) {
    const overgo = this;
    const panel = overgo.fold("Finish clip · RTX, Kandinsky VSR or stereo", false);
    panel.addEventListener("toggle", () => {
      if (!panel.open || panel.childElementCount > 1) return;
      const { el, field, controlInput, action } = overgo;
      const pick = (label, options) => controlInput({ type: "pick", label, options });
      const strength = label => pick(label, [["", "Off"], ...[1, 2, 3, 4].map(n => [String(n), String(n)])]);
      const noise = strength("Clip noise reduction"), blur = strength("Clip deblur");
      const scale = pick("Clip scale", [["", "Original"], ["2", "2×"], ["3", "3×"], ["4", "4×"]]);
      const level = pick("Clip upscale quality", overgo.rtxQualities);
      const method = pick("Clip finishing method", [["", "NVIDIA RTX"], ["2", "Kandinsky VSR · 2×"], ["2.25", "Kandinsky VSR · 2.25×"], ["4", "Kandinsky VSR · 4×"], ["stereo", "Stereo · depth shift"]]);
      const layout = pick("Stereo layout", [["sbs", "Full side by side"], ["half-sbs", "Half side by side"], ["red-cyan", "Red / cyan glasses"]]);
      const disparity = pick("Stereo disparity", [["32", "32 px"], ["16", "16 px"], ["48", "48 px"]]);
      const convergence = controlInput({ label: "Stereo convergence", attrs: { type: "number", class: "text", min: 0, max: 1, step: "any", value: 0, required: true } });
      const stereo = [field("Layout", layout), field("Maximum shift", disparity), field("Zero-depth plane · 0 far to 1 near", convergence)];
      const cuts = controlInput({ label: "Shot cut frames", attrs: { type: "text", class: "text", placeholder: "e.g. 48, 120" } });
      const frame = (label, min, value) => controlInput({ label, attrs: { type: "number", class: "text", min, value, required: true } });
      const first = frame("Preview start frame", 0, 0), count = frame("Preview frames", 1, Math.min(frames || 12, 12));
      const rtx = [field("Noise reduction", noise), field("Deblur", blur), field("Scale", scale), field("Upscale quality", level)];
      const shots = field("New shots · first frames", cuts);
      const settings = el("div", { class: "control-grid" }, field("Method", method), ...rtx, shots, ...stereo,
        field("Start frame · from 0", first), field("Preview frames", count));
      const hint = el("p", { class: "note" });
      const button = text => action("secondary", { type: "button", text });
      const preview = button("Preview range"), save = button("Export full MP4"), cancel = button("Cancel");
      cancel.hidden = true;
      const status = el("p", { class: "note", role: "status" }), result = el("div");
      const controls = [method, cuts, scale, level, noise, blur, first, count, layout, disparity, convergence];
      const update = () => {
        const pair = method.value === "stereo";
        for (const box of stereo) box.hidden = !pair;
        for (const box of rtx) box.hidden = !!method.value;
        hint.hidden = !method.value;
        shots.hidden = pair || hint.hidden;
        const side = method.value === "4" ? 128 : 256;
        hint.textContent = pair ? "Experimental · Scans the full clip on the GPU for consistent preview depth. Motion can cause depth flicker. Reduce the shift if edges stretch." :
          "Experimental · 24 fps, " + side + "×" + side + " input. May invent details. Enter cut frames from zero, separated by commas, or leave blank for a single shot.";
        level.disabled = !scale.value;
        preview.disabled = save.disabled = !(method.value || scale.value || noise.value || blur.value);
        status.textContent = save.disabled ? "Choose an effect. The original stays available for continuation." :
          "Preview is silent. Full export keeps audio and subtitles.";
        result.replaceChildren();
      };
      settings.addEventListener("input", update);
      settings.addEventListener("change", update);
      update();
      const run = overgo.runner(preview, cancel, {
        onCancel: () => { status.textContent = "Cancelled."; },
        onError: err => { status.textContent = overgo.friendlyError(err); }
      });
      const finish = partial => run(async signal => {
        if (partial && (!first.reportValidity() || !count.reportValidity())) return;
        if (method.value === "stereo" && !convergence.reportValidity()) return;
        const ask = method.value === "stereo" ? { source, stereo: layout.value, disparity: +disparity.value, convergence: +convergence.value } :
          method.value ? { source, video_sr: +method.value, cuts: cuts.value.trim() || undefined } :
          { source, upscale: +scale.value || undefined, upscale_level: scale.value ? level.value : undefined,
          denoise: +noise.value || undefined, deblur: +blur.value || undefined };
        if (partial) { ask.from = +first.value; ask.to = ask.from + +count.value; }
        for (const input of controls) input.disabled = true;
        save.disabled = true;
        result.replaceChildren();
        status.textContent = partial ? "Preparing preview…" : "Finishing the full clip…";
        try {
          const { clip, fps, frames } = await overgo.api.post("/bookstudio/finish-clip", ask, { signal });
          signal.throwIfAborted();
          status.textContent = "A · Original   B · Finished   ·   " + frames + " frames at " + fps + " fps";
          result.append(abCompare(overgo, source, clip, "video", true, 0, { start: (ask.from || 0) / fps, seconds: frames / fps }));
          if (!partial) result.append(el("a", { href: overgo.contentURL(clip), download: "finished.mp4", text: "Download finished MP4" }));
        } finally {
          for (const input of controls) input.disabled = false;
          level.disabled = !scale.value;
          save.disabled = false;
        }
      });
      preview.onclick = () => finish(true);
      save.onclick = () => finish(false);
      panel.append(settings, hint, status, el("div", { class: "row" }, preview, save, cancel), result);
    });
    return panel;
  };

  // promptsUsed: what a run's output was made from, each value offered back to the form: for a picture, the prompt and
  // negative prompt its run published beside it (moss-prompts-used, moss-prompt-mode); for a clip, its recorded
  // request's prompt, pictures or source clip, seed and preset (video-page/made-from).
  function promptsUsed(panel, used, overgo, capability) {
    const { el, contentURL } = overgo;
    const field = (name) => [...panel.querySelectorAll("label.control")]
      .find((label) => label.querySelector("span")?.textContent === name)?.querySelector("input,select,textarea");
    const set = (input, value) => {
      if (!input) return;
      input.value = value;
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    };
    if (!capability || capability.task !== "video-gen") {
      const manual = () => set(field("prompt mode"), "text");
      const shownText = (title, text, label, name) => {
        const offer = overgo.action("secondary", { type: "button", text: label });
        offer.addEventListener("click", () => { manual(); set(field(name), text); });
        return el("div", { class: "prompt-used" }, overgo.heading("section", title), el("pre", { class: "mono", text: text || "(none)" }), offer);
      };
      return el("section", { class: "prompts-used", "aria-label": "prompts used" },
        shownText("Prompt used", used.prompt, "Use as the prompt", "prompt"),
        shownText("Negative prompt used", used.negative_prompt, "Use as the negative prompt", "negative prompt"));
    }
    const controls = capability.controls || [];
    const controlFor = (key) => controls.find((control) => control.name === key);
    const controlLabel = (key, fallback) => {
      const control = controlFor(key);
      return control ? (control.label || control.role || control.name.replace(/_/g, " ")) : fallback;
    };
    const titled = (text) => text ? text[0].toUpperCase() + text.slice(1) : "";
    const entries = [];
    const addValue = (key, title, shownValue, rawValue, offerLabel, preview) => {
      const target = controlLabel(key, key.replace(/_/g, " "));
      const offer = overgo.action("secondary", { type: "button", text: offerLabel });
      offer.addEventListener("click", () => set(field(target), String(rawValue)));
      entries.push(el("div", { class: "prompt-used", "data-made-from": key },
        overgo.heading("section", title),
        ...(preview ? [preview] : []),
        el("pre", { class: "mono", text: String(shownValue) }),
        offer));
    };
    if (used.prompt) addValue("prompt", "Prompt", used.prompt, used.prompt, "Use as the prompt");
    if (used.negative_prompt) addValue("negative_prompt", "Negative prompt", used.negative_prompt, used.negative_prompt, "Use as the negative prompt");
    const mediaKeys = [];
    for (const control of controls) {
      if (control.type === "artifact" && used[control.name]) mediaKeys.push(control.name);
    }
    for (const key of ["start_image", "end_image", "image", "source_artifact", "source_clip", "control_clip", "control_video"]) {
      if (used[key] && !mediaKeys.includes(key)) mediaKeys.push(key);
    }
    const fallbackMediaLabels = { start_image: "start picture", end_image: "end picture", image: "picture", source_artifact: "source clip", source_clip: "source clip", control_clip: "control clip", control_video: "control video" };
    for (const key of mediaKeys) {
      const control = controlFor(key);
      const label = controlLabel(key, fallbackMediaLabels[key] || key.replace(/_/g, " "));
      const isPicture = (control && control.media === "image") || key === "start_image" || key === "end_image" || key === "image";
      const preview = isPicture ? el("img", { src: contentURL(used[key]), alt: titled(label), class: "picture-thumb" }) : null;
      addValue(key, titled(label), used[key], used[key], "Use as " + label, preview);
    }
    if (used.seed !== undefined && used.seed !== null && used.seed !== "") {
      addValue("seed", "Seed", used.seed, used.seed, "Use this seed");
    }
    if (used.preset) {
      const control = controlFor("preset");
      const shownPreset = (control && control.names && control.names[used.preset]) || used.preset;
      addValue("preset", "Preset", shownPreset, used.preset, "Use this preset");
    }
    for (const camKey of ["camera_move", "camera_pose"]) {
      if (used[camKey]) {
        const control = controlFor(camKey);
        const shownMove = (control && control.names && control.names[used[camKey]]) || used[camKey];
        const title = camKey === "camera_move" ? "Camera move" : "Camera pose";
        addValue(camKey, title, shownMove, used[camKey], "Use this " + title.toLowerCase());
      }
    }
    if (used.camera_speed !== undefined && used.camera_speed !== null && used.camera_speed !== "") {
      addValue("camera_speed", "Camera speed", used.camera_speed, used.camera_speed, "Use this camera speed");
    }
    if (!entries.length) return null;
    return el("section", { class: "prompts-used", "aria-label": "What made this clip" }, ...entries);
  }

  // recordedInput reads the run's explicit request artifact from /runs?id=...
  // (resolved on the server via runrecord.ResolveRunRequest for both new and
  // legacy runs, SQA-572); none where the run has no recorded request.
  // A request kept as its digest (one above a mebibyte) names no picture, so no source is offered for it.
  async function recordedInput(completed, overgo, runDetail) {
    if (!completed.run && !runDetail) return {};
    let run = runDetail;
    if (!run) {
      try { run = await overgo.api.get("/runs?id=" + encodeURIComponent(completed.run)); }
      catch (err) { if (err.status === 404) return {}; throw err; }
    }
    return await overgo.recordedRequest(run.request, overgo.signal) || {};
  }

  // picture: a generated picture as the page shows it. One too small to be read at its own size, as a small model's is
  // (page-close/real-use: a picture a few pixels across stood as a dot), is drawn larger, each of its pixels a square.
  const smallPicture = 128;
  function picture(overgo, id, alt) {
    const shown = overgo.el("img", { src: overgo.contentURL(id), alt, class: "workbench-output" });
    shown.addEventListener("load", () => shown.classList.toggle("workbench-output-small", shown.naturalWidth < smallPicture && shown.naturalHeight < smallPicture));
    return shown;
  }

  // played: a made clip or sound as the element that plays it, named for what it is. A clip plays as it stands, over
  // and over and without its sound until a person turns that on, as a clip that is a GIF does; one too small to be
  // read at its own size is drawn larger, as a picture is (page-close/real-use: a small model's clip stood as a black
  // square a few pixels across).
  function played(overgo, kind, id) {
    const player = overgo.mediaPlayer(kind, overgo.contentURL(id));
    player.setAttribute("aria-label", kind === "video" ? "Generated clip" : "Generated sound");
    if (kind !== "video") return player;
    player.muted = true; player.loop = true; player.autoplay = true; player.playsInline = true;
    const done = overgo.awaited();
    player.addEventListener("loadeddata", done, { once: true });
    player.addEventListener("error", done, { once: true });
    player.addEventListener("abort", done, { once: true });
    player.addEventListener("loadedmetadata", () => player.classList.toggle("workbench-output-small", player.videoWidth < smallPicture && player.videoHeight < smallPicture));
    return player;
  }

  function formatSeconds(ms) {
    if (!Number.isFinite(ms) || ms <= 0) return "";
    const seconds = ms / 1000;
    return (seconds >= 10 ? seconds.toFixed(1) : seconds.toFixed(2).replace(/0$/, "")) + " s";
  }

  function clipFigureText(clip, elapsedMS) {
    const parts = [];
    if (clip && clip.width > 0 && clip.height > 0) parts.push(clip.width + "×" + clip.height);
    if (clip && clip.frames > 0) parts.push(clip.frames + (clip.frames === 1 ? " frame" : " frames"));
    if (clip && clip.fps > 0) parts.push(clip.fps + " fps");
    const elapsed = formatSeconds(elapsedMS);
    if (elapsed) parts.push(elapsed);
    return parts.join(" · ");
  }

  function liveEditCapability(workbench) {
    return (workbench && workbench.capabilities || []).find((capability) =>
      capability.task === "video-gen" && !capability.refusal &&
      (capability.controls || []).some((control) => control.name === "source_artifact" && control.type === "artifact" && control.media === "video"));
  }

  const media = (capability) => !capability?.refusal && ["image-gen", "video-gen"].includes(capability?.task);

  // A slot belongs to each preset that exposes it. The preset names, labels and
  // file kinds come from the active recipe, including slots nested in a group.
  function mediaSlots(capabilities, kind) {
    const slots = [];
    for (const capability of capabilities.filter(media)) {
      const controls = capability.controls || [];
      const preset = controls.find(c => c.name === "preset");
      for (const parent of controls) {
        const choices = (preset?.choices || []).filter(choice => preset.shows?.[choice]?.includes(parent.name));
        const governed = Object.values(preset?.shows || {}).some(names => names.includes(parent.name));
        for (const control of parent.fields || [parent]) {
          if (control.type !== "artifact" || control.media !== kind) continue;
          for (const choice of governed ? choices : [""]) {
            const label = [capability.name, preset?.names?.[choice] || choice, parent !== control && parent.label, control.label || control.name].filter(Boolean).join(" · ");
            slots.push({ capability, preset: choice, parent, control, label, shows: preset?.shows?.[choice] });
          }
        }
      }
    }
    return slots;
  }

  window.overgo.mediaSlots = mediaSlots;

  function videoTarget(workbench, name, companion) {
    const candidates = workbench.slots[name === "source_clip" ? "video" : "image"]
      .filter(slot => slot.capability.task === "video-gen" && slot.control.name === name);
    return candidates.find(slot => slot.shows?.includes(companion)) ||
      candidates.find(slot => !slot.shows && (!companion || slot.capability.controls.some(c => c.name === companion)));
  }

  function inpTarget(workbench) {
    return videoTarget(workbench, "start_image", "end_image") || videoTarget(workbench, "start_image");
  }

  function cameraTarget(workbench) {
    return videoTarget(workbench, "start_image", "camera_move");
  }

  function controlTarget(workbench) {
    return videoTarget(workbench, "source_clip", "source_clip");
  }

  function chooseSlot(workbench, slot, id) {
    frameCaptureSeq++;
    const { capability, preset, parent, control } = slot;
    const prompt = workbench.fields.get("prompt")?.input.value;
    const values = {};
    if (prompt !== undefined && capability.controls.some(c => c.name === "prompt")) values.prompt = prompt;
    if (preset) values.preset = preset;
    const same = workbench.selected() === capability && (!preset || workbench.fields.get("preset").input.value === preset);
    if (!same) {
      for (const c of capability.controls) {
        if (c.type === "artifact" || c.fields?.some(part => part.type === "artifact")) values[c.name] = "";
      }
    }
    workbench.open(capability.recipe, values);
    const field = workbench.fields.get(parent.name);
    const input = parent === control ? field.input : field.input.parts.get(control.name).input;
    const drawer = input.closest(".advanced-controls");
    if (drawer) drawer.open = true;
    if (id) {
      input.value = id;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
    return input;
  }

  function promptDrops(workbench, overgo) {
    const { controls } = workbench;
    const choices = overgo.el("div", { class: "row generation-slots", role: "group", "aria-label": "Use dropped file" });
    const onPrompt = event => event.target === workbench.fields.get("prompt")?.input && media(workbench.selected());
    controls.addEventListener("dragover", event => { if (onPrompt(event)) event.preventDefault(); });
    controls.addEventListener("drop", event => {
      if (!onPrompt(event)) return;
      const file = event.dataTransfer.files[0];
      if (!file) return;
      event.preventDefault();
      event.target.closest("label").after(choices);
      const kind = overgo.mediaKind(file.type);
      const slots = [...(workbench.slots[kind] || [])];
      if (file.type === "image/gif") slots.push(...workbench.slots.video);
      choices.replaceChildren(overgo.el("span", { class: "note", text: slots.length ? "Use " + file.name + " as" : "No active model accepts this file." }),
        ...slots.map(slot => overgo.action("chip", { text: slot.label, "data-preset": slot.preset, onclick: () => {
          choices.replaceChildren();
          chooseSlot(workbench, slot).storePicture(file);
        } })), overgo.action("quiet", { text: "Dismiss", onclick: () => choices.replaceChildren() }));
    });
  }

  // Only a retained request may be varied. The current form might now describe
  // a different model, prompt, preset or input picture.
  function resultActions(overgo, workbench, capability, kind, id, recorded) {
    const buttons = [];
    const slots = workbench.slots[kind];
    const offer = (text, slot) => {
      if (slot) buttons.push(overgo.action("secondary", { text, title: slot.label, onclick: () => chooseSlot(workbench, slot, id) }));
    };
    const same = slots.filter(slot => slot.capability.task === kind + "-gen");
    if (!workbench.studio) offer("Edit", same.find(slot => slot.control.role === "source") || same[0]);
    if (kind === "image") offer("Animate", inpTarget(workbench) || slots.find(slot => slot.capability.task === "video-gen"));
    const seed = capability?.controls?.find(c => c.role === "seed" || c.name === "seed");
    if (Object.keys(recorded).length && seed && media(capability)) buttons.push(overgo.action("secondary", { text: "Make another", title: "Repeat with a new seed", onclick: () => {
      const input = { ...recorded };
      do { input[seed.name] = crypto.getRandomValues(new Uint32Array(1))[0]; }
      while (input[seed.name] === (recorded[seed.name] ?? seed.bounds?.default ?? seed.default));
      if (workbench.restoreDraft({ recipe: capability.recipe, values: input })) workbench.submit({ capability, input });
    } }));
    return overgo.el("div", { class: "row generation-next" }, ...buttons);
  }

  // Use the run list's ordering, not artifact creation order. Two runs with
  // different settings can produce identical bytes.
  function setup(workbench, overgo, studio) {
    workbench.studio = studio;
    const { capabilities, evidence, controls, status, run } = workbench;
    const { el, api, signal, fmt } = overgo;
    const models = new Map(capabilities.filter(c => media(c) || studio?.songActions && c.task === "audio-generation" && !c.refusal).map(cap => [cap.recipe, cap]));
    workbench.slots = { image: mediaSlots(capabilities, "image"), video: mediaSlots(capabilities, "video") };
    if (!models.size) return;
    promptDrops(workbench, overgo);
    const strip = el("div", { class: "intake-strip generation-history", role: "group", "aria-label": "Generation history" });
    evidence.before(strip);
    let selection = 0, listing = 0;
    workbench.invalidate = () => { selection++; };
    for (const event of ["input", "change"]) controls.closest(".workflow-form").addEventListener(event, workbench.invalidate);
    function mark(id) {
      for (const item of strip.querySelectorAll("[data-run]")) item.setAttribute("aria-pressed", String(item.dataset.run === id));
    }
    async function recall(detail, button, picture) {
      if (run.disabled) return;
      const mine = ++selection;
      const current = () => mine === selection && !run.disabled && !signal.aborted;
      mark(detail.id);
      try {
        const values = await overgo.recordedRequest(detail.request, signal);
        if (!current()) return;
        if (!values) { status.textContent = "The request for this run was not retained."; return; }
        const capability = models.get(detail.recipe);
        const result = el("div");
        const completed = { task: capability.task, run: detail.id, outputs: detail.outputs, detail, recorded: values, picture };
        await shown(result, completed, overgo, values, capability, workbench);
        if (!current()) return;
        const focused = document.activeElement === button;
        workbench.renderOperation({ state: "completed", run: detail.id });
        if (workbench.restoreDraft({ recipe: detail.recipe, values })) status.replaceChildren("History / ", overgo.runLink(detail.id));
        evidence.replaceChildren(...result.childNodes);
        if (focused) button.focus();
      } catch (err) { if (current()) status.replaceChildren(overgo.failure(err)); }
    }
    async function load(id, cursor) {
      const mine = ++listing;
      try {
        const page = await api.get("/runs?limit=" + overgo.intakeStripLimit + (cursor ? "&cursor=" + encodeURIComponent(cursor) : ""), { signal });
        const runs = page.runs.filter(row => row.outcome === "succeeded" && row.outputs && models.has(row.recipe));
        const details = await Promise.all(runs.map(async row => {
          const detail = await api.get("/runs?id=" + encodeURIComponent(row.id), { signal });
          // The first stage of a Fantasi song stores a JSON plan under the
          // same recipe. Only finished recordings belong in the player.
          if (models.get(row.recipe).task === "audio-generation") {
            const items = await api.get("/artifacts?id=" + encodeURIComponent(detail.outputs[0]), { signal });
            if (items.artifacts?.[0]?.descriptor.media_type !== "audio/wav") return null;
          }
          return detail;
        }));
        if (signal.aborted || mine !== listing) return;
        const items = details.filter(detail => detail?.request).map(detail => {
          const cap = models.get(detail.recipe);
          const name = (cap.name || fmt.shortID(cap.recipe)) + " · " + fmt.shortID(detail.id);
          const button = overgo.action("plain", { class: "intake-thumb", "data-run": detail.id, title: name,
            "aria-label": "Restore " + name, onclick: event => recall(detail, button, event.target.dataset.picture) },
            studio ? studio.contact(detail) : cap.task === "image-gen" ? el("img", { src: overgo.contentURL(detail.outputs[0]), alt: "" }) : el("span", { text: "Clip · " + fmt.shortID(detail.id) }));
          return button;
        });
        if (cursor) strip.lastElementChild.remove();
        else strip.replaceChildren(el("span", { class: "note", text: "History" }));
        strip.append(...items);
        if (page.next) strip.append(overgo.action("quiet", { text: "Older runs", onclick: () => load(id, page.next) }));
        if (strip.children.length === 1) strip.replaceChildren();
        if (!cursor) mark(id);
      } catch (err) {
        if (!signal.aborted && listing === mine) strip.replaceChildren(el("span", { class: "note", text: overgo.friendlyError(err) }));
      }
    }
    function move(event) {
      if (run.disabled || event.isComposing || event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return;
      const prompt = workbench.fields.get("prompt")?.input;
      const typing = event.target === prompt;
      if (typing && (prompt.selectionStart !== prompt.selectionEnd ||
          (event.key === "ArrowUp" ? prompt.selectionStart !== 0 : event.key !== "ArrowDown" || prompt.selectionEnd !== prompt.value.length))) return;
      const step = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      const items = [...strip.querySelectorAll("[data-run]")];
      const at = items.indexOf(typing ? strip.querySelector('[aria-pressed="true"]') : event.target);
      const next = items[at + step];
      if (!next) return;
      event.preventDefault();
      if (!typing) next.focus();
      next.click();
    }
    strip.addEventListener("keydown", move);
    controls.addEventListener("keydown", event => { if (event.target === workbench.fields.get("prompt")?.input) move(event); });
    workbench.refreshHistory = load;
    load();
  }

  // frameCaptureSeq guards asynchronous paused-frame captures (like depthPreview's madeFrom guard):
  // any newer selection or workflow replacement advances the counter so a stale upload never overwrites it.
  let frameCaptureSeq = 0;

  const heldVideoSlotNames = ["start_image", "end_image", "source_clip", "control_clip", "source_artifact", "camera_move", "camera_speed"];

  function openVideoFromHeld(workbench, target, slotValues, keepExisting) {
    if (!workbench || !target) return;
    frameCaptureSeq++;
    const values = {};
    if (target.preset) values.preset = target.preset;
    const names = new Set((target.capability.controls || []).map((c) => c.name));
    if (!keepExisting) {
      for (const name of heldVideoSlotNames) {
        if (names.has(name) && !(name in slotValues)) values[name] = "";
      }
    }
    for (const [name, value] of Object.entries(slotValues || {})) {
      if (names.has(name)) values[name] = value;
    }
    workbench.open(target.capability.recipe, values);
  }

  async function captureClipFrame(overgo, video, note, onCaptured) {
    const asked = ++frameCaptureSeq;
    const stamp = video.currentTime.toFixed(2) + "s";
    note.textContent = "Storing frame at " + stamp + "…";
    try {
      const file = await overgo.pausedFrame(video);
      const stored = await overgo.api.upload("/artifacts/intake", file);
      remember(stored.id, "frame " + stamp + " · " + overgo.fmt.shortID(stored.id), "image");
      if (frameCaptureSeq !== asked) {
        note.textContent = "Captured frame stored, keeping your newer choice.";
        return;
      }
      note.textContent = "";
      onCaptured(stored.id);
    } catch (err) {
      if (frameCaptureSeq === asked) note.textContent = overgo.friendlyError(err);
    }
  }

  function clipFrameActions(overgo, video, workbench) {
    const inp = inpTarget(workbench);
    const cam = cameraTarget(workbench);
    if (!inp && !cam) return null;
    const { el } = overgo;
    const note = el("span", { class: "note", role: "status" });
    const buttons = [];
    if (inp) {
      buttons.push(overgo.action("secondary", {
        type: "button", text: "Use paused frame as start picture",
        onclick: () => captureClipFrame(overgo, video, note, (id) => openVideoFromHeld(workbench, inp, { start_image: id }, false)),
      }));
      if ((inp.capability.controls || []).some((c) => c.name === "end_image")) {
        buttons.push(overgo.action("secondary", {
          type: "button", text: "Use paused frame as end picture",
          onclick: () => captureClipFrame(overgo, video, note, (id) => openVideoFromHeld(workbench, inp, { end_image: id }, true)),
        }));
      }
    }
    if (cam) {
      buttons.push(overgo.action("secondary", {
        type: "button", text: "Move camera from paused frame",
        onclick: () => captureClipFrame(overgo, video, note, (id) => openVideoFromHeld(workbench, cam, { start_image: id }, false)),
      }));
    }
    return el("div", { class: "row held-clip-actions", "data-clip-frame-actions": "1" }, ...buttons, note);
  }

  function heldPicturesSection(overgo, workbench) {
    const { el, contentURL } = overgo;
    const pictures = heldByKind("image");
    const inp = inpTarget(workbench);
    const cam = cameraTarget(workbench);
    if (!pictures.length || (!inp && !cam)) return null;
    const hasEnd = inp && (inp.capability.controls || []).some((c) => c.name === "end_image");
    return el("section", { class: "held-clips", "aria-label": "Held pictures" },
      overgo.heading("section", "Held pictures"),
      el("ul", { class: "held-clips-list" },
        ...pictures.map((item) => {
          const actions = [];
          if (inp) {
            actions.push(overgo.action("secondary", {
              type: "button", text: "Make a clip from this",
              onclick: () => openVideoFromHeld(workbench, inp, { start_image: item.id }, false),
            }));
          }
          if (hasEnd) {
            actions.push(overgo.action("secondary", {
              type: "button", text: "Use as end picture",
              onclick: () => openVideoFromHeld(workbench, inp, { end_image: item.id }, true),
            }));
          }
          if (cam) {
            actions.push(overgo.action("secondary", {
              type: "button", text: "Move camera from this",
              onclick: () => openVideoFromHeld(workbench, cam, { start_image: item.id }, false),
            }));
          }
          return el("li", { class: "held-clip-item", "data-picture-id": item.id },
            el("img", { src: contentURL(item.id), alt: item.label, class: "picture-thumb" }),
            el("span", { class: "mono", text: item.label }),
            el("div", { class: "row held-clip-actions" }, ...actions));
        })));
  }

  function heldClipsSection(overgo, workbench) {
    const { el } = overgo;
    const clips = heldByKind("video");
    if (!clips.length) return null;
    const editor = liveEditCapability(workbench);
    const control = controlTarget(workbench);
    return el("section", { class: "held-clips", "aria-label": "Held clips" },
      overgo.heading("section", "Held clips"),
      el("ul", { class: "held-clips-list" },
        ...clips.map((item) => {
          const actions = [];
          if (control) {
            actions.push(overgo.action("secondary", {
              type: "button", text: "Redraw this clip",
              onclick: () => openVideoFromHeld(workbench, control, { source_clip: item.id }, false),
            }));
          }
          if (editor) {
            actions.push(overgo.action("secondary", {
              type: "button", text: "Edit this clip",
              onclick: () => { frameCaptureSeq++; workbench.open(editor.recipe, { source_artifact: item.id }); },
            }));
          }
          return el("li", { class: "held-clip-item", "data-clip-id": item.id },
            el("span", { class: "mono", text: item.label }),
            ...(item.figures ? [el("span", { class: "note", text: " · " + item.figures })] : []),
            ...(actions.length ? [el("div", { class: "row held-clip-actions" }, ...actions)] : []));
        })));
  }

  // forecastShown: a forecast drawn after the series it was asked of (page-data/forecast): the series as sent, or as
  // the run's record keeps it, which is the list alone, and then what the model gave, read from its output's JSON. The
  // model's answer is one flat list, each step its point value and then its value at each of the levels the model's
  // capability lists (page-close/real-use: a real model's ten numbers a step had been drawn as one line of ten times
  // the steps). The point values are the forecast, and the values at the lowest and the highest level the range shaded
  // behind it. A run whose model is no longer listed has no levels to read its list by, so its forecast is linked and
  // not drawn, as is a list that is not whole steps.
  async function forecastShown(host, completed, overgo, sent, capability, workbench) {
    const { el, contentURL } = overgo, outputs = completed.outputs || [];
    const input = sent || await recordedInput(completed, overgo);
    const history = Array.isArray(input) ? input : Array.isArray(input.series) ? input.series : [];
    let given = [];
    for (const id of outputs) {
      const blob = await overgo.api.blob(contentURL(id));
      if (!blob.type.startsWith("application/json")) continue;
      try { const read = JSON.parse(await blob.text()); if (Array.isArray(read) && read.every(Number.isFinite)) given = read; } catch (_) { /* an output that is no list is linked below */ }
    }
    const stored = el("div", { class: "artifact-links" }, ...outputs.map((id) => overgo.artifactLink(id, "Stored forecast")));
    const levels = capability ? capability.levels || [] : null, width = levels ? 1 + levels.length : 0;
    if (!given.length) {
      host.replaceChildren(overgo.refused("This output has no numeric forecast to display."), stored);
      return;
    }
    if (!levels || given.length % width) {
      host.replaceChildren(el("div", { class: "note", text: levels ? "The forecast's " + given.length + " numbers are not whole steps of " + width + ", so it is not drawn." : "The model this run used is no longer listed, so its forecast is not drawn." }), stored);
      return;
    }
    const at = (part) => given.filter((_, index) => index % width === part);
    const forecast = at(0), low = levels.length > 1 ? at(1) : null, high = low && at(width - 1);
    const step = overgo.controlInput({ type: "range", label: "Forecast step",
      attrs: { type: "range", min: 1, max: forecast.length, value: 1, class: "forecast-step", hidden: forecast.length === 1 } });
    const chart = overgo.viz.forecastSeries(history, forecast, { label: "The series and its forecast", low, high, step });
    const prediction = el("div", { class: "forecast-values", role: "group", "aria-label": "Selected prediction" });
    const percentile = (value) => "P" + Number((100 * value).toFixed(4));
    const range = low && percentile(levels[0]) + " – " + percentile(levels.at(-1));
    function inspect() {
      const i = Number(step.value) - 1;
      const interval = low && low[i] + " – " + high[i];
      prediction.replaceChildren(overgo.stat("Step", step.value + " of " + forecast.length), overgo.stat("Forecast", forecast[i]),
        ...(interval ? [overgo.stat(range, interval)] : []));
      step.setAttribute("aria-valuetext", "Step " + step.value + " of " + forecast.length + ", forecast " + forecast[i] + (interval ? ", " + range + " is " + interval : ""));
    }
    step.addEventListener("input", inspect);
    inspect();
    const reuse = history.length && !capability.refusal ? overgo.action("secondary", {
      text: "Reuse series", onclick: () => workbench.open(capability.recipe, { series: history }, "series"),
    }) : null;
    const result = overgo.section(forecast.length + "-step forecast", { summary: capability.name || overgo.fmt.shortID(capability.recipe) },
      el("div", { class: "forecast-key" },
        history.length ? el("span", { text: "Observed · " + history.length }) : el("span", { text: "Original series unavailable" }),
        el("span", { class: "predicted", text: "Forecast" }), low ? el("span", { class: "interval", text: range }) : null),
      chart, prediction, step,
      el("div", { class: "row" }, reuse, stored),
      el("details", { class: "forecast-guide" }, el("summary", { text: "How to read this chart" }),
        el("div", { class: "note", text: "The series, " + history.length + " numbers, and its forecast, " + forecast.length + " numbers, dashed" + (low ? ", with the range between the model's " + levels[0] + " and " + levels.at(-1) + " levels shaded." : ".") })));
    result.classList.add("forecast-result");
    host.replaceChildren(result);
  }

  // shown: a completed run's outputs, its pictures beside an A/B compare: a sharpened run's picture as drawn (A) and
  // sharpened (B), as each MOSS Ultra section's comparer shows them (moss-sharpened-pair), else its picture (B) against
  // the picture its request started from or the picture drawn before it (A); and what its picture was drawn from where
  // the run says (promptsUsed). A forecast is drawn (forecastShown), a table's predictions listed, and a clip, a sound
  // and words shown as what they are. The pictures a request started from are the
  // ones sent, not the form's as the run ends, and for a run this page did not send (followed again after a reload)
  // the ones its recorded request names (recordedInput, SQA-463).
  async function shown(host, completed, overgo, sent, capability, workbench) {
    const { el, contentURL, fmt } = overgo;
    let outputs = completed.outputs || [];
    if (completed.task === "forecast") return forecastShown(host, completed, overgo, sent, capability, workbench);
    // A table model's rows are shown with what the model gives each (page-data/table): the rows that had no answer,
    // each with the class whose score is greatest, by the class's own name where the table that made the request is
    // still the page's (tableKept), and by its number where the run is followed without it.
    if (completed.task === "tabular") {
      const input = sent || await recordedInput(completed, overgo);
      let given = null;
      for (const id of outputs) {
        const blob = await overgo.api.blob(contentURL(id));
        if (!blob.type.startsWith("application/json")) continue;
        try { const read = JSON.parse(await blob.text()); if (read && Array.isArray(read.predictions)) given = read; } catch (_) { /* an output that is no prediction is linked below */ }
      }
      const kept = tableKept && tableKept.x === JSON.stringify(input.x || null) ? tableKept : null;
      const taught = input.train_rows || 0, width = given ? given.output_dim : 0, classes = kept ? kept.classes.length : width;
      const classed = [];
      for (let row = taught; given && row < given.rows; row++) {
        const scores = given.predictions.slice(row * width, row * width + Math.max(1, Math.min(width, classes)));
        const best = scores.indexOf(Math.max(...scores));
        const said = input.task === "regression" ? String(scores[0]) : kept ? kept.classes[best] : "class " + best;
        classed.push([...(kept ? kept.asked[row - taught] : ["row " + (row + 1)]), said]);
      }
      host.replaceChildren(
        el("div", { class: "note", text: classed.length + (classed.length === 1 ? " row" : " rows") + " classed, each with what the model gives it." }),
        overgo.table([...(kept ? kept.names : ["Row"]), kept ? kept.answer : "Class"], classed),
        el("div", { class: "artifact-links" }, ...outputs.map((id) => overgo.artifactLink(id, "Stored predictions"))));
      return;
    }
    // A video run's clip plays in the workbench (an MP4 as video, a GIF as a picture) with its size, frames, rate
    // and seconds, and the workbench keeps clips newest first as it keeps pictures (video-page/player).
    if (completed.task === "video-gen") {
      let runDetail = completed.detail;
      if (!runDetail && completed.run) {
        try { runDetail = await overgo.api.get("/runs?id=" + encodeURIComponent(completed.run)); }
        catch (err) { if (err.status !== 404) throw err; }
      }
      const elapsedMS = (runDetail && runDetail.measured_ns ? Number(runDetail.measured_ns) / 1e6 : 0) || (completed.progress && completed.progress.elapsed_ms) || 0;
      const recorded = completed.recorded || await recordedInput(completed, overgo, runDetail);
      const input = sent || recorded;
      const sourceClips = [input.source_artifact, input.source_clip, input.control_clip, input.control_video].filter(Boolean);
      const priorClips = heldByKind("video");
      for (const id of sourceClips) {
        let meta = {};
        if (!heldMedia.some((item) => item.id === id && item.mime)) {
          try {
            const listed = await overgo.api.get("/artifacts?id=" + encodeURIComponent(id));
            const found = (listed.artifacts && listed.artifacts[0]) || null;
            if (found && found.descriptor && found.descriptor.media_type) meta = { mime: found.descriptor.media_type };
          } catch (err) { if (err.status !== 404) throw err; }
        }
        remember(id, "source · " + fmt.shortID(id), "video", meta);
      }
      const parts = [];
      const produced = [];
      for (const id of outputs) {
        const listed = await overgo.api.get("/artifacts?id=" + encodeURIComponent(id));
        const item = (listed.artifacts && listed.artifacts[0]) || null;
        const mime = (item && item.descriptor && item.descriptor.media_type) || "", kind = overgo.mediaKind(mime);
        const shape = (item && item.clip) || null;
        const figures = clipFigureText(shape, elapsedMS);
        const label = "run " + fmt.shortID(completed.run || id) + " · " + fmt.shortID(id);
        if (kind === "image" || kind === "video") {
          remember(id, label, "video", { mime, clip: shape, elapsed_ms: elapsedMS, figures });
          produced.push({ id, kind });
          const mediaEl = kind === "image" ? picture(overgo, id, "Generated clip") : played(overgo, "video", id);
          const figureNote = el("div", { class: "note clip-figures", "data-clip-id": id, text: figures });
          if (!shape) {
            const updateSize = (w, h) => {
              if (w > 0 && h > 0) figureNote.textContent = clipFigureText({ width: w, height: h }, elapsedMS);
            };
            if (kind === "video") mediaEl.addEventListener("loadedmetadata", () => updateSize(mediaEl.videoWidth, mediaEl.videoHeight), { once: true });
            else mediaEl.addEventListener("load", () => updateSize(mediaEl.naturalWidth, mediaEl.naturalHeight), { once: true });
          }
          const frameBar = kind === "video" ? clipFrameActions(overgo, mediaEl, workbench) : null;
          parts.push(el("div", { class: "workbench-outputs" }, mediaEl), figureNote, ...(frameBar ? [frameBar] : []));
          if (mime === "video/mp4") parts.push(overgo.finishClip(id, shape?.frames));
        } else if (mime.startsWith("text/")) {
          parts.push(el("p", { text: await (await overgo.api.blob(contentURL(id))).text() }));
        }
      }
      const last = produced[produced.length - 1];
      if (last) parts.push(resultActions(overgo, workbench, capability, "video", last.id, recorded));
      const compatible = (item) => {
        if (!last || outputs.includes(item.id)) return false;
        const itemKind = item.mime && item.mime.startsWith("image/") ? "image" : "video";
        return itemKind === last.kind;
      };
      const sourceMatch = sourceClips.find((id) => !outputs.includes(id));
      const beforeClip = priorClips.find(compatible);
      const compareA = sourceMatch || (beforeClip && beforeClip.id);
      const compare = compareA && last ? abCompare(overgo, compareA, last.id, "video") : null;
      const made = promptsUsed(workbench.controls, input, overgo, capability || { task: "video-gen", controls: [] });
      const held = heldClipsSection(overgo, workbench);
      const heldPics = heldPicturesSection(overgo, workbench);
      host.replaceChildren(...parts, ...(made ? [made] : []), ...(compare ? [compare] : []), ...(held ? [held] : []), ...(heldPics ? [heldPics] : []), el("div", { class: "artifact-links" }, ...outputs.map((id) => overgo.artifactLink(id))));
      return;
    }
    // A clip, a recording and an answer in words are each shown as what they are, where a made clip had stood as a
    // link to it (page-close/real-use): a GIF as a picture, a video and a sound played, words as words. What the store
    // says an output is decides, and each stored output is linked beneath.
    if (completed.task !== "image-gen") {
      const parts = [];
      for (const id of outputs) {
        const listed = await overgo.api.get("/artifacts?id=" + encodeURIComponent(id));
        const mime = (listed.artifacts && listed.artifacts[0] && listed.artifacts[0].descriptor.media_type) || "", kind = overgo.mediaKind(mime);
        if (kind === "image") parts.push(picture(overgo, id, "Generated clip"));
        else if (kind !== "document") {
          parts.push(el("div", { class: "workbench-outputs" }, played(overgo, kind, id)));
          if (kind === "audio" && workbench.studio?.songActions) parts.push(workbench.studio.songActions(id));
        }
        else if (mime.startsWith("text/")) parts.push(el("p", { text: await (await overgo.api.blob(contentURL(id))).text() }));
      }
      host.replaceChildren(...parts, el("div", { class: "artifact-links" }, ...outputs.map((id) => overgo.artifactLink(id))));
      return;
    }
    // A run's outputs are its pictures and, where it says what they were drawn from, that document.
    const fetched = await Promise.all(outputs.map(async (id) => ({ id, blob: await overgo.api.blob(contentURL(id)) })));
    const drawnFrom = fetched.find((output) => output.blob.type.includes("json"));
    const used = drawnFrom ? JSON.parse(await drawnFrom.blob.text()) : null;
    outputs = fetched.filter((output) => output !== drawnFrom).map((output) => output.id);
    const recorded = completed.recorded || await recordedInput(completed, overgo);
    const input = sent || recorded;
    const started = [input.image, input.control && input.control.picture].filter(Boolean);
    const pictures = heldByKind("image");
    const before = pictures.find((picture) => !outputs.includes(picture.id) && !started.includes(picture.id));
    for (const id of started) remember(id, "started from · " + fmt.shortID(id), "image");
    // A sharpened run's outputs are its picture as drawn, then sharpened (moss-sharpened-pair).
    const paired = outputs.length === 2;
    // Stored run records sort IDs, so only the live pair has a known finishing order.
    const roles = paired && !completed.detail ? ["drawn · ", "sharpened · "] : ["", ""];
    for (const [index, id] of [...outputs.entries()].reverse()) remember(id, roles[index] + "run " + fmt.shortID(completed.run || id) + " · " + fmt.shortID(id), "image");
    const a = paired ? outputs[0] : started[0] || (before && before.id);
    const heldPics = heldPicturesSection(overgo, workbench);
    host.replaceChildren(
      el("div", { class: "workbench-outputs" }, ...outputs.map((id) => picture(overgo, id, "Generated picture"))),
      ...(outputs.length ? [overgo.finishPictures(outputs)] : []),
      ...(outputs.length && workbench.studio ? [workbench.studio.imageActions(outputs, recorded, capability, completed.picture)] : []),
      ...(outputs.length ? [resultActions(overgo, workbench, capability, "image", outputs.at(-1), recorded)] : []),
      ...(used ? [promptsUsed(workbench.controls, used, overgo)] : []),
      ...(a && outputs.length ? [abCompare(overgo, a, outputs[outputs.length - 1])] : []),
      ...(heldPics ? [heldPics] : []));
  }

  // tableAssist: a table model's request is its cells as one list of numbers, its answers as another and three
  // counts, which nobody types (page-data/table). A person pastes the table, its first row the columns' names, and
  // chooses the column to class: the rows that hold an answer there teach the model, and come first, and the rows
  // that hold none are the ones classed. A column of words is a column of categories, each word its number, and an
  // empty number is zero. The request's controls are filled from the table and stay to be read and changed. What the
  // numbers stood for is kept (tableKept) for the result, which names each row's class as the table named it.
  let tableKept = null;
  function tableAssist(capability, fields, overgo) {
    if (capability.task !== "tabular") return null;
    const { el } = overgo;
    const box = overgo.controlInput({ type: "prose", label: "Table to class", rows: 6, placeholder: "Paste a table: its first row names the columns, with commas between cells. Leave the answer empty in the rows to be classed." });
    const answer = overgo.controlInput({ type: "pick", label: "Column to class", options: [] });
    const note = el("span", { class: "note", role: "status" });
    const fill = () => {
      const rows = overgo.csvRows(box.value).filter((row) => row.some((cell) => cell.trim() !== ""));
      const names = rows[0] || [], body = rows.slice(1), chosen = answer.value;
      answer.replaceChildren(...names.map((name, index) => el("option", { value: String(index), text: name })));
      answer.value = chosen !== "" && Number(chosen) < names.length ? chosen : String(Math.max(0, names.length - 1));
      const at = Number(answer.value), cell = (row, index) => (row[index] || "").trim();
      const known = body.filter((row) => cell(row, at) !== ""), asked = body.filter((row) => cell(row, at) === "");
      if (names.length < 2 || !known.length || !asked.length) {
        note.textContent = body.length ? "The table needs rows with an answer in the column to class, and rows without one." : "";
        return;
      }
      const ordered = [...known, ...asked], features = names.map((_, index) => index).filter((index) => index !== at);
      const classes = [...new Set(known.map((row) => cell(row, at)))], categorical = [];
      const columns = features.map((index, place) => {
        const cells = ordered.map((row) => cell(row, index));
        if (cells.every((held) => Number.isFinite(Number(held)))) return cells.map(Number);
        categorical.push(place);
        const words = [...new Set(cells)];
        return cells.map((held) => words.indexOf(held));
      });
      const x = ordered.flatMap((_, row) => columns.map((column) => column[row]));
      const y = ordered.map((row, index) => (index < known.length ? classes.indexOf(cell(row, at)) : 0));
      overgo.rememberedControls.apply(fields, { task: "classification", x, y, rows: ordered.length, cols: features.length, train_rows: known.length, categorical_columns: categorical });
      tableKept = { x: JSON.stringify(x), names: features.map((index) => names[index]), answer: names[at], classes, asked: asked.map((row) => features.map((index) => cell(row, index))) };
      note.textContent = known.length + (known.length === 1 ? " row teaches" : " rows teach") + " the model, and " + asked.length + (asked.length === 1 ? " row is" : " rows are") + " classed among " + classes.join(", ") + ".";
    };
    box.addEventListener("input", fill);
    answer.addEventListener("change", fill);
    return el("fieldset", { class: "control-group", "data-control": "table" }, el("legend", { text: "Table" }), box,
      el("label", { class: "control" }, el("span", { text: "Column to class" }), answer), note);
  }

  window.overgo.workflowWorkspace({ id: "generation", scope: "generation", media, setup, preview: depthPreview, renderEvidence: shown, assist: tableAssist });
})();
