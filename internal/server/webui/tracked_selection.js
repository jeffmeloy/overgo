import { studioMenu } from "./studio_navigation.js";
import { alternateTakes } from "./alternate_takes.js";
import { stillMask } from "./still_mask.js";
import { finishStill } from "./still_finish.js";

// A mask belongs to the source, even when a take is trimmed, moved or
// replaced. The editor works in milliseconds. Only the saved record uses
// fractions of source time, so it doesn't depend on the timeline clock.
export function trackedSelection(overgo, controls) {
  const { part, card, grid, pick, button, edit } = controls;
  const { el, field, controlInput, api, contentURL } = overgo;
  let project, primary, current, open, revision, preview;
  const reset = () => preview?.clear();
  overgo.whileActive(() => reset);
  const section = part((id, sources, production, uses, portraits = {}, reviewed, characters) => {
    const { selections: saved = [], alternates = [], still, footage } = production;
    const picture = still || footage;
    if (project !== id || primary !== picture) { project = id; current = primary = picture; }
    const options = new Map();
    for (const s of [...saved, ...sources]) if (!options.has(s.source)) options.set(s.source, s);
    const choices = [["", "Choose a take or upload a file"], ...[...options].map(([key, s]) =>
      [key, (s.keys ? "Saved · " : "") + s.label])];
    const menu = studioMenu(overgo, "Selection source", choices);
    const file = controlInput({ type: "file", label: "Selection file", attrs: { type: "file", accept: "image/png,image/jpeg,video/mp4" } });
    const editor = el("div"), status = el("p", { class: "note", role: "status", "aria-label": "Selection status" });
    const alternate = el("div");
    function choose(key) {
      reset();
      preview = null;
      for (const player of section.host.querySelectorAll("video")) player.pause();
      alternate.replaceChildren();
      alternate.hidden = false;
      menu.reveal(key);
      current = key;
      editor.replaceChildren();
      status.textContent = "";
      const s = options.get(key);
      if (!s) return;
      const source = el(s.still ? "img" : "video", { src: contentURL(key), "aria-label": "Selection picture",
        alt: s.still && s.label, playsinline: true });
      if (!s.still) source.muted = true;
      const display = el("div", { class: "studio-monitor" }, source);
      const reference = el("div", { class: "studio-stage", hidden: true });
      editor.append(el("div", { class: "studio-still" }, display, reference));
      let pinned;
      function pin(asset) {
        if (asset === pinned) return;
        pinned = asset;
        reference.replaceChildren();
        reference.hidden = !asset;
        if (!asset) return;
        const file = asset instanceof File;
        const url = file ? URL.createObjectURL(asset) : contentURL(asset);
        const img = el("img", { src: url, alt: "Replacement reference", "aria-label": "Pinned reference" });
        img.onload = img.onerror = e => {
          if (file) URL.revokeObjectURL(url);
          if (e.type === "error" && img.isConnected) reference.replaceChildren("Cannot open the reference picture.");
        };
        reference.append(img);
      }
      source.onerror = () => { status.textContent = "Cannot open this picture. Choose a PNG, JPEG or a playable MP4."; };
      source.addEventListener(s.still ? "load" : "loadeddata", () => {
        const save = async selection => {
          const next = saved.filter(item => item.source !== key);
          if (selection) next.unshift(selection);
          // A crop or a new import may have replaced the source while this
          // canvas was open. Include it in the optimistic check.
          if (key === still || key === footage) return edit(["production"], { ...production, selections: next.length ? next : undefined }, production);
          return edit(["production", "selections"], next.length ? next : null, saved.length ? saved : null);
        };
        if (!source.isConnected) return;
        if (key === still) alternate.append(finishStill(overgo, controls, id, production, characters));
        const { still: mask, jumpToStart } = maskEditor(s, source, display, editor, status, save, alternate, pin, reviewed);
        const canvas = s.still && key === still;
        if (s.keys || canvas) {
          preview = alternateTakes(overgo, controls, {
            selection: s, canvas, picture: source, options, shots: uses.filter(u => u.sources.includes(key)).map(u => u.shot),
            production, film: id, revision: reviewed, portraits, save, pin, useLayer: mask?.useLayer, point: mask?.point,
            paintMask: (canvas, at) => drawMask(canvas, maskAt(s.keys, at), .4)
          });
          alternate.append(preview.host);
        } else {
          for (const a of alternates) {
            if (a.source === key && a.inputs?.mask) alternate.append(button("Restore mask from " + a.name, () => save(a.inputs.mask)));
          }
        }
        // Both editors read the clip's original presentation time before
        // the mask scrubber seeks to the first saved key.
        jumpToStart();
      }, { once: true });
    }
    open = key => { choose(key); menu.scrollIntoView({ block: "start" }); };
    menu.onchange = () => { file.value = ""; choose(menu.value); };
    file.onchange = async () => {
      const picked = file.files[0];
      if (!picked) return;
      try {
        status.textContent = "Opening " + picked.name + "…";
        const stored = await api.upload("/artifacts/intake", picked);
        if (picked !== file.files[0] || !file.isConnected) return;
        if (!options.has(stored.id)) {
          options.set(stored.id, { source: stored.id, label: picked.name, still: picked.type.startsWith("image/") });
          choices.push([stored.id, picked.name]);
        }
        choose(stored.id);
      } catch (err) { status.textContent = overgo.friendlyError(err); }
    };
    choose(options.has(current) ? current : picture || saved[0]?.source || "");
    return [card("Timeline · Tracked selection", grid(field("Selection source", menu), field("Open a still or MP4", file)), editor, status), alternate];
  });
  return {
    host: section.host, open: key => open(key), reset,
    show(film) {
      if (revision !== film.revision) reset();
      revision = film.revision;
      const sources = [], uses = [];
      const { selections, alternates } = film.production;
      for (const a of alternates || []) {
        const original = selections?.find(s => s.source === a.source) || a.inputs?.mask;
        if (a.inputs) sources.push({ source: a.source, label: original?.label || "Original", still: original?.still ?? true });
        if (original || a.kind === "still") sources.push({ source: a.picture, label: a.name + " · " + a.kind, still: original?.still ?? true });
      }
      if (film.production.still) sources.push({ source: film.production.still, label: "Project image", still: true });
      if (film.production.footage) sources.push({ source: film.production.footage, label: "Project footage" });
      for (const s of film.screens || []) {
        const source = s.original_clip || s.clip;
        if (source) sources.push({ source, label: s.shot + " · " + (s.caption || s.speaker || "Timeline") });
        uses.push({ shot: s.shot, sources: [source, ...(s.pictures || []).map(c => c.original || c.picture)] });
      }
      for (const [shot, takes] of Object.entries(film.takes || {})) {
        takes.forEach((take, i) => sources.push({ source: take.clip, label: shot + " · Take " + (i + 1) }));
      }
      for (const [key, made] of Object.entries(film.made || {})) {
        if (key.startsWith("picture/")) sources.push({ source: made.file, label: key, still: true });
      }
      const characters = (film.script.characters || []).flatMap(who => who.outfits?.length ?
        who.outfits.map(o => [controls.outfitKey(who.id, o.name), who.name + " · " + o.name]) :
        [[controls.outfitKey(who.id), who.name]]);
      section.show(film.id, sources, film.production, uses, film.portraits, revision, characters);
    }
  };

  function maskEditor(s, source, display, editor, status, save, alternate, pin, reviewed) {
    const width = source.naturalWidth || source.videoWidth, height = source.naturalHeight || source.videoHeight;
    const origin = source.currentTime;
    const duration = s.still ? 1 : Math.round(source.duration * 1000);
    const millis = fraction => Math.round(fraction * duration);
    const seconds = ms => (ms / 1000).toFixed(3);
    const keys = (s.keys || []).map(k => ({ ...k, at: millis(k.at) }));
    const canvas = el("canvas", { width, height, "aria-label": "Selection mask", class: "studio-mask" });
    display.style.aspectRatio = width + " / " + height;
    display.append(canvas);
    const input = (label, type, min, max, value, step = 1) => controlInput({ label, type, attrs: { type, min, max, step, value } });
    const range = (label, value) => input(label, "number", 0, duration / 1000, seconds(millis(value)), 0.001);
    const from = range("Selection in", s.from ?? 0), to = range("Selection out", s.to ?? 1);
    const start = () => Math.round(from.valueAsNumber * 1000), end = () => Math.round(to.valueAsNumber * 1000);
    const seek = input("Scrub selection", "range", 0, duration - 1, start());
    const time = el("output", { "aria-label": "Selection time" });
    const tool = controlInput({ label: "Mask tool", ...pick(["Box", "Move", "Paint", "Erase", ...(s.still ?
      ["Ellipse", "Polygon", "Lasso", "Depth", "Pan"] : ["Protect", "Move foreground"])]) });
    const subtract = s.still && controlInput({ label: "Subtract shape", attrs: { type: "checkbox" } });
    const size = input("Brush size", "range", 1, 100, 5);
    const markers = el("div", { class: "row my-s2" });
    const row = (...items) => el("div", { class: "row my-s2" }, ...items);
    let at = start(), drag, pan, polygon;
    const still = s.still && stillMask(overgo, controls, { s, source, display, canvas, editor, status, keys, draw, dirty, input, row, pin });
    const inside = () => at >= start() && at < end();
    const clear = !still && button("Clear protection", () => change({ at, strokes: layers(maskAt(keys, at))[0] }));
    const highlight = !still && controlInput({ label: "Show foreground", attrs: { type: "checkbox" } });
    function draw(strokes = maskAt(keys, at)) {
      time.textContent = seconds(at) + " s" + (inside() ? "" : " · Outside range");
      drawMask(canvas, inside() ? strokes : [], 1, highlight.checked && source.paused, still?.layer);
      if (still) still.finish(!!drag);
      else clear.disabled = !inside() || strokes.at(-1)?.tool !== "protect";
    }
    function jump(ms) {
      source.pause?.();
      seek.value = ms;
      at = seek.valueAsNumber;
      if (!s.still) source.currentTime = origin + at / 1000;
      draw();
    }
    function list() {
      markers.replaceChildren(...keys.map(k => button(seconds(k.at) + " s" +
        (k.occluded ? " · Hidden" : k.strokes.at(-1).tool === "protect" ? " · Protected" : ""), () => jump(k.at), "chip")));
    }
    function dirty() {
      polygon = null;
      reset();
      if (!still) pin();
      alternate.hidden = true;
      status.textContent = "Unsaved selection";
    }
    function change(key) {
      source.pause?.();
      if (still) still.before(key);
      const i = keys.findIndex(k => k.at === at);
      if (i >= 0) keys.splice(i, 1);
      if (key) { keys.push(key); keys.sort((a, b) => a.at - b.at); }
      if (still) return still.refresh();
      list();
      draw();
      dirty();
    }
    const point = e => {
      const b = canvas.getBoundingClientRect();
      const x = clamp((e.clientX - b.left) / b.width), y = clamp((e.clientY - b.top) / b.height);
      return still ? still.point(x, y) : { x, y };
    };
    const close = still && button("Close polygon", () => {
      if (!polygon || polygon.points.length < 3) { status.textContent = "Place at least three vertices."; return; }
      const strokes = [...maskAt(keys, at), polygon];
      polygon = null;
      change({ at, strokes });
    });
    if (still) {
      const shapes = row(field("Subtract shape", subtract), close);
      tool.onchange = () => {
        if (polygon) status.textContent = "Polygon cancelled.";
        polygon = null;
        shapes.hidden = !["Ellipse", "Polygon", "Lasso"].includes(tool.value);
        close.hidden = tool.value !== "Polygon";
        draw();
      };
      subtract.onchange = tool.onchange;
      shapes.hidden = true;
      editor.append(shapes);
    }
    canvas.onpointerdown = e => {
      if (drag || pan || e.button !== 0) return;
      source.pause?.();
      if (!inside()) { status.textContent = "Move inside the selection range first."; return; }
      let mode = tool.value.toLowerCase();
      const [base, foreground] = layers(maskAt(keys, at));
      const shape = ["polygon", "ellipse", "lasso"].includes(mode);
      if (!base.length && !["paint", "box", "pan", "depth"].includes(mode) && !(still?.layer && mode === "erase") &&
          !(shape && (!subtract.checked || still.layer))) {
        status.textContent = "Draw a box or paint a mask first."; return;
      }
      if (mode === "move foreground" && !foreground.length) { status.textContent = "Use Protect to mark the foreground first."; return; }
      if (e.isPrimary) canvas.setPointerCapture(e.pointerId);
      if (mode === "pan") { pan = still.pan(e); return; }
      if (still && still.state.inverted) {
        if (mode === "paint") mode = "erase";
        else if (mode === "erase") mode = "paint";
      }
      const p = point(e);
      if (mode === "polygon") {
        polygon ??= { tool: "polygon", points: [], subtract: subtract.checked !== still.state.inverted };
        polygon.points.push(p);
        draw([...base, polygon]);
        status.textContent = polygon.points.length + " vertices · Click to add a vertex, then close the polygon.";
        return;
      }
      const stroke = shape ? { tool: "polygon", points: [p], subtract: subtract.checked !== still.state.inverted } :
        { tool: mode, width: size.valueAsNumber / 100, points: [p] };
      drag = (event, release) => {
        const q = point(event);
        if (mode === "depth") {
          if (release) {
            still.depth(p, q);
            return null;
          }
          return [...base, { tool: "paint", points: [p, q], width: 2 / Math.min(width, height) }];
        }
        if (mode === "ellipse") return [...base, { tool: mode, subtract: stroke.subtract, points: [
          { x: Math.min(p.x, q.x), y: Math.min(p.y, q.y) },
          { x: Math.max(p.x, q.x), y: Math.max(p.y, q.y) }] }];
        if (mode === "box") return [{ tool: mode, points: [
          { x: Math.min(p.x, q.x), y: Math.min(p.y, q.y) },
          { x: Math.max(p.x, q.x), y: Math.max(p.y, q.y) }] }, ...foreground];
        if (mode === "move") return [...translate(base, q.x - p.x, q.y - p.y), ...foreground];
        if (mode === "move foreground") return [...base, ...translate(foreground, q.x - p.x, q.y - p.y)];
        const last = stroke.points.at(-1);
        if (q.x !== last.x || q.y !== last.y) stroke.points.push(q);
        return mode === "protect" ? [...base, ...foreground, stroke] : [...base, stroke, ...foreground];
      };
    };
    canvas.onpointermove = e => { if (pan) pan(e); else if (drag) draw(drag(e)); };
    canvas.onpointercancel = () => { drag = pan = null; draw(); };
    canvas.onpointerup = e => {
      if (pan) { pan(e); pan = null; return; }
      if (!drag) return;
      const strokes = drag(e, true);
      drag = null;
      if (!strokes) { draw(); return; }
      const flat = ({ points: [p, q] }) => p.x === q.x || p.y === q.y;
      if (strokes.some(s => s.tool === "polygon" && s.points.length < 3 || s.tool === "ellipse" && flat(s))) {
        status.textContent = "Drag across the area of the shape.";
        draw();
      } else if (strokes[0].tool === "box" && flat(strokes[0])) {
        status.textContent = "Drag across the subject, or use Paint for a single dab.";
        draw();
      } else change({ at, strokes });
    };
    seek.oninput = () => jump(seek.valueAsNumber);
    function rangeChanged() {
      jump(at);
      dirty();
    }
    from.onchange = to.onchange = rangeChanged;
    if (!s.still) {
      highlight.onchange = () => draw();
      const play = button("Review selection", () => {
        if (!source.paused) { source.pause(); return; }
        if (!inside()) jump(start());
        status.textContent = "";
        source.play().catch(err => { status.textContent = overgo.friendlyError(err); });
      });
      let callback;
      source.onpause = () => {
        source.cancelVideoFrameCallback(callback);
        play.textContent = "Review selection";
        draw();
      };
      source.onplay = () => {
        play.textContent = "Pause review";
        const changed = watchPicture(source, canvas);
        const frame = (_, { mediaTime }) => {
          if (source.paused) return;
          at = Math.round((mediaTime - origin) * 1000);
          if (at >= end()) { jump(start()); return; }
          seek.value = at;
          draw();
          if (changed()) {
            jump(at);
            status.textContent = "Picture changed. Check the mask, correct it or mark the subject hidden.";
            return;
          }
          callback = source.requestVideoFrameCallback(frame);
        };
        callback = source.requestVideoFrameCallback(frame);
      };
      editor.append(seek, row(play, time, button("Set selection in", () => { from.value = seconds(at); rangeChanged(); }),
        button("Set selection out", () => { to.value = seconds(at + 1); rangeChanged(); })),
        grid(field("In (s)", from), field("Out (s)", to)), markers);
    }
    const commit = button("Save selection", async () => {
      source.pause?.();
      if (polygon) { status.textContent = "Close the polygon or choose another tool first."; return; }
      if (!(start() >= 0 && start() < end() && end() <= duration) || keys.some(k => k.at < start() || k.at >= end())) {
        status.textContent = "Choose a range within the source containing every keyframe."; return;
      }
      if (!still?.layer && !keys.some(k => k.strokes)) { status.textContent = "Draw a visible mask first."; return; }
      if (still?.pending) { status.textContent = "Wait for the mask or reference to open."; return; }
      commit.disabled = true;
      const saved = await save({ source: s.source, label: s.label, still: s.still, from: start() / duration, to: end() / duration,
        ...still?.state, keys: keys.map(k => ({ ...k, at: k.at / duration })) });
      if (saved && saved.revision !== reviewed) {
        // Only the refreshed editor knows the new revision and mask.
        alternate.hidden = true;
        status.textContent = "Opening saved selection…";
        return;
      }
      if (saved) { alternate.hidden = false; status.textContent = "Selection saved."; }
      commit.disabled = false;
    }, "primary");
    editor.append(el("p", { class: "note", text: "Drag a box or paint the subject. Paint adds to the mask and Erase removes from it." +
      (s.still ? " Drag a line across the subject with Depth to replace the mask with a connected depth range." :
        " Scrub and move or redraw to add keyframes. Mark hidden until the subject reappears. Review pauses on abrupt changes.") }),
      !s.still && el("p", { class: "note", text: "Manual tracking · Studio interpolates between keyframes. Assisted tracking requires a verified local model." }),
      grid(field("Mask tool", tool), field("Brush size (%)", size)),
      !s.still && row(field("Show foreground", highlight), clear,
        el("span", { class: "note", text: "Protect keeps pixels unchanged even under paint. Show them in amber while paused, or use Move foreground to follow them." })),
      row(!s.still && button("Mark hidden", () => { if (inside()) change({ at, occluded: true }); }),
        button(s.still ? "Clear mask" : "Remove keyframe", () => { polygon = null; change(null); }), commit,
        s.keys && button("Delete selection", () => save(null), "danger")));
    if (s.keys) status.textContent = "Selection saved.";
    if (!still) list();
    return { still, jumpToStart: () => jump(at) };
  }
}

function drawMask(canvas, strokes, opacity = 1, highlight = false, layer) {
  const { width, height } = canvas, brush = canvas.getContext("2d");
  brush.clearRect(0, 0, width, height);
  if (layer) brush.putImageData(layer, 0, 0);
  brush.fillStyle = brush.strokeStyle = "#00e0cf";
  brush.lineCap = brush.lineJoin = "round";
  for (const stroke of strokes) {
    const [p, q] = stroke.points;
    const remove = stroke.subtract || stroke.tool === "erase" || stroke.tool === "protect" && !highlight;
    if (stroke.tool === "protect" && highlight) brush.fillStyle = brush.strokeStyle = "#ffa800";
    brush.globalAlpha = remove ? 1 : opacity;
    brush.globalCompositeOperation = remove ? "destination-out" : "source-over";
    if (stroke.tool === "box") {
      brush.fillRect(p.x * width, p.y * height, (q.x - p.x) * width, (q.y - p.y) * height);
    } else if (stroke.tool === "ellipse") {
      brush.beginPath();
      brush.ellipse((p.x + q.x) * width / 2, (p.y + q.y) * height / 2, (q.x - p.x) * width / 2,
        (q.y - p.y) * height / 2, 0, 0, 2 * Math.PI);
      brush.fill();
    } else if (stroke.tool === "polygon") {
      brush.beginPath();
      brush.moveTo(p.x * width, p.y * height);
      for (const v of stroke.points) brush.lineTo(v.x * width, v.y * height);
      if (stroke.points.length >= 3) brush.fill("evenodd");
      else {
        brush.lineWidth = 2;
        brush.lineTo(p.x * width, p.y * height);
        brush.stroke();
      }
    } else {
      brush.lineWidth = stroke.width * Math.min(width, height);
      brush.beginPath();
      if (!q) {
        brush.arc(p.x * width, p.y * height, brush.lineWidth / 2, 0, 2 * Math.PI);
        brush.fill();
      } else {
        brush.moveTo(p.x * width, p.y * height);
        for (const v of stroke.points) brush.lineTo(v.x * width, v.y * height);
        brush.stroke();
      }
    }
  }
}

const clamp = v => Math.max(0, Math.min(1, v));
function translate(strokes, x, y) {
  return strokes.map(s => ({ ...s, points: s.points.map(p => ({ x: clamp(p.x + x), y: clamp(p.y + y) })) }));
}

// Protection is always applied last. Each layer travels with its own first
// stroke until another visible pose takes over, never across an occlusion.
function layers(strokes) {
  const at = strokes.findIndex(s => s.tool === "protect");
  return at < 0 ? [strokes, []] : [strokes.slice(0, at), strokes.slice(at)];
}

function maskAt(keys, at) {
  const i = keys.findLastIndex(k => k.at <= at);
  const a = keys[i], b = keys[i + 1];
  if (!a?.strokes) return [];
  if (!b?.strokes || at === a.at) return a.strokes;
  const f = (at - a.at) / (b.at - a.at);
  const [subject, foreground] = layers(a.strokes), [next, cover] = layers(b.strokes);
  function between(strokes, target) {
    if (!strokes.length || !target.length) return strokes;
    const p = strokes[0].points[0], q = target[0].points[0];
    return translate(strokes, (q.x - p.x) * f, (q.y - p.y) * f);
  }
  const result = between(subject, next);
  if (subject[0].tool === "box" && next[0].tool === "box") {
    const r = subject[0].points[1], s = next[0].points[1];
    result[0].points[1] = { x: r.x + (s.x - r.x) * f, y: r.y + (s.y - r.y) * f };
  }
  return result.concat(between(foreground, cover));
}

// Compare consecutive pictures and the colour under the moving selection.
// A jump of a quarter of the RGB range is a prompt to review, never a change
// to the saved path. Use a small copy rather than reading back full HD frames.
function watchPicture(source, mask) {
  const buffer = document.createElement("canvas");
  buffer.width = Math.min(128, mask.width);
  buffer.height = Math.min(128, mask.height);
  const { width, height } = buffer, brush = buffer.getContext("2d", { willReadFrequently: true });
  function pixels(image) {
    brush.clearRect(0, 0, width, height);
    brush.drawImage(image, 0, 0, width, height);
    return brush.getImageData(0, 0, width, height).data;
  }
  let previous, colour;
  return () => {
    const frame = pixels(source), selection = pixels(mask);
    const mean = [0, 0, 0];
    let count = 0, change = 0;
    for (let i = 0; i < frame.length; i += 4) {
      const selected = selection[i + 3] > 0;
      if (selected) count++;
      for (let c = 0; c < 3; c++) {
        if (selected) mean[c] += frame[i + c];
        if (previous) change += Math.abs(previous[i + c] - frame[i + c]);
      }
    }
    const next = count && mean.map(v => v / count);
    const uncertain = next && colour && next.some((v, c) => Math.abs(v - colour[c]) > 255 / 4);
    previous = frame;
    colour = next;
    return uncertain || change > width * height * 3 * 255 / 4;
  };
}
