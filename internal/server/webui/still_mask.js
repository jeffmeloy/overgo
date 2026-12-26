// The browser presents the oriented photo. Go and the mask use the stored
// raster, so only the view and its inverse pointer mapping follow EXIF.
export function stillMask(overgo, { button, grid }, { s, source, display, canvas, editor, status, keys, draw, dirty, input, row }) {
  const { el, field, controlInput, api, contentURL } = overgo;
  let rotation = 0, flip = false;
  if (globalThis.VideoFrame && "rotation" in VideoFrame.prototype) {
    const frame = new VideoFrame(source, { timestamp: 0 });
    ({ rotation, flip } = frame);
    canvas.width = frame.codedWidth;
    canvas.height = frame.codedHeight;
    frame.close();
  } else {
    // WebCodecs needs a secure context. On plain HTTP show the stored
    // pixels directly. naturalWidth still reports the oriented size.
    source.style.imageOrientation = "none";
    source.style.width = source.style.height = "auto";
    source.style.maxHeight = "none";
    canvas.width = source.offsetWidth;
    canvas.height = source.offsetHeight;
    source.style.width = source.style.height = source.style.maxHeight = "";
  }
  const { width, height } = canvas;
  const ratio = rotation % 180 ? height / width : width / height;
  display.style.aspectRatio = ratio;
  display.style.maxWidth = "min(48rem, " + (65 * ratio) + "dvh)";
  const turn = rotation % 180 ? " scale(" + width / height + "," + height / width + ")" : "";
  canvas.style.transform = (flip ? "scaleX(-1) " : "") + "rotate(" + rotation + "deg)" + turn;
  function point(x, y) {
    if (flip) x = 1 - x;
    for (let angle = rotation; angle > 0; angle -= 90) [x, y] = [y, 1 - x];
    return { x, y };
  }

  const zoom = input("Mask zoom", "range", 100, 800, 100);
  let x = 0, y = 0;
  function view(dx, dy) {
    const scale = zoom.valueAsNumber / 100;
    const limit = (v, size) => Math.sign(v) * Math.min(Math.abs(v), size * (scale - 1) / 2);
    x = limit(dx, display.clientWidth);
    y = limit(dy, display.clientHeight);
    for (const node of [source, canvas]) {
      node.style.translate = x + "px " + y + "px";
      node.style.scale = scale;
    }
  }
  zoom.oninput = zoom.onchange = () => view(x, y);
  function pan(e) {
    const left = x - e.clientX, top = y - e.clientY;
    return event => view(left + event.clientX, top + event.clientY);
  }

  const history = [];
  const undo = button("Undo mask edit", () => {
    const previous = history.pop();
    keys.splice(0, keys.length, ...previous.keys);
    state = previous.state;
    refresh();
  });
  let state = { inverted: !!s.inverted, feather: s.feather || 0, reference: s.reference };
  const feather = input("Feather radius", "number", 0, Math.min(width, height), state.feather);
  const protect = controlInput({ label: "Show protected area", attrs: { type: "checkbox" } });
  const invert = button("Invert mask", () => change({ inverted: !state.inverted }));
  const file = controlInput({ label: "Replacement reference", type: "file", attrs: { type: "file", accept: "image/png,image/jpeg" } });
  const reference = el("div", { class: "studio-stage" });
  const clear = button("Remove reference", () => change({ reference: undefined }));
  function remember() { history.push({ keys: keys.slice(), state }); }
  function change(patch) {
    remember();
    state = { ...state, ...patch };
    refresh();
  }
  function refresh(initial = false) {
    undo.disabled = !history.length;
    invert.disabled = !keys.length;
    invert.setAttribute("aria-pressed", state.inverted);
    feather.value = state.feather;
    clear.hidden = reference.hidden = !state.reference;
    if (reference.dataset.id !== (state.reference || "")) {
      reference.replaceChildren();
      if (state.reference) reference.append(el("img", { src: contentURL(state.reference), alt: "Replacement reference" }));
      reference.dataset.id = state.reference || "";
    }
    if (!initial) { dirty(); draw(); }
  }
  feather.onchange = () => {
    if (feather.value && feather.validity.valid) change({ feather: feather.valueAsNumber });
    else feather.value = state.feather;
  };
  protect.onchange = () => draw();
  file.onchange = async () => {
    const picked = file.files[0];
    if (!picked) return;
    try {
      status.textContent = "Opening " + picked.name + "…";
      const stored = await api.upload("/artifacts/intake", picked);
      if (!file.isConnected || file.files[0] !== picked) return;
      if (stored.id === s.source) status.textContent = "Choose a different replacement picture.";
      else change({ reference: stored.id });
    } catch (err) { status.textContent = overgo.friendlyError(err); }
    finally { if (file.files[0] === picked) file.value = ""; }
  };
  const pair = el("div", { class: "studio-still" });
  display.after(pair);
  pair.append(display, reference);
  editor.append(grid(field("Zoom (%)", zoom), field("Feather (source px)", feather), field("Replacement reference", file)),
    row(undo, invert, field("Show protected area", protect), clear),
    el("p", { class: "note", text: "Teal takes the edit. Show protected area marks unchanged pixels in amber. Zoom in and drag with Pan to inspect detail." }));
  refresh(true);
  return {
    point, pan,
    get pending() { return file.files.length; },
    get state() { return state; },
    before(key) {
      remember();
      if (!key) state = { ...state, inverted: false };
    },
    refresh,
    finish(dragging) {
      const brush = canvas.getContext("2d");
      if (state.inverted || protect.checked) {
        brush.globalCompositeOperation = state.inverted !== protect.checked ? "source-out" : "source-in";
        brush.fillStyle = protect.checked ? "#ffa800" : "#00e0cf";
        brush.fillRect(0, 0, width, height);
      }
      // Keep pointer moves on the canvas. Read back the full raster on release.
      if (state.feather && keys.length && !dragging) featherAlpha(brush, width, height, state.feather);
    }
  };
}

// Match the clipped, two-pass box average in TrackedSelection.MaskAt.
// Use the red channel for the intermediate plane, then restore the tint.
function featherAlpha(brush, width, height, radius) {
  const image = brush.getImageData(0, 0, width, height), pixels = image.data;
  function pass(count, length, stride, step, from, to) {
    for (let i = 0; i < count; i++) {
      let sum = 0, left = 0, right = 0, base = i * stride;
      for (let j = 0; j < length; j++) {
        while (right < length && right <= j + radius) sum += pixels[base + right++ * step + from];
        if (left < j - radius) sum -= pixels[base + left++ * step + from];
        pixels[base + j * step + to] = Math.round(sum / (right - left));
      }
    }
  }
  pass(height, width, width * 4, 4, 3, 0);
  pass(width, height, 4, width * 4, 0, 3);
  brush.putImageData(image, 0, 0);
  brush.globalCompositeOperation = "source-in";
  brush.fillRect(0, 0, width, height);
}
