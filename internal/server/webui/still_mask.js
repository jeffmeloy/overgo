// The browser presents the oriented photo. Go and the mask use the stored
// raster, so only the view and its inverse pointer mapping follow EXIF.
export function stillMask(overgo, { button, grid }, { s, source, display, canvas, editor, status, keys, draw, dirty, input, row, pin }) {
  const { el, field, controlInput, api } = overgo;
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
  let layer, loading;
  const undo = button("Undo mask edit", () => {
    loading = null;
    band.hidden = true;
    const previous = history.pop();
    keys.splice(0, keys.length, ...previous.keys);
    state = previous.state;
    layer = previous.layer;
    refresh();
  });
  let state = { inverted: !!s.inverted, feather: s.feather || 0, grow: s.grow || 0, reference: s.reference, raster: s.raster };
  const grow = input("Grow or shrink", "number", -Math.max(width, height), Math.max(width, height), state.grow);
  const feather = input("Feather radius", "number", 0, Math.min(width, height), state.feather);
  const protect = controlInput({ label: "Show protected area", attrs: { type: "checkbox" } });
  const invert = button("Invert mask", () => change({ inverted: !state.inverted }));
  const file = controlInput({ label: "Replacement reference", type: "file", attrs: { type: "file", accept: "image/png,image/jpeg" } });
  const clear = button("Remove reference", () => change({ reference: undefined }));
  function remember() { history.push({ keys: keys.slice(), state, layer }); }
  function change(patch) {
    loading = null;
    band.hidden = true;
    remember();
    state = { ...state, ...patch };
    refresh();
  }
  function refresh(initial = false) {
    undo.disabled = !history.length;
    invert.disabled = !keys.length;
    invert.setAttribute("aria-pressed", state.inverted);
    feather.value = state.feather;
    grow.value = state.grow;
    clear.hidden = !state.reference;
    if (!initial) { dirty(); draw(); }
    pin(state.reference);
  }
  for (const [key, control] of Object.entries({ grow, feather })) control.onchange = () => {
    if (control.value && control.validity.valid) change({ [key]: control.valueAsNumber });
    else control.value = state[key];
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
  const upload = controlInput({ label: "Import mask", type: "file", attrs: { type: "file", accept: "image/png" } });
  const low = input("Far depth", "range", 0, 1, 0, "any"), high = input("Near depth", "range", 0, 1, 1, "any");
  const band = grid(field("Far depth", low), field("Near depth", high));
  band.hidden = true;
  let line;
  async function depth(start, end, adjust = false) {
    const token = loading = {};
    status.textContent = adjust ? "Updating depth range…" : "Reading picture depth…";
    try {
      const result = await api.post("/bookstudio/depth-mask", { source: s.source, start, end,
        ...(adjust ? { low: low.valueAsNumber, high: high.valueAsNumber } : {}) });
      if (loading !== token || !upload.isConnected) return;
      if (!await useLayer(result.raster, false, true)) return;
      line = { start, end };
      for (const slider of [low, high]) {
        slider.min = result.min;
        slider.max = result.max;
        slider.disabled = result.max === result.min;
      }
      low.value = result.low;
      high.value = result.high;
      band.hidden = false;
    } catch (err) {
      if (loading === token) status.textContent = overgo.friendlyError(err);
    } finally { if (loading === token) loading = null; }
  }
  low.onchange = high.onchange = () => depth(line.start, line.end, true);
  async function useLayer(input, initial = false, fromDepth = false) {
    const token = loading = {};
    try {
      const picked = input instanceof File;
      const blob = picked ? input : await api.blob(overgo.contentURL(input), { signal: overgo.signal });
      if (blob.type !== "image/png") throw new Error("Choose a grayscale PNG.");
      const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
      const scratch = el("canvas", { width, height }).getContext("2d");
      try {
        if (bitmap.width !== width || bitmap.height !== height) throw new Error("Choose a mask matching the source dimensions.");
        scratch.drawImage(bitmap, 0, 0);
      } finally { bitmap.close(); }
      const plane = scratch.getImageData(0, 0, width, height), p = plane.data;
      for (let i = 0; i < p.length; i += 4) {
        if (p[i] !== p[i + 1] || p[i] !== p[i + 2] || p[i + 3] !== 255) throw new Error("Choose an opaque grayscale PNG.");
        p[i + 3] = p[i]; p[i] = 0; p[i + 1] = 224; p[i + 2] = 207;
      }
      if (loading !== token || !upload.isConnected) return;
      const raster = picked ? (await api.upload("/artifacts/intake", input)).id : input;
      if (loading !== token || !upload.isConnected) return;
      if (!initial) {
        remember();
        keys.splice(0, keys.length, { at: 0 });
        state = { ...state, raster, inverted: false, feather: 0, grow: 0 };
      }
      layer = plane;
      if (initial) draw();
      else refresh();
      if (!fromDepth) band.hidden = true;
      return true;
    } catch (err) {
      if (loading === token) status.textContent = overgo.friendlyError(err);
    } finally { if (loading === token) loading = null; }
  }
  upload.onchange = () => {
    if (upload.files[0]) useLayer(upload.files[0]);
    upload.value = "";
  };
  editor.append(grid(field("Zoom (%)", zoom), field("Feather (source px)", feather), field("Replacement reference", file),
    field("Import mask", upload, "Grayscale PNG at source size. White selects, black protects. Import replaces the current drawing."),
    field("Grow or shrink (px)", grow, "Positive expands the selection. Negative shrinks it before feathering.")),
    band, row(undo, invert, field("Show protected area", protect), clear),
    el("p", { class: "note", text: "Teal takes the edit. Show protected area marks unchanged pixels in amber. Zoom in and drag with Pan to inspect detail." }));
  refresh(true);
  if (s.raster) useLayer(s.raster, true);
  return {
    point, pan, useLayer, depth,
    get layer() { return layer; },
    get pending() { return file.files.length || loading || state.raster && !layer; },
    get state() { return state; },
    before(key) {
      loading = null;
      band.hidden = true;
      remember();
      if (!key) {
        loading = layer = null;
        state = { ...state, inverted: false, raster: undefined, grow: 0 };
      }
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
      if ((state.grow || state.feather) && keys.length && !dragging) {
        finishAlpha(brush, width, height, protect.checked ? -state.grow : state.grow, state.feather);
      }
    }
  };
}

// Match the two square passes in TrackedSelection.finishMask. Use red
// for the intermediate plane, then restore the selection tint.
function finishAlpha(brush, width, height, grow, radius) {
  const image = brush.getImageData(0, 0, width, height), pixels = image.data;
  const queue = grow && new Int32Array(Math.max(width, height));
  function pass(count, length, stride, step, from, to, reach, average) {
    for (let i = 0; i < count; i++) {
      let sum = 0, left = 0, right = 0, base = i * stride;
      let head = 0, tail = 0;
      for (let j = 0; j < length; j++) {
        while (right < length && right <= j + reach) {
          const value = pixels[base + right * step + from];
          if (average) sum += value;
          else {
            while (tail > head) {
              const last = pixels[base + queue[tail - 1] * step + from];
              if (grow > 0 ? last > value : last < value) break;
              tail--;
            }
            queue[tail++] = right;
          }
          right++;
        }
        if (average) {
          if (left < j - reach) sum -= pixels[base + left++ * step + from];
          pixels[base + j * step + to] = Math.round(sum / (right - left));
        } else {
          if (queue[head] < j - reach) head++;
          pixels[base + j * step + to] = pixels[base + queue[head] * step + from];
        }
      }
    }
  }
  function square(reach, average) {
    pass(height, width, width * 4, 4, 3, 0, reach, average);
    pass(width, height, 4, width * 4, 0, 3, reach, average);
  }
  if (grow) square(Math.abs(grow), false);
  if (radius) square(radius, true);
  brush.putImageData(image, 0, 0);
  brush.globalCompositeOperation = "source-in";
  brush.fillRect(0, 0, width, height);
}
