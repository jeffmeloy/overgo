// Source coordinates always cover the whole picture, including unselected
// areas. The saved mask limits the transfer independently of these marks.
export function performanceEdit(overgo, { grid, button, menu, note, inputs, clear, showMethod, edit },
  { selection, picture, boxed, portraits, paintMask, production }) {
  const { el, field, controlInput, contentURL, api } = overgo;
  const { source, keys, to } = selection;
  const { duration, currentTime: origin } = picture;
  const visible = keys.filter(k => !k.occluded);
  const speakers = Object.keys(portraits).filter(id => portraits[id].file);
  const person = menu("Person editor", [["character", "Frontal portrait overlay"],
    ...(boxed ? [["hold", "Hold tracked region"]] : [])], "Aligned take");
  const wardrobe = menu("Wardrobe editor", [...(boxed ? [["boxes", "Fit to tracked boxes"]] : []),
    ["corners", "Mark four corners per pose"]], "Aligned take");
  person.onchange = wardrobe.onchange = showMethod;
  const transfer = field("Person editor", person);
  for (const [id, choice] of Object.entries(portraits)) {
    if (choice.waits) transfer.append(note(id + " · " + choice.waits));
  }
  const clothing = field("Wardrobe editor", wardrobe);
  const methods = el("div", {}, transfer, clothing), host = el("div");
  const garment = inputs(true, "Garment picture", "Garment file", "Upload a garment");
  let prepare;
  function show(kind) {
    transfer.hidden = kind !== "person";
    clothing.hidden = kind !== "wardrobe";
    methods.hidden = transfer.hidden && clothing.hidden;
    if (transfer.hidden) person.value = "";
    if (clothing.hidden) wardrobe.value = "";
    host.replaceChildren();
    if (person.value === "hold") {
      host.append(note("The first visible box supplies the picture. Move the box with the subject and leave a little space for soft edges. Hidden frames and protected areas keep the original footage."));
      prepare = ask => { ask.hold = true; };
    } else prepare = person.value ? character() : wardrobe.value ? clothes() : null;
    return !!prepare;
  }

  function marks(label, media, names) {
    const canvas = el("canvas", { class: "studio-mask", "aria-label": label });
    const display = el("div", { class: "studio-monitor" }, media, canvas);
    const hint = note("");
    const undo = button("Undo point", () => { points.pop(); clear(); draw(); }, "quiet");
    undo.setAttribute("aria-label", "Undo point · " + label);
    let points = [], at;
    function draw() {
      const { width, height } = canvas, ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, width, height);
      if (at != null) {
        ctx.save();
        paintMask(canvas, at);
        ctx.restore();
      }
      const unit = Math.max(1, width / 300);
      ctx.lineWidth = unit;
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = "#000";
      if (names.length === 4 && points.length > 1) {
        ctx.beginPath();
        for (const p of points) ctx.lineTo(p.x * width, p.y * height);
        if (points.length === 4) ctx.closePath();
        ctx.stroke();
      }
      for (const p of points) {
        ctx.beginPath();
        ctx.arc(p.x * width, p.y * height, unit * 4, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.fill();
      }
      hint.textContent = points.length < names.length ? "Mark the " + names[points.length] + "." : "All points marked.";
      undo.disabled = !points.length;
    }
    media.addEventListener(media.tagName === "IMG" ? "load" : "loadedmetadata", () => {
      canvas.width = media.videoWidth || media.naturalWidth;
      canvas.height = media.videoHeight || media.naturalHeight;
      display.style.aspectRatio = canvas.width + " / " + canvas.height;
      draw();
    });
    media.onerror = () => { hint.textContent = "Cannot open this picture."; };
    canvas.onpointerdown = e => {
      if (e.button !== 0 || points.length === names.length || media.seeking ||
          !(media.naturalWidth || media.readyState >= 2 && at != null)) return;
      const b = canvas.getBoundingClientRect();
      points.push({ x: (e.clientX - b.left) / b.width, y: (e.clientY - b.top) / b.height });
      clear();
      draw();
    };
    draw();
    return {
      host: el("div", {}, note(label), display, hint, undo),
      face() {
        const [left, right, mouth] = points;
        return mouth && { left, right, mouth };
      },
      seek(time, fraction, saved = []) {
        points = saved;
        at = fraction;
        media.currentTime = origin + time;
        draw();
      }
    };
  }

  // Share the open source's blob URL while keeping its mask scrubber independent.
  const frame = () => el("video", { src: picture.currentSrc, "aria-label": "Performance frame", playsinline: true });
  function character() {
    const presenter = menu("Replacement presenter", speakers, "Choose a presenter");
    const consent = controlInput({ label: "Likeness permission", attrs: { type: "checkbox" } });
    const neutral = controlInput({ label: "Neutral frame", attrs: { type: "range", step: 1, disabled: true } });
    const time = note("Reading source frame rate…");
    const features = ["screen-left eye", "screen-right eye", "mouth centre"];
    const original = marks("Source points", frame(), features);
    const target = el("div");
    let portrait, clip, valid, index;
    presenter.onchange = () => {
      clear();
      consent.checked = false;
      portrait = presenter.value && marks("Portrait points", el("img", {
        src: contentURL(portraits[presenter.value].file), alt: presenter.value, "aria-label": "Replacement portrait"
      }), features);
      target.replaceChildren(...(portrait ? [portrait.host] : []));
    };
    function seek() {
      if (!clip || index === neutral.valueAsNumber) return;
      clear();
      index = neutral.valueAsNumber;
      const at = index / clip.frames;
      valid = at < to && !!keys.findLast(k => k.at <= at)?.strokes;
      time.textContent = "Frame " + index + " · " + (index / clip.fps).toFixed(3) + " s" + (valid ? "" : " · Hidden");
      // Seek inside the sample, away from rounded MP4 frame boundaries.
      original.seek((index + .5) / clip.fps, valid ? at : null);
    }
    neutral.oninput = neutral.onchange = seek;
    consent.onchange = clear;
    host.append(grid(field("Replacement presenter", presenter), field("I have permission to replace this performer and use this likeness", consent)),
      note("This 2D overlay follows a front-facing performer. For a head turn or profile, use an aligned take. Choose a frame with open eyes and a relaxed, closed mouth. Mark the eyes from screen left to right, then the mouth on both faces."),
      field("Neutral frame", neutral), time, grid(original.host, target));
    if (production.mode === "movie") {
      // Imported footage has no avatar presenter card. Save the portrait
      // through the same consent and file checks before marking the face.
      const file = controlInput({ label: "New portrait", attrs: { type: "file", accept: "image/png,image/jpeg" } });
      const name = controlInput({ label: "New presenter name", type: "string" });
      const permission = controlInput({ label: "Portrait permission", attrs: { type: "checkbox" } });
      const message = note("");
      file.onchange = () => { permission.checked = false; };
      const save = button("Save portrait", async () => {
        const id = name.value.trim(), picked = file.files[0];
        if (!id || Object.hasOwn(portraits, id) || !picked || !permission.checked) {
          message.textContent = "Choose a new presenter name, a picture and permission to use it.";
          return;
        }
        save.disabled = true;
        try {
          const portrait = (await api.upload("/artifacts/intake", picked)).id;
          if (file.isConnected && picked === file.files[0] && permission.checked) {
            await edit(["production", "presenters"], [...(production.presenters || []),
              { id, portrait, likeness_consent: true, framing: "headshot", layout: "full" }], production.presenters || null);
          }
        } catch (err) { message.textContent = overgo.friendlyError(err); }
        finally { save.disabled = false; }
      });
      host.prepend(overgo.fold("Add a presenter", !speakers.length, grid(field("New presenter name", name), field("New portrait", file)),
        field("I have permission to use this portrait", permission), save, message));
    }
    api.get("/artifacts?id=" + encodeURIComponent(source)).then(result => {
      if (!neutral.isConnected) return;
      clip = result.artifacts[0]?.clip;
      if (!clip) { time.textContent = "Cannot read the frame rate of this clip."; return; }
      neutral.min = Math.ceil(visible[0].at * clip.frames);
      neutral.max = Math.ceil(to * clip.frames) - 1;
      neutral.value = neutral.min;
      neutral.disabled = false;
      seek();
    }).catch(err => { time.textContent = overgo.friendlyError(err); });
    return ask => {
      if (!valid) return "Choose a visible neutral frame first.";
      if (!portrait) return "Choose a presenter first.";
      if (!consent.checked) return "Confirm permission for both likenesses.";
      const source = original.face(), picture = portrait.face();
      if (!source || !picture) return "Mark both eyes and the mouth on both pictures.";
      ask.character = { presenter: presenter.value, likeness_consent: consent.checked, neutral: index, source, portrait: picture };
    };
  }

  function clothes() {
    host.append(note("Garment warp · Use a front-facing PNG cutout or JPEG cropped to the garment. Use Protect for hands and foreground."), garment.fields);
    let fit;
    if (wardrobe.value === "corners") {
      fit = visible.map(() => []);
      const pose = menu("Garment pose", visible.map((key, i) => [String(i), (i + 1) + " · " + (key.at * duration).toFixed(3) + " s"]));
      const corners = marks("Garment corners", frame(), ["top left", "top right", "bottom right", "bottom left"]);
      pose.onchange = () => {
        const i = pose.selectedIndex, at = visible[i].at;
        corners.seek(at * duration, at, fit[i]);
      };
      host.append(note("Mark each visible pose clockwise from the top left."), field("Garment pose", pose), corners.host);
      pose.onchange();
    }
    return ask => {
      const missing = fit?.findIndex(points => points.length < 4);
      if (missing >= 0) return "Mark all four corners for pose " + (missing + 1) + ".";
      ask.wardrobe = { fit };
    };
  }

  return { methods, host, garment, show, prepare: ask => prepare?.(ask) };
}
