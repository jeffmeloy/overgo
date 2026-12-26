// Keep native menus usable with thousands of choices. Paging never changes
// the selected value or sends an edit. A direct jump can cross any page.
export function studioMenu(overgo, label, choices, initial) {
  const menu = overgo.controlInput({ label, type: "pick" });
  const size = 30;
  let selected;
  function draw(start) {
    const end = Math.min(start + size, choices.length);
    const option = ([value, text]) => overgo.el("option", { value, text });
    const rows = choices.slice(start, end).map(option);
    if (selected >= 0 && (selected < start || selected >= end)) rows.unshift(option(choices[selected]));
    function page(at, text) {
      return overgo.el("option", { "data-start": at, text });
    }
    if (start) rows.unshift(page(start - size, "↑ Earlier choices"));
    if (end < choices.length) rows.push(page(end, "↓ More choices"));
    menu.replaceChildren(...rows);
    if (selected >= 0) menu.value = choices[selected][0];
  }
  menu.reveal = value => {
    selected = choices.findIndex(([key]) => key === String(value));
    if (selected < 0) selected = choices.length ? 0 : -1;
    draw(Math.max(0, Math.floor(selected / size)) * size);
    return menu.value === String(value);
  };
  // Output previews also listen to input, which fires before change.
  menu.addEventListener("input", event => {
    if (menu.selectedOptions[0]?.dataset.start != null) event.stopImmediatePropagation();
  });
  menu.addEventListener("change", event => {
    const start = menu.selectedOptions[0]?.dataset.start;
    if (start == null) selected = choices.findIndex(([key]) => key === menu.value);
    else {
      event.stopImmediatePropagation();
      draw(Number(start));
    }
  });
  menu.reveal(initial);
  return menu;
}

// Only create cards, players and controls for this page.
export function studioPages({ el }, button, items, size, render, current = 0) {
  if (items.length <= size) return render(items, 0);
  const content = el("div"), position = el("span", { class: "note", role: "status" });
  let start = Math.floor(current / size) * size;
  const before = button("Previous page", () => show(start - size));
  const after = button("Next page", () => show(start + size));
  function show(at) {
    start = at;
    const page = items.slice(start, start + size);
    content.replaceChildren(render(page, start));
    position.textContent = (start + 1) + "–" + (start + page.length) + " of " + items.length;
    before.disabled = !start;
    after.disabled = start + size >= items.length;
  }
  show(start);
  return el("div", {}, el("div", { class: "row" }, before, position, after), content);
}

export function shotOutline(overgo, film, select) {
  const { el, field } = overgo;
  const { script } = film;
  const chapters = new Map(), rows = [], byID = new Map();
  const findings = new Map();
  for (const f of film.found || []) {
    if (!findings.has(f.shot)) findings.set(f.shot, []);
    findings.get(f.shot).push(f);
  }
  for (const scene of script.scenes || []) {
    if (!scene.shots?.length) continue;
    const key = String(scene.chapter);
    if (!chapters.has(key)) chapters.set(key, []);
    chapters.get(key).push(scene);
    for (const each of scene.shots) {
      const { id } = each, shown = film.shown?.[id];
      const state = shown?.waits ? "waits" : shown?.clip ? "has a take" : "not drawn";
      const flags = [...(findings.get(id) || []), ...(film.takes?.[id] || []).flatMap(t => t.found || [])];
      const title = script.chapters?.[scene.chapter - 1] || "Chapter " + key;
      const label = id + " · " + state;
      const detail = [film.keep?.[id] && "kept", flags.length && "Review", title, scene.title || scene.id, each.action].filter(Boolean).join(" · ");
      const text = [label, detail, scene.id, each.source, ...flags.flatMap(f => [f.code, f.detail, f.fix])].join(" ").toLowerCase();
      const row = { id, scene, each, label, detail, text };
      rows.push(row);
      byID.set(id, row);
    }
  }
  const chapter = studioMenu(overgo, "Chapter", [...chapters.keys()].map(k => [k, k + " · " + (script.chapters?.[k - 1] || "Untitled")]));
  const scenes = el("div");
  const search = overgo.controlInput({ type: "string", search: true, label: "Find shots", placeholder: "Shot, passage or finding" });
  const count = el("span", { class: "note", role: "status" });
  const track = el("div", { class: "outline-track" });
  const list = el("div", { class: "shot-outline", role: "group", "aria-label": "Shot outline" }, track);
  const passage = el("div", { class: "preview-text", role: "region", "aria-label": "Source passage" });
  const path = el("strong");
  const host = el("div", {}, el("div", { class: "control-grid" }, field("Chapter", chapter), scenes, field("Find shots", search)),
    count, list, path, passage);
  host.hidden = !rows.length;
  let filtered = rows, active, sceneMenu;
  // One line per button with a touch-sized target. Overscan one at either end.
  const height = 48, visible = 6;
  function draw(focus) {
    const first = Math.max(0, Math.floor(list.scrollTop / height) - 1);
    const buttons = filtered.slice(first, first + visible + 3).map((r, offset) => {
      const index = first + offset;
      const title = r.label + " · " + r.detail;
      const button = overgo.action("chip", { text: r.label, title, "data-detail": r.detail, "data-index": index,
        "aria-label": title, "aria-pressed": String(r === active),
        onclick: () => { select(r.id); reveal(index, true); } });
      button.style.top = index * height + "px";
      button.style.height = height - 4 + "px";
      button.onkeydown = event => {
        const next = { ArrowUp: index - 1, ArrowDown: index + 1, PageUp: index - visible, PageDown: index + visible, Home: 0, End: filtered.length - 1 };
        if (!Object.hasOwn(next, event.key)) return;
        event.preventDefault();
        reveal(Math.max(0, Math.min(filtered.length - 1, next[event.key])), true);
      };
      return button;
    });
    const index = focus ?? (track.contains(document.activeElement) ? Number(document.activeElement.dataset.index) : -1);
    track.replaceChildren(...buttons);
    const focused = buttons[index - first];
    const tab = focused || buttons.find(b => b.getAttribute("aria-pressed") === "true") || buttons[0];
    for (const b of buttons) b.tabIndex = b === tab ? 0 : -1;
    focused?.focus({ preventScroll: focus == null });
  }
  function reveal(index, focus) {
    if (index >= 0) {
      const top = index * height;
      if (top < list.scrollTop || top + height > list.scrollTop + visible * height) list.scrollTop = top;
    }
    draw(focus ? index : undefined);
  }
  function filter() {
    const query = search.value.toLowerCase().trim();
    filtered = query ? rows.filter(r => r.text.includes(query)) : rows;
    count.textContent = filtered.length + " of " + rows.length + " shots";
    track.style.height = filtered.length * height + "px";
    list.style.height = Math.min(visible, filtered.length) * height + "px";
    list.scrollTop = 0;
    draw();
  }
  list.onscroll = () => draw();
  search.oninput = filter;
  function jump(scene) {
    if (search.value) { search.value = ""; filter(); }
    select(scene.shots[0].id);
  }
  chapter.onchange = () => jump(chapters.get(chapter.value)[0]);
  filter();
  return { host, row: id => byID.get(id) || rows[0], show(row, focus) {
    const key = String(row.scene.chapter);
    if (active?.scene.chapter !== row.scene.chapter) {
      chapter.reveal(key);
      const choices = chapters.get(key);
      sceneMenu = studioMenu(overgo, "Scene", choices.map(s => [s.id, s.title || s.id]));
      sceneMenu.onchange = () => jump(choices.find(s => s.id === sceneMenu.value));
      scenes.replaceChildren(field("Scene", sceneMenu));
    }
    active = row;
    sceneMenu.reveal(row.scene.id);
    path.textContent = [script.title, chapter.selectedOptions[0].text, sceneMenu.selectedOptions[0].text, row.id].join(" › ");
    passage.textContent = row.each.source || "No source passage saved.";
    reveal(filtered.indexOf(row), focus);
  } };
}

// A personal bookmark is independent of approvals, film edits and undo.
// The same MP4 can be the result of different requests.
export function studioPosition(project) {
  const key = "overgo.studio.position." + project;
  let saved;
  try { saved = JSON.parse(localStorage.getItem(key)); } catch (_) { /* storage may be disabled */ }
  function save(shot, take, frame, focus) {
    saved = { shot, take: take && { clip: take.clip, asked: take.asked, seed: take.seed }, frame, focus };
    try { localStorage.setItem(key, JSON.stringify(saved)); } catch (_) { /* still usable in this tab */ }
  }
  return { saved, save, frame(shot, take) {
    const t = saved?.take;
    if (saved?.shot === shot && t && t.clip === take.clip && t.asked === take.asked && t.seed === take.seed) return saved.frame;
  } };
}

export function sourceFrame(overgo, video, position, id, take, fps) {
  const { el, field } = overgo;
  const last = take.frames - 1;
  const frame = overgo.controlInput({ label: "Source frame", attrs: { class: "text", type: "number", min: 0, max: last, step: 1, required: true } });
  frame.value = Math.min(last, position.frame(id, take) ?? take.from ?? 0);
  function seek() {
    if (video.readyState && frame.validity.valid) video.currentTime = (frame.valueAsNumber + .5) / fps;
  }
  video.onloadedmetadata = seek;
  frame.onchange = () => {
    if (!frame.reportValidity()) return;
    video.pause();
    seek();
    position.save(id, take, frame.valueAsNumber, "frame");
  };
  video.ontimeupdate = () => {
    if (document.activeElement === frame || video.seeking || !video.isConnected) return;
    frame.value = Math.min(last, Math.floor(video.currentTime * fps));
    if (video.paused && document.activeElement === video) position.save(id, take, frame.valueAsNumber, "frame");
  };
  return el("div", { class: "row" }, field("Source frame", frame), el("span", { class: "note", text: "0–" + last + " · " + fps + " fps" }));
}

export function projectCards(overgo, script, listing, { button, card, field, picture, recording, outfitKey, pick, prose, selected, edit }) {
  const { el } = overgo;
  const entries = [];
  function add(title, terms, draw) {
    entries.push({ search: [title, ...terms].join(" ").toLowerCase(), draw: () => card(title, ...draw()) });
  }
  function use(title, change) {
    return script.hasShots && button(title, () => {
      const { scene, each } = selected();
      change(each, ["script", "scenes", scene.id, "shots", each.id]);
    });
  }
  for (const who of script.characters || []) {
    const path = ["script", "characters", who.id];
    for (const outfit of who.outfits?.length ? who.outfits : [null]) {
      const name = [who.name, outfit?.name].filter(Boolean).join(" · ");
      add(name, ["cast", who.id, who.look, outfit && "wardrobe", outfit?.look, ...(outfit?.garments || [])], () => [
        field("Look", [...path, "look"], prose),
        outfit && field("Wardrobe", [...path, "outfits", outfit.name, "look"], prose),
        picture(outfitKey(who.id, outfit?.name), outfit ? who.name + ", " + outfit.name : who.name),
        use("Use in shot", (each, at) => {
          const cast = [...(each.cast || [])], index = cast.findIndex(c => c.who === who.id);
          cast[index < 0 ? cast.length : index] = { who: who.id, outfit: outfit?.name };
          if (index < 0 && !each.places?.some(p => p.who === who.id)) {
            edit(at, { ...each, cast, places: [...(each.places || []), { who: who.id, place: "" }] });
          } else edit([...at, "cast"], cast);
        })
      ]);
    }
  }
  for (const list of ["places", "props"]) for (const thing of script[list] || []) {
    const place = list === "places";
    add(thing.name, [place ? "location" : "prop", thing.id, thing.look], () => [
      field("Look", ["script", list, thing.id, "look"], prose), picture(outfitKey(thing.id), thing.name),
      place ? use("Use for scene", (_, path) => edit([...path.slice(0, -2), "place"], thing.id))
        : use("Use in shot", (each, path) => edit([...path, "props"], [...new Set([...(each.props || []), thing.id])]))
    ]);
  }
  for (const voice of script.voices || []) {
    const path = ["script", "voices", voice.id];
    add(voice.name + "'s voice", [voice.id, voice.profile, voice.sample, voice.tone], () => [
      field("Sounds like", [...path, "profile"], prose), field("Tone", [...path, "tone"]),
      field("Says in its recording", [...path, "sample"], prose), field("The model's own voice", [...path, "preset"]),
      field("Is heard", [...path, "heard"], pick(listing.choices.heard || [], "as it is")), recording("voice/" + voice.id),
      use("Add voice beat", (each, path) => edit([...path, "beats"], [...(each.beats || []), { voice: voice.id }]))
    ]);
  }
  for (const look of listing.looks) add(look.name.replaceAll("_", " "), ["look", ...Object.values(look)], () => [
    el("p", { class: "note", text: look.medium }), button("Use for film", () => edit(["script", "look"], look))
  ]);
  const search = overgo.controlInput({ type: "string", search: true, label: "Find project cards", placeholder: "Cast, wardrobe, locations, props, voices or looks" });
  const results = el("div", { role: "group", "aria-label": "Project cards" });
  search.oninput = () => {
    const query = search.value.toLowerCase().trim();
    const matches = entries.filter(e => e.search.includes(query));
    results.replaceChildren(matches.length ? studioPages(overgo, button, matches, 6, items =>
      el("div", { class: "artifact-gallery" }, ...items.map(e => e.draw()))) : overgo.empty("No matching cards."));
  };
  search.oninput();
  return el("div", {}, overgo.field("Find project cards", search), results);
}
