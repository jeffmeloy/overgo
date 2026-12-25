/* BookStudio: a book, or a finished script, becomes a film. The server does everything that is done with films
   (bookstudio.Operations). The tab shows one film, and sends each change together with what was there before it, so that
   nobody takes back what another person, or an agent, changed meanwhile. */
(function () {
  "use strict";
  // An entry of a list goes by one of these, as the server finds it, or by its number.
  const names = ["id", "clip", "name", "who"];
  const at = (value, path) => path.reduce((within, name) => within == null ? undefined : !Array.isArray(within) ? within[name]
    : within.find((entry) => names.some((key) => entry && entry[key] === name)) ?? within[name], value);
  const outfitKey = (who, outfit) => "picture/" + who + (outfit ? "/" + outfit : "");

  window.overgo.registerTab({
    id: "bookstudio",
    async mount(panel, overgo) {
      const { el, api, action, contentURL } = overgo;
      // What went wrong with a person's last change stands over the tab, whatever part of the film they are in.
      const said = el("div", { class: "tab-answer", role: "status", "aria-label": "BookStudio's answer", hidden: true });
      const trouble = el("div");
      let film = null, open = "", shot = "", watched = "", listing = { films: [], looks: [], choices: {} }, models = {};

      // ---- what is asked of the server ----
      const act = async (ask) => {
        const answer = await overgo.act(said, async (signal) => { const given = await ask(signal); said.replaceChildren(); return given; });
        said.hidden = !said.firstChild;
        if (!said.hidden) said.append(button("Close", () => { said.hidden = true; }, "quiet"));
        load();
        list();
        return answer;
      };
      const ask = (path, asked) => act((signal) => api.post(path, asked, { signal }));
      const edit = (path, to, was = at(film, path)) => ask("/bookstudio/edit", { film: film.id, at: path, was: was ?? null, to });
      const again = (key) => edit(["again", key], ((film.again || {})[key] || 0) + 1);

      // part: a part of the tab that is drawn again when what it shows changed, but not while a person writes in it or
      // plays something in it.
      function part(draw) {
        const host = el("div");
        let drawn = "", wanted = null;
        const used = () => host.contains(document.activeElement) && document.activeElement.matches("input, textarea, select") ||
          [...host.querySelectorAll("audio, video")].some((player) => !player.paused && !player.ended);
        function draws() {
          if (!wanted || used()) return;
          const shows = JSON.stringify(wanted);
          if (shows !== drawn) {
            drawn = shows;
            const pressed = host.contains(document.activeElement) ? document.activeElement.textContent : "";
            host.replaceChildren(...[draw(...wanted)].flat(Infinity).filter(Boolean));
            const same = pressed && [...host.querySelectorAll("button")].find((button) => button.textContent === pressed);
            if (same) same.focus();
          }
          wanted = null;
        }
        host.addEventListener("focusout", (event) => { if (!host.contains(event.relatedTarget)) draws(); });
        host.addEventListener("pause", draws, true);
        return { host, show(...shows) { wanted = shows; draws(); } };
      }

      // field: one part of the film under its name, changed there once a person is done with it, from what they saw.
      function field(label, path, control = { type: "string" }) {
        const input = overgo.controlInput({ label, ...control });
        let now = at(film, path);
        if (control.type === "check") input.checked = !!now;
        else input.value = control.lines ? (now || []).join("\n") : now ?? "";
        input.addEventListener("change", async () => {
          const to = control.type === "check" ? input.checked :
            control.lines ? input.value.split("\n").map((line) => line.trim()).filter(Boolean) :
            control.type === "number" ? (input.value === "" ? null : Number(input.value)) : input.value;
          if (await edit(path, to, now)) now = to;
        });
        return overgo.field(label, input);
      }
      const grid = (...fields) => el("div", { class: "control-grid" }, ...fields);
      const prose = { type: "prose", rows: 2 }, lines = { type: "prose", rows: 2, lines: true }, number = { type: "number" };
      const pick = (values, none) => ({ type: "pick", options: [...(none ? [["", none]] : []), ...values.map((value) => Array.isArray(value) ? value : [value, value])] });
      const button = (text, onclick, kind = "secondary") => action(kind, { text, onclick });
      // ends: the first frame of a take that the film shows and the one after its last, each sent with the other as one
      // change of the take, from the take a person saw. A part of the clip that lies past either end of the part before
      // it is reached by no change of one number: the server takes no take that ends before it starts.
      function ends(path) {
        let now = at(film, path);
        const both = [["from", "From frame"], ["to", "To frame"]].map(([end, label]) => ({ end, label, input: overgo.controlInput({ label, ...number }) }));
        const change = async () => {
          const to = { ...now };
          // A record leaves out an end that is 0, which is the clip's own.
          for (const { end, input } of both) { if (Number(input.value)) to[end] = Number(input.value); else delete to[end]; }
          if (await edit(path, to, now)) now = to;
        };
        return both.map(({ end, label, input }) => {
          input.value = now[end] ?? "";
          input.addEventListener("change", change);
          return overgo.field(label, input);
        });
      }

      // own: a file of a person's own in the place of a made one, and back.
      function own(key, noun, accept) {
        const made = (film.made || {})[key], given = made && !made.asked;
        const file = overgo.controlInput({ type: "file", label: "Your own " + noun, accept });
        file.addEventListener("change", () => act(async (signal) => {
          const kept = await api.upload("/artifacts/intake", file.files[0], { signal });
          await api.post("/bookstudio/edit", { film: film.id, at: ["made", key], was: made ?? null, to: { file: kept.id } }, { signal });
        }));
        return el("div", { class: "row my-s2" }, file, given ? button("Make one instead", () => edit(["made", key], null)) : [made && button("Make it again", () => again(key))],
          button("Use my own " + noun, () => file.click()));
      }
      function picture(key, label) {
        const made = (film.made || {})[key];
        return [made ? el("img", { class: "picture-thumb", src: contentURL(made.file), alt: label }) : el("p", { class: "note", text: "No picture yet." }), own(key, "picture", "image/*")];
      }
      function recording(key) {
        const made = (film.made || {})[key];
        return [made ? el("audio", { controls: true, src: contentURL(made.file) }) : el("p", { class: "note", text: "No recording yet." }), own(key, "recording", "audio/*")];
      }
      const card = (title, ...children) => el("div", { class: "artifact" }, el("div", { class: "artifact-what", text: title }), ...children.flat(Infinity));
      const found = (findings) => (findings || []).map((each) => el("p", { class: each.stops ? "refusal" : "note", text: each.detail + ". " + each.fix }));

      // ---- the film ----
      const head = part((run, needs, findings, first) => {
        const until = overgo.controlInput({ type: "pick", label: "Make it up to", options: [["", "the whole film"], ...(listing.choices.stages || []).map((stage) => [stage, "the " + stage])] });
        const count = {};
        for (const need of needs) count[need.stage] = (count[need.stage] || 0) + 1;
        return [
          el("div", { class: "row my-s2" },
            run.running ? button("Stop", () => ask("/bookstudio/stop", { film: film.id })) : action("primary", { text: "Make the film", disabled: !needs.length, onclick: () => ask("/bookstudio/make", { film: film.id, until: until.value }) }),
            run.running ? null : overgo.field("Make it up to", until),
            first ? null : button("Undo the last change", () => ask("/bookstudio/undo", { film: film.id }))),
          el("p", { class: "note", role: "status", "aria-label": "how the film goes", text: run.running ? "Being made: " + ((run.said || [])[0] || "started") :
            needs.length ? "Still to be made: " + Object.entries(count).map(([stage, n]) => stage + " " + n).join(", ") : "Everything is made." }),
          run.left ? el("div", { class: "refusal" }, ...run.left.split("\n").map((line) => el("div", { text: line }))) : null,
          found(findings)];
      });
      const needed = part((needs) => overgo.table(["What", "Of", "Waits for"], needs.map((need) => [need.stage, need.name, need.waits || ""]), "", "Nothing."));
      const finished = part((cut) => {
        if (!cut) return el("p", { class: "note", text: "The film is put together once every shot has a take." });
        const file = (of) => "/bookstudio/file?film=" + encodeURIComponent(film.id) + "&part=" + of + "&cut=" + cut.asked;
        const link = (of, name, text) => el("a", { href: file(of), download: name, text });
        const player = el("div");
        return [player, el("div", { class: "row my-s2" },
          button("Play the film", () => player.replaceChildren(el("video", { class: "workbench-output", controls: true, src: file("film"), "aria-label": film.script.title }))),
          el("span", { class: "note", text: overgo.fmt.duration(cut.seconds * 1000) }), link("film", cut.film, "Save the film"), link("subtitles", cut.subtitles, "Save its subtitles"),
          link("export", film.id + ".zip", "Save it for an editing program"))];
      });
      const modelFields = [["write", "Writes the script", "chat"], ["draw", "Draws pictures", "image-gen"], ["redraw", "Draws someone in other clothes", "image-gen"], ["speak", "Records voices", "speech"],
        ["film", "Draws shots", "video-gen"], ["look", "Looks at takes", "chat"], ["listen", "Writes down what takes say", "transcription"]];
      // Without a choice of what draws, speaks or films, the server takes a model it has. Nothing else is done without one.
      const offered = (key, task, now) => pick([...(models[task] || []), ...(now && !(models[task] || []).some(([id]) => id === now) ? [[now, overgo.fmt.shortID(now)]] : [])],
        ["draw", "speak", "film"].includes(key) && models[task] ? "the server chooses" : "none");
      const settings = part((script, used) => [
        grid(field("Title", ["script", "title"]), field("Notes to the writing model", ["script", "notes"], prose),
          ...["medium", "materials", "light", "lens", "details", "people"].map((of) => field("Look: " + of, ["script", "look", of], prose))),
        grid(...modelFields.map(([key, label, task]) => field(label, ["models", key], offered(key, task, used[key]))), field("The voice model reads directions in [brackets]", ["models", "directed"], { type: "check" }),
          field("Retakes while something is found", ["retakes"], number), field("Open with titles", ["titles"], { type: "check" }))]);
      const cast = part((script) => el("div", { class: "artifact-gallery" },
        ...(script.characters || []).map((who) => card(who.name, field("Look", ["script", "characters", who.id, "look"], prose),
          (who.outfits || []).length ? who.outfits.map((outfit) => [el("div", { class: "note", text: outfit.name }), field("Look", ["script", "characters", who.id, "outfits", outfit.name, "look"], prose), picture(outfitKey(who.id, outfit.name), who.name + ", " + outfit.name)])
            : picture(outfitKey(who.id), who.name))),
        ...[["places", script.places], ["props", script.props]].flatMap(([list, entries]) => (entries || []).map((thing) =>
          card(thing.name, field("Look", ["script", list, thing.id, "look"], prose), picture(outfitKey(thing.id), thing.name)))),
        ...(script.voices || []).map((voice) => card(voice.name + "'s voice", field("Sounds like", ["script", "voices", voice.id, "profile"], prose), field("Tone", ["script", "voices", voice.id, "tone"]),
          field("Says in its recording", ["script", "voices", voice.id, "sample"], prose), field("The model's own voice", ["script", "voices", voice.id, "preset"]),
          field("Is heard", ["script", "voices", voice.id, "heard"], pick(listing.choices.heard || [], "as it is")), recording("voice/" + voice.id)))));

      // ---- its shots, one of them open ----
      const stateOf = (id) => { const now = (film.shown || {})[id] || {}; return now.waits ? "waits" : now.clip ? "has a take" : "not drawn"; };
      const shots = part((scenes) => scenes.map((scene) => el("div", { class: "row my-s2", role: "group", "aria-label": scene.title || scene.id },
        el("span", { class: "note", text: scene.title || scene.place }),
        ...scene.shots.map((each) => action("chip", { text: each.id + " · " + each.state, "aria-pressed": String(each.id === shot), onclick: () => { shot = each.id; watched = ""; showShot(); } })))));
      const takes = part((id, shown, taken, kept, findings, clip) => {
        const take = (taken || []).find((each) => each.clip === clip);
        return [
          clip ? el("video", { class: "workbench-output", controls: true, src: contentURL(clip), "aria-label": "shot " + id }) : el("p", { class: "note", text: shown.waits || "It is not drawn yet." }),
          el("div", { class: "row my-s2" }, ...(taken || []).map((each, n) => action("chip", { text: "Take " + (n + 1) + " · " + each.frames + " frames" + (each.clip === kept ? " · kept" : "") + ((each.found || []).length ? " · " + each.found.length + " found" : ""),
            "aria-pressed": String(each.clip === clip), onclick: () => { watched = each.clip; showShot(); } }))),
          take ? el("div", { class: "row my-s2" }, take.clip === kept ? button("Let BookStudio choose the take", () => edit(["keep", id], null)) : button("Keep this take", () => edit(["keep", id], take.clip)),
            ...ends(["takes", id, take.clip])) : null,
          el("div", { class: "row my-s2" }, button("Draw another take", () => again(id)), button("Make only this shot", () => ask("/bookstudio/make", { film: film.id, shot: id }))),
          found(take && take.found), found(findings)];
      });
      const words = part((path, each) => {
        const beats = each.beats || [], voices = pick((film.script.voices || []).map((voice) => [voice.id, voice.name]), "said on screen");
        const nameOf = (id) => (at(film, ["script", "characters", id]) || {}).name || id;
        const people = pick((each.cast || []).map((one) => [one.who, nameOf(one.who)]), "nobody"), framing = (end) => ["size", "side"].map((of) => field((end === "opening" ? "Opens, " : "Closes, ") + of, [...path, end, of], pick(listing.choices[of + "s"] || [], "not said")));
        const wish = overgo.controlInput({ type: "prose", label: "What has to change", rows: 2 });
        return [
          el("div", { class: "row my-s2" }, overgo.field("What has to change", wish), button("Have the shot rewritten", () => ask("/bookstudio/rewrite", { film: film.id, shot: each.id, wish: wish.value }))),
          grid(field("The scene is in", [...path.slice(0, -2), "place"], pick((film.script.places || []).map((place) => [place.id, place.name]))), field("What happens", [...path, "action"], prose), field("Camera", [...path, "camera"], prose), field("Light", [...path, "light"], prose), field("What is where", [...path, "layout"], prose),
            field("Sound", [...path, "sound"], prose), field("The last frame shows", [...path, "closes"], prose), field("Words the audience reads", [...path, "readable"], lines),
            field("Seconds", [...path, "seconds"], number), field("Joined by", [...path, "opens"], pick(listing.choices.opens || [])), ...framing("opening"), ...framing("closing"),
            ...(each.places || []).map((place) => field("Place of " + nameOf(place.who), [...path, "places", place.who, "place"]))),
          ...beats.map((beat, n) => el("div", { role: "group", "aria-label": "beat " + (n + 1) }, grid(
            field("Who", [...path, "beats", String(n), "who"], people), field("Does", [...path, "beats", String(n), "does"], prose), field("Feels", [...path, "beats", String(n), "feels"]),
            field("Says", [...path, "beats", String(n), "line"], prose), field("In the voice of", [...path, "beats", String(n), "voice"], voices), field("How it is said", [...path, "beats", String(n), "tone"])),
            beat.line && beat.voice ? recording("line/" + each.id + "/" + (n + 1)) : null,
            button("Remove this beat", () => edit([...path, "beats"], beats.filter((_, other) => other !== n), beats)))),
          button("Add a beat", () => edit([...path, "beats"], [...beats, {}], beats))];
      });
      const prompt = part((path, now) => [el("pre", { class: "preview-text", text: now || "" }), field("Your own text in its place", [...path, "prompt"], { type: "prose", rows: 6 })]);
      const shotView = el("div", {}, takes.host, overgo.fold("What happens in the shot", false, words.host), overgo.fold("What the video model is told", false, prompt.host));

      function showShot() {
        const scenes = film.script.scenes || [];
        let scene = scenes.find((each) => each.shots.some((one) => one.id === shot));
        if (!scene && scenes.length) { scene = scenes[0]; shot = scene.shots.length ? scene.shots[0].id : ""; watched = ""; }
        shots.show(scenes.map((each) => ({ id: each.id, title: each.title, place: each.place, shots: each.shots.map((one) => ({ id: one.id, state: stateOf(one.id) })) })), shot);
        shotView.hidden = !shot;
        if (!shot) return;
        const each = scene.shots.find((one) => one.id === shot), now = (film.shown || {})[shot] || {}, taken = (film.takes || {})[shot];
        const path = ["script", "scenes", scene.id, "shots", shot], voiced = Object.fromEntries(Object.entries(film.made || {}).filter(([key]) => key.startsWith("line/" + shot + "/")));
        takes.show(shot, now, taken, (film.keep || {})[shot], (film.found || []).filter((finding) => finding.shot === shot), (taken || []).some((take) => take.clip === watched) ? watched : now.clip);
        words.show(path, each, voiced, film.script.voices, scene.place, film.script.places);
        prompt.show(path, now.prompt, each.prompt);
      }

      const shotless = el("p", { class: "note", text: "Its shots are here once the script is written." });
      const view = el("div", { hidden: true });
      overgo.sectionsInto(view)(overgo.heading("section", "The film"), head.host, finished.host, overgo.fold("What still has to be made", false, needed.host), overgo.fold("Look, notes and models", false, settings.host),
        overgo.heading("section", "Who and what is in it"), cast.host, overgo.heading("section", "Shots"), shotless, shots.host, shotView);
      const load = overgo.read(trouble, async (signal) => open ? await api.get("/bookstudio/film?film=" + encodeURIComponent(open), { signal }) : null, (now) => {
        trouble.replaceChildren();
        film = now;
        view.hidden = !film;
        if (!film) return;
        const script = film.script;
        head.show(film.run, film.needs || [], (film.found || []).filter((finding) => !finding.shot), !film.before && !film.changed);
        needed.show(film.needs || []);
        finished.show(film.cut || null);
        settings.show({ title: script.title, notes: script.notes, look: script.look, retakes: film.retakes, titles: film.titles }, film.models || {}, models);
        cast.show({ characters: script.characters, places: script.places, props: script.props, voices: script.voices }, Object.fromEntries(Object.entries(film.made || {}).filter(([key]) => !key.startsWith("line/"))));
        shotless.hidden = !!(script.scenes || []).length;
        showShot();
        follow();
      }, { loading: null });
      // follow reads the film again whenever its run has news. This and what a person does here is shown without the page's
      // events, which behind the model swapper come from another process than the one that makes the films.
      let following = false;
      async function follow() {
        if (following || !film?.run?.running) return;
        following = true;
        const news = await overgo.quiet(api.get("/bookstudio/progress?film=" + encodeURIComponent(film.id) + "&after=" + film.run.lines, { signal: overgo.signal }), "the film is not followed");
        following = false;
        if (news) load();
      }

      // ---- the films, and a new one ----
      const chosen = part((films) => {
        if (!films.length) return overgo.empty("There are no films yet. Start one from a book below.");
        const input = overgo.controlInput({ type: "pick", label: "Film", options: films.map((each) => [each.id, each.title + " · " + each.shots + (each.shots === 1 ? " shot" : " shots") + (each.running ? " · being made" : "")]) });
        input.value = open;
        input.addEventListener("change", () => { open = input.value; shot = ""; load(); });
        return overgo.field("Film", input);
      });
      const list = overgo.read(trouble, (signal) => api.get("/bookstudio/films", { signal }), (now) => {
        listing = now;
        if (!open && now.films.length) { open = now.films[0].id; load(); }
        chosen.show(now.films, open);
      }, { loading: null });

      function starting() {
        const title = overgo.controlInput({ type: "string", label: "Title" }), book = overgo.controlInput({ type: "prose", label: "Text of the book", rows: 8, placeholder: "Paste it here, with a line like Chapter 2 before each chapter." });
        const notes = overgo.controlInput({ type: "prose", label: "Notes to the writing model", rows: 2 }), count = overgo.controlInput({ type: "number", label: "About how many shots" });
        const look = overgo.controlInput({ type: "pick", label: "Look", options: listing.looks.map((each) => [each.name, each.name.replaceAll("_", " ")]) });
        const file = overgo.controlInput({ type: "file", label: "Text file of the book", accept: "text/plain,text/markdown,.txt,.md" });
        file.addEventListener("change", () => act(async () => { if (file.files[0]) book.value = await file.files[0].text(); }));
        const used = modelFields.map(([key, label, task]) => {
          const input = overgo.controlInput({ label, ...offered(key, task) });
          // A film is written, drawn and spoken by the first model there is for it. What films it is found by the engine that
          // its shots name: the first is not always one that draws them. What checks it is a choice.
          if (["write", "draw", "speak"].includes(key)) input.value = ((models[task] || [])[0] || [""])[0];
          return { key, label, input };
        });
        const start = button("Start the film", async () => {
          const made = await ask("/bookstudio/create", { title: title.value, book: book.value, notes: notes.value, shots: Number(count.value), look: listing.looks.find((each) => each.name === look.value),
            models: Object.fromEntries(used.map(({ key, input }) => [key, input.value])) });
          if (made) { open = made.film; shot = ""; book.value = ""; title.value = ""; load(); }
        }, "primary");
        return [grid(overgo.field("Title", title), overgo.field("Look", look), overgo.field("About how many shots", count), overgo.field("Notes to the writing model", notes)), overgo.field("Text of the book", book),
          grid(...used.map(({ label, input }) => overgo.field(label, input))), el("div", { class: "row my-s2" }, start, button("Read the book from a file", () => file.click()), file)];
      }

      panel.append(chosen.host, trouble, view, said);
      // A film has nothing to choose where the server has no such model, which its form shows.
      const listed = overgo.quiet(api.get("/v1/models", { signal: overgo.signal }), "the form offers no model that writes");
      const recipes = overgo.quiet(api.get("/generation/capabilities", { signal: overgo.signal }), "the form offers no model that draws or speaks");
      const [served, media] = await Promise.all([listed, recipes]);
      for (const each of (Array.isArray(media) ? media : []).filter((one) => !one.refusal)) (models[each.task] = models[each.task] || []).push([each.recipe, each.name || overgo.fmt.shortID(each.recipe)]);
      models.chat = ((served || {}).data || []).map((each) => [each.id, each.id]);
      await list();
      said.before(overgo.fold("Start a film", !listing.films.length, ...starting()));
    },
  });
})();
