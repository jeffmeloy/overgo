/* Media Studio shares one project across Image, Video, Music, Lip sync and BookStudio. The server handles film operations
   (bookstudio.Operations). The tab shows one film, and sends each change together with what was there before it, so that
   nobody takes back what another person, or an agent, changed meanwhile. */
export const studio = (function () {
  // An entry of a list goes by one of these, as the server finds it, or by its number.
  const names = ["id", "clip", "name", "who"];
  const at = (value, path) => path.reduce((within, name) => within == null ? undefined : !Array.isArray(within) ? within[name]
    : within.find((entry) => names.some((key) => entry && entry[key] === name)) ?? within[name], value);
  const outfitKey = (who, outfit) => "picture/" + who + (outfit ? "/" + outfit : "");

  return {
    async mount(panel, overgo) {
      const { el, api, action, contentURL } = overgo;
      // What went wrong with a person's last change stands over the tab, whatever part of the film they are in.
      const said = el("div", { class: "tab-answer", role: "status", "aria-label": overgo.title + " status", hidden: true });
      const trouble = el("div");
      let film = null, asset = "", open = "", shot = "", watched = "", listing = { films: [], looks: [], choices: {} }, models = {};

      // Native module loads are pending work even between API calls.
      const [{ studioMenu, studioPages, projectCards, shotOutline, studioPosition, sourceFrame },
        { clipChain, branchEditor }, { readerOutput }, { rehearsals }, { trackedSelection },
        { performanceEditor, onCamera, speakerTurns }, { mixedTimeline, pictureMonitor, syncPicture }, { studioCanvas, portraitCrop }, { scriptReader },
        { studioLibrary, studioSource }, { storyEditor, ideaForm }, { recordingSections, recordingStage, firstAfter, atSample }] = await Promise.all([
        import("/studio_navigation.js"), import("/clip_chain.js"), import("/reader_output.js"),
        import("/rehearsal.js"), import("/tracked_selection.js"), import("/performance.js"),
        import("/mixed_timeline.js"), import("/studio_canvas.js"), import("/script_reader.js"), import("/studio_source.js"),
        import("/studio_story.js"), import("/recording_sections.js")
      ]).finally(overgo.awaited());
      let outline, position, restore;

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
      const history = redo => {
        watched = "";
        return ask("/bookstudio/undo", { film: film.id, revision: film.revision, redo });
      };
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
        return { host, show(...shows) { wanted = shows; draws(); },
          clear() { wanted = null; drawn = ""; host.replaceChildren(); } };
      }

      // field: one part of the film under its name, changed there once a person is done with it, from what they saw.
      function field(label, path, control = { type: "string" }) {
        let now = at(film, path);
        const input = control.type === "pick" ? studioMenu(overgo, label, control.options, now) : overgo.controlInput({ label, ...control });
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
      const found = (findings) => studioPages(overgo, button, findings || [], 10, page =>
        el("div", {}, ...page.map(each => el("p", { class: each.stops ? "refusal" : "note", text: each.detail + ". " + each.fix }))));

      // ---- the film ----
      // Jobs owns operation progress, including the snapshot after reconnect.
      // Only update this row on a report, leaving the editor and players alone.
      const queue = el("div", { class: "artifact", role: "region", "aria-label": "Render queue" });
      const progress = el("div", { class: "note", role: "status" });
      const elapsed = el("span", { class: "note" });
      function jobProgress() {
        const status = overgo.operationStatus(film?.run.operation);
        const p = status?.progress;
        progress.textContent = status ? [status.task, status.state, status.text, p?.total && p.completed + " / " + p.total,
          p?.elapsed_ms && overgo.fmt.elapsed(p.elapsed_ms)].filter(Boolean).join(" · ") : "";
      }
      function renderQueue({ run, render = {} }) {
        queue.dataset.job = run.job || "";
        const size = n => n == null ? "unknown" : overgo.fmt.bytes(n);
        const time = ns => ns ? overgo.fmt.elapsed(ns / 1e6) : "unknown";
        const next = run.running ? "Rendering" : "Next";
        const title = run.job ? [run.scope, "started at revision " + run.revision, run.running ? "running" : run.left ? "interrupted" : "finished"].join(" · ") : "Render queue";
        elapsed.textContent = run.job ? overgo.fmt.elapsed(run.elapsed_ms || 0) : "";
        queue.replaceChildren(el("div", { class: "row" }, el("strong", { text: title }), elapsed,
          run.operation && button("View job", () => overgo.showOperation(run.operation), "quiet"),
          button("Refresh resources", () => load(), "quiet")), progress,
          el("div", { class: "note", text: [render.step && next + " · " + render.step, "Estimate", "Cold " + time(render.cold_ns),
            "Warm " + time(render.warm_ns) + (render.without_load ? " (load time removed)" : ""), "GPU peak " + size(render.peak), "Output " + size(render.output)].filter(Boolean).join(" · ") }),
          el("div", { class: "note", text: "Free now · GPU " + size(render.free_device) + " · Storage " + size(render.free_storage) }),
          ...[render.unavailable, !run.running && render.warning, render.busy && "GPU busy. Check Activity or keep editing while it runs.",
            run.left && "Review the unfinished work and retry. Completed files are kept."].filter(Boolean).map(text => el("div", { class: "refusal", text })));
        jobProgress();
      }
      overgo.subscribe((name, value) => {
        if (name === "operation.snapshot" || name === "operation" && value.status.id === film?.run.operation) jobProgress();
        if (film && (name === "runtime.sessions" || name === "stream.ready")) load();
      });
      const head = part((run, needs, findings, first, mode, redo, id, revision, warning) => {
        const until = overgo.controlInput({ type: "pick", label: "Make it up to", options: [["", "the whole film"], ...(listing.choices.stages || []).map((stage) => [stage, "the " + stage])] });
        const count = {};
        for (const need of needs) count[need.stage] = (count[need.stage] || 0) + 1;
        const blocked = needs.length && needs.every(need => need.waits) ? needs[0].waits : "";
        return [
          el("p", { class: "note", text: modeNames[mode] }),
          el("div", { class: "row my-s2" },
            run.running ? button("Stop", () => ask("/bookstudio/stop", { film: id, job: run.job })) : action("primary", { text: mode === "avatar-audio" ? "Animate speakers" : "Make the film", disabled: !needs.length || !!blocked || !!warning, onclick: () => ask("/bookstudio/make", { film: id, revision, until: until.value }) }),
            run.running || blocked || mode === "avatar-audio" ? null : overgo.field("Make it up to", until),
            first ? null : button("Undo the last change", () => history(false)),
            redo && button("Redo the last change", () => history(true))),
          el("p", { class: "note", role: "status", "aria-label": "how the film goes", text: run.running ? "Being made: " + ((run.said || [])[0] || "started") :
            blocked || (needs.length ? "Still to be made: " + Object.entries(count).map(([stage, n]) => stage + " " + n).join(", ") : "Everything is made.") }),
          run.left ? el("div", { class: "refusal" }, ...run.left.split("\n").map((line) => el("div", { text: line }))) : null,
          found(findings)];
      });
      const needed = part(needs => studioPages(overgo, button, needs, 20, page =>
        overgo.table(["What", "Of", "Waits for"], page.map(need => [need.stage, need.name, need.waits || ""]), "", "Nothing.")));
      const remaining = overgo.fold("What still has to be made", false, needed.host);
      const showRemaining = () => remaining.open && film ? needed.show(film.needs || []) : needed.clear();
      remaining.addEventListener("toggle", showRemaining);
      const finished = part((cut, id, blocked) => {
        if (blocked) return overgo.refused(blocked);
        if (!cut) return el("p", { class: "note", text: "The film is put together once every shot has a take." });
        const file = (of) => "/bookstudio/file?film=" + encodeURIComponent(film.id) + "&part=" + of + "&cut=" + cut.asked;
        const link = (of, name, text) => el("a", { href: file(of), download: name, text });
        const player = el("div");
        if (cut.output) {
          const o = cut.output;
          return card("Last render · " + o.quality + " · " + o.scope + " · " + o.height + "p",
            el("video", { class: "workbench-output", controls: true, src: file("film"), "aria-label": "Rendered output" }),
            el("div", { class: "row" }, el("span", { class: "note", text: overgo.fmt.duration(cut.seconds * 1000) }),
              link("film", film.id + "-" + o.scope + ".mp4", "Save MP4"),
              cut.subtitles && link("subtitles", film.id + "-" + o.scope + ".srt", "Save captions")));
        }
        return [player, el("div", { class: "row my-s2" },
          button("Play the film", () => player.replaceChildren(el("video", { class: "workbench-output", controls: true, src: file("film"), "aria-label": film.script.title }))),
          el("span", { class: "note", text: overgo.fmt.duration(cut.seconds * 1000) }), link("film", cut.film, "Save the film"), link("subtitles", cut.subtitles, "Save its subtitles"),
          link("export", film.id + ".zip", "Save it for an editing program"))];
      });
      const modelFields = [["write", "Writes the script", "chat"], ["draw", "Draws pictures", "image-gen"], ["redraw", "Draws someone in other clothes", "redraw"], ["speak", "Records voices", "speech"],
        ["film", "Draws shots", "video-gen"], ["look", "Looks at takes", "chat"], ["listen", "Writes down what takes say", "transcription"]];
      // Without a choice of what draws, speaks or films, the server takes a model it has. Nothing else is done without one.
      const offered = (key, task, now) => pick([...(models[task] || []), ...(now && !(models[task] || []).some(([id]) => id === now) ? [[now, overgo.fmt.shortID(now) + " (unavailable)"]] : [])],
        !models[task]?.length ? "No compatible recipe" : ["draw", "speak", "film"].includes(key) ? "the server chooses" : "none");
      const movieSettings = part((script, used) => [
        grid(field("Notes to the writing model", ["script", "notes"], prose),
          ...["medium", "materials", "light", "lens", "details", "people"].map((of) => field("Look: " + of, ["script", "look", of], prose))),
        grid(...modelFields.map(([key, label, task]) => field(label, ["models", key], offered(key, task, used[key]))), field("The voice model reads directions in [brackets]", ["models", "directed"], { type: "check" }),
          field("Retakes while something is found", ["retakes"], number), field("Open with titles", ["titles"], { type: "check" }))]);
      const cast = part(script => projectCards(overgo, script, listing, { button, card, field, picture, recording, outfitKey, pick, prose,
        selected: () => outline.row(shot), edit }));
      const library = part((id, revision, people, packs = [], copies = []) => {
        const scopes = { project: "This project only", local: "Local projects only", transfer: "Local projects, exports and peers" };
        const input = (label, control) => overgo.controlInput({ label, ...control });
        const pack = input("Library pack", pick(packs.map(p => [p.id, p.id + " · v" + p.version + " · " + scopes[p.scope]]), "New pack"));
        const name = input("New pack ID", { type: "string", placeholder: "Small letters, digits and hyphens" });
        const source = input("Project cast", pick(people.map(([kind, who, title], i) => [String(i), title + " · " + kind])));
        const scope = input("Consent scope", pick(Object.entries(scopes)));
        const permission = "Permission to save and reuse this likeness and voice within this scope";
        const consent = input(permission, { attrs: { type: "checkbox" } });
        const note = el("p", { class: "note", role: "status" });
        const change = (action, to) => ask("/bookstudio/edit", { film: id, revision, at: ["cast", action, pack.value || name.value.trim()],
          was: packs.find(p => p.id === pack.value)?.version || 0, to });
        const copy = button("Copy into project", () => change("copy", null));
        const save = button("Save pack", () => {
          const [kind, who] = people[source.value];
          return change("save", { [kind]: who, scope: scope.value, consent: consent.checked });
        });
        const newID = overgo.field("New pack ID", name);
        function refresh() {
          const selected = packs.find(p => p.id === pack.value);
          newID.hidden = !!selected;
          const copied = copies.find(p => p.id === pack.value);
          copy.disabled = !selected || !!copied || selected.scope === "project" && selected.film !== id;
          save.disabled = !people.length || !consent.checked || !selected && !name.value.trim();
          save.textContent = selected ? "Save new version" : "Save pack";
          note.textContent = copied ? "This project already has version " + copied.version + "." :
            selected ? "From " + selected.film + ". " + (copy.disabled ? "Permission is limited to that project." :
            "Copies keep this version even if the library changes.") : "Choose a saved pack to copy, or save a member of this project’s cast.";
        }
        pack.onchange = () => {
          scope.value = packs.find(p => p.id === pack.value)?.scope || "project";
          consent.checked = false;
          refresh();
        };
        scope.onchange = source.onchange = () => { consent.checked = false; refresh(); };
        consent.onchange = name.oninput = refresh;
        refresh();
        return [grid(overgo.field("Library pack", pack), copy), note,
          people.length ? [grid(newID, overgo.field("Project cast", source), overgo.field("Consent scope", scope)),
            overgo.field(permission, consent), save] : null,
          copies.map(p => el("div", { class: "row" }, el("span", { text: p.id + " · v" + p.version + " · " + scopes[p.scope] }),
            p.look.medium && button("Use saved look", () => edit(["script", "look"], p.look))))];
      });
      function showLibrary() {
        if (film) library.show(film.id, film.revision, [
          ...(film.script.characters || []).map(c => ["character", c.id, c.name]),
          ...(film.production.presenters || []).map(p => ["presenter", p.id, p.id])
        ], listing.cast, film.cast_packs);
      }

      // ---- its shots, one of them open ----
      function extend(project, revision, id, shown, take, index) {
        const { fps, overlap, frames } = film.extension;
        const recipes = models["video-gen"] || [];
        const available = model => recipes.some(([key]) => !model || key === model);
        const native = take && !shown.restart && available(take.inputs.model);
        const why = shown.restart || (take && !native ? "The saved recipe is unavailable." : "");
        const label = take ? "What happens next" : "New shot from footage";
        const words = overgo.controlInput({ label, ...prose });
        const seconds = n => (n / fps).toFixed(2) + " s";
        const length = overgo.controlInput({ label: "Shot length", ...pick(frames.map(n => [String(n), seconds(n) + " · " + n + " frames"])) });
        const quality = overgo.controlInput({ label: "Shot quality", ...pick([["final", "Final"], ["draft", "Draft"]]) });
        const boundary = el("p", { class: "note" });
        const method = native ? "native" : "reference";
        const make = button(native ? "Continue natively" : "Reference restart", () => ask("/bookstudio/make", {
          film: project, shot: id, extend: { revision, take: index + 1, method, prompt: words.value,
            frames: Number(length.value), draft: quality.value === "draft" }
        }));
        make.disabled = !native && !available(film.models.film);
        const describe = () => {
          const usable = Number(length.value) - (native ? overlap : 0);
          const end = take && (take.to || take.frames);
          boundary.textContent = (take ? "Cut at frame " + end + " · " + seconds(end) + ". " : "Imported footage. ") +
            (native ? "Saved tail and color drift · " + overlap + " repeated frames skipped. " :
              (why ? why + " " : "") + "Use the clip as a video reference for a new shot. ") +
            usable + " new frames · " + seconds(usable) + ". " +
            (quality.value === "draft" ? "Draft cannot save a tail." : "Final saves a tail for the next shot.");
        };
        length.onchange = quality.onchange = describe;
        describe();
        return el("div", { role: "group", "aria-label": label + " settings" },
          card(shown.next ? "Alternate ending for " + shown.next : take ? "Extend this take" : "Start a new shot",
            overgo.field(label, words), grid(overgo.field("Shot length", length), !native && overgo.field("Shot quality", quality)),
            boundary, make, make.disabled && overgo.refused("Choose an available video recipe in Project Settings."),
            native && !shown.next && chain.settings(project, id, revision, index + 1, words, length)));
      }
      const shots = el("div");
      function chooseShot(id) {
        for (const player of shotView.querySelectorAll("video, audio")) player.pause();
        shot = id;
        watched = "";
        position.save(shot);
        showShot();
        if (!timeline.host.hidden) timeline.select(shot);
      }
      const takes = part((id, shown, taken = [], kept, findings, index, revision, project, pending) => {
        const take = taken[index], clip = take?.clip || shown.clip;
        const row = (...items) => el("div", { class: "row my-s2" }, ...items);
        const label = each => "Take " + (taken.indexOf(each) + 1);
        const monitor = el("div"), controls = el("div");
        const stop = () => { for (const video of monitor.querySelectorAll("video")) video.pause(); };
        function watch(each) {
          stop();
          watched = each;
          position.save(id, each, undefined, "take");
          if (each === take) single();
          else showShot();
        }
        function compare() {
          stop();
          const others = taken.filter(each => each !== take);
          const other = studioMenu(overgo, "Compare with", others.map((each, i) => [String(i), label(each)]));
          const pair = el("div");
          const draw = () => {
            stop();
            const b = others[Number(other.value)];
            pair.replaceChildren(overgo.compareResults(clip, b.clip, "video"),
              row(button("Branch from A", () => watch(take)), button("Branch from B", () => watch(b))));
          };
          other.onchange = draw;
          monitor.replaceChildren(row(el("strong", { text: "A · " + label(take) }), overgo.field("B", other)), pair);
          controls.hidden = true;
          draw();
        }
        function single() {
          controls.hidden = false;
          if (!clip) return monitor.replaceChildren(el("p", { class: "note", text: shown.waits || "It is not drawn yet." }));
          const video = el("video", { class: "workbench-output", controls: true, src: contentURL(clip), "aria-label": "shot " + id });
          monitor.replaceChildren(video);
          if (take?.frames) monitor.append(sourceFrame(overgo, video, position, id, take, take.inputs?.fps || film.extension.fps));
          monitor.append(overgo.finishClip(clip, take?.frames));
        }
        single();
        if (take) {
          if (pending && pending.shot === id && pending.take === index + 1) {
            controls.append(button("Approve and continue", () => ask("/bookstudio/make",
              { film: project, shot: id, extend: { revision, take: index + 1, method: "approve" } })));
          }
          if (take.inputs?.overlap_frames) {
            const usable = (take.to || take.frames) - take.from;
            controls.append(el("p", { class: "note", text: "The film uses this take from frame " + take.from + " · " +
              usable + " usable frames · " + (usable / take.inputs.fps).toFixed(2) + " s" }));
          }
          const impact = el("div", { role: "status", "aria-label": "Take changes", class: "note" });
          const inspect = button("Preview changes", async () => {
            inspect.disabled = true;
            const choice = { revision, shot: id, clip: clip === kept ? undefined : clip };
            try {
              const query = new URLSearchParams({ film: project, choice: JSON.stringify(choice) });
              const { reasons = [], joins = [], redraw = [] } = await api.get("/bookstudio/film?" + query, { signal: overgo.signal });
              impact.replaceChildren(el("strong", { text: redraw.length ? "Redraw and refine · " + redraw.join(", ") : "No new shots to render" }),
                ...reasons.map(text => el("div", { text })), ...(joins.length ? [el("div", { text: "Review joins · " + joins.join(", ") })] : []));
            } catch (err) { impact.textContent = overgo.friendlyError(err); }
            finally { inspect.disabled = false; }
          });
          controls.append(row(taken.length > 1 && button("Compare takes", compare), inspect,
            button("Select in this take", () => selection.open(clip)), clip === kept ? button("Let BookStudio choose the take", () => edit(["keep", id], null, kept)) : button("Keep this take", () => edit(["keep", id], clip, kept ?? null)),
            ...ends(["takes", id, String(index)])), impact);
          if (take.inputs?.model) {
            const parent = taken.find(each => each.clip === take.parent);
            const branch = (prompt, locked, refine) => ask("/bookstudio/make", { film: project, shot: id, branch: { revision, take: index + 1, prompt, locked, refine } });
            const draft = take.inputs.preset === "draft";
            controls.append(card(label(take) + (parent ? " from " + label(parent) : "") + " · Seed " + take.seed,
              branchEditor(overgo, button, take.inputs.prompt, branch),
              draft && button("Refine this draft", () => branch(undefined, undefined, true)),
              draft && el("p", { class: "note", text: "Finish the saved prompt and seed at full quality. Compare the result before choosing which take to keep." }),
              el("p", { class: "note", text: "Another seed uses the saved prompt. Rewrite prompt keeps the seed. Choose Keep this take to change the film." }),
              overgo.fold("Saved inputs", false, el("div", { class: "preview-text", text: JSON.stringify(take.inputs, null, 2) }))));
          } else controls.append(el("p", { class: "note", text: "This take has no saved generation inputs or recipe. Select an area to edit it." }));
          controls.append(index + 1 === shown.take ? extend(project, revision, id, shown, take, index)
            : el("p", { class: "note", text: "Keep this take to extend it." }));
        }
        return [
          monitor,
          studioPages(overgo, button, taken, 10, (page, start) => row(...page.map((each, n) => action("chip", { text: "Take " + (start + n + 1) + " · " + each.frames + " frames" + (each.inputs?.preset ? " · " + each.inputs.preset : "") + (each.clip === kept ? " · kept" : "") + ((each.found || []).length ? " · " + each.found.length + " found" : ""),
            "aria-pressed": String(each === take), onclick: () => watch(each) }))), Math.max(0, index)),
          controls,
          row(!take?.inputs && button("Draw another take", () => again(id)), button("Make only this shot", () => ask("/bookstudio/make", { film: project, revision, shot: id }))),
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
          studioPages(overgo, button, beats, 4, (page, start) => el("div", {}, ...page.map((beat, offset) => {
            const n = start + offset;
            return el("div", { role: "group", "aria-label": "beat " + (n + 1) }, grid(
              field("Who", [...path, "beats", String(n), "who"], people), field("Does", [...path, "beats", String(n), "does"], prose), field("Feels", [...path, "beats", String(n), "feels"]),
              field("Says", [...path, "beats", String(n), "line"], prose), field("In the voice of", [...path, "beats", String(n), "voice"], voices), field("How it is said", [...path, "beats", String(n), "tone"])),
              beat.line && beat.voice ? recording("line/" + each.id + "/" + (n + 1)) :
                beat.line && each.drive_speech ? recording("performance/" + each.id) : null,
              button("Remove this beat", () => edit([...path, "beats"], beats.filter((_, other) => other !== n), beats)));
          }))),
          button("Add a beat", () => edit([...path, "beats"], [...beats, {}], beats))];
      });
      const prompt = part((path, now) => [el("pre", { class: "preview-text", "aria-label": "Current shot prompt", text: now || "" }), field("Your own text in its place", [...path, "prompt"], { type: "prose", rows: 6 })]);
      const story = storyEditor(overgo, { part, grid, pick, button, ask });
      const shotView = el("div", {}, takes.host, overgo.fold("Plan a shot", false, story.host),
        overgo.fold("What happens in the shot", false, words.host), overgo.fold("What the video model is told", false, prompt.host));

      function showShot() {
        const row = outline.row(shot);
        shotView.hidden = !row;
        if (!row) { takes.clear(); story.clear(); words.clear(); prompt.clear(); return; }
        if (shot !== row.id) { shot = row.id; watched = ""; }
        outline.show(row, restore === "shot");
        const { scene, each } = row, now = film.shown?.[shot] || {}, taken = film.takes?.[shot];
        const path = ["script", "scenes", scene.id, "shots", shot], voiced = Object.fromEntries(Object.entries(film.made || {}).filter(([key]) => key.startsWith("line/" + shot + "/")));
        // Distinct requests can produce the same clip. Keep browsing the
        // exact request selected even after a background result arrives.
        const index = (taken || []).findIndex(t => t.clip === watched?.clip && t.asked === watched.asked && t.seed === watched.seed);
        takes.show(shot, now, taken, film.keep?.[shot], (film.found || []).filter(f => f.shot === shot),
          index >= 0 ? index : (now.take || 0) - 1, film.revision, film.id,
          !film.run.running && film.chain?.review && film.chain.revision === film.revision && film.chain);
        story.show(film.id, film.revision, each, film.story_locks?.[shot], taken?.[now.take - 1], !!(each.source || each.talk?.length || film.book));
        words.show(path, each, voiced, film.made?.["performance/" + shot], film.script.voices, scene.place, film.script.places);
        prompt.show(path, now.prompt, each.prompt);
        if (restore === "frame" || restore === "take") {
          const target = takes.host.querySelector(restore === "frame" ? '[aria-label="Source frame"]' : '[aria-pressed="true"]');
          if (target && index >= 0) target.focus();
          else outline.show(row, true);
        }
        restore = null;
      }

      const modeNames = { movie: "Movie", "avatar-script": "Avatar Reads Script", "avatar-audio": "Avatar Follows Audio" };
      const projectTitle = part(() => field("Title", ["script", "title"]));
      const settings = part(projectForm);
      const presenter = part(presenterForm);
      const performance = part(audioReader);
      const sources = part((production, id, track, revision) => {
        const { mode, reading, recording, footage } = production;
        return [
          mode === "avatar-script" && card("Reading script", el("pre", { class: "preview-text", text: reading })),
          mode === "movie" && recording && card("Recording", el("audio", { controls: true, "aria-label": "Source recording", src: contentURL(track?.mix[0].file || recording) })),
          footage && card("Footage", el("video", { class: "workbench-output", controls: true, "aria-label": "Source footage", src: contentURL(footage) }), overgo.finishClip(footage)),
          footage && mode === "movie" && extend(id, revision, "", {}, null, -1)];
      });
      const chain = clipChain(overgo, { button, card, grid, part, pick, ask, review: id => {
        chooseShot(id); shotView.scrollIntoView();
      } });
      const output = readerOutput(overgo, { part, card, grid, pick, button, ask });
      const rehearsal = rehearsals(overgo, act);
      const editors = { still: [], repaint: [], clip: [], frames: [] };
      const selection = trackedSelection(overgo, { part, card, grid, pick, button, edit, editors, outfitKey });
      const direct = performanceEditor(overgo, { grid, pick, button, supported: id =>
        Array.isArray(media) && media.some(r => r.recipe === id && !r.refusal && r.controls?.some(c => c.name === "prompt")) });
      const timeline = mixedTimeline(overgo, { part, card, grid, pick, button, act, output, direct, edit });
      const canvas = part((id, picture, look, shots, avatar) => studioCanvas(overgo, {
        media, looks: listing.looks, button, pick, id, picture, look,
        setStill: id && !picture && (image => edit(["production", "still"], image, null)),
        insert: shots && (image => selectFilm(id, "", image)),
        present: avatar && (image => presenter.portrait(image))
      }));
      const reader = scriptReader(overgo, { part, grid, pick, card, button, edit, again, ask, direct });
      const shotless = el("p", { class: "note", text: "Its shots are here once the script is written." });
      const view = el("div", { hidden: true }), storyboard = el("div");
      overgo.sectionsInto(view)(overgo.heading("section", "The film"), head.host, queue, overgo.fold("Project Settings", false, settings.host), overgo.fold("Cast library", false, library.host), presenter.host, reader.host, sources.host, timeline.host, selection.host, output.host, finished.host, remaining);
      overgo.sectionsInto(storyboard)(overgo.heading("section", "Shots"), shotless, chain.status.host, shots, shotView, overgo.heading("section", "Who and what is in it"), cast.host);
      view.append(storyboard);
      const load = overgo.read(trouble, async (signal) => open ? await api.get("/bookstudio/film?film=" + encodeURIComponent(open), { signal }) : null, (now) => {
        trouble.replaceChildren();
        const changed = film?.id !== now?.id || film?.production.mode !== now?.production.mode;
        if (film && changed) {
          for (const player of performance.host.querySelectorAll("audio, video")) player.pause();
          performance.clear();
          rehearsal.reset();
          selection.reset();
          for (const player of view.querySelectorAll("video, audio")) player.pause();
          for (const part of [takes, story, words, prompt, cast, presenter, reader, timeline, sources, finished]) part.clear();
          shots.replaceChildren();
        }
        if (now && (!position || now.id !== film?.id)) {
          position = studioPosition(now.id);
          shot = position.saved?.shot || "";
          watched = position.saved?.take;
          restore = shot && (position.saved?.focus || "shot");
        }
        film = now;
        if (!music.hidden) showMusic();
        view.hidden = !film;
        if (!film) {
          follow();
          return;
        }
        const script = film.script;
        head.show(film.run, film.needs || [], (film.found || []).filter((finding) => !finding.shot), !film.before && !film.changed, film.production.mode, !!film.after, film.id, film.revision, film.render?.warning);
        renderQueue(film);
        if (remaining.open) showRemaining();
        projectTitle.show(film.id, script.title);
        settings.show(film.id, film.production);
        showLibrary();
        const recorded = film.production.mode === "avatar-audio" && film.soundtrack;
        if (recorded) performance.show(film.id, film.production, recorded, film.recorded, script.title, film.preview?.portrait, film.production.cuts?.length ? film.screens : undefined, film.transfer_blocked);
        if (musicProject === film.id) { musicProject = ""; workspace("Music"); }
        else if (changed) workspace(recorded ? "Lip sync" : "BookStudio");
        sources.show(film.production, film.id, film.soundtrack, film.production.mode === "movie" && film.production.footage && film.revision);
        timeline.host.hidden = !film.screens?.length && !film.sequence_error;
        if (timeline.host.hidden) timeline.clear();
        selection.show(film);
        if (!timeline.host.hidden) timeline.show(film.id, film.screens || [], film.production, film.lines, cutaway, (film.screens || []).map(s => {
          const t = film.takes?.[s.source || s.shot]?.find(t => t.clip === (s.original_clip || s.clip));
          if (t) return { tail: t.to && t.to !== t.frames ? null : t.tail, from: t.inputs?.continuation_latent_id, mode: t.inputs?.mode, checked: t.checked, found: t.found };
        }), film.production.mode === "movie" && shot, film.revision, film.sequence_error, film.preview?.portrait);
        if (cutaway && timeline.host.hidden) trouble.append(overgo.refused("Choose a project with a timeline before placing a picture."));
        storyboard.hidden = film.production.mode !== "movie";
        canvas.show(film.id, film.production.still, script.look, !timeline.host.hidden, storyboard.hidden);
        canvas.host.hidden = false;
        presenter.host.hidden = !storyboard.hidden;
        if (storyboard.hidden) presenter.show(film.id, film.production, film.preview, film.revision, film.run.running);
        output.host.hidden = !film.output;
        if (film.output) output.show(film.id, film.revision, film.output, film.pending, film.cut, film.run, film.screens);
        finished.host.hidden = storyboard.hidden && !film.cut?.output;
        reader.host.hidden = !film.lines?.length;
        if (!reader.host.hidden) reader.show(film.id, film.production, film.lines, film.revision, film.run.running,
          speechControls(film.production).some(c => c.name === "reference_text"));
        finished.show(finished.host.hidden ? null : film.cut || null, film.id, film.transfer_blocked);
        follow();
        if (storyboard.hidden) return;
        chain.status.show(film.id, film.revision, film.chain, film.run.running, film.extension);
        movieSettings.show({ notes: script.notes, look: script.look, retakes: film.retakes, titles: film.titles }, film.models || {}, models, film.id);
        addBook.host.hidden = !!film.book || !!script.scenes?.length;
        if (!addBook.host.hidden) addBook.show(film.id);
        outline = shotOutline(overgo, film, chooseShot);
        shots.replaceChildren(outline.host);
        cast.show({ hasShots: !!outline.row(), characters: script.characters, places: script.places, props: script.props, voices: script.voices }, Object.fromEntries(Object.entries(film.made || {}).filter(([key]) => !key.startsWith("line/"))));
        shotless.hidden = !!(script.scenes || []).length;
        showShot();
      }, { loading: null });
      // follow reads the film again whenever its run has news. This and what a person does here is shown without the page's
      // events, which behind the model swapper come from another process than the one that makes the films.
      let following;
      async function follow() {
        const run = film?.run;
        if (following && following.job === run?.job && run.running) return;
        following?.controller.abort();
        following = null;
        if (!run?.running) return;
        const controller = new AbortController();
        following = { job: run.job, controller };
        const signal = AbortSignal.any([overgo.signal, controller.signal]);
        const news = await overgo.quiet(api.get("/bookstudio/progress?film=" + encodeURIComponent(film.id) + "&after=" + run.lines, { signal }), "the film is not followed");
        if (signal.aborted) return;
        following = null;
        if (news) load();
      }

      // ---- the films, and a new one ----
      const chosen = part((films) => {
        if (!films.length) return overgo.empty("There are no films yet. Start a project below.");
        const input = overgo.controlInput({ type: "pick", label: "Film", options: films.map((each) => [each.id, each.title + " · " + each.shots + (each.shots === 1 ? " shot" : " shots") + (each.running ? " · being made" : "")]) });
        input.value = open;
        input.addEventListener("change", () => selectFilm(input.value));
        return overgo.field("Film", input);
      });
      const list = overgo.read(trouble, (signal) => api.get("/bookstudio/films", { signal }), (now) => {
        listing = now;
        showLibrary();
        if (!open && !asset) followAddress();
        if (!open && !asset && now.films.length) selectFilm(now.films[0].id);
        chosen.show(now.films, open);
      }, { loading: null });

      function importText(label, target, accept = "text/plain,text/markdown,.txt,.md") {
        const file = overgo.controlInput({ type: "file", label, accept });
        file.addEventListener("change", () => act(async () => { if (file.files[0]) target.value = await file.files[0].text(); }));
        return el("div", { class: "row my-s2" }, file, button(label, () => file.click()));
      }

      function movieForm() {
        const book = overgo.controlInput({ type: "prose", label: "Text of the book", rows: 8, placeholder: "Paste it here, with a line like Chapter 2 before each chapter." });
        const notes = overgo.controlInput({ type: "prose", label: "Notes to the writing model", rows: 2 }), count = overgo.controlInput({ type: "number", label: "About how many shots" });
        const look = overgo.controlInput({ type: "pick", label: "Look", options: listing.looks.map((each) => [each.name, each.name.replaceAll("_", " ")]) });
        const used = modelFields.map(([key, label, task]) => {
          const input = overgo.controlInput({ label, ...offered(key, task) });
          if (["write", "draw", "speak"].includes(key)) input.value = models[task]?.[0]?.[0] || "";
          return { key, label, input };
        });
        const host = el("div", {}, grid(overgo.field("Look", look), overgo.field("About how many shots", count), overgo.field("Notes to the writing model", notes)),
          overgo.field("Text of the book", book), importText("Read the book from a file", book), grid(...used.map(({ label, input }) => overgo.field(label, input))));
        return { host, value: () => ({ book: book.value, notes: notes.value, shots: Number(count.value), look: listing.looks.find((each) => each.name === look.value),
          models: Object.fromEntries(used.map(({ key, input }) => [key, input.value])) }) };
      }

      function source(saved, key, label, accept) {
        const input = overgo.controlInput({ type: "file", label, accept });
        const name = el("span", { class: "note", text: saved[key] ? "Saved " + key : "" });
        const allowed = overgo.capabilities()?.media?.intake_accept;
        const blocked = allowed && !accept.split(",").some(type => allowed.includes(type));
        input.addEventListener("change", () => { name.textContent = [...input.files].map(file => file.name).join(" → "); });
        const host = el("div", { class: "row my-s2" }, input, action("secondary", { text: (saved[key] ? "Replace " : "Choose ") + label.toLowerCase(),
          disabled: blocked, onclick: () => input.click() }), name, blocked && overgo.refused("This server does not accept " + accept + " files."));
        return { host, input, key, accept, name };
      }

      const formats = "audio/wav,audio/flac,audio/mpeg,audio/mp4,audio/ogg,audio/webm,video/mp4,video/webm,.m4b,.m4a";
      async function uploadRecording(files, signal) {
        const limit = overgo.capabilities()?.media?.max_media_bytes, sources = [];
        if (!limit) throw new Error("The server has no recording upload limit configured.");
        for (const file of files) {
          const ext = file.name.split(".").pop().toLowerCase();
          const mediaType = ({ wav: "audio/wav", mp4: "video/mp4", ogg: "audio/ogg", m4b: "audio/mp4", m4a: "audio/mp4", mp3: "audio/mpeg", flac: "audio/flac" })[ext] || file.type;
          const parts = [];
          for (let start = 0; start < file.size; start += limit) {
            const part = await api.upload("/artifacts/intake?recording", file.slice(start, start + limit), { signal, mediaType });
            parts.push(part.id);
          }
          if (!parts.length) throw new Error(file.name + " is empty.");
          sources.push({ title: file.name, parts });
        }
        return sources;
      }

      // A single audio element plays the mix in file order. The picture follows
      // its clock and holds through gaps. Guide comparison is confined to the audition below.
      function audioReader(id, production, track, shots = [], title, portrait, screens = [], blocked) {
        const { rate, samples, mix, chapters } = track, ranges = production.ranges || [];
        const seconds = sample => (sample / rate).toFixed(3) + " s";
        const canvas = el("canvas", { class: "recording-wave", width: 1344, height: 96, "aria-label": "Recording waveform" });
        // The guide's sample offsets already include its delay. Only the
        // display changes here. The player stays on the original mix.
        const waves = new Map([["mix", mix]]);
        const choices = [["mix", "Original mix"]];
        function offer(key, title, parts) {
          if (!parts?.length || !parts.every(p => p.peaks?.length)) return;
          waves.set(key, parts);
          choices.push([key, title]);
        }
        offer("stem", "Speech stem", track.guide);
        for (const [id, parts] of Object.entries(track.guides || {})) offer("speaker:" + id, "Guide · " + id, parts);
        const sourceMenu = studioMenu(overgo, "Waveform source", choices, "mix");
        sourceMenu.onchange = () => zoom(left, right);
        let left = 0, right = samples;
        const context = canvas.getContext("2d"), pixel = at => canvas.width * (at - left) / (right - left);
        const caption = el("p", { class: "note", "aria-label": "Current transcript" });
        const cast = el("p", { class: "note", "aria-label": "Current performance" });
        const player = el("div"), screen = el("div"), ready = shots.filter(s => s.clip);
        const playhead = el("progress", { class: "recording-position", "aria-label": "Position in recording", max: samples, value: 0 });
        let piece, audio, picture, video, tick, stop = samples, index = -1;
        // Rebuild peak columns only on zoom. Handle drags paint at most one column per pixel.
        const peaks = new Uint8Array(canvas.width), markers = new Set();
        function zoom(start, end) {
          left = start;
          right = end;
          for (const { slider, value } of [from, to]) {
            slider.min = left;
            slider.max = right;
            slider.value = value();
          }
          peaks.fill(0);
          const parts = waves.get(sourceMenu.value);
          for (let p = firstAfter(parts, left, p => p.to); p < parts.length && parts[p].from < right; p++) {
            const part = parts[p], bins = part.peaks || [];
            const scale = bins.length / (part.to - part.from);
            const width = (pixel(part.to) - pixel(part.from)) / bins.length;
            const start = Math.max(0, Math.floor((left - part.from) * scale));
            const end = Math.min(bins.length, Math.ceil((right - part.from) * scale));
            for (let i = start; i < end; i++) {
              const x = pixel(part.from) + i * width;
              for (let j = Math.max(0, Math.floor(x)); j < Math.min(canvas.width, x + width); j++) peaks[j] = Math.max(peaks[j], bins[i]);
            }
          }
          markers.clear();
          for (let i = firstAfter(chapters, left - 1, c => c.at); i < chapters.length && chapters[i].at < right; i++) {
            markers.add(Math.floor(pixel(chapters[i].at)));
          }
          for (const s of production.sections || []) {
            if (s.to <= left || s.from >= right) continue;
            markers.add(Math.floor(pixel(s.from)));
            markers.add(Math.floor(pixel(s.to)));
            for (const beat of s.beats || []) markers.add(Math.floor(pixel(s.from + beat)));
          }
          draw();
        }
        const loop = overgo.controlInput({ label: "Loop range", type: "check", attrs: { type: "checkbox" } });
        let repeatFrom;
        const play = button("Play range", () => seek(from.value(), true, to.value(), from.value()));
        const focus = button("Zoom to range", () => zoom(from.value(), to.value()));
        const use = button("Use for preview", () => {
          audio.pause();
          edit(["production", "preview"], { ...production.preview, from: from.value() / rate, to: to.value() / rate });
        });
        const presenters = (production.presenters || []).map(p => p.id);
        const speaker = overgo.controlInput({ label: "Range speaker", ...pick(presenters, "Hold picture") });
        const overlap = overgo.controlInput({ label: "Overlap speaker", ...pick(presenters, "No overlap") });
        let suggested;
        const turns = speakerTurns(overgo, { button, pick, grid, source, formats, uploadRecording, act, edit, studioPages },
          { id, production, track, seconds, pause: () => audio.pause(), selection: () => ({ start: from.value(), end: to.value() }),
            select: (start, end, timed) => select(start, end, -1, true, timed), current: revision => film?.id === id && film.revision === revision });
        const words = overgo.controlInput({ label: "Range transcript", ...prose });
        const status = el("p", { class: "note", role: "status", "aria-label": "Selected range" });
        function boundary(label) {
          const input = type => overgo.controlInput({ label: label + (type === "range" ? " handle" : " sample"), attrs: { class: "text", type, min: 0, max: samples, step: 1 } });
          const slider = input("range"), number = input("number");
          const update = value => { slider.value = number.value = value; };
          slider.oninput = () => { number.value = slider.value; draw(); };
          number.oninput = () => {
            slider.value = number.value;
            if (number.valueAsNumber < left || number.valueAsNumber > right) zoom(0, samples);
            else draw();
          };
          return { update, value: () => number.valueAsNumber, field: overgo.field(label + " sample", number), slider };
        }
        const from = boundary("Start"), to = boundary("End");
        const sections = recordingSections(overgo, { button, grid, edit, importText }, production,
          { rate, seconds, from, to, select, speaker, overlap, pause: () => audio.pause(), playhead: () => playhead.value });
        const layer = pictureMonitor(overgo, screen, sync, "Section picture", "Section movie");
        const monitor = recordingStage(overgo, production, track, { title, portrait, screen: layer.display, screens, canvas, player, playhead, button,
          choose(section, i) {
            if (!production.sections?.length) return select(section.from, section.to);
            for (const menu of [sections.querySelector('[aria-label="Recording section"]'), timeline.host.querySelector('[aria-label="Direct section"]')]) {
              if (menu?.reveal(String(i))) menu.dispatchEvent(new Event("change"));
            }
          }
        });
        if (choices.length > 1) canvas.before(el("div", { class: "performance-row" },
          overgo.field("Waveform source", sourceMenu), el("span", { class: "note", text: "Playback uses the original mix." })));
        // Cue times are local to the speaker's turn. Keep the same samples
        // of the mix under each direction when a boundary moves.
        const transcript = r => r?.words?.map(w => w.text).join(" ") || r?.text || "";
        function portion(r, start, end) {
          const performance = r.performance && { ...r.performance };
          if (performance?.cues) performance.cues = performance.cues.map(c => ({ ...c,
            from: Math.max(start, r.from + c.from) - start, to: Math.min(end, r.from + c.to) - start
          })).filter(c => c.from < c.to);
          const words = r.words?.filter(w => w.from < end && start < w.to).map(w =>
            ({ ...w, from: Math.max(start, w.from), to: Math.min(end, w.to) }));
          return { ...r, from: start, to: end, performance, words: words?.length ? words : undefined };
        }
        function replace(first, count, ...parts) {
          const next = ranges.slice();
          next.splice(first < 0 ? next.length : first, count, ...parts);
          audio.pause();
          // A cutaway is relative to a screen, which starts again at each
          // file or range boundary. Move its source offset with the trim.
          if (count && production.cuts?.length && !production.sections?.length && (count !== parts.length ||
              parts.some((r, i) => r.from !== ranges[first + i].from || r.to !== ranges[first + i].to))) {
            const affected = new Map(film.screens.filter(s => s.shot.startsWith("recording/") &&
              s.pictures?.length && s.at >= ranges[first].from && s.at < ranges[first + count - 1].to).map(s => [s.shot, s]));
            const cuts = production.cuts.flatMap(c => {
              const s = affected.get(c.shot);
              if (!s) return [c];
              const kept = [];
              for (const r of parts) {
                const start = Math.max(s.at + c.from, r.from), end = Math.min(s.at + c.to, r.to, s.at + s.samples);
                if (start >= end) continue;
                const at = Math.max(r.from, mix.find(p => p.from <= start && start < p.to).from,
                  chapters.findLast(c => c.at <= start).at);
                kept.push({ ...c, shot: "recording/" + at, from: start - at, to: end - at, offset: (c.offset || 0) + start - s.at - c.from });
              }
              return kept;
            }).sort((a, b) => a.from - b.from);
            if (affected.size) return edit(["production"], { ...production, ranges: next, cuts }, production);
          }
          if (suggested || ranges.some(r => r.words)) return edit(["production"], { ...production, ranges: next }, production);
          edit(["production", "ranges"], next, production.ranges ?? null);
        }
        const tokens = () => words.value.trim().split(/\s+/).filter(Boolean);
        function saveSelection(split) {
          const r = ranges[index] || suggested, start = from.value(), end = to.value();
          const text = tokens();
          if (r?.words && text.length !== r.words.length) return rangeActions();
          const corrected = r?.words ? { ...r, words: r.words.map((w, i) => ({ ...w, text: text[i] })) } : r;
          const selected = portion(corrected || {}, start, end);
          selected.speaker = speaker.value;
          selected.overlap = overlap.value;
          if (!r?.words) selected.text = words.value;
          if (!selected.speaker) delete selected.performance;
          else if (selected.performance && (selected.overlap || selected.performance.listener === selected.speaker)) delete selected.performance.listener;
          const parts = [];
          if (split && r.from < start) {
            parts.push(portion(corrected, r.from, start));
            if (selected.text === r.text) selected.text = "";
          }
          parts.push(selected);
          if (split && end < r.to) parts.push({ ...portion(corrected, end, r.to), text: "" });
          replace(index, index >= 0 ? 1 : 0, ...parts);
        }
        const save = button("Save range", () => saveSelection(false));
        const split = button("Split range", () => saveSelection(true));
        function joinedCues(a, b) {
          return [...(a.performance?.cues || []), ...(portion(b, a.from, b.to).performance?.cues || [])];
        }
        const move = button("Move shared boundary", () => {
          const left = from.value() !== ranges[index].from;
          const first = left ? index - 1 : index, at = left ? from.value() : to.value();
          let a = ranges[first], b = ranges[first + 1];
          if (a.words || b.words) {
            const words = [...(a.words || []), ...(b.words || [])];
            a = { ...a, words };
            b = { ...b, words };
          }
          if (a.speaker && a.speaker === b.speaker) {
            const cues = joinedCues(a, b);
            const both = r => ({ ...r, from: a.from, performance: { ...r.performance, cues } });
            return replace(first, 2, portion(both(a), a.from, at), portion(both(b), at, b.to));
          }
          replace(first, 2, portion(a, a.from, at), portion(b, at, b.to));
        });
        const merge = button("Merge with next", () => {
          const a = ranges[index], b = ranges[index + 1];
          const joined = portion(a, a.from, b.to);
          joined.text = [a.text, b.text].filter(Boolean).join(" ");
          if (a.words || b.words) joined.words = [...(a.words || []), ...(b.words || [])];
          if (a.speaker) joined.performance = { ...a.performance, cues: joinedCues(a, b) };
          replace(index, 2, joined);
        });
        function onTimeline(label) {
          if (!timeline.select("recording/" + ranges[index].from)) {
            status.textContent = "Pause the timeline to load the updated ranges.";
            return;
          }
          const field = timeline.host.querySelector('[aria-label="' + label + '"]');
          if (field) field.focus();
          else status.textContent = "Pause the timeline to load the updated ranges.";
        }
        const cues = button("Listener and cues", () => onTimeline("Silent listener"));
        const remove = button("Remove range", () => replace(index, 1));
        const tools = el("div", { class: "row" }, split, move, merge, cues, button("Edit cutaway", () => onTimeline("Cutaway source")), remove);
        speaker.onchange = overlap.onchange = words.oninput = rangeActions;
        function rangeActions() {
          overlap.disabled = !speaker.value;
          for (const option of overlap.options) option.disabled = !!speaker.value && option.value === speaker.value;
          if (!speaker.value || overlap.value === speaker.value) overlap.value = "";
          const start = from.value(), end = to.value();
          const valid = Number.isInteger(start) && Number.isInteger(end) && start >= 0 && end > start && end <= samples;
          play.disabled = focus.disabled = use.disabled = !valid;
          const prev = ranges[index - 1], r = ranges[index], next = ranges[index + 1];
          const timed = (r || suggested)?.words;
          const unchanged = r && speaker.value === (r.speaker || "") && overlap.value === (r.overlap || "") && words.value === transcript(r);
          const compatible = other => !(r?.words && other?.text || other?.words && r?.text);
          save.disabled = !valid || ranges.some((other, i) => i !== index && other.from < end && start < other.to);
          split.disabled = !r || !valid || start < r.from || end > r.to || start === r.from && end === r.to;
          move.hidden = !valid || !unchanged || !(
            compatible(prev) && prev?.to === r.from && start !== r.from && start > prev.from && end === r.to ||
            compatible(next) && next?.from === r.to && end !== r.to && end < next.to && start === r.from);
          merge.disabled = !unchanged || !next || !compatible(next) || start !== r.from || end !== r.to || r.to !== next.from ||
            r.speaker !== next.speaker || r.overlap !== next.overlap || r.performance?.listener !== next.performance?.listener ||
            !!r.performance?.neutral_prompt !== !!next.performance?.neutral_prompt;
          if (Object.values(production.locks || {}).some(Boolean)) {
            save.disabled = split.disabled = move.disabled = merge.disabled = remove.disabled = true;
            status.textContent = "Unlock the timeline tracks to edit speaker ranges.";
          } else if (timed && tokens().length !== timed.length) {
            save.disabled = split.disabled = true;
            status.textContent = "Keep one word per timestamp (" + timed.length + "). Use Shot caption for an untimed replacement.";
          } else status.textContent = !valid ? "Choose a start before the end, within the recording." : save.disabled && move.hidden ?
            "Select a saved range to edit it, or choose an unassigned interval." : seconds(start) + " – " + seconds(end) + " · " + (end - start) + " samples";
        }
        function draw() {
          rangeActions();
          const start = from.value(), end = to.value();
          monitor.range(start, end);
          const style = getComputedStyle(panel);
          context.clearRect(0, 0, canvas.width, canvas.height);
          context.fillStyle = style.getPropertyValue("--acc-soft");
          context.fillRect(pixel(start), 0, pixel(end) - pixel(start), canvas.height);
          const bright = style.getPropertyValue("--acc"), a = pixel(start), b = pixel(end);
          context.fillStyle = bright;
          for (let x = 0; x < canvas.width; x += 6) {
            const peak = Math.max(...peaks.subarray(x, x + 6));
            const h = Math.max(1, Math.round(peak * canvas.height / 100));
            context.globalAlpha = x >= a && x < b ? 1 : 0.5;
            context.fillRect(x, (canvas.height - h) / 2, 4, h);
          }
          context.globalAlpha = 1;
          context.fillStyle = style.getPropertyValue("--ink");
          for (const x of markers) context.fillRect(x, 0, 2, canvas.height);
        }
        // Hold the preceding frame through gaps, or the first before playback.
        const takeAt = at => ready[Math.max(0, firstAfter(ready, at, r => r.from) - 1)];
        function sync() {
          cancelAnimationFrame(tick);
          if (!audio.paused && audio.isConnected) tick = requestAnimationFrame(sync);
          const at = piece.from + Math.round(audio.currentTime * rate);
          playhead.value = at;
          if (at >= stop && stop < piece.to && !audio.paused) {
            if (loop.checked && repeatFrom != null) return seek(repeatFrom, true, stop, repeatFrom);
            audio.pause();
            stop = samples;
          }
          const turn = atSample(ranges, at);
          const text = turn?.words ? atSample(turn.words, at)?.text || "" : turn?.text || "";
          if (caption.textContent !== text) caption.textContent = text;
          const cue = turn?.performance?.cues?.find(c => c.from <= at - turn.from && at - turn.from < c.to);
          const active = turn?.speaker ? [onCamera(production.presenters.find(p => p.id === turn.speaker), turn.performance?.listener, turn.overlap),
            cue?.gaze, cue?.gesture, cue?.expression].filter(Boolean).join(" · ") : "";
          if (cast.textContent !== active) cast.textContent = active;
          const shot = takeAt(at);
          if (picture !== shot) {
            picture = shot;
            video = shot && el("video", { class: "workbench-output", "aria-label": "Recorded performance", src: contentURL(shot.clip) });
            if (video) { video.muted = true; video.onloadedmetadata = sync; }
            screen.replaceChildren(...(video ? [video] : []));
          }
          const cut = monitor.show(at, turn, shot);
          layer.showCut(cut, at, rate, audio.paused, !!shot);
          if (!video?.readyState) return;
          const hold = audio.paused || at < shot.from || at >= shot.to;
          const time = Math.max(0, (Math.min(at, shot.to) - shot.from + (shot.skip || 0)) / rate);
          syncPicture(overgo, video, Math.min(time, video.duration), hold, status);
        }
        function seek(at, play, until = samples, repeat) {
          const next = mix[firstAfter(mix, at, p => p.to)];
          if (!next || at < next.from) return;
          stop = until;
          repeatFrom = repeat;
          if (!play) audio?.pause();
          if (next !== piece) {
            if (audio) audio.pause();
            piece = next;
            audio = el("audio", { controls: true, "aria-label": "Source recording", src: contentURL(next.file) });
            player.replaceChildren(audio);
            audio.onplay = audio.onpause = audio.onseeked = audio.ontimeupdate = sync;
            audio.onended = () => {
              if (current !== audio || !audio.isConnected) return;
              if (piece.to < stop) seek(piece.to, true, stop, repeatFrom);
              else if (loop.checked && repeatFrom != null) seek(repeatFrom, true, stop, repeatFrom);
            };
          }
          const current = audio;
          const ready = () => {
            if (current !== audio || !current.isConnected) return;
            audio.currentTime = (at - piece.from) / rate;
            if (play) audio.play().catch(error => { status.textContent = error.message; });
          };
          audio.onloadedmetadata = null;
          if (audio.readyState) ready();
          else audio.onloadedmetadata = ready;
        }
        function select(start, end, n = -1, anonymous = false, timed) {
          index = n;
          suggested = timed && { from: start, to: end, words: timed };
          tools.hidden = n < 0;
          cues.hidden = !ranges[n]?.speaker;
          from.update(start);
          to.update(end);
          speaker.value = anonymous ? "" : n < 0 ? production.presenter || "" : ranges[n].speaker || "";
          overlap.value = ranges[n]?.overlap || "";
          words.value = transcript(ranges[n] || suggested);
          if (left === 0 && right === samples && audio) draw();
          else zoom(0, samples);
          seek(start, false);
        }
        function scrub(event) {
          const at = left + Math.floor((right - left) * event.offsetX / canvas.clientWidth);
          seek(Math.max(left, Math.min(right - 1, at)), false);
        }
        canvas.onclick = scrub;
        canvas.onpointermove = event => { if (event.buttons === 1) scrub(event); };
        const chapter = (c, i) => select(c.at, chapters[i + 1]?.at ?? samples);
        const saved = production.preview;
        const start = Math.round((saved?.from || 0) * rate), end = saved?.to ? Math.round(saved.to * rate) : samples;
        if ((saved?.from || saved?.to) && start >= 0 && start < end && end <= samples) select(start, end);
        else chapter(chapters[0], 0);
        const take = studioMenu(overgo, "Recorded take", ready.map((s, i) =>
          [String(i), seconds(s.from) + " – " + seconds(s.to) + (s.approved ? " · Approved" : " · Review")]), ready.findIndex(s => !s.approved));
        const approve = button("Approve recorded take", () => {
          audio.pause();
          const s = ready[Number(take.value)];
          edit(["keep", s.take_key], s.clip);
        });
        take.onchange = () => { approve.disabled = !!ready[Number(take.value)]?.approved; };
        take.onchange();
        const intervals = [], cutaways = new Set(production.cuts?.map(c => c.shot));
        let last = 0;
        function gap(end) {
          const start = last;
          if (start < end) intervals.push(() => button("Unassigned · " + seconds(start) + " – " + seconds(end), () => select(start, end, -1, true)));
        }
        ranges.forEach((r, i) => {
          gap(r.from);
          const held = cutaways.has("recording/" + r.from) ? "Cutaway" : "Hold";
          const label = r.overlap ? r.speaker + " + " + r.overlap : r.speaker || held;
          intervals.push(() => button(label + " · " + seconds(r.from) + " – " + seconds(r.to), () => select(r.from, r.to, i)));
          if (r.performance?.listener) intervals.push(() => el("span", { class: "note", text: r.performance.listener + " listening" }));
          last = r.to;
        });
        gap(samples);
        monitor.show(from.value(), atSample(ranges, from.value()), takeAt(from.value()));
        return [monitor.stage, card("Recorded performance",
          el("p", { class: "note", text: rate + " Hz · " + samples + " samples · " + seconds(samples) + (track.guide ? " · Speech stem drives lips" : "") }),
          cast, caption,
          ready.length > 0 && el("div", { class: "row" }, overgo.field("Recorded take", take),
            button("Review take", () => { const s = ready[Number(take.value)]; seek(s.from, true, s.to); }), approve),
          studioPages(overgo, button, chapters, 10, (page, start) =>
            el("div", { class: "row" }, ...page.map((c, i) => button(c.title + " · " + seconds(c.at), () => chapter(c, start + i))))),
          turns, from.slider, to.slider, grid(from.field, to.field, overgo.field("Range speaker", speaker), overgo.field("Overlap speaker", overlap)), status,
          overgo.field("Range transcript", words), importText("Import transcript for range", words),
          el("div", { class: "row" }, play, overgo.field("Loop range", loop), focus, button("Zoom out", () => zoom(0, samples)),
            button("Full recording", () => select(0, samples)), use),
          el("div", { class: "row" },
            button("Send range to output", () => output.select(from.value(), to.value())), save,
            blocked ? overgo.refused(blocked) : el("a", { href: "/bookstudio/file?film=" + encodeURIComponent(id) + "&part=export", download: id + ".zip", text: "Export timeline and original mix" })),
          tools,
          sections,
          el("p", { class: "note", text: "Only assigned speakers animate. Move a handle to trim a range. Split keeps timed words with the audio and leaves an untimed transcript on the first part." }),
          studioPages(overgo, button, intervals, 12, page => el("div", { class: "row" }, ...page.map(draw => draw()))))];
      }

      function speechControls(saved) {
        return (Array.isArray(media) && media.find(c => c.recipe === saved.speech)?.controls) || [];
      }

      function presenterForm(id, saved, preview, revision, running) {
        rehearsal.reset();
        const speakers = saved.presenters || [], overrides = saved.overrides || [], selection = saved.preview || {};
        const reading = saved.mode === "avatar-script";
        const input = (label, control, value) => {
          const node = overgo.controlInput({ label, ...control });
          node.setAttribute("aria-label", label);
          if (control.type === "check") node.checked = !!value;
          else if (value != null) node.value = value;
          return node;
        };
        const named = node => overgo.field(node.getAttribute("aria-label"), node);
        const scenes = (film.script.scenes || []).map(s => s.id);
        const scene = scenes.length ? studioMenu(overgo, "Presenter scene", pick(scenes, "Project default").options, selection.scene)
          : input("Presenter scene", { type: "string", placeholder: "Optional scene ID" }, selection.scene);
        const speaker = input("Presenter", pick(speakers.map(p => p.id), "New presenter"));
        const line = reading && studioMenu(overgo, "Preview line", saved.reading.split("\n").map((words, i) => [String(i + 1), words]).filter(([, words]) => words.trim()), selection.line);
        const from = input("From seconds", number, selection.from || 0), to = input("To seconds", number, selection.to);
        const cast = (film.script.characters || []).flatMap(c => (c.outfits?.length ? c.outfits : [{}]).map(o =>
          [outfitKey(c.id, o.name), [c.name, o.name].filter(Boolean).join(" · ")]));
        const speech = speechControls(saved);
        const voices = speech.find(c => c.name === "voice")?.choices || [];
        const acceptsSample = speech.some(c => c.name === "reference_audio");
        const acceptsTranscript = speech.some(c => c.name === "reference_text");
        const editor = el("div"), results = el("div"), message = el("p", { class: "note", role: "status" });
        const available = (task, recipe) => !!models[task]?.some(([key]) => key === recipe);
        const make = (text, until, disabled) => action("secondary", { text, disabled: running || !!disabled,
          onclick: () => ask("/bookstudio/make", { film: id, preview: revision, until }) });
        function editCard() {
          const p = speakers.find(p => p.id === speaker.value) || {};
          const identity = input("Presenter ID", { type: "string" }, p.id);
          const appearance = studioMenu(overgo, "Portrait source", [...cast, ["upload", "Use a portrait"], ["generate", "Generate a portrait"]],
            p.character ? outfitKey(p.character, p.outfit) : p.portrait ? "upload" : "generate");
          const portrait = source(p, "portrait", "Portrait", "image/png,image/jpeg");
          let chosen = p.portrait;
          const thumbnail = el("div");
          const likeness = input("Permission to use this portrait", { type: "check" }, p.likeness_consent);
          const crop = portraitCrop(overgo, { button, grid }, () => portrait.input.files[0] || chosen);
          const upload = el("div", {}, thumbnail, portrait.host, crop.host, named(likeness));
          const description = input("Portrait description", prose, p.description);
          const draw = input("Portrait recipe", offered("portrait", "image-gen", p.draw), p.draw || models["image-gen"]?.[0]?.[0]);
          const describe = named(description);
          const generate = grid(describe, named(draw), !models["image-gen"] && overgo.refused("No image recipe can draw a portrait."));
          const framing = input("Framing", pick([["headshot", "Headshot"], ["bust", "Bust"]]), p.framing);
          const layout = input("Layout", pick([["full", "Full screen"], ["pip", "Picture-in-picture"]]), p.layout);
          const background = source(p, "background", "Background", "image/png,image/jpeg,video/mp4");
          const clear = input("Remove background", { type: "check" });
          const preset = input("Voice preset", pick([...new Set([...voices, ...(p.preset ? [p.preset] : [])])], "Model default"), p.preset);
          const voice = input("Voice source", pick([["preset", "Preset"], ["sample", "Voice sample"]]), p.sample ? "sample" : "preset");
          const sample = source(p, "sample", "Voice sample", "audio/wav");
          const consent = input("Permission to use this voice", { type: "check" }, p.voice_consent);
          const transcript = input("Voice sample transcript", prose, p.transcript);
          const reference = el("div", {}, sample.host, named(consent), acceptsTranscript && named(transcript),
            !acceptsSample && overgo.refused("Choose a speech recipe that accepts voice samples."),
            reading && p.sample && el("audio", { controls: true, "aria-label": "Saved voice sample", src: contentURL(p.sample) }));
          const presets = named(preset);
          const show = () => {
            upload.hidden = appearance.value !== "upload";
            describe.hidden = appearance.value !== "generate";
            generate.hidden = appearance.value !== "generate" && (!appearance.value.startsWith("picture/") || !!film.made?.[appearance.value]);
            reference.hidden = voice.value !== "sample";
            presets.hidden = !reference.hidden;
          };
          appearance.addEventListener("change", show);
          voice.addEventListener("change", show);
          presenter.portrait = image => {
            appearance.reveal("upload");
            portrait.input.value = "";
            portrait.name.textContent = "Variation · " + overgo.fmt.shortID(image);
            chosen = image;
            crop.reset();
            thumbnail.replaceChildren(el("img", { class: "picture-thumb", src: contentURL(image), alt: "Selected variation" }));
            likeness.checked = false;
            show();
            likeness.focus();
          };
          portrait.input.addEventListener("change", () => { crop.reset(); thumbnail.replaceChildren(); likeness.checked = false; });
          sample.input.addEventListener("change", () => { consent.checked = false; });
          show();
          const save = button("Save presenter", async () => {
            const who = identity.value.trim(), where = scene.value.trim();
            if (!who || (who !== p.id && speakers.some(other => other.id === who))) {
              message.textContent = "Enter a unique presenter ID or select a saved presenter.";
              return;
            }
            const next = { ...p, id: who, framing: framing.value, layout: layout.value };
            const files = [];
            delete next.character; delete next.outfit;
            if (appearance.value.startsWith("picture/")) [, next.character, next.outfit] = appearance.value.split("/");
            if (upload.hidden) { delete next.portrait; delete next.likeness_consent; }
            else {
              if (!likeness.checked || !(portrait.input.files.length || chosen)) {
                message.textContent = "Choose a portrait and confirm permission to use it.";
                return;
              }
              next.likeness_consent = true;
              next.portrait = chosen;
              files.push(portrait);
            }
            if (!generate.hidden) {
              if (!describe.hidden) next.description = description.value;
              next.draw = draw.value;
            }
            if (clear.checked) delete next.background;
            else files.push(background);
            if (reading) {
              if (reference.hidden) {
                next.preset = preset.value;
                delete next.sample; delete next.voice_consent; delete next.transcript;
              } else {
                if (!consent.checked || !(sample.input.files.length || p.sample)) {
                  message.textContent = "Choose a sample and confirm permission to use this voice.";
                  return;
                }
                delete next.preset;
                next.voice_consent = true;
                next.transcript = acceptsTranscript ? transcript.value : "";
                files.push(sample);
              }
            }
            const production = { ...saved, presenters: [...speakers.filter(each => each.id !== who), next],
              overrides: overrides.filter(o => o.scene !== where), preview: { ...selection, scene: where } };
            if (where && who !== saved.presenter) production.overrides.push({ scene: where, presenter: who });
            if (!where || !saved.presenter) production.presenter = who;
            if (reading) production.preview.line = Number(line.value);
            else { production.preview.from = Number(from.value); production.preview.to = Number(to.value); }
            save.disabled = true;
            const result = await act(async signal => {
              for (const { key, input } of files) {
                const file = key === "portrait" ? await crop.file(input.files[0]) : input.files[0];
                if (file) next[key] = (await api.upload("/artifacts/intake", file, { signal, mediaType: key === "sample" ? "audio/wav" : file.type })).id;
              }
              return api.post("/bookstudio/edit", { film: id, at: ["production"], was: saved, to: production }, { signal });
            });
            if (result?.revision === revision) { results.hidden = false; message.textContent = ""; }
            save.disabled = false;
          });
          editor.replaceChildren(grid(named(identity), named(appearance), named(framing), named(layout)), upload, generate,
            el("div", { class: "note", text: "Use a still image or MP4 as the background. Only the presenter’s audio will play." }),
            background.host, ...(p.background ? [named(clear)] : []), ...(reading ? [grid(named(voice), presets), reference] : []),
            reading ? named(line) : grid(named(from), named(to)), el("div", { class: "row my-s2" }, save));
        }
        const select = () => {
          speaker.value = overrides.find(o => o.scene === scene.value)?.presenter || saved.presenter || "";
          editCard();
        };
        scene.addEventListener("change", select);
        speaker.addEventListener("change", editCard);
        select();
        const current = speakers.find(p => p.id === speaker.value);
        if (current) {
          const canDraw = available("image-gen", current.draw), canSpeak = !reading || available("speech", saved.speech);
          const canFilm = available("avatar", saved.avatar);
          const incompatible = reading && (current.sample && !acceptsSample || current.preset && !voices.includes(current.preset));
          const reason = !canSpeak && !preview.audio ? "Choose an available speech recipe." :
            incompatible && !preview.audio ? "Save a voice supported by the speech recipe." :
            !canFilm ? "Choose an available avatar recipe." : preview.waits;
          const audio = preview.audio && el("audio", { controls: true, "aria-label": "Preview audio", src: contentURL(preview.audio) });
          const audition = () => {
            if (!preview.has_guide) return null;
            if (!preview.guide) return make("Prepare guide", "lines");
            const label = el("span", { role: "status", text: "Original mix" });
            const guide = el("audio", { controls: true, hidden: true, "aria-label": "Guide audio", src: contentURL(preview.guide) });
            const toggle = button("Listen to guide", () => {
              const [before, after] = guide.hidden ? [audio, guide] : [guide, audio];
              const playing = !before.paused;
              before.pause();
              before.hidden = true;
              after.hidden = false;
              after.currentTime = before.ended ? 0 : before.currentTime;
              after.muted = before.muted;
              after.volume = before.volume;
              after.playbackRate = before.playbackRate;
              toggle.textContent = guide.hidden ? "Listen to guide" : "Return to mix";
              label.textContent = guide.hidden ? "Original mix" : "Voice guide · preview only";
              if (playing) after.play().catch(error => {
                if (error.name !== "AbortError") label.textContent = error.message;
              });
            });
            toggle.disabled = true;
            guide.onloadedmetadata = audio.onloadedmetadata = () => { toggle.disabled = !audio.readyState || !guide.readyState; };
            return el("div", { class: "row" }, guide, toggle, label);
          };
          results.append(...[
            preview.portrait ? el("img", { class: "picture-thumb", alt: "Presenter portrait", src: contentURL(preview.portrait) }) :
              make("Generate portrait", "pictures", !canDraw || !(current.character || current.description)),
            audio || make(reading ? "Audition line" : "Audition range", "lines", !canSpeak || incompatible),
            audition(),
            preview.clip ? el("video", { class: "workbench-output", controls: true, "aria-label": "Preview take", src: contentURL(preview.clip) }) :
              make("Accept audio and preview", "shots", reason),
            reason && el("p", { class: "note", text: reason }),
          ].filter(Boolean));
        }
        const form = card("Presenter", grid(named(scene), named(speaker)), editor, message, results);
        const live = current && rehearsal.card(id, saved, current, preview.portrait,
          Array.isArray(media) && media.find(c => c.task === "speech" && !c.refusal && (!saved.speech || c.recipe === saved.speech)),
          () => button("Review offline options", () => {
            const target = results.querySelector("button:not(:disabled), audio, video") || speaker;
            target.focus();
            target.scrollIntoView({ block: "nearest" });
          }));
        if (live) form.append(live);
        const pending = event => {
          if (live?.contains(event.target)) return;
          if (live) { rehearsal.reset(); live.hidden = true; }
          for (const player of form.querySelectorAll("audio, video")) player.pause();
          results.hidden = true;
          message.textContent = "Save the presenter to preview these changes.";
        };
        form.addEventListener("input", pending);
        form.addEventListener("change", pending);
        return form;
      }

      // One form for a new project and for changing its production. Saving a mode changes only those inputs,
      // together, from the version that was shown. The movie's own fields keep their individual edits.
      function projectForm(id, saved = { mode: "movie" }) {
        const mode = overgo.controlInput({ label: "Production mode", ...pick(listing.choices.modes.map(key => [key, modeNames[key]])) });
        mode.value = saved.mode;
        const title = overgo.controlInput({ type: "string", label: "Title" });
        const from = overgo.controlInput({ label: "Start with", ...pick([["book", "Book"], ["idea", "Idea"], ["script", "BookStudio script"], ["recording", "Recording"], ["footage", "Footage"]]) });
        const idea = !id && ideaForm(overgo);
        const startWith = overgo.field("Start with", from);
        const movie = id ? null : movieForm();
        const screenplay = overgo.controlInput({ type: "prose", label: "Script JSON", rows: 8, placeholder: "Paste a BookStudio script with its scenes and shots." });
        const finishedScript = !id && el("div", {}, overgo.field("Script JSON", screenplay),
          importText("Open a saved script", screenplay, "application/json,.json"));
        const reading = overgo.controlInput({ type: "prose", label: "Reading script", rows: 8, placeholder: "Paste the words exactly as they should be read." });
        reading.value = saved.reading || "";
        function recipe(key, label, task) {
          const input = overgo.controlInput({ label, ...offered(key, task, saved[key]) });
          input.value = saved[key] || models[task]?.[0]?.[0] || "";
          input.disabled = !models[task]?.length;
          return { input, host: overgo.field(label, input) };
        }
        const speech = recipe("speech", "Speech recipe", "speech"), avatar = recipe("avatar", "Avatar video recipe", "avatar");
        const script = el("div", {}, overgo.field("Reading script", reading), importText("Read the script from a file", reading), speech.host,
          !models.speech && overgo.refused("No active speech recipe can read the script."));
        const reader = el("div", {}, avatar.host, !models.avatar && overgo.refused("No active video recipe accepts both a portrait and driving audio."));
        const stem = source(saved, "stem", "Speech stem", formats);
        const removeStem = overgo.controlInput({ type: "check", attrs: { type: "checkbox" }, label: "Remove speech stem" });
        const offset = overgo.controlInput({ label: "Guide offset in samples", attrs: { class: "text", type: "number", step: 1 } });
        offset.value = saved.guide_offset || 0;
        const speechGuide = el("div", {}, stem.host, overgo.field("Guide offset in samples", offset), saved.stem && overgo.field("Remove speech stem", removeStem),
          el("p", { class: "note", text: "Audio and clip soundtracks play in selection order at the highest sample rate. Use a voice guide of the same duration. Positive offsets delay the mouth, negative offsets advance it. Compare the guide in Presenter. Only the mix is exported." }));
        const recording = source(saved, "recording", "Recording", formats), footage = source(saved, "footage", "Footage", "video/mp4");
        recording.input.multiple = stem.input.multiple = true;
        const switchMovie = el("p", { class: "note", text: "Save to return to the movie editor and set up the book, cast and shots." });
        const movieFields = movie ? movie.host : saved.mode === "movie" ? el("div", {}, addBook.host, movieSettings.host) : switchMovie;
        const show = () => {
          const isMovie = mode.value === "movie";
          startWith.hidden = !!id || !isMovie;
          movieFields.hidden = !isMovie || (!id && from.value !== "book");
          if (finishedScript) finishedScript.hidden = !isMovie || from.value !== "script";
          if (idea) idea.host.hidden = !isMovie || from.value !== "idea";
          script.hidden = mode.value !== "avatar-script";
          reader.hidden = isMovie;
          recording.host.hidden = mode.value !== "avatar-audio" && !(isMovie && (id || from.value === "recording"));
          speechGuide.hidden = mode.value !== "avatar-audio";
          footage.host.hidden = !isMovie || (!id && from.value !== "footage");
        };
        // Lip sync temporarily offers a recording. Only a choice in the form
        // changes which draft to show when the person returns to BookStudio.
        if (!id) {
          let draft = mode.value;
          mode.addEventListener("change", () => { draft = mode.value; });
          showDraft = recording => {
            mode.value = recording ? "avatar-audio" : draft;
            show();
          };
        }
        mode.addEventListener("change", show);
        from.addEventListener("change", show);
        show();

        const save = button(id ? "Save settings" : "Create project", async () => {
          const production = { ...saved, mode: mode.value };
          if (!script.hidden) { production.reading = reading.value; production.speech = speech.input.value; }
          if (!reader.hidden) production.avatar = avatar.input.value;
          const request = { title: title.value, production, ...(movie && !movie.host.hidden ? movie.value() : {}) };

          save.disabled = true;
          const result = await act(async signal => {
            if (finishedScript && !finishedScript.hidden) request.script = JSON.parse(screenplay.value);
            if (idea && !idea.host.hidden) request.idea = idea.value();
            if (!recording.host.hidden && recording.input.files.length) {
              production.sources = await uploadRecording(recording.input.files, signal);
              production.recording = production.sources[0].parts[0];
              delete production.stem;
              delete production.guides;
              delete production.ranges;
              delete production.sections;
              delete production.guide_offset;
              delete production.preview;
            }
            if (!speechGuide.hidden && stem.input.files.length) production.stem = await uploadRecording(stem.input.files, signal);
            if (!speechGuide.hidden && removeStem.checked) delete production.stem;
            if (!speechGuide.hidden && production.stem) production.guide_offset = Number(offset.value);
            if (!production.stem) delete production.guide_offset;
            if (!footage.host.hidden && footage.input.files.length) {
              production.footage = (await api.upload("/artifacts/intake", footage.input.files[0], { signal, mediaType: footage.accept })).id;
            }
            if (!id) {
              const created = await api.post("/bookstudio/create", request, { signal });
              selectFilm(created.film);
              return created;
            }
            return api.post("/bookstudio/edit", { film: id, at: ["production"], was: saved, to: production }, { signal });
          });
          save.disabled = false;
          if (result && !id) {
            form.closest("details").open = false;
            form.replaceWith(projectForm());
          }
        }, id ? "secondary" : "primary");
        const form = el("div", {}, grid(id ? projectTitle.host : overgo.field("Title", title), overgo.field("Production mode", mode), startWith),
          movieFields, idea.host, finishedScript, script, reader, recording.host, speechGuide, footage.host, el("div", { class: "row my-s2" }, save));
        return form;
      }

      const addBook = part(id => {
        const book = overgo.controlInput({ type: "file", label: "Book", accept: "text/plain,.txt" });
        book.addEventListener("change", () => act(async signal => {
          const kept = await api.upload("/artifacts/intake", book.files[0], { signal });
          return api.post("/bookstudio/edit", { film: id, at: ["book"], was: null, to: kept.id }, { signal });
        }));
        return el("div", { class: "row my-s2" }, book, button("Add a book", () => book.click()));
      });
      const incoming = el("div", { role: "region", "aria-label": "Studio source" });
      const modes = ["Image", "Video", "Music", "Lip sync", "BookStudio"];
      const navigation = el("nav", { class: "studio-workspaces", "aria-label": overgo.title + " workspaces" },
        ...modes.map(name => button(name, () => workspace(name), "quiet")));
      const videos = el("div", { hidden: true, role: "region", "aria-label": "Video generation" });
      const songs = el("div");
      let selectedSong = "", musicProject = "";
      const score = part((id, title, tracks, scenes, locked, file) => {
        if (!id) return el("p", { class: "note", text: "Open a project to add music. You can also open a track as a recording for Lip sync." });
        const places = [["", "Whole project"], ...scenes];
        const target = studioMenu(overgo, "Music destination", places, "");
        const level = overgo.controlInput({ label: "Music level", attrs: { type: "number", class: "text", min: 1, max: 100, step: 1, required: true } });
        const save = button("Add music", () => {
          if (!level.reportValidity()) return;
          const scene = target.value;
          const track = { file, level: level.valueAsNumber, ...(scene ? { scene } : {}) };
          change([...tracks.filter(t => (t.scene || "") !== scene), track]);
        }, "primary");
        function change(next) {
          if (film?.id === id && !locked) edit(["production", "music"], next.length ? next : null, tracks.length ? tracks : null);
        }
        const update = () => {
          const current = tracks.find(t => (t.scene || "") === target.value);
          level.value = current?.level ?? 20;
          save.textContent = current ? current.file === file ? "Save level" : "Replace music" : "Add music";
          save.disabled = locked || !file;
        };
        target.addEventListener("change", update);
        update();
        return card("Music for " + title,
          studioPages(overgo, button, tracks, 5, page => el("div", {}, ...page.map(t => {
            const name = places.find(([key]) => key === (t.scene || ""))?.[1] || t.scene;
            const remove = button("Remove music", () => change(tracks.filter(other => other !== t)));
            const use = button("Edit level", () => { selectedSong = t.file; showMusic(t.scene || ""); });
            use.disabled = remove.disabled = locked;
            return el("div", { class: "row my-s2" }, el("strong", { text: name + " · " + t.level + "%" }),
              el("audio", { controls: true, src: contentURL(t.file), "aria-label": name + " music" }), use, remove);
          }))),
          locked ? overgo.refused("Unlock sound to change music.") : el("div", {},
            el("p", { class: "note", text: file ? "Selected track · " + overgo.fmt.shortID(file) : "Choose a generated track or a saved WAV." }),
            grid(overgo.field("Music destination", target), overgo.field("Music level (%)", level)), save,
            el("p", { class: "note", text: "Music plays once from the start of the project or scene. Speech levels and lip-sync guides stay unchanged." })));
      });
      function showMusic(scene) {
        const p = film?.production;
        const scenes = p?.mode === "movie" ? (film.script.scenes || []).map(s => [s.id, s.title || s.id]) : [];
        score.show(film?.id, film?.script.title, p?.music || [], scenes, !!p?.locks?.sound, selectedSong);
        if (scene !== undefined) {
          const menu = score.host.querySelector('[aria-label="Music destination"]');
          if (menu) { menu.reveal(scene); menu.dispatchEvent(new Event("change")); }
        }
      }
      function chooseSong(file) {
        selectedSong = file;
        showMusic("");
        score.host.scrollIntoView({ block: "nearest" });
      }
      const music = el("section", { hidden: true, "aria-label": "Music generation" }, songs);
      function openMusic() {
        music.append(score.host);
        showMusic();
        if (songs.firstChild || songs.workspace) return;
        const labels = { caption: "Track description", lyrics: "Lyrics", instrumental: "Instrumental", duration: "Duration (seconds)", vocal_language: "Vocal language" };
        const capabilities = (Array.isArray(media) ? media : [])
          .filter(c => c.task === "audio-generation" && c.verification === "verified" && !c.refusal)
          .map(c => ({ ...c, controls: c.controls.map(control => labels[control.name] ?
            { ...control, label: labels[control.name], advanced: false } : control) }));
        if (!capabilities.length) {
          songs.append(overgo.refused("Activate a verified music recipe to generate a track."));
          return;
        }
        Promise.resolve(overgo.embed("generation", songs, { id: "studio-music", capabilities,
          contact: detail => el("span", { text: "Track · " + overgo.fmt.shortID(detail.id) }),
          assist: (_, fields) => {
            for (const [name, field] of fields) field.input.setAttribute("aria-label", labels[name] || name.replaceAll("_", " "));
            const toggle = fields.get("instrumental")?.input;
            const sync = () => {
              for (const name of ["lyrics", "vocal_language", "audio_codes"]) {
                const field = fields.get(name);
                if (field) field.hidden = field.input.disabled = toggle?.value === "true";
              }
            };
            toggle?.addEventListener("change", sync);
            sync();
            return el("p", { class: "note", text: "Describe the track and set its length in seconds. Supply your own lyrics for vocals or choose instrumental." });
          },
          songActions: file => el("div", { class: "row" }, button("Use this track", () => chooseSong(file)),
            button("Open as recording", () => selectFilm("", file)))
        })).catch(err => songs.replaceChildren(overgo.failure(err))).finally(overgo.awaited());
      }
      let createProject, showDraft;
      function workspace(name) {
        for (const tab of navigation.children) tab.setAttribute("aria-pressed", String(tab.textContent === name));
        if (name !== "Lip sync") {
          for (const player of performance.host.querySelectorAll("audio, video")) player.pause();
        }
        performance.host.hidden = name !== "Lip sync";
        music.hidden = name !== "Music";
        if (music.hidden) {
          for (const player of music.querySelectorAll("audio")) player.pause();
          score.host.remove();
        } else openMusic();
        videos.hidden = name !== "Video";
        if (videos.hidden) for (const player of videos.querySelectorAll("audio, video")) player.pause();
        if (name === "Video" && !videos.firstChild && !videos.workspace) {
          const capabilities = (Array.isArray(media) ? media : []).filter(c => c.task === "video-gen");
          if (!capabilities.some(c => !c.refusal)) videos.append(overgo.refused("No active video recipe is available."));
          else Promise.resolve(overgo.embed("generation", videos, { id: "studio-video", capabilities,
            assist: (_, fields) => { const prompt = fields.get("prompt"); if (prompt) prompt.input.dataset.draftTarget = "video prompt"; },
            contact: detail => el("span", { text: "Clip · " + overgo.fmt.shortID(detail.id) })
          })).catch(err => videos.replaceChildren(overgo.failure(err))).finally(overgo.awaited());
        }
        if (name === "Image") {
          canvas.host.hidden = false;
          if (!canvas.host.firstChild) canvas.show("");
          canvas.host.firstChild.open = true;
        } else if (canvas.host.firstChild) canvas.host.firstChild.open = false;
        if (createProject) {
          const recording = name === "Lip sync" && !performance.host.firstChild;
          if (recording) createProject.open = true;
          showDraft(recording);
        }
      }
      panel.append(navigation, performance.host, videos, music, canvas.host, incoming, chosen.host, trouble, view, said);
      const vectors = overgo.capabilities()?.control_vectors && await import("/control_vector.js");
      const drafts = el("div");
      function newDraft() {
        if (vectors) drafts.replaceChildren(vectors.controlVector(overgo, { studio: panel }).host);
      }
      if (vectors) {
        navigation.after(drafts);
        newDraft();
      }
      workspace("BookStudio");
      // Opening a shared URL only reads the source. Creating a project is an explicit edit.
      let cutaway = "", sourceView;
      const narrow = matchMedia("(max-width: 1050px)");
      const resume = () => sourceView?.resume();
      const suspend = () => sourceView?.suspend();
      overgo.whileActive(() => { resume(); return suspend; });
      overgo.listen(window, "pagehide", suspend);
      overgo.listen(window, "pageshow", resume);
      overgo.listen(narrow, "change", () => sourceView?.layout(narrow.matches));
      function clearSource() {
        sourceView?.close();
        sourceView = null;
        incoming.replaceChildren();
      }
      overgo.onRelease(clearSource);
      const preview = overgo.read(incoming, async signal => {
        const requested = asset;
        if (!requested) return null;
        try { return await studioLibrary(overgo, requested, signal); }
        catch (err) { throw new Error("Cannot open " + requested + ". " + overgo.friendlyError(err)); }
      }, page => {
        clearSource();
        if (!page) return;
        if (overgo.mediaKind(page.item.descriptor.media_type) === "image") canvas.show("", page.item.descriptor.id);
        sourceView = studioSource(overgo, page, {
          button, pick, models, media, formats, films: listing.films,
          async create(start, title, production, files) {
            start.disabled = true;
            const created = await act(async signal => {
              if (files?.length) {
                production.sources = await uploadRecording([...files], signal);
                production.recording = production.sources[0].parts[0];
              }
              return api.post("/bookstudio/create", { title, production }, { signal });
            });
            if (created && incoming.isConnected && asset === page.item.descriptor.id) selectFilm(created.film);
            start.disabled = false;
          },
          insert: (id, picture) => selectFilm(id, "", picture),
          score: (id, file) => { selectedSong = file; musicProject = id; selectFilm(id); }
        });
        sourceView.layout(narrow.matches);
        incoming.append(sourceView.host);
      }, { loading: null });
      function selectFilm(id, source = "", picture = "") {
        clearSource();
        if (id !== open || source !== asset) newDraft();
        if (!id) workspace(source ? "" : "BookStudio");
        asset = source;
        cutaway = picture;
        open = id;
        canvas.host.hidden = !!id;
        if (!id) canvas.show("");
        position = null;
        shot = watched = "";
        if (id) overgo.showView("bookstudio", "bookstudio?" + new URLSearchParams({ film: id, ...(picture ? { picture } : {}) }));
        chosen.show(listing.films, open);
        view.hidden = true;
        preview();
        load();
      }
      function followAddress() {
        if (!location.hash.startsWith("#bookstudio?")) return;
        const query = new URLSearchParams(location.hash.split("?")[1]);
        const source = query.get("asset") || "";
        const project = source ? "" : query.get("film") || "";
        const picture = query.get("picture") || "";
        if (source === asset && project === open && picture === cutaway && (film || incoming.querySelector(".studio-source"))) return;
        selectFilm(project, source, picture);
      }
      const listed = overgo.quiet(api.get("/v1/models", { signal: overgo.signal }), "the form offers no model that writes");
      const recipes = overgo.quiet(api.get("/generation/capabilities", { signal: overgo.signal }), "the form offers no model that draws or speaks");
      const [served, media] = await Promise.all([listed, recipes]);
      editors.frames = overgo.mediaSlots(Array.isArray(media) ? media : [], "image").filter(s =>
        s.capability.task === "video-gen" && s.parent === s.control && s.control.name === "start_image");
      for (const each of Array.isArray(media) ? media : []) {
        if (each.refusal || !each.recipe) continue;
        const controls = Object.fromEntries((each.controls || []).map(c => [c.name, c]));
        const has = (...names) => names.every(name => controls[name]);
        const slot = (name, kind) => controls[name]?.type === "artifact" && controls[name].media === kind;
        const choice = [each.recipe, each.name || overgo.fmt.shortID(each.recipe)];
        const offer = task => (models[task] = models[task] || []).push(choice);
        // The alternate operation supplies these fields to the native generation routes.
        const accepts = (...names) => has(...names) && each.controls.every(c => !c.required || names.includes(c.name));
        // A voice or style reference does not drive the timing of a performance.
        if (each.task === "video-gen") {
          if (slot("reference_1", "image") && slot("driving_audio", "audio")) offer("avatar");
          if (has("reference_1", "reference_audio_1", "platos_key", "frames")) offer(each.task);
          const shape = controls.source_artifact?.shape;
          if (accepts("prompt", "source_artifact", "seed", "format") && slot("source_artifact", "video") &&
              (!controls.format.choices?.length || controls.format.choices.includes("mp4")) &&
              shape?.width > 0 && shape.height > 0 && shape.rate > 0 && shape.min_frames > 0 &&
              shape.max_frames >= shape.min_frames && shape.step > 0) {
            editors.clip.push({ choice, frames: shape.max_frames });
          }
        } else if (each.task === "image-gen") {
          if (has("prompt", "width", "height", "seed")) {
            if (has("reference_1")) offer("redraw");
            if (!each.controls.some(c => c.required && c.type === "artifact")) offer(each.task);
            const w = controls.width.bounds, h = controls.height.bounds;
            if (accepts("prompt", "width", "height", "seed", "preset", "image", "denoise", "sharpen") &&
                slot("image", "image") && controls.denoise.type === "number" && controls.sharpen.type === "object" &&
                w?.step > 0 && h?.step === w.step) {
              const sections = controls.preset;
              for (const preset of sections.choices || []) {
                const shows = sections.shows?.[preset], settings = sections.settings?.[preset];
                const multiple = sections.canvas_multiples?.[preset];
                if (shows?.includes("image") && shows.includes("denoise") && settings?.sharpen && multiple > 0 && multiple % w.step === 0) {
                  editors.repaint.push({ recipe: each.recipe, preset, strength: settings.denoise,
                    choice: [each.recipe + "/" + preset, "Repaint · " + choice[1] + " · " + (sections.names?.[preset] || preset)] });
                }
              }
            }
            if (accepts("prompt", "width", "height", "seed", "reference_1") && slot("reference_1", "image") &&
                w?.default > 0 && h?.default > 0 && w.step > 0 && w.step === h.step) {
              editors.still.push({ choice, replacement: slot("reference_2", "image"), pixels: w.default * h.default, step: w.step });
            }
          }
        } else if (each.task !== "speech" || has("text", "seed")) offer(each.task);
      }
      models.chat = ((served || {}).data || []).map((each) => [each.id, each.id]);
      await list();
      if (!open && !asset) canvas.show("");
      overgo.listen(window, "hashchange", followAddress);
      if (listing.choices.modes) {
        createProject = overgo.fold("New Project", !listing.films.length && !asset, projectForm());
        view.before(createProject);
      }
    },
  };
})();
