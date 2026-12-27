(function () {
  "use strict";
  window.overgo.registerTab({
    id: "artifacts",
    async mount(panel, overgo) {
      const { api, el, fmt } = overgo;
      const kind = overgo.controlInput({ type: "string", label: "Artifact kind", attrs: { class: "text", placeholder: "kind" } });
      const loadButton = overgo.action("primary", { text: "Load" });
      const previous = overgo.action("secondary", { text: "Previous" });
      const next = overgo.action("secondary", { text: "Next" });
      const status = el("span", { class: "note" });
      const gallery = el("div", { class: "artifact-gallery" });
      const batch = el("div");
      panel.append(
        el("div", { class: "row" }, kind, loadButton, previous, next, status),
        batch, gallery);
      // shown is the page the gallery shows, asked the page the newest load reads: a page moves (cursor, back stack)
      // only when its answer arrives, so a failed or superseded read leaves the shown page's place as it was.
      const top = { cursor: "", prior: [] };
      let shown = top, asked = top;
      let nextCursor = "";

      // what: an item named by what it is, its media read plainly ("PNG picture", "Recipe", "Gate result"), else its kind;
      // its identity is the card's detail (moss-page/names).
      function what(item) {
        const type = item.descriptor.media_type || "";
        const [family, subtype = ""] = type.split("/");
        const plain = { image: "picture", audio: "audio", video: "video" }[family];
        if (plain) return subtype.split("+")[0].toUpperCase() + " " + plain;
        const named = /^vnd\.overgo\.(.+?)\+json$/.exec(subtype);
        const words = (named ? named[1] : item.descriptor.id.split(":", 1)[0]).replace(/[-_.]+/g, " ");
        return words.charAt(0).toUpperCase() + words.slice(1);
      }
      // media: a picture as a thumbnail that shows it whole in its card when pressed (a new tab would ask the content
      // route without the page's key), audio and video as their players, anything else a link to its bytes.
      function media(item) {
        if (!item.payload) return null;
        const type = item.descriptor.media_type || "";
        const url = overgo.contentURL(item.descriptor.id);
        if (type.startsWith("image/")) {
          return overgo.action("plain", { type: "button", class: "artifact-thumb-button", "aria-label": "Show the " + what(item) + " whole", "aria-pressed": "false", onclick: (event) => {
            const card = event.currentTarget.closest(".artifact");
            event.currentTarget.setAttribute("aria-pressed", String(card.classList.toggle("whole")));
          } }, el("img", { src: url, alt: what(item), class: "artifact-thumb" }));
        }
        if (type.startsWith("audio/")) return el("audio", { src: url, controls: true });
        if (type.startsWith("video/")) {
          const video = el("video", { src: url, controls: true });
          return type === "video/mp4" ? el("div", {}, video, overgo.finishClip(item.descriptor.id, item.clip?.frames)) : video;
        }
        return el("a", { href: url, text: "Download" });
      }
      // The newest load owns the gallery: a slower earlier answer does not replace it.
      const load = overgo.read(gallery, (signal) => {
        const get = () => {
          const query = new URLSearchParams();
          // A link elsewhere in the workbench shows one entry; Load lists the gallery again.
          const focus = overgo.focusedArtifact();
          if (focus) query.set("id", focus);
          else {
            if (asked.cursor) query.set("cursor", asked.cursor);
            if (kind.value.trim()) query.set("kind", kind.value.trim());
          }
          return api.get("/artifacts?" + query, { signal });
        };
        // A page the server no longer continues (410 view_expired) is read again from the top.
        return get().catch((err) => {
          if (err.status !== 410 || !asked.cursor) throw err;
          asked = top;
          return get();
        });
      }, (result) => {
        const focus = overgo.focusedArtifact();
        shown = asked;
        nextCursor = result.next || "";
        status.textContent = focus ? "showing " + fmt.shortID(focus) + "; Load lists every item" : result.artifacts.length + " of " + fmt.grouped(result.count) + " items";
        previous.disabled = !!focus || shown.prior.length === 0;
        next.disabled = !!focus || !result.truncated;
        const pictures = result.artifacts.filter(item => item.payload &&
          ["image/png", "image/jpeg"].includes(item.descriptor.media_type)).map(item => item.descriptor.id);
        batch.replaceChildren(...(pictures.length > 1 ? [overgo.finishPictures(pictures)] : []));
        gallery.replaceChildren(...result.artifacts.map((item) => el("article", { class: "artifact" + (item.payload ? "" : " bare") },
          media(item), item.payload ? overgo.studioLink(item.descriptor) : null,
          pictures.includes(item.descriptor.id) && overgo.finishPictures([item.descriptor.id]),
          el("div", { class: "artifact-what", title: item.descriptor.media_type || "", text: what(item) }),
          el("div", { class: "note", text: fmt.bytes(item.descriptor.size) }),
          el("div", { class: "note mono", title: item.descriptor.id, text: fmt.shortID(item.descriptor.id) }),
          (item.producers || []).length ? el("div", { class: "row note" }, "Made by", ...item.producers.map(run => overgo.runLink(run, item.descriptor.id))) :
            item.descriptor.id.startsWith("run:") ? overgo.runLink(item.descriptor.id, null, "Review run") : null)));
      }, { loading: "Loading artifacts…" });
      loadButton.addEventListener("click", () => overgo.openArtifact(null));
      next.addEventListener("click", () => { asked = { cursor: nextCursor, prior: [...shown.prior, shown.cursor] }; load(); });
      previous.addEventListener("click", () => { asked = { cursor: shown.prior.at(-1) || "", prior: shown.prior.slice(0, -1) }; load(); });
      const focused = () => { asked = top; load(); };
      overgo.listen(window, "overgo-artifact-focus", focused);
      await load();
    },
  });
})();
