// Register at boot. The film editor and its imports belong to the mounted tab.
window.overgo.registerTab({
  id: "bookstudio",
  async mount(panel, overgo) {
    const { studio } = await import("./bookstudio.js");
    if (!overgo.signal.aborted) return studio.mount(panel, overgo);
  },
});
