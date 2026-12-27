package webuilane

import "overgo/internal/apimanifest"

// idleScript runs in each document the browser loads, before the page's own scripts (Page.addScriptToEvaluateOnNewDocument),
// and keeps what the page is doing that can still change what it shows, so a wait whose predicate cannot come true ends
// once the page is idle, in every run, where it had waited for ever (idle-wait: four hangs on 2026-11-24). No clock
// says the page is idle: its own work does.
//
// The page is busy while it awaits a fetch to its body's end (a streamed answer included) and to the answer of each
// read of the whole body it asked for, a one-shot timer, a file
// read, a blob's bytes, a picture it encodes or decodes, a recording until it stops, an audio context's resumption, an
// animation that ends until it has, a picture or a clip loading, a
// frame it asked for until the frame runs, a sound it plays until the sound ends, a worklet it made until the worklet
// is disconnected, or a run it follows (overgo.awaiting), an operation a request of its own was accepted for (202) among
// them until the page hears it ended. A subscription the page holds open (apimanifest.HeldOpenHeader), its activity
// stream, is no work once its answer has begun: what it still owes the page is read from the account its server keeps
// (apimanifest.HeldAccountHeader) before a wait calls the page idle (owed). The work an interval
// starts, synchronously in its handler, is polling: it does not make the page busy, but a wait does not end while it
// is in flight, and it ends only once every interval has fired since the page last was busy, so a poll's answer is
// read before the page is called idle. The wait keeps the native timers (__laneIdle.native) for its own loop.
const idleScript = `(() => {
  if (window.__laneIdle) return;
  const idle = window.__laneIdle = { work: 0, polling: 0, polls: 0, timeouts: new Set(), intervals: new Map(), held: new Set() };
  const native = idle.native = {
    setTimeout: window.setTimeout.bind(window), clearTimeout: window.clearTimeout.bind(window),
    setInterval: window.setInterval.bind(window), clearInterval: window.clearInterval.bind(window), fetch: window.fetch.bind(window),
  };
  // begin counts one piece of work until the function it returns runs: polling work apart from the rest. Work that
  // carries on an earlier piece is counted as that piece was (polled).
  idle.begin = (polled = idle.polling > 0) => {
    if (polled) idle.polls++; else idle.work++;
    let ended = false;
    return () => { if (ended) return; ended = true; if (polled) idle.polls--; else idle.work--; };
  };
  window.setTimeout = function (handler, delay, ...rest) {
    if (idle.polling > 0) return native.setTimeout(handler, delay, ...rest);
    const id = native.setTimeout(() => { idle.timeouts.delete(id); if (typeof handler === "function") handler(...rest); }, delay);
    idle.timeouts.add(id);
    return id;
  };
  window.clearTimeout = function (id) { idle.timeouts.delete(id); native.clearTimeout(id); };
  window.setInterval = function (handler, delay, ...rest) {
    const entry = { fired: 0 };
    const id = native.setInterval(() => {
      entry.fired++;
      idle.polling++;
      try { if (typeof handler === "function") handler(...rest); } finally { idle.polling--; }
    }, delay);
    idle.intervals.set(id, entry);
    return id;
  };
  window.clearInterval = function (id) { idle.intervals.delete(id); native.clearInterval(id); };
  window.fetch = function (input, init) {
    // The request counts while its body is read to the end and while a read of the whole body is awaited: hold counts
    // it again, as it was first counted, when such a read starts after the rest has ended.
    const polled = idle.polling > 0;
    let end = idle.begin(polled), open = 1;
    const hold = () => { if (open++ === 0) end = idle.begin(polled); };
    const release = () => { if (--open === 0) end(); };
    return native.fetch(input, init).then((response) => {
      // A status that carries no body (204, 304) is passed on as it came, its work done.
      if (!response.body || [101, 103, 204, 205, 304].includes(response.status)) { release(); return response; }
      // A copy of the body is read to its end, so a streamed answer counts until it ends. An answer that accepted the
      // request for later (202) and names the operation that carries it out is kept, and that operation is followed
      // before the request's count ends (followed), so no turn between the two reads the page idle.
      const [kept, counted] = response.body.tee();
      const reader = counted.getReader();
      if (response.ok && response.headers.has("` + apimanifest.HeldOpenHeader + `")) {
        held(response, reader, init && init.headers || (input instanceof Request ? input.headers : undefined));
        release();
        return answered(kept, response);
      }
      const accepted = response.status === 202 ? [] : null;
      const drain = () => reader.read().then(({ done, value }) => {
        if (!done) { if (accepted) accepted.push(value); return drain(); }
        if (accepted) followed(accepted);
        release();
      }, release);
      drain();
      const answer = answered(kept, response);
      // A read of the whole body answers in a task after the body's end, and a wait that read the page between the two
      // called it idle before the page had the answer (2026-11-28, the Monitor's second read). The request counts until
      // each such read has answered; release is the first to hear the answer, so what the page does with it, in the
      // same turn, is counted before a wait reads the page again.
      for (const name of ["arrayBuffer", "blob", "bytes", "formData", "json", "text"]) {
        const read = answer[name];
        if (typeof read !== "function") continue;
        answer[name] = function (...args) {
          hold();
          let result;
          try { result = read.apply(answer, args); } catch (err) { release(); throw err; }
          Promise.resolve(result).then(release, release);
          return result;
        };
      }
      return answer;
    }, (err) => { release(); throw err; });
  };
  // answered is the answer the page is handed in place of response: the same, its body the copy the lane leaves it.
  const answered = (kept, response) => {
    const answer = new Response(kept, { status: response.status, statusText: response.statusText, headers: response.headers });
    Object.defineProperty(answer, "url", { value: response.url });
    return answer;
  };
  // held follows a subscription the page holds open: the bytes it has received, read from the lane's copy, until it
  // ends. One whose server keeps an account names it, read with the subscription's own headers (owed).
  const held = (response, reader, headers) => {
    const address = response.headers.get("` + apimanifest.HeldAccountHeader + `");
    const stream = { account: address && new URL(address, response.url), headers, received: 0, waiters: [] };
    if (stream.account) idle.held.add(stream);
    const wake = () => { stream.waiters = stream.waiters.filter((waiter) => !waiter()); };
    const ended = () => { idle.held.delete(stream); wake(); };
    const drain = () => reader.read().then(({ done, value }) => {
      if (done) { ended(); return; }
      stream.received += value.length;
      wake();
      return drain();
    }, ended);
    drain();
  };
  // owed answers whether a subscription the page holds open was owed what its server had written or held for it when
  // asked, once the page has received that or the subscription has ended: an event the server publishes reaches the
  // page with no work of the page's, and a wait read the page idle while its next event was still in the server
  // (2026-12-12: TestWebUIBrowserServingStream's reconnect, under load). An account that cannot be read owes nothing.
  idle.owed = () => Promise.all([...idle.held].map((stream) => native.fetch(stream.account, { headers: stream.headers })
    .then((answer) => answer.ok ? answer.json() : { written: 0 }).then(({ written }) => {
      const reached = () => !idle.held.has(stream) || stream.received >= written;
      if (reached()) return false;
      return new Promise((resolve) => stream.waiters.push(() => reached() && (resolve(true), true)));
    }, () => false))).then((owed) => owed.includes(true));
  // followed follows the operation an accepted request's answer names, as the page's own follower does
  // (overgo.waitOperation), which counts it among the runs the page awaits (overgo.awaiting) until the page hears it
  // ended, or that it waits on a person's decision, which the page's work cannot bring. A page that starts an operation
  // and only shows it had been called idle while the operation ran: the Library's validation, whose end the page shows
  // (2026-12-10, TestWebUIBrowserMOSSGeneration at the gate). A page without the follower follows none.
  const followed = (chunks) => {
    const overgo = window.overgo;
    if (!overgo || typeof overgo.waitOperation !== "function") return;
    const bytes = new Uint8Array(chunks.reduce((size, chunk) => size + chunk.length, 0));
    chunks.reduce((at, chunk) => { bytes.set(chunk, at); return at + chunk.length; }, 0);
    let answer = null;
    try { answer = JSON.parse(new TextDecoder().decode(bytes)); } catch (_) { return; }
    if (!answer || typeof answer.operation !== "string" || !answer.operation) return;
    const waiting = new AbortController();
    overgo.waitOperation(answer.operation, (status) => { if (status && status.state === "blocked") waiting.abort(); }, waiting.signal).catch(() => {});
  };
  // counted wraps a method whose work ends when its promise settles.
  const counted = (owner, name) => {
    const original = owner && owner[name];
    if (typeof original !== "function") return;
    owner[name] = function (...args) {
      const end = idle.begin();
      let answer;
      try { answer = original.apply(this, args); } catch (err) { end(); throw err; }
      Promise.resolve(answer).then(end, end);
      return answer;
    };
  };
  counted(Blob.prototype, "arrayBuffer");
  counted(Blob.prototype, "text");
  // A read of a body counts until it answers, whatever made the answer: a test that answers window.fetch itself, with a
  // Response it builds, wraps the fetch counted above, and its answers' reads had gone uncounted (SQA-713).
  for (const name of ["arrayBuffer", "blob", "bytes", "formData", "json", "text"]) counted(Response.prototype, name);
  // A hash set is the page's work until its hashchange is dispatched: the browser queues the event, and the page's
  // handler opens the tab the hash names only then. A wait that read the page between the two called it idle with the
  // last tab still open (SQA-713: TestWebUIBrowserHardenedStates, twice, 0.5 s and 0.7 s into its run). A hash the
  // history methods set fires no hashchange, and is seen as it is set.
  let hashSeen = location.hash;
  window.addEventListener("hashchange", () => { hashSeen = location.hash; }, true);
  for (const name of ["pushState", "replaceState"]) {
    const original = history[name];
    history[name] = function (...args) {
      try { return original.apply(this, args); } finally { hashSeen = location.hash; }
    };
  }
  idle.hashQueued = () => location.hash !== hashSeen;
  // A picture the page encodes or decodes counts until it is done: the capture dialog encodes its photo in toBlob,
  // and a wait read the page idle mid-encode on a busy machine (2026-12-07).
  counted(window, "createImageBitmap");
  counted(HTMLImageElement.prototype, "decode");
  if (window.OffscreenCanvas) counted(OffscreenCanvas.prototype, "convertToBlob");
  const toBlob = HTMLCanvasElement.prototype.toBlob;
  HTMLCanvasElement.prototype.toBlob = function (callback, ...args) {
    const end = idle.begin();
    try { return toBlob.call(this, (blob) => { end(); callback(blob); }, ...args); } catch (err) { end(); throw err; }
  };
  if (window.AudioContext) counted(AudioContext.prototype, "resume");
  if (window.AudioWorklet) counted(AudioWorklet.prototype, "addModule");
  // A file read counts until its loadend.
  for (const name of ["readAsArrayBuffer", "readAsDataURL", "readAsText", "readAsBinaryString"]) {
    const original = FileReader.prototype[name];
    if (typeof original !== "function") continue;
    FileReader.prototype[name] = function (...args) {
      const end = idle.begin();
      this.addEventListener("loadend", end, { once: true });
      return original.apply(this, args);
    };
  }
  // A recording counts from its start until its stop is dispatched; the page's own stop handler runs after this one.
  if (window.MediaRecorder) {
    const start = MediaRecorder.prototype.start;
    MediaRecorder.prototype.start = function (...args) {
      const end = idle.begin();
      this.addEventListener("stop", end, { once: true });
      this.addEventListener("error", end, { once: true });
      return start.apply(this, args);
    };
  }
  // A frame the page asks for counts until it runs or is cancelled: a layout settles a frame after a fold opens, and a
  // wait that read the page before that frame read the layout before it. A frame asked for from inside a frame is a
  // loop's next turn, as a meter drawn each frame asks, and is polling as an interval's work is.
  const frames = new Map();
  let inFrame = 0;
  native.requestAnimationFrame = window.requestAnimationFrame.bind(window);
  native.cancelAnimationFrame = window.cancelAnimationFrame.bind(window);
  window.requestAnimationFrame = function (callback) {
    if (inFrame > 0 || idle.polling > 0) return native.requestAnimationFrame(callback);
    const end = idle.begin();
    const id = native.requestAnimationFrame((time) => {
      frames.delete(id); end(); inFrame++;
      try { callback(time); } finally { inFrame--; }
    });
    frames.set(id, end);
    return id;
  };
  window.cancelAnimationFrame = function (id) {
    const end = frames.get(id);
    if (end) { frames.delete(id); end(); }
    native.cancelAnimationFrame(id);
  };
  // closed ends work when the audio context it runs in closes, which stops whatever plays or records in it.
  const closed = (context, end) => context.addEventListener("statechange", () => { if (context.state === "closed") end(); });
  // A sound the page plays counts from its start until it ends: a reply read aloud is heard to its end. A looped sound
  // has no end and is not counted.
  if (window.AudioBufferSourceNode) {
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      if (!this.loop) {
        const end = idle.begin();
        this.addEventListener("ended", end, { once: true });
        closed(this.context, end);
      }
      return start.apply(this, args);
    };
  }
  // A worklet the page makes counts until it is disconnected from everything or its context closes: the capture
  // dialog records sound through one, from the start of a recording to its stop.
  if (window.AudioWorkletNode) {
    const Worklet = window.AudioWorkletNode;
    window.AudioWorkletNode = class extends Worklet {
      constructor(...args) {
        super(...args);
        const end = idle.begin();
        closed(this.context, end);
        const disconnect = this.disconnect.bind(this);
        this.disconnect = (...targets) => { if (targets.length === 0) end(); return disconnect(...targets); };
      }
    };
  }
  // A script or a stylesheet the page adds (boot.js loads its libraries so) loads until its load or error event, which
  // a listener on the document sees first, in its capture.
  const loaded = new WeakSet();
  for (const name of ["load", "error"]) {
    document.addEventListener(name, (event) => { if (event.target && event.target.tagName) loaded.add(event.target); }, true);
  }
  const loading = (element) => !loaded.has(element) && (element.tagName === "SCRIPT" ? !!element.src : element.rel === "stylesheet" && !element.sheet);
  // busy says the page awaits work of its own: a request, a timer, a file or blob read, a recording, a run it follows,
  // a key change's remount (overgo.remounting, SQA-713), a hash whose hashchange is still queued, or a script,
  // stylesheet, picture or clip still loading. A clip fed by a live stream, a camera's preview, has no
  // address to load and is loading until its first frame is in: the capture dialog waits for that frame to show its
  // preview, and a wait for the preview was called idle before the frame came, one run of every browser test in
  // eight, once no interval gave the wait time (2026-11-27).
  idle.busy = () => document.readyState !== "complete" || idle.work > 0 || idle.timeouts.size > 0 ||
    ((window.overgo && window.overgo.awaiting) || 0) > 0 || ((window.overgo && window.overgo.remounting) || 0) > 0 || idle.hashQueued() ||
    // The fetch observer drains a separate copy. The app can still
    // be consuming its body, which also keeps laneTabBuilt false.
    (window.overgo?.api?.inFlight?.() || 0) > 0 ||
    // Dynamic imports have no script element. The shell marks the active panel until its mount settles.
    !!document.querySelector('.panel.active[aria-busy="true"]') ||
    [...document.querySelectorAll("script[src], link[rel=stylesheet]")].some(loading) ||
    [...document.images].some((picture) => picture.src && !picture.complete) ||
    [...document.querySelectorAll("video, audio")].some((media) => !media.error &&
      (media.srcObject ? media.readyState < 2 && media.srcObject.active : !!media.currentSrc && (media.seeking || media.readyState < 1))) ||
    // An animation that ends is still changing what the page shows until it does; one that runs for ever never ends.
    document.getAnimations().some((animation) => (animation.playState === "running" || animation.pending) &&
      Number.isFinite(animation.effect?.getComputedTiming().endTime));
  idle.fired = () => new Map([...idle.intervals].map(([id, entry]) => [id, entry.fired]));
  // laneShown is the browser's own answer to whether a person sees an element (checkVisibility): an element in a closed
  // fold keeps a rectangle, so a count of rectangles calls it shown. laneTabBuilt says a tab's panel is the active one,
  // its mount has ended, the panel saying it is busy until then, and nothing is asked of the server: a mount asks the
  // server several times, with nothing in flight between two asks. A browser test reads what shows and waits for a
  // tab through these two (TestABrowserTestAsksTheBrowserWhatShows).
  window.laneShown = (node) => !!node && node.checkVisibility({ checkVisibilityCSS: true });
  window.laneTabBuilt = (tab) => !!document.querySelector("#panel-" + tab + ".active:not([aria-busy])") &&
    !!window.overgo && window.overgo.api.inFlight() === 0;
})()`

// idleWait is the part of a wait (predicateWait) that ends it once the page is idle: it keeps the moment the page was
// last busy (the intervals' counts then), and the page is idle once it has not been busy since, no polling work is in
// flight, every interval has fired since that moment, and the wait has read the page quiet at three turns running.
// The wait reads the page in a frame's callbacks, and what a frame's rendering delivers, a size or a crossing the
// page observes (ResizeObserver, IntersectionObserver), comes after them: three quiet turns hold two whole renders
// between them, the second for what the first one's observers changed. Read at two, the conversation's log was
// called idle before the observer that keeps it at its newest line had run, once no interval gave the wait time.
// A page idle so is settled once nothing a subscription it holds open was owed is still on its way to it (laneSettled). A
// page without the instrumentation (idleScript) is never idle.
const idleWait = `
	const lane = window.__laneIdle;
	let quietFrom = null, quietTurns = 0;
	const idle = () => {
		if (!lane) return false;
		if (lane.busy()) { quietFrom = null; return false; }
		const fired = lane.fired();
		if (!quietFrom) { quietFrom = fired; quietTurns = 0; return false; }
		if (++quietTurns < 3) return false;
		if (lane.polls > 0) return false;
		for (const [id, count] of fired) if (!quietFrom.has(id) || count <= quietFrom.get(id)) return false;
		return true;
	};
	// laneSettled says the page is idle and owes nothing to a subscription it holds open (owed): a page owed something
	// waits for it, and is read quiet again from when it came.
	const laneSettled = () => !idle() ? Promise.resolve(false) : lane.owed().then((owed) => {
		if (!owed && !lane.busy()) return true;
		quietFrom = null;
		return false;
	});
	const later = (lane && lane.native.setTimeout) || setTimeout;
`
