// Package webuilane owns the real-browser acceptance transport used by Overgo's GUI lane.
package webuilane

import (
	"bufio"
	"cmp"
	"context"
	"crypto/rand"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/strictjson"
	"overgo/internal/webuilane/chromium"
)

const (
	webSocketGUID                 = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
	webSocketProtocolVersion      = "13"
	webSocketKeyBytes             = 16
	webSocketMaskBytes            = 4
	webSocketBaseHeaderBytes      = 2
	webSocketLength64Bytes        = 8
	webSocketFinalBit        byte = 0x80
	webSocketOpcodeMask      byte = 0x0f
	webSocketLengthMask      byte = 0x7f
	webSocketContinuation    byte = 0x0
	webSocketText            byte = 0x1
	webSocketClose           byte = 0x8
	webSocketPing            byte = 0x9
	webSocketPong            byte = 0xA
	webSocketLength16             = 126
	webSocketLength64             = 127
)

// Browser is one page a test drives, in a browser context of its own: its cookies, storage, cache and downloads are its
// own. It opens in the browser its run hands it (chromium.HandedEnvironment), or in one it starts for itself and ends
// with it, where none is handed to it.
type Browser struct {
	// own is the browser the page started for itself, none where its run handed it one.
	own  *chromium.Process
	wait context.Context
	// profile is the page's own temporary folder, which its downloads go to.
	profile string
	// control is the browser-wide socket the page's context was made through and is disposed through; context names it.
	control *webSocket
	context string
	socket  *webSocket
	// output is the newest of what the browser wrote, where the page started its own; a browser a run hands its tests
	// keeps its own, which the run's log shows where the run fails (chromium.Process.Output).
	output func() string
}

// Open opens one real page at pageURL in a browser context of its own (CDP Target.createBrowserContext), in the browser
// its run hands it (chromium.HandedEnvironment); a test run alone, handed none, starts executable for the page and ends
// it with the page.
func Open(ctx context.Context, executable, pageURL string) (*Browser, error) {
	if ctx == nil || executable == "" || pageURL == "" {
		return nil, errors.New("webui lane: browser, URL, and context are required")
	}
	// The budget the lane declared is read before anything is launched: one it cannot read starts no browser.
	var budget time.Duration
	if declared := os.Getenv(WaitBudgetEnvironment); declared != "" {
		var err error
		if budget, err = time.ParseDuration(declared); err != nil || budget <= 0 {
			return nil, errors.Join(fmt.Errorf("webui lane: %s is %q, want how long a wait for the page's answer may take", WaitBudgetEnvironment, declared), err)
		}
	}
	browser := &Browser{wait: ctx}
	endpoint := os.Getenv(chromium.HandedEnvironment)
	if endpoint == "" {
		own, err := chromium.Start(ctx, executable)
		if err != nil {
			return nil, err
		}
		browser.own, browser.output, endpoint = own, own.Output, own.Endpoint()
	}
	if err := browser.open(ctx, endpoint, pageURL, budget); err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	return browser, nil
}

// open makes the page's context and target in the browser at endpoint, readies the page's socket and loads pageURL.
func (browser *Browser) open(ctx context.Context, endpoint, pageURL string, budget time.Duration) error {
	profile, err := chromium.TemporaryFolder()
	if err != nil {
		return err
	}
	browser.profile = profile
	if browser.control, err = dialWebSocket(ctx, endpoint); err != nil {
		return err
	}
	var line struct {
		Arguments []string `json:"arguments"`
	}
	if err := browser.control.call(ctx, "Browser.getBrowserCommandLine", nil, &line); err != nil {
		return fmt.Errorf("webui lane: the browser at %s does not say what it runs with: %w", endpoint, err)
	}
	// Find may have located a wrapper. The browser process, including a
	// shared one, knows the executable whose linked libraries matter.
	if len(line.Arguments) == 0 || !filepath.IsAbs(line.Arguments[0]) {
		return fmt.Errorf("webui lane: the browser at %s did not name its executable", endpoint)
	}
	readnotes.Runtime(line.Arguments[0])
	if missing := slices.DeleteFunc(chromium.Switches(), func(switched string) bool { return slices.Contains(line.Arguments, switched) }); len(missing) > 0 {
		return fmt.Errorf("webui lane: the browser at %s runs without %s, which every browser the lane drives runs with (chromium.Start)", endpoint, strings.Join(missing, " "))
	}
	// The context goes with the socket it was made through, so a test's process that ends without closing its page
	// leaves nothing of its own in a browser its run shares.
	var made struct {
		BrowserContextID string `json:"browserContextId"`
	}
	if err := browser.control.call(ctx, "Target.createBrowserContext", map[string]any{"disposeOnDetach": true}, &made); err != nil {
		return err
	}
	browser.context = made.BrowserContextID
	var target struct {
		TargetID string `json:"targetId"`
	}
	if err := browser.control.call(ctx, "Target.createTarget", map[string]any{"url": "about:blank", "browserContextId": browser.context}, &target); err != nil {
		return err
	}
	page, err := url.Parse(endpoint)
	if err != nil {
		return err
	}
	page.Path = "/devtools/page/" + target.TargetID
	if browser.socket, err = dialWebSocket(ctx, page.String()); err != nil {
		return err
	}
	browser.socket.budget = budget
	// Inspector reports the renderer's crash or the target's detach, and Page
	// a JavaScript dialog, each of which ends every wait on the page; Log
	// reports each load that failed, with the browser's reason for it.
	for _, domain := range []string{"Runtime.enable", "Inspector.enable", "Page.enable", "Log.enable"} {
		if err := browser.Call(ctx, domain, nil, nil); err != nil {
			return err
		}
	}
	// A page beside others in one browser is not the one window the browser focuses; it is told it has the focus, as a
	// page alone in its browser has, so focus, blur and the keyboard reach it as they reach a person's page.
	if err := browser.Call(ctx, "Emulation.setFocusEmulationEnabled", map[string]any{"enabled": true}, nil); err != nil {
		return err
	}
	// Every document the target loads keeps, from before its own scripts run, what it is still doing, by which a wait
	// that cannot come true ends once the page is idle (idleScript).
	if err := browser.Call(ctx, "Page.addScriptToEvaluateOnNewDocument", map[string]any{"source": idleScript}, nil); err != nil {
		return err
	}
	// Every document the target loads gets the binding a wait reports the
	// page's state through.
	if err := browser.Call(ctx, "Runtime.addBinding", map[string]any{"name": pageStateBinding}, nil); err != nil {
		return err
	}
	// Downloads belong to this page and leave with its temporary folder.
	if err := browser.DownloadTo(ctx, filepath.Join(profile, "downloads")); err != nil {
		return err
	}
	if err := browser.Call(ctx, "Page.navigate", map[string]any{"url": pageURL}, nil); err != nil {
		return err
	}
	return browser.Eventually(ctx, `document.readyState === "complete"`)
}

// DownloadTo sends the downloads of the page's context to directory, and the browser reports each one's progress to the
// page's socket as events (AwaitDownload).
func (browser *Browser) DownloadTo(ctx context.Context, directory string) error {
	return browser.Call(ctx, "Browser.setDownloadBehavior", map[string]any{
		"behavior": "allow", "browserContextId": browser.context, "downloadPath": directory, "eventsEnabled": true,
	}, nil)
}

// Close disposes of the page's context, with its target, ends the browser where the page started its own, and removes
// only the page's verified temporary folder; a second close does nothing.
func (browser *Browser) Close() error {
	if browser == nil {
		return nil
	}
	if browser.socket != nil {
		// The page goes with its browser: how that ended is returned.
		_ = browser.socket.close()
	}
	var disposed error
	if browser.control != nil {
		if browser.context != "" {
			disposed = browser.control.call(context.WithoutCancel(browser.wait), "Target.disposeBrowserContext", map[string]any{"browserContextId": browser.context}, nil)
		}
		// The page goes with its browser: how that ended is returned.
		_ = browser.control.close()
	}
	ended := browser.own.Close()
	removed := chromium.RemoveTemporary(browser.profile)
	browser.socket, browser.control, browser.context, browser.own, browser.profile = nil, nil, "", nil, ""
	return errors.Join(disposed, ended, removed)
}

// Call invokes one DevTools method.
func (browser *Browser) Call(ctx context.Context, method string, parameters any, result any) error {
	if browser == nil || browser.socket == nil {
		return errors.New("webui lane: browser socket is unavailable")
	}
	return browser.socket.call(ctx, method, parameters, result)
}

// evaluation is what the browser answers of a script it ran: its value, or the exception it ended on.
type evaluation struct {
	Result struct {
		ObjectID string          `json:"objectId"`
		Value    json.RawMessage `json:"value"`
	} `json:"result"`
	Exception json.RawMessage `json:"exceptionDetails"`
}

// Evaluate runs JavaScript in the page and decodes its returned value. A promise it answers is awaited while the page
// has work that can settle it, and no longer: once the page is idle (idleWait) with the promise unsettled, the
// evaluation fails and says what the page shows, where it had waited for ever (SQA-698: a download the page dropped
// left a test's await unanswered for an hour under its lane's -timeout=0). An object is read by value.
func (browser *Browser) Evaluate(ctx context.Context, expression string, result any) error {
	var evaluated evaluation
	if err := browser.Call(ctx, "Runtime.evaluate", map[string]any{"expression": expression}, &evaluated); err != nil {
		return err
	}
	if len(evaluated.Exception) != 0 {
		return fmt.Errorf("webui lane: JavaScript exception: %s", evaluated.Exception)
	}
	value := evaluated.Result.Value
	if object := evaluated.Result.ObjectID; object != "" {
		var settled evaluation
		err := browser.Call(ctx, "Runtime.callFunctionOn", map[string]any{
			"objectId": object, "functionDeclaration": settledWhileBusy, "awaitPromise": true, "returnByValue": true,
		}, &settled)
		// An object the page has already let go of with its document needs no release.
		if released := browser.Call(ctx, "Runtime.releaseObject", map[string]any{"objectId": object}, nil); released != nil && !navigationInterrupted(released) {
			err = errors.Join(err, released)
		}
		if err != nil {
			return err
		}
		if len(settled.Exception) != 0 {
			return fmt.Errorf("webui lane: JavaScript exception: %s", settled.Exception)
		}
		var answer struct {
			Value json.RawMessage `json:"value"`
			Idle  string          `json:"idle"`
		}
		if err := json.Unmarshal(settled.Result.Value, &answer); err != nil {
			return err
		}
		if answer.Idle != "" {
			return browser.withPageState(fmt.Errorf("webui lane: the page is idle and the promise the script answered is unsettled, so it cannot settle: %s%s", answer.Idle, browser.loadsFailed()))
		}
		value = answer.Value
	}
	return decoded(value, result)
}

// awaited runs a script whose promise ends of itself, as a wait's does once the page is idle (predicateWait), and
// decodes what it settles to.
func (browser *Browser) awaited(ctx context.Context, expression string, result any) error {
	var evaluated evaluation
	if err := browser.Call(ctx, "Runtime.evaluate", map[string]any{
		"expression": expression, "returnByValue": true, "awaitPromise": true,
	}, &evaluated); err != nil {
		return err
	}
	if len(evaluated.Exception) != 0 {
		return fmt.Errorf("webui lane: JavaScript exception: %s", evaluated.Exception)
	}
	return decoded(evaluated.Result.Value, result)
}

// decoded decodes a script's value into result, where one is asked for.
func decoded(value json.RawMessage, result any) error {
	if result == nil {
		return nil
	}
	if len(value) == 0 {
		return errors.New("webui lane: JavaScript result has no value")
	}
	return json.Unmarshal(value, result)
}

// settledWhileBusy is called on what a script answered: an object it gives by value, and a promise once it settles,
// or what the page shows once the page is idle with the promise unsettled (idleWait). The wait's own frames are the
// browser's and no work of the page's, and a hidden page is read on its task queue, where frames stop.
const settledWhileBusy = `function () {
	const awaited = this;
	if (typeof awaited.then !== "function") return { value: awaited };
	return new Promise((resolve, reject) => {
		let done = false;
		awaited.then((value) => { done = true; resolve({ value }); }, (error) => { done = true; reject(error); });` + pageShown + idleWait + `
		const loop = () => {
			if (done) return;
			laneSettled().then((quiet) => {
				if (done) return;
				if (quiet) { done = true; resolve({ idle: shown() }); return; }
				if (document.visibilityState === "visible") ((lane && lane.native.requestAnimationFrame) || requestAnimationFrame)(loop); else later(loop);
			});
		};
		loop();
	});
}`

// pageShown is the part of a wait that says what the page shows: its ready state, its panels' text, bounded, and the
// last error the workspace recorded.
const pageShown = `
	const shown = () => {
		const bound = ` + pageStateCharacters + `;
		// The open tab's title stands above the panels, in the page's main part, and is read with them.
		const text = (document.querySelector("main") || document.getElementById("panels") || {innerText: ""}).innerText.trim();
		const errors = (window.overgo && window.overgo.errors) || [];
		return "readyState " + document.readyState + ", panels " + JSON.stringify(text.length > 2 * bound ? text.slice(0, bound) + " ... " + text.slice(-bound) : text) +
			", last error " + JSON.stringify(errors.at(-1) ?? null);
	};`

// Eventually waits for a JavaScript predicate: the page re-checks it on each
// of its own animation frames and answers once it holds, so the wait follows
// the page's clock under the caller's context; a check a navigation
// interrupts is asked again of the new document, and so is one a page reads
// idle while a frame of it still loads. A wait that ends without
// its predicate carries what the page last reported: its ready state, its
// panels' text and the last error the workspace recorded. Under a limit the
// user set (WaitBudgetEnvironment) a predicate the page has not made true
// within it ends the wait so, with the caller's context still alive.
func (browser *Browser) Eventually(ctx context.Context, expression string) error {
	for {
		var answer json.RawMessage
		err := browser.awaited(ctx, predicateWait(expression), &answer)
		// The page answers whether the predicate holds, the words a shell that failed to start shows, or what it is idle
		// on, each by the kind of its answer.
		kind := strictjson.KindNone
		if err == nil {
			kind = strictjson.Kind(answer)
		}
		var ready bool
		var shown string
		var idle struct{ Idle string }
		var decodeErr error
		switch kind {
		case strictjson.KindBool:
			decodeErr = json.Unmarshal(answer, &ready)
		case strictjson.KindString:
			shown, _, decodeErr = strictjson.String(answer)
		case strictjson.KindObject:
			decodeErr = json.Unmarshal(answer, &idle)
		}
		if decodeErr != nil {
			return fmt.Errorf("webui lane: the page's answer to the predicate does not decode: %w", decodeErr)
		}
		if ready {
			return nil
		}
		if kind == strictjson.KindString {
			return fmt.Errorf("webui lane: the page's shell failed to start, so the predicate cannot hold: %s%s", shown, browser.loadsFailed())
		}
		if idle.Idle != "" {
			// A frame the browser still loads is a navigation the page started, whose end its own work does not count: a
			// document that has asked to be replaced (location.reload) reads idle until the new one comes, and the wait
			// asks again rather than end on it (2026-12-10: TestWebUIBrowserAgentSwitchMidTurn's wait after a reload, in a
			// run of the lane).
			if browser.socket.framesLoading() {
				continue
			}
			return fmt.Errorf("webui lane: the page is idle and the predicate does not hold, so it cannot come true: %s%s", idle.Idle, browser.loadsFailed())
		}
		switch cause := context.Cause(ctx); {
		case cause != nil:
			err = errors.Join(errors.New("webui lane: browser predicate did not become true"), cause)
		case err == nil:
			err = errors.New("webui lane: browser predicate wait answered without holding")
		case navigationInterrupted(err):
			continue
		}
		return browser.withPageState(err)
	}
}

// loadsFailed is the browser's account of the page's loads that failed, to
// stand after what a failed shell shows; nothing when none did.
func (browser *Browser) loadsFailed() string {
	browser.socket.mu.Lock()
	defer browser.socket.mu.Unlock()
	if len(browser.socket.failedLoads) == 0 {
		return ""
	}
	return "; the browser reported each failed load: " + strings.Join(browser.socket.failedLoads, "; ")
}

// withPageState adds to a wait's failure what the page last reported and any
// recent output written by the browser process, where the page started its own.
func (browser *Browser) withPageState(err error) error {
	if browser == nil || browser.socket == nil {
		return err
	}
	browser.socket.mu.Lock()
	reported := cmp.Or(browser.socket.pageState, "nothing")
	browser.socket.mu.Unlock()
	if browser.output == nil {
		return fmt.Errorf("%w; the page last reported %s", err, reported)
	}
	if tail := browser.output(); tail != "" {
		return fmt.Errorf("%w; the page last reported %s; browser output: %s", err, reported, tail)
	}
	return fmt.Errorf("%w; the page last reported %s", err, reported)
}

// Reload reloads the page and returns once the new document has loaded, so
// a check that follows reads the reloaded page, never the one it replaced:
// the replaced document carries a mark the reloaded one lacks.
func (browser *Browser) Reload(ctx context.Context) error {
	if err := browser.Evaluate(ctx, `window.webuiLaneReplaced = true; location.reload()`, nil); err != nil && !navigationInterrupted(err) {
		return err
	}
	return browser.Eventually(ctx, `!window.webuiLaneReplaced && document.readyState === "complete"`)
}

// predicateWait wraps a predicate in a promise the page resolves once it
// holds; a predicate that answers a promise (a fetch) holds on what the
// promise settles to, never on the promise itself; a throwing or rejecting
// predicate reads as not yet holding, and a hidden page checks on its task
// queue where animation frames stop. Every DOM mutation and visibility
// change also asks again: a page whose frames stall (a headless page the
// browser stops drawing) still answers once what it shows holds. A shell
// that failed to start offers only a page reload, after which nothing can
// hold, so the wait answers with what the page shows instead. The wait
// reports the page's state through the binding when it starts and whenever
// what the page shows changes, so a wait that never answers has still told
// the lane what the page last showed.
func predicateWait(expression string) string {
	return `new Promise((resolve) => {
	let done = false;
	const holds = () => {
		let answer = false;
		try { answer = (` + expression + `); } catch (_) { answer = false; }
		return Promise.resolve(answer).then((ready) => ready, () => false);
	};
	const failed = () => [...document.querySelectorAll("#panels button")].some((button) => button.textContent === "Reload the page");
` + pageShown + idleWait + `
	const report = () => {
		if (typeof window.` + pageStateBinding + ` !== "function") return;
		const state = shown();
		if (state === window.webuiLaneReported) return;
		window.webuiLaneReported = state;
		window.` + pageStateBinding + `(state);
	};
	const observer = new MutationObserver(() => poke());
	const finish = (answer) => {
		if (done) return;
		done = true;
		observer.disconnect();
		document.removeEventListener("visibilitychange", poke);
		resolve(answer);
	};
	const settle = (ready) => {
		if (ready) finish(true);
		else if (failed()) finish(document.getElementById("panels").innerText);
		return done;
	};
	const poke = () => { if (!done) { report(); holds().then(settle); } };
	const loop = () => {
		if (done) return;
		holds().then((ready) => {
			if (settle(ready)) return;
			return laneSettled().then((quiet) => {
				if (done) return;
				// A page with nothing left to do will not make the predicate true: the wait ends, saying what it shows. What
				// came while the page was owed it is read first.
				if (quiet) return holds().then((ready) => { if (!settle(ready)) finish({idle: shown()}); });
				// The wait's own frames are the browser's and no work of the page's, which the lane counts (idleScript).
				if (document.visibilityState === "visible") ((lane && lane.native.requestAnimationFrame) || requestAnimationFrame)(loop); else later(loop);
			});
		});
	};
	observer.observe(document, {childList: true, subtree: true, attributes: true, characterData: true});
	document.addEventListener("visibilitychange", poke);
	report();
	loop();
})`
}

// pageStateBinding is the page function a wait reports the page's state
// through; the browser relays each call to the lane as an event.
const pageStateBinding = "webuiLanePageState"

// pageStateCharacters bounds each end of the panels text a reported state
// carries: the start names the screen, the end what changed last.
const pageStateCharacters = "400"

// navigationInterrupted recognises the DevTools errors a navigation raises
// against an evaluation in the document it replaced.
func navigationInterrupted(err error) bool {
	text := err.Error()
	return strings.Contains(text, "Execution context was destroyed") ||
		strings.Contains(text, "Cannot find context with specified id") ||
		strings.Contains(text, "Inspected target navigated or closed")
}

// AwaitDownload waits until the browser reports the named download complete, and fails once it reports it canceled.
func (browser *Browser) AwaitDownload(ctx context.Context, filename string) error {
	if browser == nil || browser.socket == nil {
		return errors.New("webui lane: browser socket is unavailable")
	}
	var guid string
	canceled := false
	err := browser.socket.awaitEvent(ctx, func(method string, params json.RawMessage) (bool, error) {
		if method != "Browser.downloadWillBegin" && method != "Browser.downloadProgress" {
			return false, nil
		}
		var event struct {
			GUID              string `json:"guid"`
			SuggestedFilename string `json:"suggestedFilename"`
			State             string `json:"state"`
		}
		if err := json.Unmarshal(params, &event); err != nil {
			return false, fmt.Errorf("webui lane: the browser's %s does not decode: %w", method, err)
		}
		if method == "Browser.downloadWillBegin" {
			if event.SuggestedFilename == filename {
				guid = event.GUID
			}
			return false, nil
		}
		if guid == "" || event.GUID != guid {
			return false, nil
		}
		canceled = event.State == "canceled"
		return canceled || event.State == "completed", nil
	})
	if err == nil && canceled {
		return fmt.Errorf("webui lane: the browser canceled the download of %s", filename)
	}
	return err
}

// SetViewport drives the responsive layout through the browser's emulation owner.
func (browser *Browser) SetViewport(ctx context.Context, width, height int) error {
	if width <= 0 || height <= 0 {
		return errors.New("webui lane: viewport dimensions must be positive")
	}
	return browser.Call(ctx, "Emulation.setDeviceMetricsOverride", map[string]any{
		"width": width, "height": height, "deviceScaleFactor": float64(width) / float64(width), "mobile": false,
	}, nil)
}

type webSocket struct {
	connection net.Conn
	reader     *bufio.Reader
	mu         sync.Mutex
	nextID     uint64
	// events retains the download events read while answering calls, so a
	// download that completes during another call is still observed.
	events []cdpEvent
	// pageState is what the page last reported it showed.
	pageState string
	// failedLoads is what the browser said of the page's loads that failed,
	// the newest last and no more than failedLoadsKept: the address and the
	// browser's reason, which the page itself is never told.
	failedLoads []string
	// loading are the page's frames the browser says still load (Page.frameStartedLoading until frameStoppedLoading).
	loading map[string]bool
	// budget bounds each wait for the page's answer; zero waits as long as
	// the caller does.
	budget time.Duration
}

// cdpEvent is one unsolicited DevTools message.
type cdpEvent struct {
	Method string          `json:"method"`
	Params json.RawMessage `json:"params"`
}

// retainedEventPrefix selects the events the socket keeps between calls.
const retainedEventPrefix = "Browser.download"

// targetEnded reports an event after which the page never answers: its
// renderer crashed, the target detached from this session, or the page opened
// a JavaScript dialog, which blocks every evaluation until someone answers
// it. Any wait on the page fails at once, naming it, instead of reading a
// reply that will not come.
func targetEnded(event cdpEvent) error {
	switch event.Method {
	case "Inspector.targetCrashed", "Inspector.detached":
		return fmt.Errorf("webui lane: the page target ended (%s %s)", event.Method, event.Params)
	case "Page.javascriptDialogOpening":
		return fmt.Errorf("webui lane: the page opened a JavaScript dialog, which blocks it (%s)", event.Params)
	}
	return nil
}

func dialWebSocket(ctx context.Context, rawURL string) (*webSocket, error) {
	parsed, err := url.Parse(rawURL)
	if err != nil || parsed.Scheme != "ws" || parsed.Host == "" {
		return nil, errors.Join(errors.New("webui lane: invalid DevTools socket URL"), err)
	}
	connection, err := (&net.Dialer{}).DialContext(ctx, "tcp", parsed.Host)
	if err != nil {
		return nil, err
	}
	keyBytes := make([]byte, webSocketKeyBytes)
	if _, err := rand.Read(keyBytes); err != nil {
		connection.Close()
		return nil, err
	}
	key := base64.StdEncoding.EncodeToString(keyBytes)
	request := &http.Request{
		Method: http.MethodGet, URL: parsed, Host: parsed.Host,
		Header: http.Header{
			"Connection": {"Upgrade"}, "Upgrade": {"websocket"}, "Sec-Websocket-Version": {webSocketProtocolVersion},
			"Sec-Websocket-Key": {key},
		},
	}
	if err := request.Write(connection); err != nil {
		connection.Close()
		return nil, err
	}
	reader := bufio.NewReader(connection)
	response, err := http.ReadResponse(reader, request)
	if err != nil {
		connection.Close()
		return nil, err
	}
	expectedHash := sha1.Sum([]byte(key + webSocketGUID))
	expected := base64.StdEncoding.EncodeToString(expectedHash[:])
	if response.StatusCode != http.StatusSwitchingProtocols || response.Header.Get("Sec-Websocket-Accept") != expected {
		connection.Close()
		return nil, fmt.Errorf("webui lane: DevTools socket upgrade returned %s", response.Status)
	}
	return &webSocket{connection: connection, reader: reader}, nil
}

func (socket *webSocket) close() error {
	if socket == nil || socket.connection == nil {
		return nil
	}
	return socket.connection.Close()
}

func (socket *webSocket) call(ctx context.Context, method string, parameters any, result any) error {
	socket.mu.Lock()
	defer socket.mu.Unlock()
	socket.nextID++
	id := socket.nextID
	payload, err := json.Marshal(struct {
		ID     uint64 `json:"id"`
		Method string `json:"method"`
		Params any    `json:"params,omitempty"`
	}{ID: id, Method: method, Params: parameters})
	if err != nil {
		return err
	}
	ctx, release := socket.cancelReads(ctx)
	defer release()
	if err := socket.writeText(payload); err != nil {
		return err
	}
	for {
		message, err := socket.readText()
		if err != nil {
			return errors.Join(err, context.Cause(ctx))
		}
		var envelope struct {
			ID     uint64          `json:"id"`
			Result json.RawMessage `json:"result"`
			Error  *struct {
				Code    int    `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
			cdpEvent
		}
		if err := json.Unmarshal(message, &envelope); err != nil {
			return fmt.Errorf("webui lane: DevTools %s: a message from the browser does not decode: %w", method, err)
		}
		if envelope.ID != id {
			if err := targetEnded(envelope.cdpEvent); err != nil {
				return fmt.Errorf("DevTools %s: %w", method, err)
			}
			socket.retainEvent(envelope.cdpEvent)
			continue
		}
		if envelope.Error != nil {
			return fmt.Errorf("webui lane: DevTools %s failed (%d): %s", method, envelope.Error.Code, envelope.Error.Message)
		}
		if result == nil || len(envelope.Result) == 0 {
			return nil
		}
		return json.Unmarshal(envelope.Result, result)
	}
}

// cancelReads ends a blocked read when the context ends, or when the page has
// not answered within a limit the user set (WaitBudgetEnvironment), and clears
// the connection's deadline again once the call is over. It gives the context
// the read runs under, whose cause says which of the two ended it. With no
// limit set, a wait ends at the page's answer, its browser's end or its
// caller's cancellation: no clock of the lane's ends it (no-clocks/own-budgets).
func (socket *webSocket) cancelReads(ctx context.Context) (context.Context, func()) {
	ctx, stop := clioptions.Limited(ctx, socket.budget, fmt.Errorf("webui lane: the page did not answer within the %s you set: %w", socket.budget, context.DeadlineExceeded))
	_ = socket.connection.SetDeadline(time.Time{})
	done := make(chan struct{})
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		select {
		case <-ctx.Done():
			_ = socket.connection.SetReadDeadline(time.Unix(0, 0))
		case <-done:
		}
	}()
	return ctx, func() {
		close(done)
		<-finished
		stop()
		_ = socket.connection.SetDeadline(time.Time{})
	}
}

// failedLoadsKept is how many failed loads a socket keeps: a shell loads its
// scripts together, so the one that failed and what failed beside it fit in
// a few, and a page that fails every request does not grow the list.
const failedLoadsKept = 8

// retainEvent keeps an event the waits observe later, and notes what any other says of the page (note).
func (socket *webSocket) retainEvent(event cdpEvent) {
	if strings.HasPrefix(event.Method, retainedEventPrefix) {
		socket.events = append(socket.events, event)
		return
	}
	socket.note(event)
}

// framesLoading says a frame of the page still loads, as the browser last said.
func (socket *webSocket) framesLoading() bool {
	socket.mu.Lock()
	defer socket.mu.Unlock()
	return len(socket.loading) > 0
}

// note keeps what an event says of the page: the state it last reported through its binding, each load the browser
// logged as failed, and which of its frames still load.
func (socket *webSocket) note(event cdpEvent) {
	var called struct{ Payload string }
	var logged struct {
		Entry struct{ Source, Level, Text, URL string }
	}
	var frame struct {
		FrameID string `json:"frameId"`
	}
	switch {
	case event.Method == "Page.frameStartedLoading" && json.Unmarshal(event.Params, &frame) == nil:
		if socket.loading == nil {
			socket.loading = map[string]bool{}
		}
		socket.loading[frame.FrameID] = true
	case (event.Method == "Page.frameStoppedLoading" || event.Method == "Page.frameDetached") && json.Unmarshal(event.Params, &frame) == nil:
		delete(socket.loading, frame.FrameID)
	case event.Method == "Runtime.bindingCalled" && json.Unmarshal(event.Params, &called) == nil:
		socket.pageState = called.Payload
	case event.Method == "Log.entryAdded" && json.Unmarshal(event.Params, &logged) == nil && logged.Entry.Source == "network" && logged.Entry.Level == "error":
		kept := append(socket.failedLoads, logged.Entry.URL+": "+logged.Entry.Text)
		socket.failedLoads = kept[max(len(kept)-failedLoadsKept, 0):]
	}
}

// awaitEvent feeds every retained and arriving event to the observer until
// one satisfies it, the observer fails or the context ends; the events fed
// are consumed. A message from the browser that does not decode fails it.
func (socket *webSocket) awaitEvent(ctx context.Context, observe func(method string, params json.RawMessage) (bool, error)) error {
	socket.mu.Lock()
	defer socket.mu.Unlock()
	retained := socket.events
	socket.events = nil
	for _, event := range retained {
		if satisfied, err := observe(event.Method, event.Params); satisfied || err != nil {
			return err
		}
	}
	ctx, release := socket.cancelReads(ctx)
	defer release()
	for {
		message, err := socket.readText()
		if err != nil {
			return errors.Join(err, context.Cause(ctx))
		}
		var event cdpEvent
		if err := json.Unmarshal(message, &event); err != nil {
			return fmt.Errorf("webui lane: a message from the browser does not decode: %w", err)
		}
		if event.Method == "" {
			continue // an answer to a call that has returned
		}
		if err := targetEnded(event); err != nil {
			return err
		}
		socket.note(event)
		if satisfied, err := observe(event.Method, event.Params); satisfied || err != nil {
			return err
		}
	}
}

func (socket *webSocket) writeText(payload []byte) error {
	mask := make([]byte, webSocketMaskBytes)
	if _, err := rand.Read(mask); err != nil {
		return err
	}
	header := []byte{webSocketFinalBit | webSocketText}
	switch {
	case len(payload) < webSocketLength16:
		header = append(header, webSocketFinalBit|byte(len(payload)))
	case uint64(len(payload)) <= uint64(^uint16(0)):
		header = append(header, webSocketFinalBit|webSocketLength16)
		header = append(header, make([]byte, webSocketBaseHeaderBytes)...)
		binary.BigEndian.PutUint16(header[len(header)-webSocketBaseHeaderBytes:], uint16(len(payload)))
	default:
		header = append(header, webSocketFinalBit|webSocketLength64)
		header = append(header, make([]byte, webSocketLength64Bytes)...)
		binary.BigEndian.PutUint64(header[len(header)-webSocketLength64Bytes:], uint64(len(payload)))
	}
	header = append(header, mask...)
	masked := make([]byte, len(payload))
	for index := range payload {
		masked[index] = payload[index] ^ mask[index%len(mask)]
	}
	if _, err := socket.connection.Write(header); err != nil {
		return err
	}
	_, err := socket.connection.Write(masked)
	return err
}

func (socket *webSocket) readText() ([]byte, error) {
	var assembled []byte
	for {
		header := make([]byte, webSocketBaseHeaderBytes)
		if _, err := io.ReadFull(socket.reader, header); err != nil {
			return nil, err
		}
		final, opcode, masked := header[0]&webSocketFinalBit != 0, header[0]&webSocketOpcodeMask, header[1]&webSocketFinalBit != 0
		length := uint64(header[1] & webSocketLengthMask)
		switch length {
		case webSocketLength16:
			var extended uint16
			if err := binary.Read(socket.reader, binary.BigEndian, &extended); err != nil {
				return nil, err
			}
			length = uint64(extended)
		case webSocketLength64:
			if err := binary.Read(socket.reader, binary.BigEndian, &length); err != nil {
				return nil, err
			}
		}
		var mask []byte
		if masked {
			mask = make([]byte, webSocketMaskBytes)
			if _, err := io.ReadFull(socket.reader, mask); err != nil {
				return nil, err
			}
		}
		if length > uint64(^uint(0)>>1) {
			return nil, errors.New("webui lane: DevTools frame exceeds host bounds")
		}
		payload := make([]byte, int(length))
		if _, err := io.ReadFull(socket.reader, payload); err != nil {
			return nil, err
		}
		for index := range payload {
			if masked {
				payload[index] ^= mask[index%len(mask)]
			}
		}
		switch opcode {
		case webSocketClose:
			return nil, io.EOF
		case webSocketPing:
			if err := socket.writeControl(webSocketPong, payload); err != nil {
				return nil, err
			}
			continue
		case webSocketContinuation, webSocketText:
			assembled = append(assembled, payload...)
			if final {
				return assembled, nil
			}
		}
	}
}

func (socket *webSocket) writeControl(opcode byte, payload []byte) error {
	if len(payload) >= webSocketLength16 {
		return errors.New("webui lane: invalid control frame")
	}
	mask := make([]byte, webSocketMaskBytes)
	if _, err := rand.Read(mask); err != nil {
		return err
	}
	frame := []byte{webSocketFinalBit | opcode, webSocketFinalBit | byte(len(payload))}
	frame = append(frame, mask...)
	for index, value := range payload {
		frame = append(frame, value^mask[index%len(mask)])
	}
	_, err := socket.connection.Write(frame)
	return err
}
