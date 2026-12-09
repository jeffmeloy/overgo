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
	"strconv"
	"strings"
	"sync"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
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
	browserOutputTailBytes        = 8 * 1024
)

// browserOutput retains the newest bytes written to the Chromium process's
// stdout and stderr behind a mutex so a failed browser wait can surface codec,
// GPU, or renderer diagnostics without racing the child's output pipes.
type browserOutput struct {
	mu   sync.Mutex
	data []byte
}

// Write appends p to the bounded tail of browser stdout and stderr.
func (o *browserOutput) Write(p []byte) (int, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.data = append(o.data, p...)
	if len(o.data) > browserOutputTailBytes {
		o.data = append(o.data[:0], o.data[len(o.data)-browserOutputTailBytes:]...)
	}
	return len(p), nil
}

// String returns the trimmed newest tail of browser output.
func (o *browserOutput) String() string {
	if o == nil {
		return ""
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	return strings.TrimSpace(string(o.data))
}

// Browser is one isolated Chromium target controlled through its DevTools socket.
type Browser struct {
	supervised *processcontrol.Supervised
	wait       context.Context
	profile    string
	socket     *webSocket
	output     *browserOutput
}

// FindBrowser resolves an explicit path or an installed Chromium browser.
func FindBrowser(explicit string) (string, error) {
	if explicit != "" {
		path, err := filepath.Abs(explicit)
		if err == nil {
			if info, statErr := os.Stat(path); statErr == nil && !info.IsDir() {
				return path, nil
			}
		}
		return "", errors.New("webui lane: explicit browser executable is unavailable")
	}
	for _, name := range []string{"chrome", "chrome.exe", "chromium", "chromium.exe", "msedge", "msedge.exe"} {
		if path, err := processcontrol.LookPath(name); err == nil {
			return path, nil
		}
	}
	for _, candidate := range windowsBrowserCandidates() {
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			return candidate, nil
		}
	}
	return "", errors.New("webui lane: Chrome, Chromium, or Edge is required")
}

func windowsBrowserCandidates() []string {
	var result []string
	for _, root := range []string{os.Getenv("ProgramFiles"), os.Getenv("ProgramFiles(x86)"), os.Getenv("LocalAppData")} {
		if root == "" {
			continue
		}
		result = append(result,
			filepath.Join(root, "Google", "Chrome", "Application", "chrome.exe"),
			filepath.Join(root, "Microsoft", "Edge", "Application", "msedge.exe"),
		)
	}
	return result
}

// Open launches an isolated headless browser and opens one real page target.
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
	profile, err := os.MkdirTemp("", "overgo-webui-lane-")
	if err != nil {
		return nil, err
	}
	// Chromium also uses its default directory for intermediate downloads.
	// CDP's destination override alone does not isolate those files.
	downloads := filepath.Join(profile, "downloads")
	preferences, err := json.Marshal(map[string]any{
		"download": map[string]any{"default_directory": downloads, "prompt_for_download": false},
		"savefile": map[string]any{"default_directory": downloads},
	})
	if err != nil {
		return nil, errors.Join(err, removeProfile(profile))
	}
	if err := os.MkdirAll(filepath.Join(profile, "Default"), clioptions.OutputDirectoryMode); err != nil {
		return nil, errors.Join(err, removeProfile(profile))
	}
	if err := os.WriteFile(filepath.Join(profile, "Default", "Preferences"), preferences, clioptions.PrivateFileMode); err != nil {
		return nil, errors.Join(err, removeProfile(profile))
	}
	output := &browserOutput{}
	// The browser announces its debugging endpoint on its own output; the
	// announcement, not a poll of the profile directory, is the signal.
	announced := processcontrol.WatchLine(output, devToolsAnnouncement)
	supervised, err := processcontrol.Start(ctx, processcontrol.Command{
		Path: executable,
		Args: []string{
			"--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
			"--disable-background-networking", "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
			"--user-data-dir=" + profile, "about:blank",
		},
		Stdout: announced,
		Stderr: announced,
	})
	if err != nil {
		return nil, errors.Join(err, removeProfile(profile))
	}
	browser := &Browser{supervised: supervised, wait: ctx, profile: profile, output: output}
	port, err := waitDevToolsPort(ctx, announced, supervised)
	if err != nil {
		closeErr := browser.Close()
		return nil, errors.Join(fmt.Errorf("webui lane: browser debugging endpoint: %w: %s", err, output.String()), closeErr)
	}
	target, err := createTarget(ctx, port, "about:blank")
	if err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	browser.socket, err = dialWebSocket(ctx, target)
	if err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	browser.socket.budget = budget
	// Inspector reports the renderer's crash or the target's detach, and Page
	// a JavaScript dialog, each of which ends every wait on the page; Log
	// reports each load that failed, with the browser's reason for it.
	for _, domain := range []string{"Runtime.enable", "Inspector.enable", "Page.enable", "Log.enable"} {
		if err := browser.Call(ctx, domain, nil, nil); err != nil {
			return nil, errors.Join(err, browser.Close())
		}
	}
	// Every document the target loads keeps, from before its own scripts run, what it is still doing, by which a wait
	// that cannot come true ends once the page is idle (idleScript).
	if err := browser.Call(ctx, "Page.addScriptToEvaluateOnNewDocument", map[string]any{"source": idleScript}, nil); err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	// Every document the target loads gets the binding a wait reports the
	// page's state through.
	if err := browser.Call(ctx, "Runtime.addBinding", map[string]any{"name": pageStateBinding}, nil); err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	// Downloads belong to this run and leave with its temporary profile;
	// the browser reports each download's progress as events.
	if err := browser.Call(ctx, "Browser.setDownloadBehavior", map[string]any{
		"behavior": "allow", "downloadPath": downloads, "eventsEnabled": true,
	}, nil); err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	if err := browser.Call(ctx, "Page.navigate", map[string]any{"url": pageURL}, nil); err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	if err := browser.Eventually(ctx, `document.readyState === "complete"`); err != nil {
		return nil, errors.Join(err, browser.Close())
	}
	return browser, nil
}

// Close terminates the browser and removes only its verified temporary profile.
func (browser *Browser) Close() error {
	if browser == nil {
		return nil
	}
	if browser.socket != nil {
		_ = browser.socket.close()
	}
	var stopErr, waitErr error
	if browser.supervised != nil {
		select {
		case <-browser.supervised.Done():
		default:
			stopErr = browser.supervised.Terminate()
		}
		_, waitErr = browser.supervised.Wait(context.WithoutCancel(browser.wait))
	}
	return errors.Join(stopErr, waitErr, removeProfile(browser.profile))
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
		if released := browser.Call(ctx, "Runtime.releaseObject", map[string]any{"objectId": object}, nil); err == nil && released != nil && !navigationInterrupted(released) {
			err = released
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
			if (idle()) { done = true; resolve({ idle: shown() }); return; }
			if (document.visibilityState === "visible") ((lane && lane.native.requestAnimationFrame) || requestAnimationFrame)(loop); else later(loop);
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
// interrupts is asked again of the new document. A wait that ends without
// its predicate carries what the page last reported: its ready state, its
// panels' text and the last error the workspace recorded. Under a limit the
// user set (WaitBudgetEnvironment) a predicate the page has not made true
// within it ends the wait so, with the caller's context still alive.
func (browser *Browser) Eventually(ctx context.Context, expression string) error {
	for {
		var answer json.RawMessage
		err := browser.awaited(ctx, predicateWait(expression), &answer)
		var ready bool
		if err == nil && json.Unmarshal(answer, &ready) == nil && ready {
			return nil
		}
		var shown string
		if err == nil && json.Unmarshal(answer, &shown) == nil {
			return fmt.Errorf("webui lane: the page's shell failed to start, so the predicate cannot hold: %s%s", shown, browser.loadsFailed())
		}
		var idle struct{ Idle string }
		if err == nil && json.Unmarshal(answer, &idle) == nil && idle.Idle != "" {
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
// recent output written by the browser process.
func (browser *Browser) withPageState(err error) error {
	if browser == nil || browser.socket == nil {
		return err
	}
	browser.socket.mu.Lock()
	reported := cmp.Or(browser.socket.pageState, "nothing")
	browser.socket.mu.Unlock()
	if tail := browser.output.String(); tail != "" {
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
			// A page with nothing left to do will not make the predicate true: the wait ends, saying what it shows.
			if (idle()) { finish({idle: shown()}); return; }
			// The wait's own frames are the browser's and no work of the page's, which the lane counts (idleScript).
			if (document.visibilityState === "visible") ((lane && lane.native.requestAnimationFrame) || requestAnimationFrame)(loop); else later(loop);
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

// AwaitDownload waits until the browser reports the named download complete.
func (browser *Browser) AwaitDownload(ctx context.Context, filename string) error {
	if browser == nil || browser.socket == nil {
		return errors.New("webui lane: browser socket is unavailable")
	}
	var guid string
	return browser.socket.awaitEvent(ctx, func(method string, params json.RawMessage) bool {
		var event struct {
			GUID              string `json:"guid"`
			SuggestedFilename string `json:"suggestedFilename"`
			State             string `json:"state"`
		}
		if json.Unmarshal(params, &event) != nil {
			return false
		}
		switch method {
		case "Browser.downloadWillBegin":
			if event.SuggestedFilename == filename {
				guid = event.GUID
			}
		case "Browser.downloadProgress":
			return guid != "" && event.GUID == guid && event.State == "completed"
		}
		return false
	})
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

// devToolsAnnouncement prefixes the line a Chromium browser writes once
// its debugging endpoint listens; the address follows it.
const devToolsAnnouncement = "DevTools listening on ws://"

// waitDevToolsPort reads the port from the browser's announcement, or
// reports the browser's exit or the caller's cancellation.
func waitDevToolsPort(ctx context.Context, announced *processcontrol.LineWatch, supervised *processcontrol.Supervised) (int, error) {
	select {
	case line := <-announced.Line():
		address, _, _ := strings.Cut(line, "/")
		_, portText, _ := strings.Cut(address, ":")
		port, err := strconv.Atoi(strings.TrimSpace(portText))
		if err != nil || port <= 0 {
			return 0, fmt.Errorf("browser announced an unusable DevTools address %q", line)
		}
		return port, nil
	case <-supervised.Done():
		return 0, errors.New("browser exited before publishing DevTools port")
	case <-ctx.Done():
		return 0, ctx.Err()
	}
}

func createTarget(ctx context.Context, port int, pageURL string) (string, error) {
	endpoint := fmt.Sprintf("http://127.0.0.1:%d/json/new?%s", port, url.QueryEscape(pageURL))
	request, err := http.NewRequestWithContext(ctx, http.MethodPut, endpoint, nil)
	if err != nil {
		return "", err
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return "", err
	}
	defer response.Body.Close()
	var target struct {
		WebSocket string `json:"webSocketDebuggerUrl"`
	}
	if response.StatusCode != http.StatusOK {
		return "", fmt.Errorf("webui lane: create browser target returned %s", response.Status)
	}
	if err := json.NewDecoder(response.Body).Decode(&target); err != nil || target.WebSocket == "" {
		return "", errors.Join(errors.New("webui lane: browser target omitted DevTools socket"), err)
	}
	return target.WebSocket, nil
}

func removeProfile(profile string) error {
	if profile == "" {
		return nil
	}
	temporary, err := filepath.Abs(os.TempDir())
	resolved, resolveErr := filepath.Abs(profile)
	if err != nil || resolveErr != nil || filepath.Dir(resolved) != temporary ||
		!strings.HasPrefix(filepath.Base(resolved), "overgo-webui-lane-") {
		return errors.New("webui lane: cleanup path is not an owned temporary profile")
	}
	return os.RemoveAll(resolved)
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
			continue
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

// retainEvent keeps an event the waits observe later, the state the page
// last reported through its binding, and each load the browser logged as
// failed.
func (socket *webSocket) retainEvent(event cdpEvent) {
	var called struct{ Payload string }
	var logged struct {
		Entry struct{ Source, Level, Text, URL string }
	}
	switch {
	case strings.HasPrefix(event.Method, retainedEventPrefix):
		socket.events = append(socket.events, event)
	case event.Method == "Runtime.bindingCalled" && json.Unmarshal(event.Params, &called) == nil:
		socket.pageState = called.Payload
	case event.Method == "Log.entryAdded" && json.Unmarshal(event.Params, &logged) == nil && logged.Entry.Source == "network" && logged.Entry.Level == "error":
		kept := append(socket.failedLoads, logged.Entry.URL+": "+logged.Entry.Text)
		socket.failedLoads = kept[max(len(kept)-failedLoadsKept, 0):]
	}
}

// awaitEvent feeds every retained and arriving event to the observer until
// one satisfies it or the context ends; the events fed are consumed.
func (socket *webSocket) awaitEvent(ctx context.Context, observe func(method string, params json.RawMessage) bool) error {
	socket.mu.Lock()
	defer socket.mu.Unlock()
	retained := socket.events
	socket.events = nil
	for _, event := range retained {
		if observe(event.Method, event.Params) {
			return nil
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
		if json.Unmarshal(message, &event) != nil || event.Method == "" {
			continue
		}
		if err := targetEnded(event); err != nil {
			return err
		}
		if observe(event.Method, event.Params) {
			return nil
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
