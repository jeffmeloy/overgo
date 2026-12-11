// Package chromium owns the headless Chromium process the web UI lane drives through its DevTools endpoint: finding the
// executable, starting it with the switches every such browser runs with, handing it to a test's process, and ending it
// with its temporary profile. The webui lane starts one for each place its browser tests run in (Lane), and a browser
// test run alone starts one of its own (internal/webuilane Open).
package chromium

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
)

// HandedEnvironment names the browser-wide DevTools endpoint of the browser a run of the browser tests hands a test's
// process (Process.Environment): the test opens its pages there, each in a browser context of its own, and starts no
// browser. A test run alone, without it, starts a browser of its own.
const HandedEnvironment = "OVERGO_WEBUI_BROWSER"

// outputTailBytes bounds how much of what the browser writes is kept.
const outputTailBytes = 8 * 1024

// output keeps the newest bytes the browser writes to its stdout and stderr behind a mutex, so a failed browser wait
// can show codec, GPU or renderer diagnostics without racing the child's output pipes.
type output struct {
	mu   sync.Mutex
	data []byte
}

// Write appends p to the bounded tail of the browser's output.
func (o *output) Write(p []byte) (int, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.data = append(o.data, p...)
	if len(o.data) > outputTailBytes {
		o.data = append(o.data[:0], o.data[len(o.data)-outputTailBytes:]...)
	}
	return len(p), nil
}

// String is the trimmed newest tail of the browser's output.
func (o *output) String() string {
	o.mu.Lock()
	defer o.mu.Unlock()
	return strings.TrimSpace(string(o.data))
}

// Process is one headless Chromium, driven through its browser-wide DevTools endpoint.
type Process struct {
	supervised *processcontrol.Supervised
	wait       context.Context
	profile    string
	endpoint   string
	output     *output
}

// Find resolves an explicit path or an installed Chromium browser.
func Find(explicit string) (string, error) {
	if explicit != "" {
		path, err := filepath.Abs(explicit)
		if err == nil {
			if info, statErr := os.Stat(path); statErr == nil && !info.IsDir() {
				return path, nil
			}
		}
		return "", errors.New("webui lane: explicit browser executable is unavailable")
	}
	for _, name := range []string{"chrome", "chromium", "msedge"} {
		if path, err := processcontrol.LookPath(name); err == nil {
			return path, nil
		}
	}
	return "", errors.New("webui lane: Chrome, Chromium, or Edge is required")
}

// Switches are the switches every browser the lane drives runs with, beside its profile and debugging endpoint. A page
// opens only in a browser that says it runs with them (internal/webuilane Open), so every browser test executes them
// wherever its browser was started, and a change to them reaches each test's executed reach, as the start of the
// browser it opened for itself did before a run handed tests one (SQA-760); --enable-automation lets the browser say
// which it runs with.
func Switches() []string {
	return []string{"--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
		"--disable-background-networking", "--enable-automation"}
}

// Start starts executable as a headless browser under ctx, under processcontrol, with a temporary profile of its own,
// and answers once its DevTools endpoint listens.
func Start(ctx context.Context, executable string) (*Process, error) {
	if ctx == nil || executable == "" {
		return nil, errors.New("webui lane: a browser and a context are required")
	}
	profile, err := TemporaryFolder()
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
		return nil, errors.Join(err, RemoveTemporary(profile))
	}
	if err := os.MkdirAll(filepath.Join(profile, "Default"), clioptions.OutputDirectoryMode); err != nil {
		return nil, errors.Join(err, RemoveTemporary(profile))
	}
	if err := os.WriteFile(filepath.Join(profile, "Default", "Preferences"), preferences, clioptions.PrivateFileMode); err != nil {
		return nil, errors.Join(err, RemoveTemporary(profile))
	}
	written := &output{}
	// The browser announces its debugging endpoint on its own output; the
	// announcement, not a poll of the profile directory, is the signal.
	announced := processcontrol.WatchLine(written, devToolsAnnouncement)
	supervised, err := processcontrol.Start(ctx, processcontrol.Command{
		Path: executable,
		Args: append(Switches(), "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
			"--user-data-dir="+profile, "about:blank"),
		Stdout: announced,
		Stderr: announced,
	})
	if err != nil {
		return nil, errors.Join(err, RemoveTemporary(profile))
	}
	process := &Process{supervised: supervised, wait: ctx, profile: profile, output: written}
	process.endpoint, err = waitEndpoint(ctx, announced, supervised)
	if err != nil {
		return nil, errors.Join(fmt.Errorf("webui lane: browser debugging endpoint: %w: %s", err, written.String()), process.Close())
	}
	return process, nil
}

// Lane starts a browser a run of the browser tests hands its tests: the executable the user names (OVERGO_BROWSER), or
// one installed (Find). The run hands it to a test by the environment entry Environment answers, and ends it once its
// tests have ended (Close).
func Lane(ctx context.Context) (*Process, error) {
	executable, err := Find(os.Getenv("OVERGO_BROWSER"))
	if err != nil {
		return nil, err
	}
	return Start(ctx, executable)
}

// Endpoint is the browser's browser-wide DevTools endpoint, a ws:// address.
func (process *Process) Endpoint() string { return process.endpoint }

// Environment is the entry that hands the browser to a test's process (HandedEnvironment).
func (process *Process) Environment() string { return HandedEnvironment + "=" + process.Endpoint() }

// Output is the newest of what the browser wrote: codec, GPU or renderer diagnostics, for a failed run to show.
func (process *Process) Output() string { return process.output.String() }

// Close ends the browser and removes only its verified temporary profile; a second close does nothing.
func (process *Process) Close() error {
	if process == nil {
		return nil
	}
	var stopErr, waitErr error
	if process.supervised != nil {
		select {
		case <-process.supervised.Done():
		default:
			stopErr = process.supervised.Terminate()
		}
		_, waitErr = process.supervised.Wait(context.WithoutCancel(process.wait))
	}
	removed := RemoveTemporary(process.profile)
	process.supervised, process.profile = nil, ""
	return errors.Join(stopErr, waitErr, removed)
}

// devToolsAnnouncement prefixes the line a Chromium browser writes once
// its debugging endpoint listens; the address follows it.
const devToolsAnnouncement = "DevTools listening on ws://"

// waitEndpoint reads the browser-wide DevTools endpoint from the browser's announcement, or reports the browser's exit
// or the caller's cancellation.
func waitEndpoint(ctx context.Context, announced *processcontrol.LineWatch, supervised *processcontrol.Supervised) (string, error) {
	select {
	case line := <-announced.Line():
		endpoint, err := url.Parse("ws://" + strings.TrimSpace(line))
		if err != nil || endpoint.Port() == "" || !strings.HasPrefix(endpoint.Path, "/devtools/browser/") {
			return "", errors.Join(fmt.Errorf("browser announced an unusable DevTools address %q", line), err)
		}
		return endpoint.String(), nil
	case <-supervised.Done():
		return "", errors.New("browser exited before publishing DevTools port")
	case <-ctx.Done():
		return "", ctx.Err()
	}
}

// temporaryPrefix begins the name of each temporary folder the lane makes, a browser's profile or a page's own, which
// RemoveTemporary removes and nothing else.
const temporaryPrefix = "overgo-webui-lane-"

// TemporaryFolder makes a temporary folder of the lane's own, which RemoveTemporary removes.
func TemporaryFolder() (string, error) { return os.MkdirTemp("", temporaryPrefix) }

// RemoveTemporary removes folder, where it is one the lane made in the temporary folder (TemporaryFolder), and refuses
// any other; nothing, for none.
func RemoveTemporary(folder string) error {
	if folder == "" {
		return nil
	}
	temporary, err := filepath.Abs(os.TempDir())
	resolved, resolveErr := filepath.Abs(folder)
	if err != nil || resolveErr != nil || filepath.Dir(resolved) != temporary ||
		!strings.HasPrefix(filepath.Base(resolved), temporaryPrefix) {
		return errors.New("webui lane: cleanup path is not an owned temporary profile")
	}
	return os.RemoveAll(resolved)
}
