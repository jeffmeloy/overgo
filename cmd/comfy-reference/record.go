package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/devicelibraries"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/modelartifact"
	"overgo/internal/pathidentity"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/runrecord"
)

// recording is what one run of a section in ComfyUI's own process gave: what ran (the workflow's hash, the section,
// the hash of the request posted and each input set over the section's own, ComfyUI's version and the commit of it
// and of each custom-node pack, and each model file by the SHA-256 its recipe pins), how long ComfyUI says it ran and
// each node's steps as they came, the most of the card's memory in use while it ran, each sampler's sigmas, and each
// output: a file by its node, kind, name and SHA-256, or a node's text.
// recordedPrecision states the weight and activation precision ComfyUI ran and
// the target profile overgo computes under.
type recordedPrecision struct {
	ComfyUIDiT         string `json:"comfyui_dit"`
	ComfyUITextEncoder string `json:"comfyui_text_encoder"`
	ComfyUIVAE         string `json:"comfyui_vae"`
	ComfyUICLIPVision  string `json:"comfyui_clip_vision,omitzero"`
	OvergoProfile      string `json:"overgo_profile"`
}

type recording struct {
	Workflow     string             `json:"workflow_sha256"`
	WorkflowFile string             `json:"workflow_file,omitzero"`
	Section      string             `json:"section"`
	Request      string             `json:"request_sha256"`
	Set          map[string]any     `json:"set,omitzero"`
	Precision    *recordedPrecision `json:"precision,omitzero"`
	ComfyUI      string             `json:"comfyui_version"`
	Commits      map[string]string  `json:"commits"`
	Models       []recordedModel    `json:"models"`
	Prompt       string             `json:"prompt_id"`
	// Milliseconds is absent for recovered outputs whose full run was not observed.
	Milliseconds  int64  `json:"milliseconds,omitzero"`
	PeakCardBytes uint64 `json:"peak_card_bytes,omitzero"`
	// ResumedPeakCardBytes is the most of the card's memory in use from a resume on, where the recording resumed a run
	// (Resumed): its memory was read only from then, so it is not the run's peak, which stays unrecorded (SQA-388).
	ResumedPeakCardBytes uint64               `json:"resumed_peak_card_bytes,omitzero"`
	Sigmas               map[string][]float64 `json:"sigmas"`
	// Progress are each node's progress events by node, as ComfyUI's websocket told them; none where the recording
	// resumed a run the recorder posted before (Resumed), whose events it did not hear.
	Progress map[string][]progressStamp `json:"progress,omitzero"`
	// NodeSeconds are each executed node's elapsed seconds, read from ComfyUI's execution events.
	NodeSeconds map[string]float64 `json:"node_seconds,omitzero"`
	// QuietWaitMilliseconds is how long the recorder waited for a quiet machine before posting the prompt.
	QuietWaitMilliseconds int64               `json:"quiet_wait_milliseconds,omitzero"`
	Resumed               bool                `json:"resumed,omitzero"`
	Files                 []recordedFile      `json:"files"`
	Clips                 []recordedClip      `json:"clips,omitzero"`
	Texts                 map[string][]string `json:"texts,omitzero"`
	// Cached are the nodes ComfyUI answered from its cache of an earlier prompt, none of whose outputs this run computed.
	Cached []string `json:"cached,omitzero"`
	// Machine is the machine the recording ran on, as a run's environment names it: its time and memory are that
	// machine's (references-by-machine). A recording from before this field names none.
	Machine runrecord.Machine `json:"machine,omitzero"`
	// Driver is the GPU driver's own report of its version as the run was taken (devicelibraries.DriverReport), and
	// LoadCache the page-cache state a cold run's model files started from (startCold), none on a run that was not.
	Driver    string              `json:"driver,omitzero"`
	LoadCache runrecord.LoadCache `json:"load_cache,omitzero"`
}

func (taken recording) summary() string {
	files := fmt.Sprintf("%d files, %d clips", len(taken.Files), len(taken.Clips))
	if taken.Resumed {
		return files + ", recovered without timing or full peak"
	}
	return fmt.Sprintf("%s, %d ms, peak %.2f GiB", files, taken.Milliseconds, float64(taken.PeakCardBytes)/(1<<30))
}

// accepted is the prompt ComfyUI accepted for a request, kept beside the recording it will make from the moment
// ComfyUI accepts it until the recording is written, so a recording interrupted meanwhile resumes that prompt; and what
// produced it, ComfyUI's version, the install's commits and the model files, which a resume must still find (SQA-388).
type accepted struct {
	Prompt  string            `json:"prompt_id"`
	Request string            `json:"request_sha256"`
	ComfyUI string            `json:"comfyui_version"`
	Commits map[string]string `json:"commits"`
	Models  []recordedModel   `json:"models"`
}

// producedBy says whether the prompt was accepted under the producer taken names, the version, commits and model
// files read as this recording began.
func (a accepted) producedBy(taken recording) bool {
	return a.ComfyUI == taken.ComfyUI && maps.Equal(a.Commits, taken.Commits) && slices.Equal(a.Models, taken.Models)
}

// recordedFile is one file a run wrote, as ComfyUI's history names it, kept beside the recording.
type recordedFile struct {
	Node string `json:"node"`
	Kind string `json:"kind"`
	// Type is where ComfyUI put the file: output, what the workflow saves, or temp, a preview its page shows.
	Type   string `json:"type"`
	Name   string `json:"name"`
	SHA256 string `json:"sha256"`
	Bytes  int    `json:"bytes"`
}

// recorder runs a fixture's sections in a ComfyUI listening at server, an install's ComfyUI folder at install, and
// keeps each run's files and recording in out.
type recorder struct {
	ultra *fixture
	// recipe is the import recipe that pins the model files the workflow loads.
	recipe  modelartifact.LocalImport
	server  string
	install string
	out     string
	// receiptOut overrides where <section>.json and <section>.accepted.json are written
	// while media and tensor files remain in out/<section>/. Empty writes both to out.
	receiptOut string
	// set are inputs given over the section's own, "node.input=value", the value JSON; latents are the nodes whose
	// first output, a latent, is saved beside the images.
	set, latents []string
	// poll is how often ComfyUI's history and memory are read while the run lasts.
	poll time.Duration
	// quietMachine overrides the quiet-machine resource name in tests; empty uses quietmachine.Name.
	quietMachine string
	// workBeside reads the competing processes on a fixture's machine.
	workBeside func() []string
	// skipQuiet skips per-request quiet-machine acquisition when the caller already holds it for a whole sitting.
	skipQuiet bool
	// output receives wait notices; nil writes to os.Stderr.
	output io.Writer
	// cold is the folder ComfyUI loads the recipe's model files from, by their own folders, where a run starts with none
	// of them in memory (startCold); empty, a run starts from what ComfyUI holds.
	cold string
	// drop overrides processmeasure.DropFromPageCache in tests, where a file stays in memory as long as the test says.
	drop func(path string) (size, resident uint64, err error)
}

// latentSaver is the id of the node a recording adds to save node's latent.
func latentSaver(node string) string { return "overgo-latent-" + node }

// record runs the section titled title and returns its recording, written to out as <section>.json beside its files.
// Its destination is admitted before anything is posted: a folder that already holds the section's recording is
// refused. The prompt ComfyUI accepts is kept at once (<section>.accepted.json) until the recording is written, and a
// recording of the same request that finds it resumes that prompt through ComfyUI's history, posting nothing.
func (r recorder) record(ctx context.Context, title string) (recording, error) {
	request, err := r.ultra.request(title)
	if err != nil {
		return recording{}, err
	}
	return r.recordAPIRequest(ctx, title, "", hashOf(r.ultra.workflow), nil, request)
}

// recordAPIRequest executes an already-assembled ComfyUI API prompt request,
// writing its receipt JSON into receiptOut (or out when empty) and keeping all
// downloaded output files and decoded clip frames under out/<slug>/.
func (r recorder) recordAPIRequest(ctx context.Context, title, workflowFile, workflowHash string, precision *recordedPrecision, request map[string]apiNode) (_ recording, err error) {
	var quietWaited time.Duration
	if !r.skipQuiet {
		var releaseQuiet func() error
		releaseQuiet, quietWaited, err = r.holdQuietMachine(ctx)
		if err != nil {
			return recording{}, err
		}
		defer func() { err = errors.Join(err, releaseQuiet()) }()
	}
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return recording{}, err
	}
	taken := recording{
		Workflow: workflowHash, WorkflowFile: workflowFile, Section: title, Set: map[string]any{}, Precision: precision, Commits: map[string]string{},
		Texts: map[string][]string{}, Sigmas: map[string][]float64{}, QuietWaitMilliseconds: quietWaited.Milliseconds(), Machine: machine, Driver: devicelibraries.DriverReport(),
	}
	for _, setting := range r.set {
		at, value, given := strings.Cut(setting, "=")
		node, input, named := strings.Cut(at, ".")
		var decoded any
		if !given || !named || json.Unmarshal([]byte(value), &decoded) != nil {
			return recording{}, fmt.Errorf("comfy-reference: -set %q is not node.input=<JSON value>", setting)
		}
		if _, held := request[node].Inputs[input]; !held {
			return recording{}, fmt.Errorf("comfy-reference: -set %q names no input of the section's request", setting)
		}
		request[node].Inputs[input], taken.Set[at] = decoded, decoded
	}
	for _, node := range r.latents {
		if _, held := request[node]; !held {
			return recording{}, fmt.Errorf("comfy-reference: -save-latent %q names no node of the section's request", node)
		}
		request[latentSaver(node)] = apiNode{ClassType: "SaveLatent", Inputs: map[string]any{"samples": []any{node, 0}, "filename_prefix": "overgo-recorder/" + slug(title)}}
	}
	previews := sigmaNodes(request)
	if len(previews) == 0 {
		return recording{}, fmt.Errorf("comfy-reference: the request of %q runs no %s", title, sampler)
	}
	posted, err := json.Marshal(request)
	if err != nil {
		return recording{}, err
	}
	taken.Request = hashOf(posted)

	receiptDir := r.receiptOut
	if receiptDir == "" {
		receiptDir = r.out
	}
	if err := os.MkdirAll(receiptDir, 0o755); err != nil {
		return recording{}, err
	}
	folder, kept, acceptedPath := filepath.Join(r.out, slug(title)), filepath.Join(receiptDir, slug(title)+".json"), filepath.Join(receiptDir, slug(title)+".accepted.json")
	if _, err := os.Stat(kept); err == nil {
		return recording{}, fmt.Errorf("comfy-reference: %s already holds a recording of %q", kept, title)
	} else if !errors.Is(err, os.ErrNotExist) {
		return recording{}, err
	}
	if err := os.MkdirAll(folder, 0o755); err != nil {
		return recording{}, err
	}
	var before accepted
	if err := readJSON(acceptedPath, &before); err != nil && !errors.Is(err, os.ErrNotExist) {
		return recording{}, err
	}
	if taken.Models, err = r.models(ctx, r.recipe, request); err != nil {
		return recording{}, err
	}
	if taken.Commits, err = commits(ctx, r.install); err != nil {
		return recording{}, err
	}
	stats, err := r.stats(ctx)
	if err != nil {
		return recording{}, err
	}
	taken.ComfyUI = stats.System.Version
	beside := r.workBeside
	if r.quietMachine == "" || r.quietMachine == quietmachine.Name {
		beside = quietmachine.WorkBeside
	}
	if err := quietmachine.CheckTiming(ctx, beside); err != nil {
		return recording{}, fmt.Errorf("comfy-reference: before %q: %w", title, err)
	}
	var watch *progressWatch
	if before.Request == taken.Request && before.Prompt != "" {
		// A resumed prompt's outputs are its producer's: one accepted under another version, commit or model file is
		// refused, not credited to the install as it stands (SQA-388).
		if !before.producedBy(taken) {
			return recording{}, fmt.Errorf("comfy-reference: %s holds prompt %s, accepted under ComfyUI %s, commits %v and models %v, which the install no longer holds (ComfyUI %s, commits %v, models %v); remove it to record afresh",
				acceptedPath, before.Prompt, before.ComfyUI, before.Commits, before.Models, taken.ComfyUI, taken.Commits, taken.Models)
		}
		taken.Prompt, taken.Resumed = before.Prompt, true
	} else {
		if r.cold != "" {
			if taken.LoadCache, err = r.startCold(ctx, taken.Models); err != nil {
				return recording{}, err
			}
			// What the card holds before the run is read again: ComfyUI has given up the models it held.
			if stats, err = r.stats(ctx); err != nil {
				return recording{}, err
			}
		}
		// The socket is open before the request is posted, so it hears the run's every event.
		if watch, err = watchProgress(ctx, r.server); err != nil {
			return recording{}, err
		}
		defer watch.close()
		var queued struct {
			Prompt string                     `json:"prompt_id"`
			Errors map[string]json.RawMessage `json:"node_errors"`
		}
		if err := r.call(ctx, http.MethodPost, "/prompt", map[string]any{"prompt": json.RawMessage(posted), "client_id": clientID}, &queued); err != nil {
			return recording{}, err
		}
		if len(queued.Errors) > 0 || queued.Prompt == "" {
			return recording{}, fmt.Errorf("comfy-reference: ComfyUI refused the request of %q: %v", title, queued.Errors)
		}
		taken.Prompt = queued.Prompt
		if err := jsonfile.Write(acceptedPath, accepted{Prompt: taken.Prompt, Request: taken.Request, ComfyUI: taken.ComfyUI, Commits: taken.Commits, Models: taken.Models}, fixtureMode); err != nil {
			return recording{}, err
		}
	}
	run, peak, err := r.await(ctx, taken.Prompt, stats)
	if err = errors.Join(err, quietmachine.CheckTiming(ctx, beside)); err != nil {
		return recording{}, fmt.Errorf("comfy-reference: %q: %w", title, err)
	}
	if watch != nil {
		if taken.Progress, taken.NodeSeconds, err = watch.stamps(ctx, taken.Prompt); err != nil {
			return recording{}, err
		}
	}
	wall, cached, err := run.events()
	if err != nil {
		return recording{}, err
	}
	taken.Cached = cached
	if r.cold != "" && (taken.Resumed || len(cached) > 0) {
		return recording{}, fmt.Errorf("comfy-reference: the cold run of %q is no cold run: resumed %t, its nodes %v answered from ComfyUI's cache", title, taken.Resumed, cached)
	}
	if taken.Resumed {
		// History can recover the files, but cannot prove the machine was quiet.
		taken.ResumedPeakCardBytes = peak
	} else {
		taken.Milliseconds, taken.PeakCardBytes = wall, peak
	}
	sigmaOf := map[string]string{}
	for node, preview := range previews {
		sigmaOf[preview] = node
	}
	for _, node := range slices.Sorted(maps.Keys(run.Outputs)) {
		for _, kind := range slices.Sorted(maps.Keys(run.Outputs[node])) {
			raw := run.Outputs[node][kind]
			texts, isText, err := outputTexts(raw)
			if err != nil {
				return recording{}, fmt.Errorf("comfy-reference: node %s's %s output: %w", node, kind, err)
			}
			if isText {
				if sampled, held := sigmaOf[node]; held {
					if taken.Sigmas[sampled], err = readSigmas(texts); err != nil {
						return recording{}, err
					}
					continue
				}
				taken.Texts[node] = append(taken.Texts[node], texts...)
				continue
			}
			// An output that is neither files nor text (a flag, a count, or Create Bounding Boxes' boxes, objects that
			// name no file) names nothing to keep: a filled builder's boxes were asked of /view by no name, which refused
			// the recording (moss-real-prompt).
			files, named, err := outputFiles(raw)
			if err != nil {
				return recording{}, fmt.Errorf("comfy-reference: node %s's %s output: %w", node, kind, err)
			}
			if !named {
				continue
			}
			for _, file := range files {
				written, data, err := r.keep(ctx, folder, node, kind, file.Filename, file.Subfolder, file.Type)
				if err != nil {
					return recording{}, err
				}
				taken.Files = append(taken.Files, written)
				if isClipFile(kind, written.Name) {
					clip, err := extractClip(ctx, folder, written, data, request)
					if err != nil {
						return recording{}, err
					}
					taken.Clips = append(taken.Clips, clip)
				}
			}
		}
	}
	for node := range previews {
		if _, held := taken.Sigmas[node]; !held {
			return recording{}, fmt.Errorf("comfy-reference: the run of %q gave no sigmas of sampler %s", title, node)
		}
	}
	if err := validateRecording(taken); err != nil {
		return recording{}, err
	}
	if err := ctx.Err(); err != nil {
		return recording{}, err
	}
	if err := jsonfile.Write(kept, taken, fixtureMode); err != nil {
		return recording{}, err
	}
	return taken, os.Remove(acceptedPath)
}

// history is one prompt's entry in ComfyUI's history: whether it ended, how, the events it passed with their times,
// and each output node's outputs by kind.
type history struct {
	Status struct {
		Status    string              `json:"status_str"`
		Completed bool                `json:"completed"`
		Messages  [][]json.RawMessage `json:"messages"`
	} `json:"status"`
	Outputs map[string]map[string]json.RawMessage `json:"outputs"`
}

// events are the time from the run's start to its success, in milliseconds, as ComfyUI stamps the two events, and the
// nodes its execution_cached event names, which it answered from an earlier prompt's outputs.
func (h history) events() (int64, []string, error) {
	stamps := map[string]int64{}
	var cached []string
	for _, message := range h.Status.Messages {
		var event string
		var detail struct {
			Timestamp int64    `json:"timestamp"`
			Nodes     []string `json:"nodes"`
		}
		if len(message) != 2 {
			return 0, nil, fmt.Errorf("comfy-reference: a status message holds %d parts, not an event and its detail", len(message))
		}
		if err := errors.Join(json.Unmarshal(message[0], &event), json.Unmarshal(message[1], &detail)); err != nil {
			return 0, nil, fmt.Errorf("comfy-reference: a status message does not decode: %w", err)
		}
		stamps[event] = detail.Timestamp
		if event == "execution_cached" {
			cached = append(cached, detail.Nodes...)
		}
	}
	start, started := stamps["execution_start"]
	end, ended := stamps["execution_success"]
	if !started || !ended {
		return 0, nil, errors.New("comfy-reference: ComfyUI's history stamps no start and success of the run")
	}
	slices.Sort(cached)
	return end - start, cached, nil
}

// systemStats is what ComfyUI's /system_stats says of itself and the card.
// startCold has ComfyUI give up every model and answer it holds and drops each of models' files under r.cold from the
// page cache, so the run after it reads them from the disk, as a served cell's load does (cmd/recipe droppedLoad), and
// returns the state they start from. ComfyUI maps the files it loads and answers the request before it lets them go, and
// a mapped page stays, so the files are dropped again until none of their bytes is resident. It ends with its caller.
func (r recorder) startCold(ctx context.Context, models []recordedModel) (runrecord.LoadCache, error) {
	if err := r.call(ctx, http.MethodPost, "/free", map[string]bool{"unload_models": true, "free_memory": true}, nil); err != nil {
		return runrecord.LoadCache{}, err
	}
	paths := map[string]bool{}
	for _, model := range models {
		paths[filepath.Join(r.cold, filepath.FromSlash(model.Folder), model.Name)] = true
	}
	drop := r.drop
	if drop == nil {
		drop = processmeasure.DropFromPageCache
	}
	ticker := time.NewTicker(r.poll)
	defer ticker.Stop()
	for {
		var cache runrecord.LoadCache
		for path := range paths {
			size, resident, err := drop(path)
			if err != nil {
				return runrecord.LoadCache{}, fmt.Errorf("comfy-reference: drop %s before a cold run: %w", path, err)
			}
			cache.FileBytes, cache.ResidentBytes = cache.FileBytes+size, cache.ResidentBytes+resident
		}
		if cache.ResidentBytes == 0 {
			return cache, nil
		}
		select {
		case <-ctx.Done():
			return runrecord.LoadCache{}, fmt.Errorf("comfy-reference: %d of the model files' %d bytes stayed in memory: %w", cache.ResidentBytes, cache.FileBytes, ctx.Err())
		case <-ticker.C:
		}
	}
}

type systemStats struct {
	System struct {
		Version string `json:"comfyui_version"`
	} `json:"system"`
	Devices []struct {
		Total uint64 `json:"vram_total"`
		Free  uint64 `json:"vram_free"`
	} `json:"devices"`
}

func (r recorder) stats(ctx context.Context) (systemStats, error) {
	var stats systemStats
	if err := r.call(ctx, http.MethodGet, "/system_stats", nil, &stats); err != nil {
		return systemStats{}, err
	}
	if len(stats.Devices) == 0 {
		return systemStats{}, errors.New("comfy-reference: ComfyUI's /system_stats names no card")
	}
	return stats, nil
}

// await reads prompt's history until it ends, and ComfyUI's memory as often, and returns the history and the most of
// the card's memory in use meanwhile, read by the free memory ComfyUI reports.
func (r recorder) await(ctx context.Context, prompt string, before systemStats) (history, uint64, error) {
	peak := before.Devices[0].Total - before.Devices[0].Free
	ticker := time.NewTicker(r.poll)
	defer ticker.Stop()
	for {
		var entries map[string]history
		if err := r.call(ctx, http.MethodGet, "/history/"+url.PathEscape(prompt), nil, &entries); err != nil {
			return history{}, 0, err
		}
		if run, held := entries[prompt]; held && (run.Status.Completed || run.Status.Status == "error") {
			if run.Status.Status == "error" {
				return history{}, 0, fmt.Errorf("ComfyUI's run failed: %s", run.Status.Messages)
			}
			return run, peak, nil
		}
		stats, err := r.stats(ctx)
		if err != nil {
			return history{}, 0, err
		}
		peak = max(peak, stats.Devices[0].Total-stats.Devices[0].Free)
		select {
		case <-ctx.Done():
			return history{}, 0, ctx.Err()
		case <-ticker.C:
		}
	}
}

// keep fetches one output file through ComfyUI's /view and writes it into folder, named by its node, its subfolder and
// its file name, so two files of one name a node wrote into two subfolders are kept apart (SQA-388: named by node and
// base name alone, the second overwrote the first).
func (r recorder) keep(ctx context.Context, folder, node, kind, name, subfolder, place string) (recordedFile, []byte, error) {
	query := url.Values{"filename": {name}, "subfolder": {subfolder}, "type": {place}}
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, r.server+"/view?"+query.Encode(), nil)
	if err != nil {
		return recordedFile{}, nil, err
	}
	data, err := fetch(request)
	if err != nil {
		return recordedFile{}, nil, err
	}
	flat := strings.NewReplacer(":", "-", "/", "-", `\`, "-")
	kept := recordedFile{Node: node, Kind: kind, Type: place, Name: flat.Replace(node) + "-" + filepath.Base(name), SHA256: hashOf(data), Bytes: len(data)}
	if subfolder != "" {
		kept.Name = flat.Replace(node) + "-" + flat.Replace(subfolder) + "-" + filepath.Base(name)
	}
	return kept, data, os.WriteFile(filepath.Join(folder, kept.Name), data, fixtureMode)
}

// call sends body, JSON where given, to ComfyUI at path and decodes its JSON answer into answer, nil where none is read.
func (r recorder) call(ctx context.Context, method, path string, body, answer any) error {
	var sent io.Reader
	if body != nil {
		encoded, err := json.Marshal(body)
		if err != nil {
			return err
		}
		sent = bytes.NewReader(encoded)
	}
	request, err := http.NewRequestWithContext(ctx, method, r.server+path, sent)
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", "application/json")
	data, err := fetch(request)
	if err != nil || answer == nil {
		return err
	}
	return json.Unmarshal(data, answer)
}

// fetch sends request and returns the answer's body, refused unless ComfyUI answered 200.
func fetch(request *http.Request) ([]byte, error) {
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	if err == nil && response.StatusCode != http.StatusOK {
		err = fmt.Errorf("comfy-reference: ComfyUI answered %s %s with %s: %s", request.Method, request.URL.Path, response.Status, strings.TrimSpace(string(data)))
	}
	return data, err
}

// commits are the commit of the install's ComfyUI and of each custom-node pack it holds as a git checkout, by folder.
func commits(ctx context.Context, install string) (map[string]string, error) {
	folders := []string{"."}
	packs, err := os.ReadDir(filepath.Join(install, "custom_nodes"))
	if err != nil {
		return nil, err
	}
	for _, pack := range packs {
		_, tracked, err := pathidentity.Present(filepath.Join(install, "custom_nodes", pack.Name(), ".git"))
		if err != nil {
			return nil, err
		}
		if tracked {
			folders = append(folders, "custom_nodes/"+pack.Name())
		}
	}
	found := map[string]string{}
	for _, folder := range folders {
		output, err := gitauthority.Query(ctx, filepath.Join(install, filepath.FromSlash(folder)), "rev-parse", "HEAD")
		if err != nil {
			return nil, fmt.Errorf("comfy-reference: the commit of %s: %w", folder, err)
		}
		found[folder] = strings.TrimSpace(string(output))
	}
	return found, nil
}

// hashOf is data's SHA-256 in hex.
func hashOf(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// outputTexts reads a node's output as the texts it holds: none for an output that is no list of strings, and why for
// one that is no JSON.
func outputTexts(raw json.RawMessage) ([]string, bool, error) {
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return nil, false, err
	}
	items, isList := value.([]any)
	if !isList {
		return nil, false, nil
	}
	texts := make([]string, 0, len(items))
	for _, item := range items {
		text, isText := item.(string)
		if !isText {
			return nil, false, nil
		}
		texts = append(texts, text)
	}
	return texts, true, nil
}

// outputFile is a file a node's output names.
type outputFile struct{ Filename, Subfolder, Type string }

// outputFiles reads a node's output as the files it names: none for an output that is no list of objects each naming a
// file, and why for one that is no JSON.
func outputFiles(raw json.RawMessage) ([]outputFile, bool, error) {
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return nil, false, err
	}
	items, isList := value.([]any)
	if !isList {
		return nil, false, nil
	}
	files := make([]outputFile, 0, len(items))
	for _, item := range items {
		fields, isObject := item.(map[string]any)
		name, named := fields["filename"].(string)
		if !isObject || !named || name == "" {
			return nil, false, nil
		}
		subfolder, _ := fields["subfolder"].(string)
		kind, _ := fields["type"].(string)
		files = append(files, outputFile{Filename: name, Subfolder: subfolder, Type: kind})
	}
	return files, true, nil
}
