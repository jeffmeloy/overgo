//go:build modeltest

package server

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// The draw TestMatchedDraw makes: where it is kept, the kept draw it repeats, which side serves it, and the card it is
// held to.
var (
	matchedOut     = flag.String("matched-out", "", "keep the draw in this new directory under the data root's experiments/packed-http; empty draws into the test's temporary folder")
	matchedLike    = flag.String("matched-like", "klein-reference", "the kept draw whose pin and four requests the draw repeats")
	matchedEngine  = flag.String("matched-engine", "native", "native, or reference for the pin's sd-server container")
	matchedBudget  = flag.Int("matched-budget", 0, "GiB of card the native side is held to; above zero the reference takes its recipe's offload arguments")
	matchedDropped = flag.Bool("matched-dropped", false, "drop the served files from the page cache once the server is ready, so the first request reads them from the disk")
	matchedPause   = flag.Duration("matched-pause", 0, "the client's pause between two askings for a job, as a client that polls keeps one; zero asks again at once")
)

// TestMatchedDraw serves the four requests of a kept matched draw again, through this tree's handler or through the
// pinned sd-server container, and writes the directory cmd/evaluate's matched comparisons read (compareHTTP,
// readHTTPDraws): the pin, the commit, each request with its wall, PNG and job, the card's samples, the server's peak
// resident memory and, natively, each run's stages and stored observations. One client loop asks and times both sides,
// and it sends the kept request's own bytes, so two sides of a comparison cannot differ in what they were asked. A draw
// that is kept is refused from a tree whose code is not its commit's: the commit file is the draw's proof of what ran.
// The native side's resident memory is the test process's, which holds the client beside the server.
func TestMatchedDraw(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "packed-http")
	// The store the native side records its runs in stands on the data root's volume, as a served store does and as the
	// kept draws' stood: on a volume in memory a sync costs nothing, and a draw's wall is low by its record syncs.
	t.Setenv("TMPDIR", base)
	like, out := filepath.Join(base, *matchedLike), t.TempDir()
	run := func(path string, args ...string) string {
		t.Helper()
		output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: path, Args: args, Env: os.Environ()})
		if err != nil {
			t.Fatalf("%s %v: %v\n%s", path, args, err, output)
		}
		return strings.TrimSpace(string(output))
	}
	write := func(name string, data []byte) {
		t.Helper()
		testcheck.NoError(t, os.WriteFile(filepath.Join(out, name), data, 0o644))
	}
	if *matchedOut != "" {
		if changed := run("git", "status", "--porcelain", "--", ".", ":(exclude,top)docs"); changed != "" {
			t.Fatalf("a kept draw is of its commit, and this tree differs from it:\n%s", changed)
		}
		out = filepath.Join(base, *matchedOut)
		testcheck.NoError(t, os.Mkdir(out, 0o755))
	}
	pinned := testcheck.Must(artifact.ReadContentFile(filepath.Join(like, "pin.json")))(t)
	var pin struct {
		Image   string
		Recipes map[string]struct {
			Fileset string
			Argv    []string
			Offload []string `json:"offload_args"`
		}
	}
	testcheck.NoError(t, json.Unmarshal(pinned, &pin))
	if len(pin.Recipes) != 1 {
		t.Fatalf("%s pins %d recipes", like, len(pin.Recipes))
	}
	write("pin.json", pinned)
	write("commit", []byte(run("git", "rev-parse", "HEAD")+"\n"))
	write("device", []byte(run("nvidia-smi")+"\n"))
	write("mode", fmt.Appendf(nil, "engine=%s budget=%d\n", *matchedEngine, *matchedBudget))
	samples := testcheck.Must(os.Create(filepath.Join(out, "vram")))(t)
	defer samples.Close()
	sampler := testcheck.Must(processcontrol.Start(t.Context(), processcontrol.Command{
		Path:   "nvidia-smi",
		Args:   []string{"--query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"},
		Stdout: samples,
	}))(t)
	defer sampler.Terminate()
	secret := make([]byte, 32)
	testcheck.Must(rand.Read(secret))(t)
	key := hex.EncodeToString(secret)
	for name, served := range pin.Recipes {
		model, _, _ := strings.Cut(name, "-sdcpp-")
		files := roots.References(model, served.Fileset)
		if *matchedEngine == "native" {
			if *matchedBudget > 0 {
				t.Setenv("OVERGO_DEVICE_BUDGET_GIB", strconv.Itoa(*matchedBudget))
			}
			drawNatively(t, roots, model, files, key, like, out)
			peak := residentPeak(t, os.Getpid())
			write("ram", peak)
			t.Logf("%s", peak)
			continue
		}
		args := []string{"run", "-d", "--rm", "--pull=never", "--device", "nvidia.com/gpu=all", "--read-only", "--tmpfs", "/tmp",
			"--security-opt=no-new-privileges", "-e", "SD_API_KEY=" + key, "-p", "127.0.0.1::1234", "-v", files + ":/models:ro", pin.Image}
		args = append(args, served.Argv...)
		if *matchedBudget > 0 {
			args = append(args, served.Offload...)
		}
		started := time.Now()
		container := run("podman", args...)
		defer func() {
			write("server.log", []byte(strings.ReplaceAll(run("podman", "logs", container), key, "[redacted]")+"\n"))
			run("podman", "stop", container)
		}()
		matchedRequests(t, "http://"+run("podman", "port", container, "1234/tcp"), key, like, out, files, started)
		write("ram", residentPeak(t, testcheck.Must(strconv.Atoi(run("podman", "inspect", "--format", "{{.State.Pid}}", container)))(t)))
	}
	for i := range 4 {
		seed := strconv.Itoa(42 + i)
		var kept, drawn struct{ Request json.RawMessage }
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(artifact.ReadContentFile(filepath.Join(like, seed+".json")))(t), &kept))
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(artifact.ReadContentFile(filepath.Join(out, seed+".json")))(t), &drawn))
		picture := testcheck.Must(os.Stat(filepath.Join(out, seed+".png")))(t)
		if !bytes.Equal(kept.Request, drawn.Request) || picture.Size() == 0 {
			t.Fatalf("seed %s was not drawn from the kept request: %s, %d bytes of PNG", seed, drawn.Request, picture.Size())
		}
	}
}

// drawNatively serves model's staged files through this tree's handler, as the Sage image capability, and has the four
// requests asked of it. It writes each run's stages, the measured parts of each as the server's log, and the store's
// serving observations.
func drawNatively(t *testing.T, roots dataroot.Roots, model, files, key, like, out string) {
	t.Helper()
	ctx := t.Context()
	scratch, db := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	staged := overgodbtest.StageDir(t, filepath.Join(scratch.Models, model), files)
	source := testcheck.Must(discovery.Identified(ctx, db, staged, mediacapability.ResolveSageImage))(t)
	catalog := mediacapability.Catalog()
	capability := catalog[recipe.TaskImageGen]
	serve := capability.Execute
	stages := testcheck.Must(os.Create(filepath.Join(out, "stages.jsonl")))(t)
	defer stages.Close()
	parts := testcheck.Must(os.Create(filepath.Join(out, "server.log")))(t)
	defer parts.Close()
	capability.Execute = func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		ctx, measure := processmeasure.WithStages(ctx)
		result, err := serve(ctx, store, path, selection, raw)
		if measured, ok := result.(capabilityruntime.Measured); ok {
			fmt.Fprintln(parts, testcheck.Must(measure.Parts())(t))
			measured.Output = nil
			testcheck.NoError(t, json.NewEncoder(stages).Encode(measured))
		}
		return result, err
	}
	catalog[recipe.TaskImageGen] = capability
	_, definition, err := mediacapability.PrepareSource(ctx, db, recipe.TaskImageGen, source)
	testcheck.NoError(t, err)
	testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, db, "packed-local", definition))
	started := time.Now()
	workspace := NewStoreGenerationWorkspace(db, BindGenerationCatalog(catalog, mediacapability.Controls, mediacapability.OutputContent), 16)
	handler := testcheck.Must(New(Config{Repository: db, Workflows: workspace, APIKey: key}, &fakeGenerator{}))(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	if served := testcheck.Must(workspace.WorkflowCapabilities(ctx, workflowGeneration))(t); len(served) != 1 || served[0].Refusal != "" {
		t.Fatalf("the workspace serves %+v", served)
	}
	matchedRequests(t, server.URL, key, like, out, staged, started)
	observations := storedServingObservations(t, db)
	if len(observations) == 0 {
		t.Fatal("the store holds no serving observation of the draw")
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(out, "observations.json"), testcheck.Must(json.MarshalIndent(observations, "", "  "))(t), 0o644))
}

// matchedRequests waits for the server at base to say it is ready, then asks it the four requests kept in like, each
// after the one before it completed, and writes each one's picture, job and record into out. A wall runs from the
// request's send to the read of its completed job, asked for again after the caller's pause (-matched-pause), alike on
// both sides. With none the client asks thousands of times a second: no wall is rounded up to a pause, but a server
// that holds a large heap keeps that much garbage of the askings between collections, so a kept draw names a pause.
// Setup runs from started to ready. With -matched-dropped the files the server reads, under files, are dropped from
// the page cache once it is ready, so the first request's wall is a first picture from the disk on both sides: neither
// server reads its weights before its first request. dropped.json says what was dropped and that none stayed resident.
func matchedRequests(t *testing.T, base, key, like, out, files string, started time.Time) {
	t.Helper()
	client := http.Client{}
	fetch := func(method, path string, body []byte) ([]byte, error) {
		request, err := http.NewRequestWithContext(t.Context(), method, base+path, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		request.Header.Set("Authorization", "Bearer "+key)
		request.Header.Set("Content-Type", "application/json")
		response, err := client.Do(request)
		if err != nil {
			return nil, err
		}
		defer response.Body.Close()
		data, err := io.ReadAll(response.Body)
		if err == nil && response.StatusCode >= http.StatusMultipleChoices {
			err = fmt.Errorf("%s %s: %s: %s", method, path, response.Status, data)
		}
		return data, err
	}
	pause := runtime.Gosched
	if *matchedPause > 0 {
		pause = func() { time.Sleep(*matchedPause) }
	}
	for {
		var status struct{ State string }
		data, err := fetch(http.MethodGet, "/sdcpp/v1/models/status", nil)
		if err == nil && json.Unmarshal(data, &status) == nil && status.State == "ready" {
			testcheck.NoError(t, os.WriteFile(filepath.Join(out, "ready.json"), data, 0o644))
			break
		}
		testcheck.NoError(t, t.Context().Err())
		pause()
	}
	setup := time.Since(started)
	if *matchedDropped {
		var cache runrecord.LoadCache
		testcheck.NoError(t, filepath.WalkDir(files, func(path string, entry fs.DirEntry, err error) error {
			if err != nil || !entry.Type().IsRegular() {
				return err
			}
			size, resident, err := processmeasure.DropFromPageCache(path)
			encoded, stored := processmeasure.StoredEncoded(path)
			cache.FileBytes, cache.ResidentBytes, cache.EncodedBytes = cache.FileBytes+size, cache.ResidentBytes+resident, cache.EncodedBytes+encoded
			return errors.Join(err, stored)
		}))
		if cache.Start() != runrecord.LoadStartDropped {
			t.Fatalf("the files under %s were not dropped: %+v", files, cache)
		}
		testcheck.NoError(t, os.WriteFile(filepath.Join(out, "dropped.json"), testcheck.Must(json.MarshalIndent(cache, "", "  "))(t), 0o644))
	}
	for i := range 4 {
		seed := strconv.Itoa(42 + i)
		var kept struct{ Request json.RawMessage }
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(artifact.ReadContentFile(filepath.Join(like, seed+".json")))(t), &kept))
		var asked bytes.Buffer
		testcheck.NoError(t, json.Compact(&asked, kept.Request))
		start := time.Now()
		var submitted struct {
			Poll string `json:"poll_url"`
		}
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(fetch(http.MethodPost, "/sdcpp/v1/img_gen", asked.Bytes()))(t), &submitted))
		for {
			raw := testcheck.Must(fetch(http.MethodGet, submitted.Poll, nil))(t)
			var job struct {
				Status string
				Result struct {
					Images []struct {
						Data string `json:"b64_json"`
					}
				}
			}
			testcheck.NoError(t, json.Unmarshal(raw, &job))
			if job.Status == "completed" {
				picture := testcheck.Must(base64.StdEncoding.DecodeString(job.Result.Images[0].Data))(t)
				wall := time.Since(start)
				record := map[string]any{"request": kept.Request, "setup_ns": setup, "render_ns": wall, "started": start, "warm": i > 0}
				for name, data := range map[string][]byte{".png": picture, ".job.json": raw, ".json": testcheck.Must(json.MarshalIndent(record, "", "  "))(t)} {
					testcheck.NoError(t, os.WriteFile(filepath.Join(out, seed+name), data, 0o644))
				}
				t.Logf("seed %s render %v", seed, wall)
				break
			}
			if job.Status == "failed" || job.Status == "cancelled" {
				t.Fatalf("seed %s: %s", seed, raw)
			}
			pause()
		}
	}
}

// residentPeak is the VmHWM line of a process's status: the most memory it has held resident.
func residentPeak(t *testing.T, process int) []byte {
	t.Helper()
	status := testcheck.Must(os.ReadFile(filepath.Join("/proc", strconv.Itoa(process), "status")))(t)
	for line := range strings.Lines(string(status)) {
		if strings.HasPrefix(line, "VmHWM:") {
			return []byte(line)
		}
	}
	t.Fatalf("process %d states no peak resident memory", process)
	return nil
}
