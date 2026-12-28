//go:build modeltest

package main

import (
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modelswap"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// The same file, with every page resident before each measured load. A
// replacement child must also stop the previous server and bind a new one.
// A parked runner keeps its host state and has no HTTP or process startup.
func TestParkedRestoreAgainstPageCache(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	path := filepath.Join(roots.Checkpoints, "overgo-hfconvert", "Qwen2.5-0.5B-f16.gguf")
	private, store := activated.Root(t)
	activated.Inference(t, store, path, "", "")
	ctx := t.Context()
	binary := filepath.Join(t.TempDir(), artifact.ExecutableName("overgo-server"))
	receipt := testcheck.Must(processcontrol.Run(ctx, processcontrol.Command{
		Path: "go", Args: []string{"build", "-o", binary, "overgo/cmd/server"}, Stdout: os.Stderr, Stderr: os.Stderr,
	}))(t)
	if receipt.ExitCode != 0 {
		t.Fatalf("building server exited %d", receipt.ExitCode)
	}
	launcher := modelswap.ServerLauncher{Binary: binary, Store: private.Store, Dir: testcheck.RepoRoot(t)}
	t.Setenv("OVERGO_API_KEY", "test-restore")
	warm := func() {
		size, resident, err := processmeasure.ReadIntoPageCache(path)
		testcheck.NoError(t, err)
		if size == 0 {
			t.Fatal("page residency measurement unavailable for this checkpoint on this host")
		}
		if resident != size {
			t.Fatalf("cannot establish warm page cache: %d/%d bytes", resident, size)
		}
	}
	arms := []string{"swap", "open", "restore"}
	times := make(map[string][]time.Duration)
	var answer string
	for round := range 5 {
		for i := range arms {
			arm := arms[(i+round)%len(arms)]
			var got string
			var wall time.Duration
			if arm == "swap" {
				got, wall = restartWarmChild(t, launcher, path, warm)
			} else {
				got, wall = loadWarmRunner(t, private.Store, path, warm, arm == "restore")
			}
			if answer == "" {
				answer = got
			}
			if got == "" || got != answer {
				t.Fatalf("%s round %d first token %q, want %q", arm, round+1, got, answer)
			}
			t.Logf("round %d %s through first output %s", round+1, arm, wall)
			times[arm] = append(times[arm], wall)
		}
	}
	for _, arm := range arms {
		rows := times[arm]
		slices.Sort(rows)
		t.Logf("%s through first output min/median/max %s/%s/%s", arm, rows[0], rows[len(rows)/2], rows[len(rows)-1])
	}
	measureWarmUpload(t, path)
}

// One transfer of the same file from ordinary host memory, without parsing,
// tensor routing or allocation in the timed part. Read a byte back to fence
// the transfer. Run last so the extra host copy cannot affect the RSS peaks.
func measureWarmUpload(t *testing.T, path string) {
	t.Helper()
	ctx := t.Context()
	data := testcheck.Must(os.ReadFile(path))(t)
	worker := testcheck.Must(device.New(device.DefaultOrdinal()))(t)
	defer func() { testcheck.NoError(t, worker.Close()) }()
	set := device.NewAllocationSet(worker)
	defer func() { testcheck.NoError(t, set.Close()) }()
	ptr := testcheck.Must(set.Allocate(ctx, uint64(len(data))))(t)
	var times []time.Duration
	for range 5 {
		var first [1]byte
		start := time.Now()
		testcheck.NoError(t, worker.Do(ctx, func(s *device.State) error {
			if err := s.Driver.MemcpyHtoD(ptr, data); err != nil {
				return err
			}
			return s.Driver.MemcpyDtoH(first[:], ptr)
		}))
		times = append(times, time.Since(start))
		if first[0] != data[0] {
			t.Fatal("transfer readback mismatch")
		}
	}
	slices.Sort(times)
	t.Logf("bulk upload %d bytes min/median/max %s/%s/%s, median %.3f GB/s",
		len(data), times[0], times[len(times)/2], times[len(times)-1], float64(len(data))/float64(times[len(times)/2]))
}

const restorePrompt = "The quick brown fox jumps over the"

func restartWarmChild(t *testing.T, launcher modelswap.ServerLauncher, path string, warm func()) (string, time.Duration) {
	t.Helper()
	ctx := t.Context()
	supervisor := testcheck.Must(modelswap.New(launcher, 0))(t)
	defer func() { testcheck.NoError(t, supervisor.Close()) }()
	// Two display names force a real switch while holding the weights fixed.
	testcheck.Must(supervisor.Acquire(ctx, modelswap.Servable{Name: "before", Location: path}))(t).Release()
	// Capture the replacement's own load report. The supervisor's ready
	// time also includes startup and cannot stand in for a transfer.
	output := new(processcontrol.TailWriter)
	previous := log.Writer()
	log.SetOutput(io.MultiWriter(previous, output))
	defer log.SetOutput(previous)
	warm()
	start := time.Now()
	lease := testcheck.Must(supervisor.Acquire(ctx, modelswap.Servable{Name: "after", Location: path}))(t)
	defer lease.Release()
	ready := time.Now()
	if !lease.Swap.Launched || lease.Swap.Stop <= 0 {
		t.Fatal("no child replacement")
	}
	body := strings.NewReader(`{"prompt":"` + restorePrompt + `","n_predict":1,"temperature":0}`)
	req := testcheck.Must(http.NewRequestWithContext(ctx, http.MethodPost, lease.Target+"/completion", body))(t)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+os.Getenv("OVERGO_API_KEY"))
	response := testcheck.Must(http.DefaultClient.Do(req))(t)
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatal(response.Status)
	}
	var result struct{ Content string }
	testcheck.NoError(t, json.NewDecoder(response.Body).Decode(&result))
	end := time.Now()
	if report := output.Tail(); !strings.Contains(report, "including weights ") || !strings.Contains(report, "bytes uploaded, peak host ") {
		t.Fatalf("missing child weight and memory measurements in %q", report)
	}
	t.Logf("child %s ready to first response %s", lease.Swap, end.Sub(ready))
	return result.Content, end.Sub(start)
}

func loadWarmRunner(t *testing.T, store, path string, warm func(), parked bool) (string, time.Duration) {
	t.Helper()
	ctx := t.Context()
	var runner *inference.Runner
	var restore func(context.Context) error
	if parked {
		runner = testcheck.Must(modelcli.OpenRunner(ctx, store, path, inference.OpenOptions{}))(t)
		start := time.Now()
		restore = testcheck.Must(runner.ReleaseDevice(ctx))(t)
		t.Logf("release before restore %s", time.Since(start))
	}
	defer func() {
		if runner != nil {
			testcheck.NoError(t, runner.Close())
		}
	}()
	warm()
	loading, stages := processmeasure.WithStages(ctx)
	driver.ResetStagePeakBytes()
	before, _ := driver.ProcessTransferBytes()
	start := time.Now()
	if parked {
		testcheck.NoError(t, restore(loading))
	} else {
		runner = testcheck.Must(modelcli.OpenRunner(loading, store, path, inference.OpenOptions{}))(t)
	}
	ready := time.Now()
	after, _ := driver.ProcessTransferBytes()
	_, got, err := runner.Generate(ctx, restorePrompt, modelapi.GenerateOptions{
		MaxNewTokens: 1, Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t), DeviceGreedy: true,
	})
	end := time.Now()
	testcheck.NoError(t, err)
	var weights time.Duration
	for _, part := range testcheck.Must(stages.Parts())(t) {
		if part.Name == "weights" {
			weights += part.Wall
		}
	}
	if weights <= 0 || after <= before {
		t.Fatal("load did not record a device weight transfer")
	}
	t.Logf("parked %t load %s including weights %s, uploaded %d bytes, first output %s, host process peak %d device peak %d bytes",
		parked, ready.Sub(start), weights, after-before, end.Sub(ready), testcheck.Must(processmeasure.SelfPeakWorkingSet())(t), driver.StagePeakBytes())
	// Generate includes the prompt. The HTTP completion returns only the continuation.
	token, ok := strings.CutPrefix(got, restorePrompt)
	if !ok {
		t.Fatalf("generation lost its prompt: %q", got)
	}
	return token, end.Sub(start)
}
