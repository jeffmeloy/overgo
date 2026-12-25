package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestGateTempSurvivesAConcurrentSweep leaves an empty t.TempDir when a
// test exits abruptly. Only a sweep after the command releases it may remove it.
func TestGateTempSurvivesAConcurrentSweep(t *testing.T) {
	t.Setenv(dataroot.Env, t.TempDir())
	repo := t.TempDir()
	testcheck.WriteTextFile(t, repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, "lost_test.go", `package fixture
import ("os"; "testing")
func TestStopped(t *testing.T) {
	if err := os.WriteFile("path", []byte(t.TempDir()), 0o600); err != nil { t.Fatal(err) }
	os.Exit(1)
}
`)
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "add", "-A")
	gitFixture(t, repo, "commit", "-q", "-m", "test")
	for _, card := range []bool{false, true} {
		var dir string
		log := written(func(line []byte) (int, error) {
			if bytes.HasPrefix(line, []byte("run-tests: queued ")) {
				dir = string(testcheck.Must(os.ReadFile(filepath.Join(repo, "path")))(t))
				sweepGateTemp(io.Discard)
				testcheck.Must(os.Stat(dir))(t)
			}
			return len(line), nil
		})
		turn := landing.CardTurn{Take: func(string, io.Writer) (func() error, error) {
			return func() error { return nil }, nil
		}}
		run := landing.RunLikeOptions{Repo: repo, Card: card, Turn: turn, Log: log}
		if err := runTestsCommand(t.Context(), run, ".", io.Discard); err == nil || dir == "" {
			t.Fatalf("card=%t: expected an interrupted test and a sweep, got %v, %q", card, err, dir)
		}
		sweepGateTemp(io.Discard)
		if _, err := os.Stat(dir); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("card=%t: %s after recovery: %v", card, dir, err)
		}
		testcheck.NoError(t, os.Remove(filepath.Join(repo, "path")))
	}
}

// TestRunTestsWaitsBeforeTakingTheCard cancels a standalone command at machine
// admission. It must reach neither the card queue nor go test.
func TestRunTestsWaitsBeforeTakingTheCard(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "")
	t.Setenv(quietmachine.WorkflowRecord, "")
	ctx, cancel := context.WithCancelCause(t.Context())
	stop := errors.New("stopped before machine admission")
	cancel(stop)
	expired, release := context.WithDeadline(t.Context(), time.Now())
	defer release()
	turn := landing.CardTurn{
		Take: func(string, io.Writer) (func() error, error) {
			t.Error("entered the card queue before machine admission")
			return nil, errors.New("entered the card queue")
		},
		Holders: func() ([]string, error) { return nil, nil },
	}
	for _, request := range []context.Context{ctx, expired} {
		for _, card := range []bool{false, true} {
			var output bytes.Buffer
			err := runTestsCommand(request, landing.RunLikeOptions{Repo: t.TempDir(), Card: card, Turn: turn, Log: io.Discard}, "./pkg", &output)
			var report landing.RunLikeReport
			testcheck.NoError(t, json.Unmarshal(output.Bytes(), &report))
			if !errors.Is(err, context.Cause(request)) || !strings.Contains(err.Error(), "the quiet machine") ||
				report.TempDir != "" || report.Queued != 0 || report.Executed != 0 || report.Recorded != 0 || report.Commit != "" {
				t.Fatalf("card=%t: got %v, %+v, want %v before test setup", card, err, report, context.Cause(request))
			}
		}
	}
}

// TestRunTestsIsolatesWorkflowRecordings checks the machine at card admission and inside the test binary.
func TestRunTestsIsolatesWorkflowRecordings(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("workflow-child"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	repo := t.TempDir()
	testcheck.WriteTextFile(t, repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, "holds_test.go", `package fixture
import ("os"; "testing")
func TestHold(t *testing.T) {
	want := "shared"
	if os.Getenv("OVERGO_WORKFLOW_RECORD") != "" { want = "exclusive" }
	if got := os.Getenv("OVERGO_QUIET_MACHINE_HELD"); got != want { t.Fatalf("held %q, want %q", got, want) }
}
`)
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "add", "-A")
	gitFixture(t, repo, "commit", "-q", "-m", "fixture")
	for _, record := range []string{"", "measure.jsonl"} {
		t.Setenv("OVERGO_WORKFLOW_RECORD", record)
		want := "shared"
		if record != "" {
			want = "exclusive"
		}
		turn := landing.CardTurn{Take: func(string, io.Writer) (func() error, error) {
			if held := quietmachine.Status(quietmachine.Current()); !strings.HasPrefix(held, want) {
				t.Errorf("at card admission got %q, want %s", held, want)
			}
			return func() error { return nil }, nil
		}, Holders: func() ([]string, error) { return nil, nil }}
		testcheck.NoError(t, runTestsCommand(t.Context(), landing.RunLikeOptions{Repo: repo, Card: true, Turn: turn, Log: io.Discard}, ".", io.Discard))
	}
}

// TestARunLikeALandingRecordsWhatItRan verifies cmd/loop's -run-tests command
// runs packages in the landing's environment, emits a structured report, and
// records passing and failing results in test_passes.json; that -run selects
// the tests by go test's own selection, one that runs none refused; and that
// with -card it queues for the card's turn first (device-checks/turn): a run
// cancelled while queued starts and keeps nothing, and one let in reports how
// long it queued apart from how long it executed, while a run off the card
// never asks for the turn. A run under the caller's own build flags keeps
// nothing: an overlay whose TestBad asserts nothing leaves its failure standing.
func TestARunLikeALandingRecordsWhatItRan(t *testing.T) {
	// Serial: the runs read GOFLAGS from this process's environment, where the gate's own flag keeps a result.
	t.Setenv("GOFLAGS", "-trimpath")
	repo := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(repo, "go.mod"), []byte("module loopfixture\n\ngo 1.26\n"), 0o600))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(repo, "pkg"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(repo, "pkg", "pkg_test.go"), []byte(`package pkg

import "testing"

func TestGood(t *testing.T) {}
func TestBad(t *testing.T) { t.Fatal("boom") }
`), 0o600))

	// What runs is kept as the commit's only where the checkout holds nothing else (SQA-684).
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "add", "-A")
	gitFixture(t, repo, "commit", "-q", "-m", "the fixture")
	unasked := landing.CardTurn{Take: func(string, io.Writer) (func() error, error) {
		t.Error("a run off the card asked for the card's turn")
		return nil, errors.New("asked")
	}, Holders: func() ([]string, error) { return nil, nil }}
	asked, let := make(chan struct{}, 1), make(chan struct{})
	queued := landing.CardTurn{Take: func(string, io.Writer) (func() error, error) {
		asked <- struct{}{}
		<-let
		return func() error { return nil }, nil
	}, Holders: func() ([]string, error) { return []string{"the lane on the card"}, nil }}

	// Interrupted while queued: the command returns the cancellation, and no test runs or is kept.
	ctx, cancel := context.WithCancel(t.Context())
	var cancelledOut bytes.Buffer
	cancelled := make(chan error, 1)
	go func() {
		cancelled <- runTestsCommand(ctx, landing.RunLikeOptions{Repo: repo, Card: true, Turn: queued, Log: io.Discard}, "./pkg", &cancelledOut)
	}()
	select {
	case <-asked:
	case err := <-cancelled:
		t.Fatalf("-run-tests -card ended without queueing for the card's turn: %v", err)
	}
	cancel()
	if err := <-cancelled; !errors.Is(err, context.Canceled) || len(testcheck.Must(plan.ReadTestResults(trunkAt(t, repo)))(t)) != 0 {
		t.Fatalf("-run-tests -card interrupted while queued returned %v; want the cancellation and nothing kept", err)
	}
	close(let)

	// -run selects by go test's own selection; one that runs no test is refused.
	var selected bytes.Buffer
	if err := runTestsCommand(t.Context(), landing.RunLikeOptions{Repo: repo, Run: "^TestGood$", Turn: unasked, Log: io.Discard}, "./pkg", &selected); err != nil {
		t.Fatalf("-run-tests -run ^TestGood$: %v", err)
	}
	var good landing.RunLikeReport
	testcheck.NoError(t, json.Unmarshal(selected.Bytes(), &good))
	if !slices.Equal(good.Passed, []string{"loopfixture/pkg TestGood"}) || len(good.Failed) != 0 || good.Queued != 0 {
		t.Fatalf("-run ^TestGood$ reported %+v; want TestGood alone, unqueued", good)
	}
	if err := runTestsCommand(t.Context(), landing.RunLikeOptions{Repo: repo, Run: "^TestNoneSuch$", Turn: unasked, Log: io.Discard}, "./pkg", io.Discard); err == nil {
		t.Fatal("-run-tests with a selection that runs no test succeeded")
	}

	var stdout, stderr bytes.Buffer
	err := runTestsCommand(t.Context(), landing.RunLikeOptions{Repo: repo, Card: true, Turn: queued, Log: &stderr}, "./pkg", &stdout)
	if err == nil {
		t.Fatal("runTestsCommand succeeded despite failing test")
	}
	var report landing.RunLikeReport
	testcheck.NoError(t, json.Unmarshal(stdout.Bytes(), &report))
	if !slices.Equal(report.Passed, []string{"loopfixture/pkg TestGood"}) || !slices.Equal(report.Failed, []string{"loopfixture/pkg TestBad"}) {
		t.Fatalf("report = %+v; want TestGood passed and TestBad failed", report)
	}
	if report.Executed <= 0 || !strings.Contains(stderr.String(), "queued") {
		t.Fatalf("report = %+v, progress %s; want the execution timed and the queue said apart", report, stderr.String())
	}
	results := testcheck.Must(plan.ReadTestResults(trunkAt(t, repo)))(t)
	if res, ok := results["loopfixture/pkg TestGood"]; !ok || res.Failed {
		t.Fatalf("missing recorded pass in test_passes.json: %+v", results)
	}
	if res, ok := results["loopfixture/pkg TestBad"]; !ok || !res.Failed {
		t.Fatalf("missing recorded failure in test_passes.json: %+v", results)
	}

	overlaid := t.TempDir()
	testcheck.WriteTextFile(t, overlaid, "pkg_test.go", "package pkg\n\nimport \"testing\"\n\nfunc TestBad(t *testing.T) {}\n")
	overlay := testcheck.Must(json.Marshal(map[string]map[string]string{"Replace": {filepath.Join(repo, "pkg", "pkg_test.go"): filepath.Join(overlaid, "pkg_test.go")}}))(t)
	testcheck.WriteTextFile(t, overlaid, "overlay.json", string(overlay))
	t.Setenv("GOFLAGS", "-trimpath -overlay="+filepath.Join(overlaid, "overlay.json"))
	stdout.Reset()
	testcheck.NoError(t, runTestsCommand(t.Context(), landing.RunLikeOptions{Repo: repo, Run: "^TestBad$", Turn: unasked, Log: io.Discard}, "./pkg", &stdout))
	report = landing.RunLikeReport{}
	testcheck.NoError(t, json.Unmarshal(stdout.Bytes(), &report))
	results = testcheck.Must(plan.ReadTestResults(trunkAt(t, repo)))(t)
	if !slices.Equal(report.Passed, []string{"loopfixture/pkg TestBad"}) || !strings.Contains(report.Unkept, "GOFLAGS") || !results["loopfixture/pkg TestBad"].Failed {
		t.Fatalf("a run under an overlay reported %+v and left TestBad's result %+v; want its pass unkept", report, results["loopfixture/pkg TestBad"])
	}
}
