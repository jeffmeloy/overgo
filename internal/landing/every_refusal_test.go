package landing

import (
	"bufio"
	"bytes"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestEveryStageRefusalIsRecorded holds that any landing refused at a stage
// (including direct Run invocations and interrupted runs) appends its stage
// and cause to landing_refusals.json.
func TestEveryStageRefusalIsRecorded(t *testing.T) {
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Verify = "go test ./internal/p -run '^TestA$' -count=1"
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "row check")
	// Write a failing test so Run refuses in the verify stage.
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"broken\" }\n")
	fixture.write("internal/p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n")

	var log bytes.Buffer
	if _, err := Run(t.Context(), Options{
		Repo: fixture.repo, Ref: "row/do", Log: &log,
		Message: []byte("Break the fixture\n\nCause: test refusal.\nPredicted effect: first-output holds.\n"),
	}); err == nil {
		t.Fatal("expected verify refusal, got nil")
	}

	var refusals []Refusal
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingRefusals.Name()), &refusals))
	if len(refusals) != 1 || refusals[0].Reference != "row/do" || refusals[0].Class != "verify" || refusals[0].Cause == "" {
		t.Fatalf("after stage refusal, landing_refusals.json = %+v; want 1 verify refusal with cause", refusals)
	}

	// An interrupted run (canceled context) also appends a refusal with cause.
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Run(canceled, Options{
		Repo: fixture.repo, Ref: "row/do", Log: &log,
		Message: []byte("Interrupted run\n\nCause: test interrupt.\nPredicted effect: first-output holds.\n"),
	}); err == nil {
		t.Fatal("expected canceled landing to refuse, got nil")
	}
	refusals = nil
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingRefusals.Name()), &refusals))
	if len(refusals) != 2 || refusals[1].Cause == "" {
		t.Fatalf("after interrupted run, landing_refusals.json = %+v; want 2 refusals with causes", refusals)
	}
}

// TestAKilledLandingIsRecordedWithItsStage kills a landing subprocess mid-stage
// (while waiting on the card turn at verify) and verifies that its stage and
// cause are promoted into landing_refusals.json once without duplication.
func TestAKilledLandingIsRecordedWithItsStage(t *testing.T) {
	// Serial: sets package-level laneTurn.
	const turnName = "overgo-test-killed-refusal"
	turn := laneTurn
	laneTurn = func() (string, error) { return turnName, nil }
	t.Cleanup(func() { laneTurn = turn })

	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Verify = "go test -tags modeltest ./internal/p -run '^TestA$' -count=1"
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "row check")
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	fixture.write("internal/p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n")

	held, let := make(chan struct{}), make(chan struct{})
	var group sync.WaitGroup
	group.Go(heldTurn(t, held, let))
	<-held
	t.Cleanup(func() {
		close(let)
		group.Wait()
	})

	proc := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestFixtureLanding$")
	proc.Env = append(os.Environ(), fixtureLandingRepository+"="+fixture.repo, fixtureLandingTurn+"="+turnName)
	proc.Stderr = os.Stderr
	output := testcheck.Must(proc.StdoutPipe())(t)
	testcheck.NoError(t, proc.Start())
	lines, waiting := bufio.NewScanner(output), false
	for !waiting && lines.Scan() {
		waiting = strings.Contains(lines.Text(), "the checkout is free")
	}
	if !waiting {
		t.Fatalf("landing subprocess ended without waiting: %v", proc.Wait())
	}

	testcheck.NoError(t, proc.Process.Kill())
	_ = proc.Wait()

	// Worklist sweeps the killed run into landing_refusals.json with its stage and cause.
	items := testcheck.Must(Worklist(fixture.repo))(t)
	if len(items) == 0 {
		t.Fatal("Worklist returned no items after killed landing")
	}
	var refusals []Refusal
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingRefusals.Name()), &refusals))
	if len(refusals) != 1 || refusals[0].Reference != "row/do" || refusals[0].Class != "verify" || !strings.Contains(refusals[0].Cause, "verify") {
		t.Fatalf("after killed landing, landing_refusals.json = %+v; want 1 verify refusal with cause", refusals)
	}
	// A second Worklist call must not duplicate the swept refusal.
	testcheck.Must(Worklist(fixture.repo))(t)
	refusals = nil
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingRefusals.Name()), &refusals))
	if len(refusals) != 1 {
		t.Fatalf("second Worklist duplicated killed refusal: %d entries", len(refusals))
	}
}
