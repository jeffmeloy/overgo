package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/servingattempt"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestOnlyTheCellsThatReadTimesTakeTheQuietMachine holds which cells a cycle runs with no
// landing beside them: the serving and capability measurements and the proofs that train,
// whose first output, throughput and load a build or a test beside them slows, and not the
// benchmarks, the guards or the lanes, whose results a busy machine does not change, so a
// landing that reaches no device lane is not delayed by a quality cell.
func TestOnlyTheCellsThatReadTimesTakeTheQuietMachine(t *testing.T) {
	t.Parallel()
	for validation, timed := range map[string]bool{
		servingValidation: true, trainingProof: true, projectionProof: true,
		"image-proof": true, "video-proof": true, "speech-proof": true, "vqa-proof": true, "specialized-proof": true,
		guardValidation: false, "mmlu-pro": false, "bbh": false, "ifeval": false, "mmlu": false,
	} {
		if got := timedValidation(validation); got != timed {
			t.Errorf("%s: timed = %t, want %t", validation, got, timed)
		}
		// A timed cell's command is told that its measurement holds the quiet machine for it, so it
		// does not wait for its own parent. Any other cell's command takes the shared side itself.
		environment := cellEnvironment(validation, []string{"KEPT=1"})
		if held := slices.Contains(environment, quietmachine.HeldEnvironment+"=exclusive"); held != timed || !slices.Contains(environment, "KEPT=1") {
			t.Errorf("%s: its command runs under %q, want what it was given, and the mark of a held machine only for a timed cell: %t", validation, environment, timed)
		}
	}
}

// TestAContendedCellIsMeasuredOnceMoreAfterTheOthers holds what a run does with a timed cell whose
// measurement saw other work on the machine. The measurement is given, and starts no command: it
// answers each call in turn with what the machine showed and how the cell ended.
//
// Four cells run in order. The first is measured beside other work, the second on a quiet machine,
// the third beside other work and fails, the fourth beside other work. The first and the fourth
// are measured once more, after every other cell and in their order. The second time the first is
// quiet, and the fourth is beside other work again, which the run says. A cell that failed is not
// measured again. The run ends with two cells acquired, the one failure named and the fourth reported as measured
// beside other work both times: the scorecard keeps its times, and it earns no credit in the cycle's credit file, so a
// resumed cycle measures it again (contended-credit, SQA-481). The two quiet cells are credited.
//
// A contended measurement sets aside every observation its producer handed off, an inference measurement's longer
// prompts and warm request beside its first (SQA-739), and none published around them; a producer's handoff names
// serving observations alone.
func TestAContendedCellIsMeasuredOnceMoreAfterTheOthers(t *testing.T) {
	t.Parallel()
	// The same fixture is the isolated producer for the result-file boundary.
	if result := os.Getenv("OVERGO_TEST_SERVING_RESULT"); result != "" {
		if result == "missing" {
			return
		}
		path := os.Getenv(servingattempt.OutputEnvironment)
		if result == "malformed" {
			testcheck.NoError(t, os.WriteFile(path, []byte("{} {}"), clioptions.PrivateFileMode))
			return
		}
		if result == "no-larger" {
			// As recipe measure says a model states no size of its own: beside the handoff, in place of an attempt.
			testcheck.NoError(t, os.WriteFile(path+".no-larger", []byte("the verification states no size of its own"), clioptions.PrivateFileMode))
			return
		}
		var handed []artifact.ID
		for named := range strings.SplitSeq(result, ",") {
			handed = append(handed, testcheck.Must(artifact.ParseID(named))(t))
		}
		testcheck.NoError(t, jsonfile.Write(path, handed, clioptions.PrivateFileMode))
		if os.Getenv("OVERGO_TEST_SERVING_FAILED") != "" {
			t.Fatal("producer failed after publication")
		}
		return
	}

	// The run names a credit file of its own, so no cell of this fixture is credited to a measurement run that started
	// the test, and the credit the run keeps is read below.
	ctx := withRecords(t.Context(), runRecords{credit: filepath.Join(t.TempDir(), "credit.json")})
	cell := func(name string) Selected {
		return Selected{ModelValidation: ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, name), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name), ModelName: name, Kind: recipe.TaskInference, Validation: servingValidation, Location: "C:/models/" + name + ".gguf"}}
	}
	plan := Plan{Run: []Selected{cell("busy-once"), cell("quiet"), cell("busy-and-failed"), cell("busy-twice")}}
	failure, busy := errors.New("the cell's own failure"), []string{"compile.exe"}
	answers := []struct {
		competing []string
		err       error
	}{{busy, nil}, {nil, nil}, {busy, failure}, {busy, nil}, {nil, nil}, {busy, nil}}
	calls := 0
	measure := func(context.Context, io.Writer, func() error) (landing.Reading, error) {
		if calls >= len(answers) {
			t.Fatalf("the run measured a cell a %dth time, want %d measurements", calls+1, len(answers))
		}
		answer := answers[calls]
		calls++
		return landing.Reading{Competing: answer.competing}, answer.err
	}
	var out bytes.Buffer
	root := recipeModule(t)
	err := executeMeasured(ctx, &out, root, "C:/stores/selected", nil, plan, scopeCells, measure)
	if errors.Is(err, processcontrol.ErrIncompleteRun) {
		t.Fatalf("contention hid a real failure: %v", err)
	}
	if err == nil || !strings.Contains(err.Error(), "re-acquired 2 cell(s); 1 failed") || !strings.Contains(err.Error(), "busy-and-failed") || !strings.Contains(err.Error(), failure.Error()) ||
		!strings.Contains(err.Error(), "1 measured beside other work both times") || !strings.Contains(err.Error(), ":\n  busy-twice") {
		t.Fatalf("the run ended %v, want two cells acquired, the failed one named with its failure and the twice-contended one reported\n%s", err, out.String())
	}
	credit := testcheck.Must(cycleCellCredit(ctx, root, "C:/stores/selected"))(t)
	for _, cell := range plan.Run {
		if want := cell.ModelName == "busy-once" || cell.ModelName == "quiet"; creditedTo(t, credit, cell.ModelValidation) != want {
			t.Errorf("%s is credited %t to a resumed cycle, want %t: only a cell measured on a quiet machine earns credit", cell.ModelName, !want, want)
		}
	}
	if calls != len(answers) {
		t.Fatalf("the run measured %d times, want %d: each cell once and the two contended successes once more\n%s", calls, len(answers), out.String())
	}
	said := out.String()
	// The lines the run prints, in the order it must print them.
	at := 0
	for _, line := range []string{
		"validate -run 1/4: " + servingValidation + " busy-once", "validate -run 2/4: " + servingValidation + " quiet",
		"validate -run 3/4: " + servingValidation + " busy-and-failed", "validate -run 4/4: " + servingValidation + " busy-twice",
		"validate -run again: busy-once " + servingValidation, "validate -run again: busy-twice " + servingValidation,
		"busy-twice " + servingValidation + " was measured beside other work both times",
	} {
		found := strings.Index(said[at:], line)
		if found < 0 {
			t.Fatalf("the run's output lacks %q after its first %d bytes:\n%s", line, at, said)
		}
		at += found + len(line)
	}
	for _, absent := range []string{"again: quiet", "again: busy-and-failed", "busy-once " + servingValidation + " was measured beside other work both times", "set aside"} {
		if strings.Contains(said, absent) {
			t.Errorf("the run's output holds %q, which it must not: only a contended success is measured again, and no store is selected here\n%s", absent, said)
		}
	}
	t.Run("only contention", func(t *testing.T) {
		var attempts int
		one := Plan{Run: []Selected{cell("busy-twice")}}
		err := executeMeasured(ctx, io.Discard, root, "C:/stores/selected", nil, one, scopeCells, func(context.Context, io.Writer, func() error) (landing.Reading, error) {
			attempts++
			return landing.Reading{Competing: busy}, nil
		})
		if attempts != 2 || !errors.Is(err, processcontrol.ErrIncompleteRun) || !strings.Contains(err.Error(), "busy-twice") {
			t.Fatalf("after %d contended attempts, want an incomplete run naming the cell, got %v", attempts, err)
		}
	})
	t.Run("publication survives cancellation", func(t *testing.T) {
		root := t.TempDir()
		store := overgodbtest.Create(t, root)
		model := testutil.ArtifactID(t, artifact.KindModel, "measured")
		environment := testutil.ArtifactID(t, artifact.KindEvidence, "environment")
		recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "recipe")
		if _, err := store.Commit(t.Context(), artifact.Batch{Key: "authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: recipeID}}}); err != nil {
			t.Fatal(err)
		}
		publish := func(start int64) artifact.ID {
			observation := testcheck.Must(runrecord.PublishServingObservation(t.Context(), store, runrecord.ServingObservation{Model: model, Recipe: recipeID, Environment: environment, Task: recipe.TaskInference, StartedUnixNS: start, MeasuredNS: 1, Outcome: runrecord.OutcomeSucceeded}))(t)
			return observation.ID
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		var before, after artifact.ID
		var actual []artifact.ID
		measured := func(_ context.Context, _ io.Writer, run func() error) (landing.Reading, error) {
			before = publish(1)
			err := run()
			after = publish(4)
			cancel()
			return landing.Reading{Competing: busy}, errors.Join(err, ctx.Err())
		}
		// The producer hands off each observation it published: its first, and a reading timed again on its model.
		contended, err := measureCell(ctx, io.Discard, root, store, measured, func() ([]artifact.ID, error) {
			actual = []artifact.ID{publish(2), publish(3)}
			return actual, nil
		})
		if !contended || !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled measurement = %t, %v", contended, err)
		}
		testcheck.NoError(t, store.Refresh(t.Context()))
		for _, id := range append([]artifact.ID{before, after}, actual...) {
			children, err := store.Children(t.Context(), id)
			if err != nil || (len(children) != 0) != slices.Contains(actual, id) {
				t.Errorf("attempt %s exclusion children=%v (%v), handed off %v", id, children, err, actual)
			}
		}
	})

	executable := testcheck.Must(os.Executable())(t)
	handed := []artifact.ID{testutil.ArtifactID(t, artifact.KindEvidence, "child observation"), testutil.ArtifactID(t, artifact.KindEvidence, "child warm observation")}
	// A producer that says its model states no size of its own hands back no attempt and is taken as measuring
	// nothing, not as a lost handoff (user-size-inapplicable).
	t.Run("handoff no-larger", func(t *testing.T) {
		got, err := acquireServing(t.Context(), io.Discard, ".", executable, []string{"-test.run=^TestAContendedCellIsMeasuredOnceMoreAfterTheOthers$"}, "OVERGO_TEST_SERVING_RESULT=no-larger")
		if len(got) != 0 || err == nil || !strings.Contains(err.Error(), "no larger request to measure: the verification states no size of its own") || strings.Contains(err.Error(), "handoff") {
			t.Fatalf("a producer with no larger request returned %s (%v), want no attempt and its reason", got, err)
		}
	})
	for _, mode := range []string{"missing", "malformed", "foreign", "success", "failed"} {
		t.Run("handoff "+mode, func(t *testing.T) {
			result, want := mode, []artifact.ID(nil)
			switch mode {
			case "foreign":
				result = handed[0].String() + "," + testutil.ArtifactID(t, artifact.KindModel, "not an observation").String()
			case "success", "failed":
				result = handed[0].String() + "," + handed[1].String()
				want = handed
			}
			environment := []string{"OVERGO_TEST_SERVING_RESULT=" + result}
			if mode == "failed" {
				environment = append(environment, "OVERGO_TEST_SERVING_FAILED=1")
			}
			got, err := acquireServing(t.Context(), io.Discard, ".", executable, []string{"-test.run=^TestAContendedCellIsMeasuredOnceMoreAfterTheOthers$"}, environment...)
			if (err == nil) != (mode == "success") || !slices.Equal(got, want) || mode == "foreign" && !strings.Contains(fmt.Sprint(err), "not serving observations alone") {
				t.Fatalf("%s producer returned %v (%v), want %v", mode, got, err, want)
			}
		})
	}

}

// TestTheRepairOfAContendedMeasurementSaysWhatItSetAside holds -set-aside-siblings to the store the command selects:
// given a measurement's first attempt set aside as measured beside other work, it sets aside the reading the
// measurement published after it, under the same work, and says so; what is no attempt is refused (SQA-739).
func TestTheRepairOfAContendedMeasurementSaysWhatItSetAside(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "measured")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "environment")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "recipe")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: recipeID}}}); err != nil {
		t.Fatal(err)
	}
	took := uint64(time.Millisecond)
	first := testcheck.Must(runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
		Model: model, Recipe: recipeID, Environment: environment, Task: recipe.TaskInference, StartedUnixNS: 1, MeasuredNS: took,
		Outcome: runrecord.OutcomeSucceeded, Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: took}},
	}))(t).ID
	reading := testcheck.Must(runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
		Model: model, Recipe: recipeID, Environment: environment, Task: recipe.TaskInference, StartedUnixNS: 1 + int64(took), MeasuredNS: took,
		Outcome: runrecord.OutcomeSucceeded, SessionReused: true,
	}))(t).ID
	testcheck.Must(scorecard.SetAsideContended(ctx, store, []artifact.ID{first}, []string{"compile"}))(t)
	testcheck.NoError(t, store.Close())
	var said bytes.Buffer
	want := first.String() + " was measured beside compile; set aside the 1 observation(s) its measurement published after it: [" + reading.String() + "]"
	if err := runArgsIn(ctx, roots, []string{"-set-aside-siblings", first.String()}, &said); err != nil || !strings.Contains(said.String(), want) {
		t.Fatalf("the repair answered %v and said %q, want it to say %q", err, said.String(), want)
	}
	reader := overgodbtest.OpenReadOnly(t, roots.Store)
	if children, err := reader.Children(ctx, reading); err != nil || len(children) == 0 {
		t.Fatalf("the reading the measurement published after its first has records %v (%v), want it set aside", children, err)
	}
	if err := runArgsIn(ctx, roots, []string{"-set-aside-siblings", "not-an-attempt"}, io.Discard); err == nil || !strings.Contains(err.Error(), "validate -set-aside-siblings") {
		t.Fatalf("a repair of what is no attempt answered %v, want it refused", err)
	}
}
