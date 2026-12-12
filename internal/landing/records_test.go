package landing

import (
	"encoding/json"
	"fmt"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"testing"
	"time"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestRecordsKeepEveryConcurrentWrite holds the landing's two records to keeping every entry their writers add at
// once, a landing, a dry run and the loop beside one another (landing-records/one-writer): each writer had read the
// list, changed it and written it whole, and the last write won. A read writes nothing, and reads a run whose process
// ended without finishing as its refusal, where reading had swept it into both records beside the writers.
func TestRecordsKeepEveryConcurrentWrite(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const writers = 64
	var group sync.WaitGroup
	for writer := range writers {
		group.Go(func() {
			_, err := RecordRefusal(t.Context(), trunkAt(t, root), Refusal{Reference: fmt.Sprintf("row/%d", writer), Class: "test", RunStarted: time.Now()})
			testcheck.NoError(t, err)
		})
		group.Go(func() {
			l := &landing{home: trunkAt(t, root), Options: Options{Repo: root, Log: testWriter{t}}, spent: spent{Reference: fmt.Sprintf("row/%d", writer), Started: time.Now(), Process: writer + 1, Ended: time.Now()}}
			l.writeSpent(t.Context())
		})
	}
	group.Wait()
	refusals := testcheck.Must(ReadRefusals(trunkAt(t, root)))(t)
	_, runs, err := stateRecords[spent](trunkAt(t, root), processlock.LandingWaits)
	if err != nil || len(refusals) != writers || len(runs) != writers {
		t.Fatalf("%d writers each at once kept %d refusals and %d runs (%v); want every one", writers, len(refusals), len(runs), err)
	}

	// A run whose process has gone without an end reads as refused at its stage, and the read changes no record.
	killed := spent{Reference: "killed/do", Started: time.Now(), Outcome: "lanes", Kind: kindCommit, Process: 1 << 22}
	testcheck.NoError(t, keptRecords(t.Context(), trunkAt(t, root), processlock.LandingWaits, func(earlier []spent) []spent { return append(earlier, killed) }))
	before := recordBytes(t, root)
	refusals = testcheck.Must(ReadRefusals(trunkAt(t, root)))(t)
	if last := refusals[len(refusals)-1]; len(refusals) != writers+1 || last.Reference != "killed/do" || last.Class != "lanes" || !last.RunStarted.Equal(killed.Started) {
		t.Fatalf("a killed run reads as %+v among %d refusals; want its lanes refusal, read", last, len(refusals))
	}
	if after := recordBytes(t, root); after != before {
		t.Fatal("reading the refusals wrote the records")
	}
	// Recorded by the gate's own run, it is read once.
	testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Refusal{Reference: "killed/do", Class: "lanes", RunStarted: killed.Started}))(t)
	if refusals = testcheck.Must(ReadRefusals(trunkAt(t, root)))(t); len(refusals) != writers+1 {
		t.Fatalf("a killed run recorded by its own run reads %d refusals; want it once among %d", len(refusals), writers+1)
	}
}

// recordBytes is the two records' bytes as they stand.
func recordBytes(t *testing.T, root string) string {
	t.Helper()
	var said string
	for _, entry := range []processlock.TrunkEntry{processlock.LandingWaits, processlock.LandingRefusals} {
		data := testcheck.Must(os.ReadFile(entry.Path(trunkAt(t, root))))(t)
		said += string(data)
	}
	return said
}

// trunkAt is the trunk's checkout of the repository root is a checkout of, or root outside one (processlock.TrunkOf).
func trunkAt(t *testing.T, root string) processlock.Trunk {
	t.Helper()
	return testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
}

// testWriter says a writer's line in the test's log.
type testWriter struct{ t *testing.T }

func (w testWriter) Write(line []byte) (int, error) {
	w.t.Log(string(line))
	return len(line), nil
}

// TestAStoppedGateRecordsItsEnd holds a landing to living past a pipe it writes to that has closed
// (landing-records/true-end): a stop of the loop's service ends the loop that reads the gate's output beside the gate,
// and the gate's next line to the closed pipe killed it by SIGPIPE before it wrote its end, so the landing that hung
// 1h39m in its lanes was recorded as ending when its test stage did (2026-12-08). With SIGPIPE ignored a write to the
// pipe fails, and the stop the gate was sent ends its context, so it records its end.
func TestAStoppedGateRecordsItsEnd(t *testing.T) {
	t.Parallel()
	ctx, stop := stopOnSignals(t.Context())
	defer stop()
	if !signal.Ignored(syscall.SIGPIPE) {
		t.Fatal("a landing dies by SIGPIPE when the pipe its log goes to closes, before it records its end")
	}
	if ctx.Err() != nil {
		t.Fatalf("the landing's context ended before any signal: %v", ctx.Err())
	}
}

// TestARetriedRowCountsItsAttemptsWhateverItsBatch holds the attempts a landing took, and a refusal's recurrences, to
// its rows, whatever batch each run named them in (landing-records/row-keyed): register/sqa-696 and
// linux-baseline/machine-records were refused together, then landed with two rows more, which the day read as a first
// pass, and the refusal of a row alone counted no recurrence of its batch's (2026-12-08).
func TestARetriedRowCountsItsAttemptsWhateverItsBatch(t *testing.T) {
	t.Parallel()
	root := initStageWallsRepo(t)
	now := time.Now()
	recent := now.Add(-time.Hour)
	runs := []map[string]any{
		{"reference": "a/x,b/y", "started": recent, "ended": recent.Add(time.Minute), "outcome": "lanes", "kind": "commit"},
		{"reference": "a/x,b/y,c/z", "started": recent.Add(2 * time.Minute), "ended": recent.Add(3 * time.Minute), "outcome": "landed", "kind": "commit"},
		{"reference": "d/w", "started": recent.Add(4 * time.Minute), "ended": recent.Add(5 * time.Minute), "outcome": "landed", "kind": "commit"},
	}
	testcheck.WriteTextFile(t, root, ".overgo-runtime/landing_waits.json", string(testcheck.Must(json.Marshal(runs))(t)))
	day := testcheck.Must(DayDelivery(t.Context(), root, now, ""))(t)
	if day.Landings != 2 || day.FirstPass != 1 || day.Worst != 2 || day.WorstReference != "a/x,b/y,c/z" {
		t.Fatalf("a batch landed again with a row more reads %d landings, %d first passes, worst %d by %s; want 2, 1, 2 by a/x,b/y,c/z",
			day.Landings, day.FirstPass, day.Worst, day.WorstReference)
	}
	testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Refusal{Reference: "a/x,b/y", Class: "test", RunStarted: recent}))(t)
	again := testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Refusal{Reference: "b/y", Class: "test", RunStarted: recent.Add(time.Minute)}))(t)
	if again.Recurrences != 1 {
		t.Fatalf("a row's refusal after its batch's counts %d recurrences; want 1", again.Recurrences)
	}
}
