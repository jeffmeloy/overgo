package plan

import (
	"os"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestWhileTheCardIsHeldDispatchGivesAStepThatNeedsNone holds dispatch to host
// work while a live measurement run holds the card, while ignoring background
// lane card turns so campaign rows stay in plan order (SQA-584). With no
// measurement run active the first step, marked, is dispatched; while a live
// measurement run holds the card the first step whose mark and check need none
// is dispatched past one whose check runs on the card; with only card steps
// left the first of them is dispatched without waiting; once the measurement
// run ends the marked step is dispatched again.
func TestWhileTheCardIsHeldDispatchGivesAStepThatNeedsNone(t *testing.T) {
	t.Parallel()
	marked := Item{ID: "bridge", Title: "bridge", Steps: []Step{{ID: "capture", Title: "capture", Verify: "go test -tags integration ./internal/p -run '^TestCap$'"}}}
	checked := Item{ID: "render", Title: "render", Steps: []Step{{ID: "do", Title: "do", Verify: "go test -tags modeltest ./internal/p -run '^TestA$'"}}}
	host := Item{ID: "host", Title: "host", Steps: []Step{{ID: "do", Title: "do", Verify: "go test ./internal/p -run '^TestB$'"}}}
	if OnTheCard(CardCheckSetting + " go test ./internal/p -run '^TestB$'") {
		t.Fatal("OnTheCard returned true for hand-typed OVERGO_CUDA_TEST=1 without a cycle build tag")
	}
	if !OnTheCard("go test -tags modeltest ./internal/p -run '^TestA$'") || !OnTheCard("go test -tags=integration ./internal/p -run '^TestCap$'") {
		t.Fatal("OnTheCard returned false for a cycle-tag check")
	}
	dispatched := func(run MeasurementRun, recorded bool, items ...Item) Dispatch {
		t.Helper()
		document := Plan{Campaign: "fixture", Items: items, cardHolder: cardHolder(run, recorded)}
		return testcheck.Must(selectDispatch(document, ""))(t)
	}
	if free := dispatched(MeasurementRun{}, false, marked, checked, host); free.Item != "bridge" {
		t.Fatalf("with the card free dispatch gave %q; want bridge, the first step", free.Item)
	}

	running := MeasurementRun{Process: os.Getpid(), Started: time.Now()}
	if held := dispatched(running, true, marked, checked, host); held.Item != "host" {
		t.Errorf("while a measurement run holds the card dispatch gave %q; want host, the step that needs no card", held.Item)
	}
	if carded := dispatched(running, true, marked, checked); carded.Item != "bridge" || carded.Waiting != "" {
		t.Errorf("with only card steps left and the card held, dispatch gave %+v; want bridge, the first of them, and no wait", carded)
	}

	ended := running
	ended.Ended = time.Now()
	if given := dispatched(ended, true, marked, checked, host); given.Item != "bridge" {
		t.Errorf("once the measurement run ends dispatch gave %q; want bridge, the card step", given.Item)
	}
	if run, over := cardHolder(running, true), cardHolder(ended, true); run != "the measurement run" || over != "" {
		t.Errorf("a running measurement run reads as holder %q and an ended one %q; want the measurement run, then none", run, over)
	}
}
