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

// TestFullScorecardDispatchYieldsToReadyHostWork holds dispatch to ready host work while a measurement run holds the
// card and the first ready step is a full measurement, whose check reads the scorecard of every model (SQA-774): its
// work is the cycle that holds the card, so dispatch had kept giving it, and host rows waited hours behind it. Before the
// hold the measurement is dispatched; during it a gap read and host work go first, a host step that depends on the
// measurement stays behind it, and with only card work left the measurement is given without waiting; once the hold is
// released the measurement is dispatched again. Reading the published scorecard is no check on the card (OnTheCard), so
// landing it takes no card lease and sets no CardCheckSetting.
func TestFullScorecardDispatchYieldsToReadyHostWork(t *testing.T) {
	t.Parallel()
	measure := Item{ID: "rebaseline", Title: "rebaseline", Steps: []Step{{ID: "measure", Title: "measure", Verify: "go run ./cmd/validate -scorecard"}}}
	closing := Item{ID: "close", Title: "close", Steps: []Step{{ID: "run", Title: "run", Verify: "go run ./cmd/validate -scorecard | grep -c '| image-gen |' && go run ./cmd/validate -readme"}}}
	cycleTag := Item{ID: "render", Title: "render", Steps: []Step{{ID: "do", Title: "do", Verify: "go test -tags modeltest ./internal/p -run '^TestA$'"}}}
	gapRead := Item{ID: "gap", Title: "gap", Steps: []Step{{ID: "do", Title: "do", Verify: "go run ./cmd/validate -scorecard -gap gap -target 1"}}}
	after := Item{ID: "after", Title: "after", Steps: []Step{{ID: "do", Title: "do", Verify: "go test ./internal/p -run '^TestC$'", DependsOn: []string{"rebaseline/measure"}}}}
	host := Item{ID: "host", Title: "host", Steps: []Step{{ID: "do", Title: "do", Verify: "go test ./internal/p -run '^TestB$'"}}}

	for _, kind := range []struct {
		step       Step
		card, work bool
	}{{measure.Steps[0], false, true}, {closing.Steps[0], false, true}, {cycleTag.Steps[0], true, true}, {gapRead.Steps[0], false, false}, {host.Steps[0], false, false}} {
		if card, work := OnTheCard(kind.step.Verify), kind.step.NeedsTheCard(); card != kind.card || work != kind.work {
			t.Errorf("%q: OnTheCard=%t NeedsTheCard=%t; want %t, %t", kind.step.Verify, card, work, kind.card, kind.work)
		}
	}

	dispatched := func(run MeasurementRun, recorded bool, items ...Item) Dispatch {
		t.Helper()
		document := Plan{Campaign: "fixture", Items: items, cardHolder: cardHolder(run, recorded)}
		return testcheck.Must(selectDispatch(document, ""))(t)
	}
	running := MeasurementRun{Process: os.Getpid(), Started: time.Now()}
	ended := running
	ended.Ended = time.Now()
	for _, reading := range []struct {
		name     string
		run      MeasurementRun
		recorded bool
		items    []Item
		want     string
	}{
		{"before the hold", MeasurementRun{}, false, []Item{measure, after, gapRead, host}, "rebaseline/measure"},
		{"during the hold", running, true, []Item{measure, after, cycleTag, gapRead, host}, "gap/do"},
		{"during the hold past the gap read", running, true, []Item{measure, after, cycleTag, host}, "host/do"},
		{"during the hold behind a closing measurement", running, true, []Item{closing, host}, "host/do"},
		{"during the hold with only card work", running, true, []Item{measure, after, cycleTag}, "rebaseline/measure"},
		{"once the hold is released", ended, true, []Item{measure, after, cycleTag, gapRead, host}, "rebaseline/measure"},
	} {
		if given := dispatched(reading.run, reading.recorded, reading.items...); given.Item+"/"+given.Step != reading.want || given.Waiting != "" {
			t.Errorf("%s dispatch gave %s/%s (waiting %q); want %s", reading.name, given.Item, given.Step, given.Waiting, reading.want)
		}
	}
}
