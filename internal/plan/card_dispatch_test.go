package plan

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"overgo/internal/processlock"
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

// TestLiveWorkWithAHostCheckYieldsDuringMeasurement holds dispatch to the live card work a step is marked with
// (card_work) when its check only reads the receipts that work recorded on the host: wan-baseline/profile reserves the
// card to profile Wan while its verifier reads the profile, so dispatch read its host check alone, offered it while a
// measurement held the card and kept ready host work behind it. The mark is read from the plan's JSON as a plan file
// carries it. Its check stays off the card (OnTheCard), while its work needs it (NeedsTheCard). With the card free the
// marked step is dispatched in order and a step depending on it waits behind it; while a measurement holds the card a
// ready host prerequisite and ready host work behind it go first; with only card work left the marked step is given
// without waiting, as before.
func TestLiveWorkWithAHostCheckYieldsDuringMeasurement(t *testing.T) {
	t.Parallel()
	var items []Item
	testcheck.NoError(t, json.Unmarshal([]byte(`[
		{"id": "wan", "title": "wan", "steps": [
			{"id": "profile", "title": "profile", "verify": "go test ./internal/p -count=1 -run '^TestProfile$'", "card_work": true},
			{"id": "compare", "title": "compare", "verify": "go test ./internal/p -run '^TestCompare$'", "depends_on": ["wan/profile", "prep/do"]}]},
		{"id": "prep", "title": "prep", "steps": [{"id": "do", "title": "do", "verify": "go test ./internal/p -run '^TestPrep$'"}]},
		{"id": "after", "title": "after", "steps": [{"id": "do", "title": "do", "verify": "go test ./internal/p -run '^TestAfter$'", "depends_on": ["wan/profile"]}]},
		{"id": "render", "title": "render", "steps": [{"id": "do", "title": "do", "verify": "go test -tags modeltest ./internal/p -run '^TestA$'"}]},
		{"id": "host", "title": "host", "steps": [{"id": "do", "title": "do", "verify": "go test ./internal/p -run '^TestB$'"}]}
	]`), &items))
	wan, prep, after, render, host := items[0], items[1], items[2], items[3], items[4]
	profile := wan.Steps[0]
	if OnTheCard(profile.Verify) || !profile.NeedsTheCard() {
		t.Errorf("a marked step with a host check: OnTheCard=%t NeedsTheCard=%t; want false, true", OnTheCard(profile.Verify), profile.NeedsTheCard())
	}
	if unmarked := (Step{Verify: profile.Verify}); unmarked.NeedsTheCard() {
		t.Fatal("an unmarked host check needs the card; only the mark or the check may say so")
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
		{"with the card free", MeasurementRun{}, false, []Item{wan, prep, after, host}, "wan/profile"},
		{"while a measurement holds the card, its objective's host prerequisite", running, true, []Item{wan, prep, after, host}, "prep/do"},
		{"while a measurement holds the card, ready host work behind it", running, true, []Item{wan, after, host}, "host/do"},
		{"while a measurement holds the card, host work past it and a check on the card", running, true, []Item{wan, after, render, host}, "host/do"},
		{"while a measurement holds the card with only card work", running, true, []Item{wan, after, render}, "wan/profile"},
		{"once the measurement ends", ended, true, []Item{wan, prep, after, host}, "wan/profile"},
	} {
		document := Plan{Campaign: "fixture", Items: reading.items, cardHolder: cardHolder(reading.run, reading.recorded)}
		if given := testcheck.Must(selectDispatch(document, ""))(t); given.Item+"/"+given.Step != reading.want || given.Waiting != "" {
			t.Errorf("%s dispatch gave %s/%s (waiting %q); want %s", reading.name, given.Item, given.Step, given.Waiting, reading.want)
		}
	}
}

// TestAPinnedLanesRunHoldsTheCard holds dispatch to ready host work while a pinned re-test of the lanes runs (SQA-931):
// pinned, the sweep runs on through product commits with the card for hours, and a measurement waits on the lanes it
// holds, so on 2026-12-19 dispatch gave flash-serving/measure behind 78 model tests owed while five host rows stood
// ready. Read from the run record the runner keeps beside the plan, as the runner writes it, a pinned run whose
// process lives sends a full measurement and marked card work behind a gap read and host work, gives a step whose
// only card work is a tagged check in its place, since that takes the card's turn beside the re-test (on 2026-12-24
// two finished ones waited six hours behind every ready host row), and with only card work left gives the first of
// it without waiting; an unpinned run, which yields to the next commit (SQA-584), a pinned run
// that ended, one whose process is gone and no record at all each leave the plan's order; a record that cannot be read
// is an error, not a free card.
func TestAPinnedLanesRunHoldsTheCard(t *testing.T) {
	t.Parallel()
	measure := Item{ID: "rebaseline", Title: "rebaseline", Steps: []Step{{ID: "measure", Title: "measure", Verify: "go run ./cmd/validate -scorecard"}}}
	profile := Item{ID: "wan", Title: "wan", Steps: []Step{{ID: "profile", Title: "profile", Verify: "go test ./internal/p -run '^TestProfile$'", CardWork: true}}}
	host := Item{ID: "host", Title: "host", Steps: []Step{{ID: "do", Title: "do", Verify: "go test ./internal/p -run '^TestB$'"}}}
	tagged := Item{ID: "shot", Title: "shot", Steps: []Step{{ID: "draw", Title: "draw", Verify: "go test -tags=modeltest ./internal/p -run '^TestShot$'"}}}
	gone := exec.Command(testcheck.Must(os.Executable())(t), "-test.run=^$")
	testcheck.NoError(t, gone.Run())
	live, began := strconv.Itoa(os.Getpid()), `"commit": "d64f7b4615e7", "runner": "d64f7b4615e7", "began": "2026-12-19T05:47:19-05:00"`
	for _, reading := range []struct {
		name, record string
		items        []Item
		want         string
	}{
		{"with no run recorded", "", []Item{measure, profile, host}, "rebaseline/measure"},
		{"while a pinned run runs", `{` + began + `, "process": ` + live + `, "pinned": true}`, []Item{measure, profile, host}, "host/do"},
		{"while a pinned run runs beside a tagged check", `{` + began + `, "process": ` + live + `, "pinned": true}`, []Item{measure, profile, tagged, host}, "shot/draw"},
		{"while a pinned run runs with only card work", `{` + began + `, "process": ` + live + `, "pinned": true}`, []Item{measure, profile}, "rebaseline/measure"},
		{"while an unpinned run runs", `{` + began + `, "process": ` + live + `}`, []Item{measure, profile, host}, "rebaseline/measure"},
		{"once a pinned run ended", `{` + began + `, "process": ` + live + `, "pinned": true, "ended": "2026-12-19T08:20:00-05:00", "how": "passed"}`, []Item{measure, profile, host}, "rebaseline/measure"},
		{"once a pinned run's process is gone", `{` + began + `, "process": ` + strconv.Itoa(gone.Process.Pid) + `, "pinned": true}`, []Item{measure, profile, host}, "rebaseline/measure"},
		{"with a run record that cannot be read", `{"process": `, []Item{measure, profile, host}, ""},
	} {
		trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
		if reading.record != "" {
			testcheck.WriteTextFile(t, filepath.Dir(processlock.LanesRun.Path(trunk)), filepath.Base(processlock.LanesRun.Path(trunk)), reading.record)
		}
		document, err := besideThePlan(Plan{Campaign: "fixture", Items: reading.items}, trunk)
		if reading.want == "" {
			if err == nil {
				t.Errorf("%s the card read as held by %q without an error; want the record's reading refused", reading.name, document.cardHolder)
			}
			continue
		}
		testcheck.NoError(t, err)
		if given := testcheck.Must(selectDispatch(document, ""))(t); given.Item+"/"+given.Step != reading.want || given.Waiting != "" {
			t.Errorf("%s dispatch gave %s/%s (waiting %q, the card held by %q); want %s", reading.name, given.Item, given.Step, given.Waiting, document.cardHolder, reading.want)
		}
	}
}

// TestARecordedCardRunLetsHostWorkGoFirst holds dispatch to ready host work while the process a session named as a
// card step's run lives (SQA-982): on 2026-12-23 the spent ladder's runs held the card for hours, dispatch still named
// their step, and the ready host step behind it could be neither checked nor landed. Read from the record kept beside
// the plan, a living process sends marked card work behind host work, which a worker's landing is then admitted for
// and the card step's is not; with only card work left the first of it is given without waiting. No record, a process
// that is gone and a living one that started at another time than the record says each leave the plan's order, so the
// record needs no clearing; one that cannot be read is an error, not a free card.
func TestARecordedCardRunLetsHostWorkGoFirst(t *testing.T) {
	t.Parallel()
	ladder := Item{ID: "ladder", Title: "ladder", Steps: []Step{{ID: "run", Title: "run", Verify: "go test ./internal/p -run '^TestTable$'", CardWork: true}}}
	host := Item{ID: "host", Title: "host", Steps: []Step{{ID: "do", Title: "do", Verify: "go test ./internal/p -run '^TestB$'"}}}
	gone := exec.Command(testcheck.Must(os.Executable())(t), "-test.run=^$")
	testcheck.NoError(t, gone.Run())
	live := strconv.Itoa(os.Getpid())
	for _, reading := range []struct {
		name, record string
		items        []Item
		want         string
	}{
		{"with no run named", "", []Item{ladder, host}, "ladder/run"},
		{"while the named process lives", `{"process": ` + live + `}`, []Item{ladder, host}, "host/do"},
		{"while the named process lives with only card work", `{"process": ` + live + `}`, []Item{ladder}, "ladder/run"},
		{"once the named process is gone", `{"process": ` + strconv.Itoa(gone.Process.Pid) + `}`, []Item{ladder, host}, "ladder/run"},
		{"once its id is another process's", `{"process": ` + live + `, "process_start": 1}`, []Item{ladder, host}, "ladder/run"},
		{"with a record that cannot be read", `{"process": `, []Item{ladder, host}, ""},
	} {
		trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
		if reading.record != "" {
			// The record lies beside the sweep's, under the name the loop writes it by.
			testcheck.WriteTextFile(t, filepath.Dir(processlock.LanesRun.Path(trunk)), "card_run.json", reading.record)
		}
		document, err := besideThePlan(Plan{Campaign: "fixture", Items: reading.items}, trunk)
		if reading.want == "" {
			if err == nil {
				t.Errorf("%s the card read as held by %q without an error; want the record's reading refused", reading.name, document.cardHolder)
			}
			continue
		}
		testcheck.NoError(t, err)
		given := testcheck.Must(selectDispatch(document, ""))(t)
		if given.Item+"/"+given.Step != reading.want || given.Waiting != "" {
			t.Errorf("%s dispatch gave %s/%s (waiting %q, the card held by %q); want %s", reading.name, given.Item, given.Step, given.Waiting, document.cardHolder, reading.want)
		}
		// A worker lands the step dispatch gives and no other.
		for _, ref := range []Ref{{Item: "ladder", Step: "run"}, {Item: "host", Step: "do"}} {
			if err := admits(document, "", true, ref); (err == nil) != (ref.String() == reading.want) && len(reading.items) > 1 {
				t.Errorf("%s a worker's landing of %s was answered %v; want only %s admitted", reading.name, ref, err, reading.want)
			}
		}
	}
}
