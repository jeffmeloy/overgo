package plan

import (
	"fmt"
	"slices"
	"strings"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/verifycmd"
)

// CardCheckSetting is the environment variable the gate sets automatically when
// running a check on the card (OnTheCard), without requiring it to be hand-typed
// in plan verify commands (SQA-620).
const CardCheckSetting = "OVERGO_CUDA_TEST=1"

// OnTheCard says a step's check runs on the graphics card: it builds with a
// card tag (verifycmd.CardTags: modeltest, integration or cudatest, SQA-620).
func OnTheCard(verify string) bool {
	parsed, err := verifycmd.ParseVerify(verify)
	return err == nil && parsed.BuildsCardTags()
}

// JudgedByEveryModel says a step's check reads the whole scorecard a cycle publishes: one of its commands runs
// cmd/validate -scorecard naming no one gap (-gap, a decline's check, judged by its model's cells). A campaign's closing
// measurement is such a step (moss-close/run), and the run that passes it was started outside the session by a launcher
// of validate's phases, with neither the cycle's credit nor its execution identity, so a restart would measure again
// every cell it had finished (SQA-502). Only a field that begins with a dash names a flag, so a gap named like a
// flag (-gap gap) is still a gap read. Its check only reads a publication, so it is not OnTheCard: landing it takes no
// card lease and sets no CardCheckSetting; its work, the cycle that publishes, is what needs the card (NeedsTheCard).
func JudgedByEveryModel(verify string) bool {
	runs, err := validateRuns(verify)
	return err == nil && slices.ContainsFunc(runs, func(run validateRun) bool { return run.flags["scorecard"] && !run.flags["gap"] })
}

// validateRun is one command of a verify that runs cmd/validate: the flags it names, by name, and every value its
// fields carry, a field's after its flag's = where it has one and each of a comma-separated list.
type validateRun struct {
	flags  map[string]bool
	values []string
}

// validateRuns are the commands of verify that run cmd/validate, and why verify cannot be parsed where it cannot. Only a
// field that begins with a dash names a flag, written -name, --name or -name=value.
func validateRuns(verify string) ([]validateRun, error) {
	parsed, err := verifycmd.ParseVerify(verify)
	var runs []validateRun
	for _, segment := range parsed.Segments {
		if len(segment.Fields) < 3 || !slices.Equal(segment.Fields[:3], []string{"go", "run", "./cmd/validate"}) {
			continue
		}
		run := validateRun{flags: map[string]bool{}}
		for _, field := range segment.Fields[3:] {
			if flag, named := strings.CutPrefix(field, "-"); named {
				name, value, valued := strings.Cut(strings.TrimPrefix(flag, "-"), "=")
				run.flags[name] = true
				if !valued {
					continue
				}
				field = value
			}
			run.values = append(run.values, strings.Split(field, ",")...)
		}
		runs = append(runs, run)
	}
	return runs, err
}

// NeedsTheCard says the step's work needs the graphics card: its run or check builds with a card tag (OnTheCard, SQA-620),
// it is a full measurement whose work is a cycle of every model (JudgedByEveryModel, SQA-774), or it is marked as live
// card work its host check cannot show (CardWork: a profile whose verifier reads the receipts it recorded). A gap read
// (-scorecard -gap) and an unmarked host check need none. This orders work only; what a landing holds for the check is
// OnTheCard's.
func (step Step) NeedsTheCard() bool {
	return step.CardWork || OnTheCard(step.Verify) || JudgedByEveryModel(step.Verify) || step.Run != "" && OnTheCard(step.Run)
}

// lanesSweep is what dispatch reads of the run record the re-test's runner keeps (processlock.LanesRun, written as
// landing.LanesRun, whose package imports this one): the runner's process, whether its sweep is pinned, and its end.
type lanesSweep struct {
	Process int       `json:"process"`
	Start   int64     `json:"process_start"`
	Pinned  bool      `json:"pinned"`
	Ended   time.Time `json:"ended"`
}

// pinnedRetest names a pinned sweep of the lanes as the card's holder (lanesSweep.holder).
const pinnedRetest = "the pinned re-test"

// holder names a pinned sweep that runs now as the card's holder, else no one: pinned, it runs on through product
// commits with the card until its tests are done, and a measurement waits on the lanes it holds (SQA-931: 78 model
// tests owed on 2026-12-19, hours of it). An unpinned run yields to the next commit and holds nothing.
func (sweep lanesSweep) holder() string {
	if sweep.Pinned && sweep.Ended.IsZero() && processcontrol.Running(sweep.Process, sweep.Start) {
		return pinnedRetest
	}
	return ""
}

// CardRun is the process a session named as a card step's run in flight (loop -card-run), as its record keeps it
// beside the plan (processlock.CardRun): the lead starts a step's long run on the card by hand, and nothing of a
// measurement run or a sweep of the lanes records it. On 2026-12-23 the spent ladder's runs held the card for hours
// while dispatch still named their step, and a ready host step could be neither checked nor landed (SQA-982). The
// card's own turns say too much to be read here: every background lane takes one (SQA-584).
type CardRun struct {
	Process int   `json:"process"`
	Start   int64 `json:"process_start"`
}

// holder names the recorded run as the card's holder while its process lives, else no one: a process that ended, or
// another that was given its id since, holds nothing, so the record needs no clearing.
func (run CardRun) holder() string {
	if run.Process > 0 && processcontrol.Running(run.Process, run.Start) {
		return fmt.Sprintf("the card run of process %d", run.Process)
	}
	return ""
}

// RecordCardRun keeps process as the card run in flight in trunk's checkout, where dispatch and a landing's admission
// read it (besideThePlan). A process that does not run is refused, since it holds no card.
func RecordCardRun(trunk processlock.Trunk, process int) error {
	start, read := processcontrol.ProcessStart(process)
	if process <= 0 || !read || !processcontrol.Running(process, start) {
		return fmt.Errorf("plan: process %d does not run, so it is no card run in flight", process)
	}
	path, err := processlock.CardRun.Place(trunk)
	if err != nil {
		return err
	}
	return jsonfile.Write(path, CardRun{Process: process, Start: start}, 0o600)
}

// cardHolder names who holds the graphics card at this reading: the measurement
// run while it measures (MeasurementRun.HoldsTheCard), else empty. Background
// cycle lanes yield between tests and do not reorder dispatch (SQA-584).
func cardHolder(run MeasurementRun, recorded bool) string {
	if recorded && run.HoldsTheCard() {
		return "the measurement run"
	}
	return ""
}

// cardWaits says the step waits for the card at this reading: it needs the card and another holds it. A pinned re-test
// holds it from a full measurement, which waits on the lanes, and from marked card work or a run, which keep the card
// for their length; a step whose only card work is a tagged check takes the card's turn beside the re-test, which
// pauses for a waiter. On 2026-12-24 a pinned re-test of 839 tests kept two finished rows of tagged checks behind every
// ready host row, a worker landing only the step dispatch names.
func (document Plan) cardWaits(step Step) bool {
	if document.cardHolder == pinnedRetest {
		return step.CardWork || JudgedByEveryModel(step.Verify) || step.Run != "" && OnTheCard(step.Run)
	}
	return document.cardHolder != "" && step.NeedsTheCard()
}
