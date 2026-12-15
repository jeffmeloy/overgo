package plan

import (
	"fmt"
	"slices"
	"strings"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// MeasurementRun is a run's record of itself: the commit it measures, its
// process, when it began, each phase as it runs, and when it ended with the
// rows it filed. A measurement run (cmd/loop -improve, or the cycle the loop
// runs when the plan empties) keeps it in the process state of the checkout it
// runs from (processlock.MeasurementRun). The session hooks print it, so a
// run's end and its times are read from it, never remembered or reckoned: a
// stop once said a run launched at 02:21 started at 05:35, and on 2026-10-29 a
// detached run ended unnoticed for five hours.
type MeasurementRun struct {
	Commit  string `json:"commit"`
	Process int    `json:"process"`
	// ProcessStart is the process's start (processcontrol.ProcessStart), which with Process names it alone.
	ProcessStart int64              `json:"process_start,omitzero"`
	Started      time.Time          `json:"started"`
	Phases       []MeasurementPhase `json:"phases"`
	Ended        time.Time          `json:"ended,omitzero"`
	Filed        int                `json:"filed,omitzero"`
	// Fall is the greatest fall of free space the run saw (landing.WatchFall), which a landing's space floor reads.
	Fall uint64 `json:"space_fall,omitzero"`
	// Chosen is each model and task the run's cells were chosen for, as its cells phase records them (RecordChosen),
	// from which its publication reads which carried readings the run owes: nil where no cells phase recorded a choice,
	// empty where it chose none (carried-reached, SQA-527).
	Chosen []string `json:"chosen"`
}

// RecordChosen keeps in the run recorded at path the models and tasks its cells were chosen for, in place of any an
// earlier phase kept.
func RecordChosen(path string, chosen []string) error {
	var run MeasurementRun
	if err := jsonfile.Decode(path, &run); err != nil {
		return err
	}
	run.Chosen = append([]string{}, chosen...)
	return jsonfile.Write(path, run, runRecordMode)
}

// The phases of a measurement run, each by the name the loop records it under (cmd/loop measureCyclePhases), in the order
// it runs them: the checks the cells depend on, the cells, the publication of what they measured, and, once the cycle has
// decided, the background fill. A publication rests on the first four (cmd/validate -check-cycle).
const (
	// PhasePreflight runs each cell the scorecard waits on to where its measurement begins, measuring nothing.
	PhasePreflight = "preflight"
	// PhaseLanes runs the cycle lanes' tests the changes since each one's pass reach.
	PhaseLanes = "lanes"
	// PhaseCells measures, or credits, each cell the run chose.
	PhaseCells = "cells"
	// PhasePublication publishes the scorecard of what the cells measured.
	PhasePublication = "publication"
	// PhaseFill runs the background validations the scorecard does not compare.
	PhaseFill = "fill"
)

// MeasurementPhase is one phase of a run: when it began, when it is expected to
// end by the wall the same phase took in the run before (zero where none took
// it), when it ended and whether it passed, or that an interrupted run's credit
// stood for it. Failed names each test that failed in it, as its process
// records it the moment the test fails (RecordFailure): a failed lane decides
// the run, and on 2026-10-31 one failed in its first minute and said so only
// when the lane ended hours later.
type MeasurementPhase struct {
	Name    string    `json:"name"`
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended,omitzero"`
	Passed  bool      `json:"passed,omitzero"`
	// Cause is why a phase that did not pass ended, as its command said: the preflight's refused cells among them.
	// The Linux baseline's preflight of 2026-12-08 kept no cause, and the plan said only that preflight did not pass
	// (SQA-704).
	Cause    string `json:"cause,omitempty"`
	Credited bool   `json:"credited,omitzero"`
	PhaseRecords
}

// PhaseRecords is what a phase's own process records in the run while the phase runs, which the run's recorder keeps
// whole when it writes the phase's end over it: one struct, so a record added here outlives the phase's end with the
// rest, where a field the recorder had to copy by name would be dropped the moment the phase ended.
type PhaseRecords struct {
	// Publication is the scorecard record the phase published, its file's name and the hex SHA-256 of its bytes, as its
	// process writes it the moment the record is published (RecordPublication): the one record the run answers for, which
	// a record published beside the run, by hand or by loop -publish-scorecard, is not (cmd/validate -check-cycle).
	Publication string   `json:"publication,omitempty"`
	Failed      []string `json:"failed,omitempty"`
	// Packages is each test package a lane of the phase ran, as its process records it the moment the package ends
	// (RecordPackage): on 2026-10-31 the lanes took 5h30m of the run's 9h05m, and the walls of a minute or more were
	// kept only in the lane's own process state.
	Packages []PackageRun `json:"packages,omitempty"`
	// Cells is the progress of the phase's cells, as its process records it at each cell's start and end and each
	// measuring again (RecordCells): on 2026-12-11 a cells phase ran 5h41m and its record said only when it began,
	// though 110 cells had ended and one was running (SQA-776).
	Cells *CellProgress `json:"cells,omitempty"`
}

// CellProgress is how far a phase's cells have come: how many it runs, how many have ended and how many of those
// failed, and the cell measuring now and since when, and, once the cells are measured again for attempts the run lacks,
// the pass the repeats are on and the attempts the cell measuring holds of those it needs. Once repeats begin no cell
// ends anew: a cell measured again is the cell it was, never one more ended (Again, End).
type CellProgress struct {
	// Inputs is what the cells the phase measured or credited were measured under, as its process keeps it once every
	// one has passed: the store, the machine, the record their choice compared with and each cell's bound inputs and the
	// checkout's files its command reads. Reads is what their runs read of the data root, each entry by what it was
	// then. A publication covers what a cycle measures while both still hold (cmd/validate -check-cycle).
	Inputs string            `json:"inputs,omitempty"`
	Reads  map[string]string `json:"reads,omitempty"`
	// Commands binds covered cells to the commands formed by the cells phase,
	// including those whose earlier measurement still applies.
	Commands map[string]string `json:"cell_commands,omitempty"`
	// EarliestEnd is when the earliest run of a cell the phase measured or credited ended, kept with Inputs: a record
	// published before it was published before the cycle, and a reading since that record is the cycle's own, which its
	// publication carries none of (cmd/validate writeScorecard).
	EarliestEnd time.Time `json:"earliest_end,omitzero"`
	Total       int       `json:"total"`
	Done        int       `json:"done"`
	Failed      int       `json:"failed,omitzero"`
	// Current is the cell measuring now, empty between cells and once the cells have ended (Finish).
	Current        string    `json:"current,omitempty"`
	CurrentStarted time.Time `json:"current_started,omitzero"`
	// Pass is the pass the measuring again is on, zero until it begins; it stays between cells, so a repeat's end is
	// never a cell more ended.
	Pass int `json:"pass,omitzero"`
	// Attempts is what the cell measured again holds as its pass begins.
	Attempts RepeatAttempts `json:"attempts,omitzero"`
}

// RepeatAttempts is what a cell measured again holds of the attempts that read and judge it (scorecard.Own): how many
// its run took of those a reading is read from, and how many of its own its cells read of those that judge them.
type RepeatAttempts struct {
	Held         int `json:"held"`
	RunNeeds     int `json:"run_needs"`
	Readings     int `json:"readings"`
	ReadingsNeed int `json:"readings_need"`
}

// Begin starts the progress of total cells, none of them ended.
func (progress *CellProgress) Begin(total int) { *progress = CellProgress{Total: total} }

// Start says subject is measuring, from at, in its first measuring.
func (progress *CellProgress) Start(subject string, at time.Time) {
	progress.Current, progress.CurrentStarted = subject, at
}

// Again says subject is measuring again, from at, on pass, holding attempts.
func (progress *CellProgress) Again(subject string, at time.Time, pass int, attempts RepeatAttempts) {
	progress.Current, progress.CurrentStarted, progress.Pass, progress.Attempts = subject, at, pass, attempts
}

// End says a cell's measuring ended, failed or not. Before repeats begin that is one cell more ended; after, it is a
// cell already ended measured again, counted as failed where it failed, since one that failed is measured no more.
func (progress *CellProgress) End(failed bool) {
	if progress.Pass == 0 {
		progress.Done++
	}
	if failed {
		progress.Failed++
	}
	progress.Finish()
}

// Finish says no cell is measuring: between cells, and once the cells end, however they end.
func (progress *CellProgress) Finish() {
	progress.Current, progress.CurrentStarted, progress.Attempts = "", time.Time{}, RepeatAttempts{}
}

// RecordCells changes the cell progress of the phase of the run recorded at path that is running, beginning it where
// the phase has none; a record with no phase running is left as it is. It is written at a cell's transitions alone,
// never while one runs.
func RecordCells(path string, change func(*CellProgress)) error {
	return recordRunning(path, func(phase *MeasurementPhase) {
		if phase.Cells == nil {
			phase.Cells = &CellProgress{}
		}
		change(phase.Cells)
	})
}

// report is the progress as the run's report says it: the cells ended of all, those failed, and, where the run's
// process measures one now, the cell and since when, and measured again, its pass and the attempts it holds of those
// it needs.
func (progress CellProgress) report(live bool, at func(time.Time) string) string {
	var b strings.Builder
	fmt.Fprintf(&b, ", %d of %d cells ended", progress.Done, progress.Total)
	if progress.Failed > 0 {
		fmt.Fprintf(&b, ", %d failed", progress.Failed)
	}
	switch held := progress.Attempts; {
	case !live || progress.Current == "":
	case progress.Pass == 0:
		fmt.Fprintf(&b, ", measuring %s since %s", progress.Current, at(progress.CurrentStarted))
	default:
		fmt.Fprintf(&b, ", measuring %s again since %s, pass %d, its run holding %d of %d attempts and its cells %d of %d",
			progress.Current, at(progress.CurrentStarted), progress.Pass, held.Held, held.RunNeeds, held.Readings, held.ReadingsNeed)
	}
	return b.String()
}

// PackageRun is one test package of a lane and its wall as go test measured it.
type PackageRun struct {
	Package string        `json:"package"`
	Wall    time.Duration `json:"wall_ns"`
}

// RecordPackage adds a package a lane ran to the phase of the run recorded at path that is running.
func RecordPackage(path string, ran PackageRun) error {
	return recordRunning(path, func(phase *MeasurementPhase) { phase.Packages = append(phase.Packages, ran) })
}

// runRecordMode is the run record's file mode: local process state.
const runRecordMode = 0o600

// reportedFailures is how many of a phase's failed tests the run's report names; the rest are counted.
const reportedFailures = 3

// RecordFailure adds failed to the phase of the run recorded at path that is running; a record with no phase
// running is left as it is.
func RecordFailure(path, failed string) error {
	return recordRunning(path, func(phase *MeasurementPhase) { phase.Failed = append(phase.Failed, failed) })
}

// RecordPublication keeps, in the phase of the run recorded at path that is running, the record it published: its file's
// name and digest (PhaseRecords.Publication).
func RecordPublication(path, publication string) error {
	return recordRunning(path, func(phase *MeasurementPhase) { phase.Publication = publication })
}

// recordRunning changes the phase of the run recorded at path that is running, and keeps the record; a record with
// no phase running is left as it is.
func recordRunning(path string, change func(*MeasurementPhase)) error {
	var run MeasurementRun
	if err := jsonfile.Decode(path, &run); err != nil {
		return err
	}
	at := slices.IndexFunc(run.Phases, func(phase MeasurementPhase) bool { return phase.Ended.IsZero() && !phase.Credited })
	if at < 0 {
		return nil
	}
	change(&run.Phases[at])
	return jsonfile.Write(path, run, runRecordMode)
}

// ReadMeasurementRun reads the newest run's record, which the trunk's checkout keeps whichever worktree the run or its
// reader stands in (SQA-795); false when none is kept, and an error where it cannot be read (jsonfile.DecodeKept).
func ReadMeasurementRun(trunk processlock.Trunk) (MeasurementRun, bool, error) {
	var run MeasurementRun
	if _, err := jsonfile.DecodeKept(processlock.MeasurementRun.Path(trunk), &run); err != nil {
		return MeasurementRun{}, false, err
	}
	return run, !run.Started.IsZero(), nil
}

// HoldsTheCard says the run is measuring now, holding the graphics card: it has not ended and its process lives. On
// Oct 31 the run held the card from 1:55 AM to 11:00 AM while the lead sat idle with host work open.
func (run MeasurementRun) HoldsTheCard() bool {
	return run.Ended.IsZero() && processcontrol.Running(run.Process, run.ProcessStart)
}

// Report is the run as the hooks print it, loop -status and plan -next alike (MeasurementRunNotice): when it began, each
// phase with its verdict and wall or, running, since when, a cells phase's progress, and its end, or, where its process
// is gone with no end recorded, that it was cut short. A cell measuring is said only while the phase runs in a living
// process: an ended or cut-short run measures none.
func (run MeasurementRun) Report() string {
	at := func(moment time.Time) string { return moment.Local().Format("Jan 2 15:04 MST") }
	live := run.HoldsTheCard()
	var b strings.Builder
	fmt.Fprintf(&b, "measurement run at %.12s, process %d, began %s", run.Commit, run.Process, at(run.Started))
	for _, phase := range run.Phases {
		switch {
		case phase.Credited:
			fmt.Fprintf(&b, "; %s credited from the interrupted run", phase.Name)
		case !phase.Ended.IsZero():
			verdict := "passed"
			if !phase.Passed {
				verdict = "did not pass"
			}
			// The phase's wall is what it ran, not a limit it was held to: "did not pass in 10m" read as one (owner, 2026-11-13).
			fmt.Fprintf(&b, "; %s ran %s and %s", phase.Name, phase.Ended.Sub(phase.Started).Round(time.Minute), verdict)
		default:
			fmt.Fprintf(&b, "; %s running since %s", phase.Name, at(phase.Started))
		}
		if phase.Cells != nil {
			b.WriteString(phase.Cells.report(live && phase.Ended.IsZero() && !phase.Credited, at))
		}
		if len(phase.Failed) > 0 {
			fmt.Fprintf(&b, ", failed: %s", strings.Join(phase.Failed[:min(len(phase.Failed), reportedFailures)], ", "))
			if more := len(phase.Failed) - reportedFailures; more > 0 {
				fmt.Fprintf(&b, " and %d more", more)
			}
		}
	}
	switch {
	case !run.Ended.IsZero():
		fmt.Fprintf(&b, "; ended %s, after %s, filing %d rows", at(run.Ended), run.Ended.Sub(run.Started).Round(time.Minute), run.Filed)
	case !live:
		b.WriteString("; its process is gone with no end recorded: the run was cut short")
	default:
		b.WriteString("; running: a landing's lanes wait for its device turn with the checkout free, no device tests by hand, no push until it ends")
	}
	return b.String()
}
