package landing

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"slices"
	"time"

	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/processmeasure"
)

// spent is where the time of one run of the gate went, a landing or a
// preflight, landed or refused. The trunk's process state keeps one for
// each run, so a week of them says what limits the pace: the checks
// themselves, a wait for a measurement, a turn or the device, or runs lost to
// a tree that moved. From Started to Ended the tree may not be edited; from
// one run's end to the next one's start the session had it to edit.
type spent struct {
	Reference string    `json:"reference"`
	Started   time.Time `json:"started"`
	Ended     time.Time `json:"ended"`
	// Outcome is landed, preflight, the stage that refused the run, or
	// conflict for a refusal at the commit, where the tree or HEAD moved
	// under the landing.
	Outcome string `json:"outcome"`
	// Queue, Measurement, Turn and Device are the waits within the run: for
	// the commit running in another worktree of the repository to end, for a
	// timed measurement of the cycle to finish, for the host's lane turn, and
	// for the device to admit a lane's steps.
	Queue       time.Duration `json:"queue_wait,omitzero"`
	Measurement time.Duration `json:"measurement_wait,omitzero"`
	Turn        time.Duration `json:"turn_wait,omitzero"`
	Device      time.Duration `json:"device_wait,omitzero"`
	// Stages is the time of each stage that ran, its waits included.
	Stages map[string]time.Duration `json:"stages,omitempty"`
	// PassedStages records successful test stages even if a later one refused the run.
	PassedStages []string `json:"passed_stages,omitempty"`
	// Kind is whether the run was a commit attempt or a preflight, empty in a record from before runs said so: a refused
	// preflight and a refused commit share an outcome, the stage that refused them (review-fixes/status-measures).
	Kind string `json:"kind,omitempty"`
	// Process and Began are the run's process, by its id and its start (processcontrol.Running), and Heard the last
	// time the run wrote its record: it is written as the run starts and as each stage starts, and closed as it ends,
	// so a run ended from outside, which wrote no end, reads as ended when last heard, at the stage it had reached
	// (landing-record/do).
	Process int       `json:"process,omitempty"`
	Began   int64     `json:"process_start,omitempty"`
	Heard   time.Time `json:"heard,omitzero"`
	// Fall is the greatest fall of free space the run saw, so far where it has not ended (WatchFall): what the next
	// run's space floor reads, where it landed.
	Fall uint64 `json:"space_fall,omitzero"`
	// ReachedLanes names the card or browser lanes this run's change reached
	// (empty when the change reached no card or browser lane).
	ReachedLanes []string `json:"reached_lanes,omitempty"`
	// LaneWalls keeps each executed lane's duration apart (device, webui, cuda)
	// so model/device lane compute is separated from browser and gate overhead (SQA-581).
	LaneWalls map[string]time.Duration `json:"lane_walls,omitempty"`
	// ModelVerify marks a landing whose verify command builds with a card tag
	// (plan.OnTheCard, a check on the card), so its verify wall counts as model time
	// rather than gate overhead (SQA-587).
	ModelVerify bool `json:"model_verify,omitzero"`
	// Commit is the commit a landed run landed as.
	Commit string `json:"commit,omitempty"`
	// Tree and Base are the run's inputs, the tree its checks read and the commit it publishes onto, once it has taken
	// them: a run of the same row at both again after a refusal judged the same change (History.retry). A record from
	// before runs kept them keeps neither.
	Tree string `json:"tree,omitempty"`
	Base string `json:"base,omitempty"`
	// Worktree is the checkout the run started in, its links resolved: the trunk's checkout keeps every worktree's
	// runs, and this says which ran where (RanIn); none in a record from before (SQA-792), which the
	// trunk's checkout kept of its own runs.
	Worktree string `json:"worktree,omitempty"`
	// CPU is the processor time the run's process and the children it waited for spent from its start to its last
	// record (processmeasure.ReadTreeCPU), so far where it has not ended; none in a record from before runs kept it, which
	// a reader counts as unknown, never as no time.
	CPU time.Duration `json:"cpu_ns,omitzero"`
	// CPUUnread is why the processor time could not be read when the record was last written, which leaves CPU as it
	// was read before.
	CPUUnread string `json:"cpu_unread,omitempty"`
}

// modelDuration is the time the run's checks held the graphics card: its scorecard stage, and its verify where that
// builds with a card tag (ModelVerify), a landing's alone; every other stage and wait is the gate's own (overheadDuration).
func (run spent) modelDuration() time.Duration {
	if run.Outcome != outcomeLanded {
		return 0
	}
	model := run.Stages["scorecard"]
	if run.ModelVerify {
		model += run.Stages["verify"]
	}
	return model
}

// reachedLane reports whether the run's change reached a card or browser lane.
func (run spent) reachedLane() bool {
	return len(run.ReachedLanes) > 0 || run.Turn > 0 || run.Device > 0
}

// The kinds of a run.
const (
	kindCommit    = "commit"
	kindPreflight = "preflight"
)

// runKind is the kind of a run that is a preflight or not.
func runKind(preflight bool) string {
	if preflight {
		return kindPreflight
	}
	return kindCommit
}

// Outcomes of a run that no stage refused.
const (
	outcomeLanded    = "landed"
	outcomePreflight = "preflight"
	outcomeConflict  = "conflict"
)

// writeSpent writes the run's record as it stands into the checkout's, in place of what the run wrote before, waiting
// for the records under ctx. A record that cannot be written is said and changes nothing: the landing stands.
func (l *landing) writeSpent(ctx context.Context) {
	l.spent.Heard = time.Now()
	if l.cpuAt != nil {
		cpu, err := processmeasure.ReadTreeCPU()
		l.spent.CPUUnread = ""
		if err != nil {
			l.spent.CPUUnread = err.Error()
		} else {
			l.spent.CPU = cpu - *l.cpuAt
		}
	}
	if l.fall != nil {
		l.spent.Fall = l.fall()
	}
	var matching []spent
	err := keptRecords(ctx, l.home, processlock.LandingWaits, func(earlier []spent) []spent {
		earlier = slices.DeleteFunc(earlier, func(run spent) bool { return run.Process == l.spent.Process && run.Started.Equal(l.spent.Started) })
		if !l.spent.Ended.IsZero() && len(l.spent.PassedStages) != 0 {
			for _, run := range earlier {
				if l.spent.passedAfter(run) {
					matching = append(matching, run)
				}
			}
		}
		return append(earlier, l.spent)
	})
	if err != nil {
		fmt.Fprintf(l.Log, "land: where the run's time went was not recorded: %v\n", err)
	}
	if len(matching) != 0 {
		_, refusals, err := stateRecords[Refusal](l.home, processlock.LandingRefusals)
		if err != nil {
			fmt.Fprintf(l.Log, "land: could not read earlier failures: %v\n", err)
			return
		}
		for _, note := range slices.Sorted(maps.Values(recoveryNotes(matching, refusals))) {
			fmt.Fprintln(l.Log, "land: "+note)
		}
	}
}

// settled are the runs as a reader counts them: one that has not ended while its process runs has no outcome yet and
// is left out, and one whose process has gone without an end was ended from outside, when it was last heard, a failed
// attempt at the stage it had reached. On 2026-11-15 a landing ended from outside at 18:01 left no record, and the
// day's first-attempt rate and gate hours read better than the day was.
func settled(runs []spent) []spent {
	kept := runs[:0]
	for _, run := range runs {
		if run.Ended.IsZero() {
			if processcontrol.Running(run.Process, run.Began) {
				continue
			}
			run.Ended = run.Heard
		}
		kept = append(kept, run)
	}
	return kept
}

// GateAttempts reads the trunk's settled runs in record order, including
// refusals and preflights. Callers can cut the history at a landed commit.
func GateAttempts(ctx context.Context, root string) ([]spent, error) {
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return nil, err
	}
	_, runs, err := stateRecords[spent](trunk, processlock.LandingWaits)
	return settled(runs), err
}

// RanIn says a run of a commit's checks started in the checkout at root, as the trunk's record keeps it: a helper copy
// is finished only once one did (cmd/loop -leftovers).
func RanIn(trunk processlock.Trunk, root string) (bool, error) {
	runs, err := ranIn(trunk, root)
	return len(runs) != 0, err
}

// ranIn are the runs the trunk's record keeps that started in the checkout at root, a run recorded before runs named
// their worktree counted as the trunk's own.
func ranIn(trunk processlock.Trunk, root string) ([]spent, error) {
	checkout, err := pathidentity.Canonical(root)
	if err != nil {
		return nil, err
	}
	own, err := pathidentity.Canonical(trunk.Checkout())
	if err != nil {
		return nil, err
	}
	_, runs, err := stateRecords[spent](trunk, processlock.LandingWaits)
	return slices.DeleteFunc(runs, func(run spent) bool { return cmp.Or(run.Worktree, own) != checkout }), err
}
