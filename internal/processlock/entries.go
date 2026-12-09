package processlock

import (
	"path/filepath"
	"strings"
)

// StateEntry is one name a process keeps in a checkout's state directory (StateDirectory): a record, a lock, a log or
// a checkout, or, made with a prefix, every entry whose name begins with it. Only this package makes one, so the
// entries below are every name a process keeps there, each declared once: an entry the directory holds that none of
// them names is no process's (Kept), which cmd/loop -leftovers removes (orphan-state-files: lanes_began.json and
// lanes_verdict.json outlived their readers, and the retired replay's worktree its writer, each found by hand).
type StateEntry struct {
	name   string
	prefix bool
}

// Name is the entry's name in the state directory; a prefix's entry is named by what follows the prefix.
func (entry StateEntry) Name(suffix ...string) string { return entry.name + strings.Join(suffix, "") }

// Path is the entry's path in the state directory of the checkout at root.
func (entry StateEntry) Path(root string, suffix ...string) string {
	return filepath.Join(root, StateDirectory, entry.Name(suffix...))
}

// Place is the entry's path in the state directory of the checkout at root, the directory made where it is missing,
// as every writer of the entry needs it.
func (entry StateEntry) Place(root string, suffix ...string) (string, error) {
	return entry.Path(root, suffix...), ensureStateDirectory(root)
}

// Kept says whether a declared entry names name, an entry of a checkout's state directory.
func Kept(name string) bool {
	for _, entry := range keptEntries {
		if name == entry.name || entry.prefix && strings.HasPrefix(name, entry.name) {
			return true
		}
	}
	return false
}

// The entries of a checkout's state directory, by the package that keeps each.
var (
	// StateIgnore is the rule by which the directory ignores itself (ensureStateDirectory).
	StateIgnore = StateEntry{name: ".gitignore"}

	// GateLock is the lock of the repository's plan and gate mutations (internal/authoritylock).
	GateLock = StateEntry{name: "gate.lock"}

	// LandingWaits is the record of its waits each run of a commit's checks adds to as it ends (internal/landing).
	LandingWaits = StateEntry{name: "landing_waits.json"}
	// LandingRefusals is the record of the landings refused (internal/landing).
	LandingRefusals = StateEntry{name: "landing_refusals.json"}
	// LandingRecordsLock is the lock every writer of the landing's two records takes (internal/landing).
	LandingRecordsLock = StateEntry{name: "landing_records.lock"}
	// LandingTurnLock is the lock of the trunk's commit-attempt turn (internal/landing).
	LandingTurnLock = StateEntry{name: "landing_turn.lock"}
	// LandingCandidate names the checkouts a landing's candidate stands in, each with its lock (internal/landing).
	LandingCandidate = StateEntry{name: "landing-candidate-", prefix: true}
	// RealDataReaders is the record of the tests found reading the real data (internal/landing).
	RealDataReaders = StateEntry{name: "real_data_readers.json"}
	// PlanAside is the lead's plan a landing sets aside while the file holds the tip's (internal/landing).
	PlanAside = StateEntry{name: "plan.following"}

	// StopRecord is the dispatch's stop or resume (internal/plan).
	StopRecord = StateEntry{name: "stop.json"}
	// StopLock is the lock the stop's writers take (internal/plan).
	StopLock = StateEntry{name: "stop.lock"}
	// StopRequest is the latest prompt that asked to stop (internal/plan).
	StopRequest = StateEntry{name: "stop_request"}
	// MeasurementRun is the record a measurement run keeps of itself (internal/plan).
	MeasurementRun = StateEntry{name: "measurement_run.json"}
	// TestResults is each test's last result (internal/plan).
	TestResults = StateEntry{name: "test_passes.json"}
	// TestReach is what each test's last run executed (internal/plan).
	TestReach = StateEntry{name: "test_reach.json"}

	// LoopConfig is the machine's loop configuration (cmd/loop).
	LoopConfig = StateEntry{name: "loop.json"}

	// SessionState names what the hooks keep of each session, its end and its block, beginning with the one file all
	// sessions shared before they were told apart (internal/guard, cmd/loophook).
	SessionState = StateEntry{name: "loop_state", prefix: true}
	// WorktreeHolder is the session that holds the checkout (internal/guard).
	WorktreeHolder = StateEntry{name: "implementing_session"}
	// Implementers lists the sessions that have landed in the checkout (cmd/loophook).
	Implementers = StateEntry{name: "implementers"}

	// Cycle is the checkout the measurement cycle runs in (cmd/loop).
	Cycle = StateEntry{name: "cycle"}
	// CycleLock is the lock of the cycle's checkout (cmd/loop).
	CycleLock = StateEntry{name: "cycle.lock"}
	// CycleCredit is the cells the cycle's runs acquired (cmd/loop).
	CycleCredit = StateEntry{name: "cycle_credit.json"}
	// CycleState is where the cycle stands (cmd/loop).
	CycleState = StateEntry{name: "cycle_state.json"}
	// Lanes is the checkout the re-test runs the lanes in (cmd/loop).
	Lanes = StateEntry{name: "lanes"}
	// LanesLock is the lock a re-test runner holds while it runs the lanes (cmd/loop).
	LanesLock = StateEntry{name: "lanes.lock"}
	// LanesDue is the commit the re-test runs at next (cmd/loop).
	LanesDue = StateEntry{name: "lanes_due.json"}
	// LanesRun is how the re-test's last run went or ended (cmd/loop).
	LanesRun = StateEntry{name: "lanes_run.json"}
	// LanesLog is what the re-test runners said (cmd/loop).
	LanesLog = StateEntry{name: "lanes.log"}
	// LanesRunner names the directories the re-test runners are built into (cmd/loop).
	LanesRunner = StateEntry{name: "lanes-runner-", prefix: true}
	// Checker is the checkout the gate and the runner are built in (cmd/loop).
	Checker = StateEntry{name: "checker"}
	// CheckerLock is the lock of the checker's checkout (cmd/loop).
	CheckerLock = StateEntry{name: "checker.lock"}
	// Leftovers names the receipts of the leftovers' listings, the record of their removals and its lock (cmd/loop).
	Leftovers = StateEntry{name: "leftovers-", prefix: true}
	// Status is the work's state as status last read it (cmd/loop).
	Status = StateEntry{name: "status.json"}
)

// keptEntries are the entries this package declares, every one of them: a composite of names, so a change of one
// entry reaches what names it and Kept, and not every test of a package that imports this one (SQA-700: each entry
// had been declared by a call that added it here, and adding one made 941 of 1,076 recorded lane tests owed). Every
// entry the package declares is among them (TestEveryStateEntryIsKept).
var keptEntries = []StateEntry{
	StateIgnore,
	GateLock,
	LandingWaits,
	LandingRefusals,
	LandingRecordsLock,
	LandingTurnLock,
	LandingCandidate,
	RealDataReaders,
	PlanAside,
	StopRecord,
	StopLock,
	StopRequest,
	MeasurementRun,
	TestResults,
	TestReach,
	LoopConfig,
	SessionState,
	WorktreeHolder,
	Implementers,
	Cycle,
	CycleLock,
	CycleCredit,
	CycleState,
	Lanes,
	LanesLock,
	LanesDue,
	LanesRun,
	LanesLog,
	LanesRunner,
	Checker,
	CheckerLock,
	Leftovers,
	Status,
}
