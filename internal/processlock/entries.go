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

// stateEntries are the entries this package declares, each added as it is declared.
var stateEntries []StateEntry

// stateEntry declares the entry named name.
func stateEntry(name string) StateEntry { return declared(StateEntry{name: name}) }

// statePrefix declares the entries whose names begin with prefix, each named by what follows it (Path).
func statePrefix(prefix string) StateEntry { return declared(StateEntry{name: prefix, prefix: true}) }

func declared(entry StateEntry) StateEntry {
	stateEntries = append(stateEntries, entry)
	return entry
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
	for _, entry := range stateEntries {
		if name == entry.name || entry.prefix && strings.HasPrefix(name, entry.name) {
			return true
		}
	}
	return false
}

// The entries of a checkout's state directory, by the package that keeps each.
var (
	// StateIgnore is the rule by which the directory ignores itself (ensureStateDirectory).
	StateIgnore = stateEntry(".gitignore")

	// GateLock is the lock of the repository's plan and gate mutations (internal/authoritylock).
	GateLock = stateEntry("gate.lock")

	// LandingWaits is the record of its waits each run of a commit's checks adds to as it ends (internal/landing).
	LandingWaits = stateEntry("landing_waits.json")
	// LandingRefusals is the record of the landings refused (internal/landing).
	LandingRefusals = stateEntry("landing_refusals.json")
	// LandingTurnLock is the lock of the trunk's commit-attempt turn (internal/landing).
	LandingTurnLock = stateEntry("landing_turn.lock")
	// LandingCandidate names the checkouts a landing's candidate stands in, each with its lock (internal/landing).
	LandingCandidate = statePrefix("landing-candidate-")
	// RealDataReaders is the record of the tests found reading the real data (internal/landing).
	RealDataReaders = stateEntry("real_data_readers.json")
	// ScorecardSlice is the slice a landing last measured and landed (internal/landing).
	ScorecardSlice = stateEntry("scorecard_slice.json")
	// PlanAside is the lead's plan a landing sets aside while the file holds the tip's (internal/landing).
	PlanAside = stateEntry("plan.following")

	// StopRecord is the dispatch's stop or resume (internal/plan).
	StopRecord = stateEntry("stop.json")
	// StopLock is the lock the stop's writers take (internal/plan).
	StopLock = stateEntry("stop.lock")
	// StopRequest is the latest prompt that asked to stop (internal/plan).
	StopRequest = stateEntry("stop_request")
	// MeasurementRun is the record a measurement run keeps of itself (internal/plan).
	MeasurementRun = stateEntry("measurement_run.json")
	// TestResults is each test's last result (internal/plan).
	TestResults = stateEntry("test_passes.json")
	// TestReach is what each test's last run executed (internal/plan).
	TestReach = stateEntry("test_reach.json")
	// LaneInventory is each lane's tests at a commit (internal/plan).
	LaneInventory = stateEntry("lane_inventory.json")

	// LoopConfig is the machine's loop configuration (cmd/loop).
	LoopConfig = stateEntry("loop.json")

	// SessionState names what the hooks keep of each session, its end and its block, beginning with the one file all
	// sessions shared before they were told apart (internal/guard, cmd/loophook).
	SessionState = statePrefix("loop_state")
	// WorktreeHolder is the session that holds the checkout (internal/guard).
	WorktreeHolder = stateEntry("implementing_session")
	// Implementers lists the sessions that have landed in the checkout (cmd/loophook).
	Implementers = stateEntry("implementers")

	// Cycle is the checkout the measurement cycle runs in (cmd/loop).
	Cycle = stateEntry("cycle")
	// CycleLock is the lock of the cycle's checkout (cmd/loop).
	CycleLock = stateEntry("cycle.lock")
	// CycleCredit is the cells the cycle's runs acquired (cmd/loop).
	CycleCredit = stateEntry("cycle_credit.json")
	// CycleState is where the cycle stands (cmd/loop).
	CycleState = stateEntry("cycle_state.json")
	// Lanes is the checkout the re-test runs the lanes in (cmd/loop).
	Lanes = stateEntry("lanes")
	// LanesLock is the lock a re-test runner holds while it runs the lanes (cmd/loop).
	LanesLock = stateEntry("lanes.lock")
	// LanesDue is the commit the re-test runs at next (cmd/loop).
	LanesDue = stateEntry("lanes_due.json")
	// LanesRun is how the re-test's last run went or ended (cmd/loop).
	LanesRun = stateEntry("lanes_run.json")
	// LanesLog is what the re-test runners said (cmd/loop).
	LanesLog = stateEntry("lanes.log")
	// LanesRunner names the directories the re-test runners are built into (cmd/loop).
	LanesRunner = statePrefix("lanes-runner-")
	// Checker is the checkout the gate and the runner are built in (cmd/loop).
	Checker = stateEntry("checker")
	// CheckerLock is the lock of the checker's checkout (cmd/loop).
	CheckerLock = stateEntry("checker.lock")
	// Leftovers names the receipts of the leftovers' listings, the record of their removals and its lock (cmd/loop).
	Leftovers = statePrefix("leftovers-")
	// Status is the work's state as status last read it (cmd/loop).
	Status = stateEntry("status.json")
)
