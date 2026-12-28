package processlock

import (
	"errors"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/atomicfile"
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

// TrunkEntry is one name the repository's landings, lanes and loop keep in the state directory of its trunk's checkout
// (Trunk), wherever the process that keeps it stands: its path is made from a Trunk alone, which only TrunkOf makes, so
// no caller keeps one in a linked worktree it happens to stand in (SQA-792: landings from linked worktrees kept their
// records, locks and helper worktrees in each worktree, apart from the trunk's, and started a second lanes runner;
// SQA-795: dispatch from a linked worktree read no measurement run the trunk's cycle kept, and a cycle started there
// took a lock and a checkout of its own; SQA-796: from a linked worktree, dispatch, the cycle's refusal and status read
// no test result or reach the trunk kept, and status wrote empty lane standings over the trunk's).
type TrunkEntry StateEntry

// Name is the entry's name in the state directory; a prefix's entry is named by what follows the prefix.
func (entry TrunkEntry) Name(suffix ...string) string { return StateEntry(entry).Name(suffix...) }

// Path is the entry's path in the state directory of the trunk's checkout.
func (entry TrunkEntry) Path(trunk Trunk, suffix ...string) string {
	return StateEntry(entry).Path(trunk.checkout, suffix...)
}

// Place is the entry's path in the state directory of the trunk's checkout, the directory made where it is missing. A
// Trunk TrunkOf did not make names no checkout, and is refused.
func (entry TrunkEntry) Place(trunk Trunk, suffix ...string) (string, error) {
	if trunk.checkout == "" {
		return "", errors.New("process state: no trunk checkout was resolved (processlock.TrunkOf)")
	}
	return StateEntry(entry).Place(trunk.checkout, suffix...)
}

// Kept says whether a declared entry names name, an entry of a checkout's state directory.
func Kept(name string) bool {
	return slices.ContainsFunc(keptEntries, func(entry StateEntry) bool { return entry.names(name) }) ||
		slices.ContainsFunc(keptTrunkEntries, func(entry TrunkEntry) bool { return StateEntry(entry).names(name) })
}

// names says whether the entry names name.
func (entry StateEntry) names(name string) bool {
	return name == entry.name || entry.prefix && strings.HasPrefix(name, entry.name)
}

// The entries of a checkout's state directory, by the package that keeps each.
var (
	// StateIgnore is the rule by which the directory ignores itself (ensureStateDirectory).
	StateIgnore = StateEntry{name: ".gitignore"}
	// Cleanup can run between a lane writing its results and renaming them.
	// The same interval exists when the directory first gets its ignore rule.
	pendingWrite  = StateEntry{name: atomicfile.TemporaryPrefix, prefix: true}
	pendingIgnore = StateEntry{name: ".gitignore-", prefix: true}

	// GateLock is the lock of the repository's plan and gate mutations (internal/authoritylock).
	GateLock = StateEntry{name: "gate.lock"}

	// LandingWaits is the record of its waits each run of a commit's checks adds to as it ends (internal/landing).
	LandingWaits = TrunkEntry{name: "landing_waits.json"}
	// LandingRefusals is the record of the landings refused (internal/landing).
	LandingRefusals = TrunkEntry{name: "landing_refusals.json"}
	// LandingRecordsLock is the lock every writer of the landing's two records takes (internal/landing).
	LandingRecordsLock = TrunkEntry{name: "landing_records.lock"}
	// LandingTurnLock is the lock of the trunk's commit-attempt turn (internal/landing).
	LandingTurnLock = TrunkEntry{name: "landing_turn.lock"}
	// LandingCandidate names the checkouts a landing's candidate stands in, each with its lock (internal/landing).
	LandingCandidate = TrunkEntry{name: "landing-candidate-", prefix: true}
	// PlanAside is the lead's plan a landing sets aside while the file holds the tip's (internal/landing).
	PlanAside = TrunkEntry{name: "plan.following"}
	// TestOutput is the directory of what each test's last run by loop -run-tests said, one file a test
	// (internal/landing).
	TestOutput = TrunkEntry{name: "test_output"}

	// StopRecord is the dispatch's stop or resume (internal/plan).
	StopRecord = StateEntry{name: "stop.json"}
	// StopLock is the lock the stop's writers take (internal/plan).
	StopLock = StateEntry{name: "stop.lock"}
	// MeasurementRun is the record a measurement run keeps of itself (internal/plan).
	MeasurementRun = TrunkEntry{name: "measurement_run.json"}
	// CardRun is the process a session named as a card step's run in flight (internal/plan).
	CardRun = TrunkEntry{name: "card_run.json"}
	// TestResults is each test's last result (internal/plan).
	TestResults = TrunkEntry{name: "test_passes.json"}
	// TestReach is what each test's last run executed (internal/plan).
	TestReach = TrunkEntry{name: "test_reach.json"}

	// LoopConfig is the machine's loop configuration (cmd/loop).
	LoopConfig = TrunkEntry{name: "loop.json"}

	// SessionState holds session records used by scratch cleanup (cmd/loop).
	SessionState = StateEntry{name: "loop_state", prefix: true}
	// WorktreeHolder is the session that holds the checkout (internal/guard).
	WorktreeHolder = StateEntry{name: "implementing_session"}

	// Cycle is the checkout the measurement cycle runs in (cmd/loop).
	Cycle = TrunkEntry{name: "cycle"}
	// CycleLock is the lock of the cycle's checkout (cmd/loop).
	CycleLock = TrunkEntry{name: "cycle.lock"}
	// CycleCredit is the cells the cycle's runs acquired (cmd/loop).
	CycleCredit = TrunkEntry{name: "cycle_credit.json"}
	// CycleState is where the cycle stands (cmd/loop).
	CycleState = TrunkEntry{name: "cycle_state.json"}
	// Lanes is the checkout the re-test runs the lanes in (cmd/loop).
	Lanes = TrunkEntry{name: "lanes"}
	// LanesLock is the lock a re-test runner holds while it runs the lanes (cmd/loop).
	LanesLock = TrunkEntry{name: "lanes.lock"}
	// LanesDue is the commit the re-test runs at next (cmd/loop).
	LanesDue = TrunkEntry{name: "lanes_due.json"}
	// LanesRun is how the re-test's last run went or ended (cmd/loop).
	LanesRun = TrunkEntry{name: "lanes_run.json"}
	// LanesLog is what the re-test runners said (cmd/loop).
	LanesLog = TrunkEntry{name: "lanes.log"}
	// LanesRunner names the directories the re-test runners are built into (cmd/loop).
	LanesRunner = TrunkEntry{name: "lanes-runner-", prefix: true}
	// Checker is the checkout the gate and the runner are built in (cmd/loop).
	Checker = TrunkEntry{name: "checker"}
	// CheckerLock is the lock of the checker's checkout (cmd/loop).
	CheckerLock = TrunkEntry{name: "checker.lock"}
	// Leftovers names the receipts of the leftovers' listings, the record of their removals and its lock (cmd/loop).
	Leftovers = TrunkEntry{name: "leftovers-", prefix: true}
	// Status is the work's state as status last read it (cmd/loop).
	Status = TrunkEntry{name: "status.json"}
)

// keptEntries are the entries this package declares in each checkout, every one of them: a composite of names, so a
// change of one entry reaches what names it and Kept, and not every test of a package that imports this one (SQA-700:
// each entry had been declared by a call that added it here, and adding one made 941 of 1,076 recorded lane tests
// owed). Every entry the package declares is among them or keptTrunkEntries (TestEveryStateEntryIsKept).
var keptEntries = []StateEntry{
	StateIgnore,
	pendingWrite, pendingIgnore,
	GateLock,
	StopRecord,
	StopLock,
	SessionState,
	WorktreeHolder,
}

// keptTrunkEntries are the entries this package declares in the trunk's checkout (TrunkEntry), every one of them, a
// composite of names as keptEntries is (TestEveryStateEntryIsKept).
var keptTrunkEntries = []TrunkEntry{
	LandingWaits,
	LandingRefusals,
	LandingRecordsLock,
	LandingTurnLock,
	LandingCandidate,
	PlanAside,
	TestOutput,
	MeasurementRun,
	CardRun,
	TestResults,
	TestReach,
	LoopConfig,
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
