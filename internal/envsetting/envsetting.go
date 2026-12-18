// Package envsetting reads the settings a process's environment holds, each through the function of its kind, so that
// reading one declares it. A result setting is one a capability's answer can depend on: the count of an execution
// identity (internal/inferencesurface) reads each name a package's code passes to Result, quoted as it is written, and
// the value of each joins the identity that package's answers are kept under. A neutral setting changes nothing a
// capability computes, and Neutral takes the reason where it is read. Code an identity counts reads the environment
// through no other function: a read of its own is refused, since nothing says whether an answer depends on it.
package envsetting

import (
	"os"
	"syscall"
)

// Result reads a setting a capability's answer can depend on. The name is written as a quoted literal where it is
// read, so the count can read it.
func Result(name string) string { return os.Getenv(name) }

// Neutral reads a setting that changes nothing a capability computes (a diagnostic, a bound passed on to a child, where
// overgo's data lies), because says why where it is read.
func Neutral(name, because string) string { return os.Getenv(name) }

// NeutralLookup is Neutral, saying too whether the setting is set at all.
func NeutralLookup(name, because string) (string, bool) { return os.LookupEnv(name) }

// UncachedNeutral reads a process-coordination setting (such as a parent's held
// turns) via syscall.Getenv so go test does not key its test cache on values
// that govern only waiting and never what a test computes (SQA-609).
func UncachedNeutral(name, because string) string {
	value, _ := syscall.Getenv(name)
	return value
}

// TreeIdentity names the identity of what a go command loads from the checkout, its packages' directories and the
// module's files, by their bytes, which the gate gives its tests: a test that starts go on the module's packages reads
// it, processcontrol reading it at the start (readsTheTree), so go test's cache, which sees the settings a test read and
// not what its child built or listed, keeps its pass only while that tree stands. The tree's commands' build identity
// had missed the test files a child go test compiles (SQA-692).
const TreeIdentity = "OVERGO_TREE_IDENTITY"

// DataReads names the input log shared by a covered process and its children.
const DataReads = "OVERGO_DATA_READS"

// TurnEnvironment carries the turns a process holds to the processes it starts, each turn's name to its holder's
// process id (processcontrol's turns): a process started while its holder has the turn uses it in the holder's place,
// as quietmachine.HeldEnvironment does for the quiet machine, so a child its holder waits on never waits for its
// parent. It is named here, beside the tree's identity, so what holds a suite to not reading either (suitetest) names
// it without importing processcontrol (SQA-765).
const TurnEnvironment = "OVERGO_TURNS_HELD"
