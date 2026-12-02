// Package testskip classifies integration skips where they are taken: each
// records its kind as a test attribute, which the evidence parser reads in
// place of the skip's message. It imports nothing from the repository.
package testskip

import (
	"errors"
	"os"
	"strings"
	"testing"
)

const (
	// Key is the attribute carrying a skip's kind.
	Key = "overgo.skip"
	// KindShort is classified in a short run only.
	KindShort = "short"
	// KindInapplicable -- another lane, an opt-in not given -- is a declared
	// exclusion in every run, earning no credit.
	KindInapplicable = "inapplicable"
	// KindRemade -- a test whose data is gone while a named row re-creates it -- is
	// a declared exclusion earning no credit, which a lane that refuses skips
	// reads as declared.
	KindRemade = "remade"
	// StoreAcceptanceEnv opts into the producer-store census and guard checks.
	StoreAcceptanceEnv = "OVERGO_STORE_ACCEPTANCE"
)

// Stored receipts and harness files frozen by an acquisition record cite the
// skip messages without a kind, so the evidence parser reads them where no
// kind was recorded.
const (
	// ShortIntegration is the message of a short-mode skip.
	ShortIntegration = "integration excluded by -short"
	// Inapplicable is the message prefix of a declared exclusion.
	Inapplicable = "integration inapplicable here"
	// DataRemade is the message prefix of a test declared while its data is
	// re-created.
	DataRemade = "integration data being remade"
)

// Short skips an integration test under -short; the guard is the call's own,
// so no environment gate can cite it.
func Short(t testing.TB, detail ...string) {
	if testing.Short() {
		t.Helper()
		t.Attr(Key, KindShort)
		t.Skip(strings.Join(append([]string{ShortIntegration}, detail...), ": "))
	}
}

// NotApplicable skips an integration test that cannot apply where it runs.
func NotApplicable(t testing.TB, reason string) {
	t.Helper()
	t.Attr(Key, KindInapplicable)
	t.Skip(Inapplicable + ": " + reason)
}

// StoreAcceptance holds the producer-store checks until the run opts in.
func StoreAcceptance(t testing.TB) {
	if os.Getenv(StoreAcceptanceEnv) == "" {
		t.Helper()
		NotApplicable(t, "store-lineage acceptance runs when "+StoreAcceptanceEnv+" is set")
	}
}

// Remade skips a test whose data is gone while row re-creates it, naming the
// row: a declared exclusion of its own kind (KindRemade).
func Remade(t testing.TB, row, reason string) {
	t.Helper()
	t.Attr(Key, KindRemade)
	t.Skip(DataRemade + " by " + row + ": " + reason)
}

// VerifyOutput rejects successful shell verification whose output shows a
// filter that matched no test, a package with none or a skipped test, and,
// where goTest says the command ran a go test, as its caller knows it, one
// that did not prove its tests ran. A command running none keeps ordinary
// exit-code semantics, whatever its text names.
func VerifyOutput(goTest bool, out string) error {
	switch {
	case strings.Contains(out, "[no tests to run]"):
		return errors.New("go test filter matched no tests")
	case strings.Contains(out, "[no test files]"):
		return errors.New("package has no tests")
	case strings.Contains(out, "--- SKIP:"):
		return errors.New("go test skipped a test")
	case goTest &&
		!strings.Contains(out, "--- PASS:") &&
		!(strings.Contains(out, "Benchmark") && strings.Contains(out, "ns/op") && strings.Contains(out, "\nPASS\n")):
		return errors.New("go test output contains no explicit passing test")
	}
	return nil
}
