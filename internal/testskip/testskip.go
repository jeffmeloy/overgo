// Package testskip classifies integration skips where they are taken: each
// records its kind as a test attribute, which the evidence parser reads in
// place of the skip's message. It imports nothing from the repository.
package testskip

import (
	"errors"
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

// NotApplicable skips an integration test that cannot apply where it runs.
func NotApplicable(t testing.TB, reason string) {
	t.Helper()
	t.Attr(Key, KindInapplicable)
	t.Skip(Inapplicable + ": " + reason)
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
