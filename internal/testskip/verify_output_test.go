package testskip

import "testing"

// TestVerifyOutputRejectsVacuousAndSkippedRuns verifies that VerifyOutput
// refuses empty test filters, empty packages, skipped tests, and go test runs
// without an explicit passing test while accepting passing runs.
func TestVerifyOutputRejectsVacuousAndSkippedRuns(t *testing.T) {
	t.Parallel()
	for _, bad := range []struct {
		name   string
		goTest bool
		output string
	}{
		{"no tests", true, "testing: warning: no tests to run\nPASS\n[no tests to run]\n"},
		{"no test files", true, "?   \tovergo/pkg\t[no test files]\n"},
		{"skipped", true, "--- SKIP: TestA (0.00s)\nPASS\n"},
		{"no pass line", true, "ok  \tovergo/pkg\t0.01s\n"},
	} {
		if err := VerifyOutput(bad.goTest, bad.output); err == nil {
			t.Errorf("%s: VerifyOutput returned nil, want refusal", bad.name)
		}
	}
	for _, good := range []struct {
		name   string
		goTest bool
		output string
	}{
		{"pass test", true, "--- PASS: TestA (0.00s)\nPASS\n"},
		{"benchmark", true, "BenchmarkA-8\t1000\t12 ns/op\nPASS\n"},
		{"non-go-test", false, "ready\n"},
	} {
		if err := VerifyOutput(good.goTest, good.output); err != nil {
			t.Errorf("%s: VerifyOutput returned %v, want nil", good.name, err)
		}
	}
}
