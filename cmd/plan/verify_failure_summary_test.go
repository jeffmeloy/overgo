package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/planverify"
	"overgo/internal/testcheck"
)

// TestVerifyFailureSummary holds the parser-to-command handoff plan -verify uses:
// a failing go test verifier reports the failed package and test name and the
// final assertion line, not a wall of raw output, while the run's exit code
// stays the authority. It runs one bounded failing package, never a suite.
func TestVerifyFailureSummary(t *testing.T) {
	t.Parallel()
	module := t.TempDir()
	write := func(name, content string) {
		testcheck.NoError(t, os.WriteFile(filepath.Join(module, name), []byte(content), 0o644))
	}
	write("go.mod", "module verifyfailurefixture\n\ngo 1.25\n")
	// TestPasses fails where the check runs as a session: a check is given no lane role, worker or execution mode,
	// whether its caller's process holds one or binds one (SQA-923).
	var session []string
	for _, name := range sessionEnvironment {
		session = append(session, name+"=the-calling-session")
	}
	write("fixture_test.go", "package fixture\n\nimport (\n\t\"os\"\n\t\"strings\"\n\t\"testing\"\n)\n\n"+
		"func TestPasses(t *testing.T) {\n\tfor _, entry := range os.Environ() {\n"+
		"\t\tif strings.HasPrefix(entry, \"OVERGO_AUTOMATION_\") {\n\t\t\tt.Fatal(\"the check ran as a session: \" + entry)\n\t\t}\n\t}\n}\n\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"seeded assertion sentinel\") }\n")

	_, err := planverify.Execute(t.Context(), module, "go test . -run '^(TestPasses|TestFails)$' -count=1", session)
	if err == nil {
		t.Fatal("a failing verifier reported success")
	}
	summary := err.Error()
	for _, want := range []string{"TestFails", "seeded assertion sentinel"} {
		if !strings.Contains(summary, want) {
			t.Fatalf("failure summary omits %q: %s", want, summary)
		}
	}
	if strings.Contains(summary, "TestPasses") {
		t.Fatalf("failure summary named a passing test: %s", summary)
	}
}
