package landing

import (
	"bytes"
	"strings"
	"testing"
)

// TestADryRunSaysEveryFailureItFinds holds a preflight to going on past a stage that judges the change by itself
// (dry-run-all/do). A change that fails its step's check and breaks an invariant test fails
// the preflight once, with both named: stopping at the first, the dry run named the check alone, and the invariant
// failure was learned of from a second dry run, minutes later. The log says the stage failed as it fails, so a reader need
// not wait for the end. A change that does not build ends the preflight at that stage: the stages after it would say
// only that it does not build. A commit attempt ends at its first failure, as before.
func TestADryRunSaysEveryFailureItFinds(t *testing.T) {
	t.Parallel()
	const older = "package plan\n\nimport (\n\t\"testing\"\n\n\t\"fixture/internal/p\"\n)\n\nfunc TestOlder(t *testing.T) {\n\tif p.A() != \"base\" && p.A() != \"shipped\" {\n\t\tt.Fatal(p.A())\n\t}\n}\n"
	stub := map[string]string{
		"internal/p/p.go":         "package p\n\nfunc A() string { return \"base\" }\n",
		"internal/plan/p_test.go": older,
	}
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	run := func(fixture *repoFixture, preflight bool) (string, error) {
		var said bytes.Buffer
		_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: &said, Preflight: preflight})
		return said.String(), err
	}

	// The check fails and so does an invariant test: one preflight names both.
	both := newCheckedFixture(t, stub, shippedCheck)
	both.write("internal/p/p.go", "package p\n\nfunc A() string { return \"wrong\" }\n")
	said, err := run(both, true)
	if err == nil || !strings.Contains(err.Error(), "verify: ") || !strings.Contains(err.Error(), "invariants: ") || !strings.Contains(err.Error(), "TestOlder") {
		t.Fatalf("a preflight of a change that fails its check and breaks an invariant test ended with %v, want both the verify and the invariants stages named; it said\n%s", err, said)
	}
	if !strings.Contains(said, "land: verify failed; the dry run goes on to the stages after it") {
		t.Fatalf("the preflight did not say the check failed as it failed; it said\n%s", said)
	}
	if class := Classify("row/do", err.Error()).Class; class != "verify" {
		t.Fatalf("the refusal is classed as %q, want the first stage that failed, verify", class)
	}

	// A commit attempt of the same change ends at the check, with no stage after it run.
	if said, err := run(both, false); err == nil || !strings.Contains(err.Error(), "verify: ") || strings.Contains(said, "goes on") || strings.Contains(said, ": test\n") {
		t.Fatalf("a commit attempt of that change ended with %v, want it ended at the check; it said\n%s", err, said)
	}

	// A change that does not build ends the preflight where that is found.
	unbuilt := newCheckedFixture(t, stub, shippedCheck)
	unbuilt.write("internal/p/p.go", "package p\n\nfunc A() string { return shipped }\n")
	if said, err := run(unbuilt, true); err == nil || strings.Contains(err.Error(), "verify: ") || strings.Contains(err.Error(), "invariants: ") || strings.Contains(said, "goes on") {
		t.Fatalf("a preflight of a change that does not build ended with %v, want it ended at the stage that found that; it said\n%s", err, said)
	}
}

// TestCheapRefusalsSkipDerivation exercises the multi-error preflight and the ordinary gate.
func TestCheapRefusalsSkipDerivation(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ stage, change, check string }{
		{"rules", "func Undocumented() {}\n", "true"},
		{"form", "func local() {}\n", "go test ./internal/p -run '^TestMissing$' -count=1"},
		{"vet", "import \"fmt\"\n\nfunc local() { fmt.Printf(\"%s\", 3) }\n", "true"},
	} {
		fixture := newCheckedFixture(t, map[string]string{
			"internal/p/p.go":          emptyPackage,
			"cmd/api-manifest/main.go": "package main\n\nfunc main() { panic(\"unexpected generator\") }\n",
		}, tc.check)
		fixture.write("internal/p/p.go", emptyPackage+"\n"+tc.change)
		for _, dry := range []bool{true, false} {
			var log bytes.Buffer
			_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Log: &log, Preflight: dry,
				Message: []byte("Change the fixture\n\nCause: check stage order.\nPredicted effect: first-output holds.\n")})
			if err == nil || !strings.Contains(err.Error(), "land: "+tc.stage+":") || strings.Contains(log.String(), ": derive\n") || strings.Contains(err.Error(), "unexpected generator") {
				t.Errorf("%s refusal, dry %t: %v\n%s", tc.stage, dry, err, log.String())
			}
		}
	}
}
