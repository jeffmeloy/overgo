package landing

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processcontrol"
)

// TestAnOnTheCardCheckRunsAfterTheTestStage holds SQA-601: a card-bound step
// check runs after invariants and test (and is skipped by preflight), so a
// failing test stage refuses the landing without ever running the card verify
// or taking the card turn; on a passing test stage, host tests run without the
// card turn before verify takes it.
func TestAnOnTheCardCheckRunsAfterTheTestStage(t *testing.T) {
	// Serial: overrides package-level laneTurn and lanes.
	const name = "overgo-test-verify-last-turn"
	turn, gated := laneTurn, lanes
	laneTurn = func() (string, error) { return name, nil }
	lanes = nil
	t.Cleanup(func() { laneTurn, lanes = turn, gated })
	modelTest := "//go:build modeltest\n\npackage p\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n" +
		"func TestA(t *testing.T) {\n\tif os.Getenv(\"OVERGO_CUDA_TEST\") != \"1\" {\n\t\tt.Fatal(\"gate did not set OVERGO_CUDA_TEST=1 on cycle-tag check\")\n\t}\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n"
	hostTest := func(failHost bool) string {
		failLine := ""
		if failHost {
			failLine = "\tt.Fatal(\"host test failed\")\n"
		}
		return "package p\n\nimport (\n\t\"os\"\n\t\"strings\"\n\t\"testing\"\n)\n\n" +
			"func TestB(t *testing.T) {\n" + failLine +
			"\tif held := os.Getenv(\"" + processcontrol.TurnEnvironment + "\"); strings.Contains(held, \"" + name + "\") {\n" +
			"\t\tt.Fatalf(\"a test the test stage runs rides on the card's turn %q\", held)\n\t}\n}\n"
	}
	run := func(t *testing.T, value string, failHost, preflight bool) (string, error) {
		t.Helper()
		fixture := newRowFixture(t, map[string]string{"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"})
		editPlan(t, fixture, func(document *plan.Plan) {
			document.Items[0].Steps[0].Verify = "go test -tags modeltest ./internal/p -run '^TestA$' -count=1"
		})
		fixture.git("add", "-A")
		fixture.git("commit", "-q", "-m", "the row's card check")
		fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \""+value+"\" }\n")
		fixture.write("internal/p/p_test.go", hostTest(failHost))
		fixture.write("internal/p/p_model_test.go", modelTest)
		var said strings.Builder
		_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Log: &said, Preflight: preflight,
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
		return said.String(), err
	}
	stageRan := func(said, stage string) bool {
		return slices.ContainsFunc(strings.Split(said, "\n"), func(line string) bool {
			return strings.HasPrefix(line, "land: stage ") && strings.HasSuffix(line, ": "+stage)
		})
	}
	// Preflight skips the card-bound verify even when the card check would fail.
	if said, err := run(t, "unshipped", false, true); err != nil || stageRan(said, "verify") {
		t.Errorf("preflight with card-bound verify ended %v (ran verify=%t); want pass without running verify:\n%s", err, stageRan(said, "verify"), said)
	}
	// A failing host test refuses before running the card-bound verify.
	if said, err := run(t, "unshipped", true, false); err == nil || !strings.Contains(err.Error(), "test") || stageRan(said, "verify") {
		t.Errorf("landing with failing host test ended %v (ran verify=%t); want refusal at test before verify:\n%s", err, stageRan(said, "verify"), said)
	}
	// A passing landing runs test (without the card turn) and then verify.
	if said, err := run(t, "shipped", false, false); err != nil || !stageRan(said, "test") || !stageRan(said, "verify") {
		t.Errorf("passing card-bound landing failed: %v:\n%s", err, said)
	}
}
