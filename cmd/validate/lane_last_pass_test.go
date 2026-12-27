package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestLaneFixturesCannotWriteAnEnclosingCheckout exercises both ways
// validate finds its records, under a real but disposable checkout.
func TestLaneFixturesCannotWriteAnEnclosingCheckout(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	scratch := filepath.Join(root, "scratch")
	testcheck.NoError(t, os.Mkdir(scratch, 0o700))
	local := testcheck.Must(processlock.TrunkOf(t.Context(), scratch))(t)
	repository := testcheck.Must(processlock.RepositoryTrunkOf(t.Context(), scratch))(t)
	if local.Checkout() != scratch || repository.Checkout() != "" {
		t.Fatalf("fixture in %s resolved its enclosing checkout: local %q, repository %q", scratch, local.Checkout(), repository.Checkout())
	}
	testcheck.NoError(t, plan.RecordEachTestResult(local, map[string]plan.TestResult{"fixture TestLocal": {Commit: "fixture"}}))
	outer := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	if outer.Checkout() != root || len(testcheck.Must(plan.ReadTestResults(outer))(t)) != 0 {
		t.Fatalf("fixture results escaped to %s", outer.Checkout())
	}
}

// TestAYieldKeepsTheLanesLastPass holds a re-test that yields to keeping the lane's last pass and saying what the lane
// still owes (SQA-763): a lane that passed whole at one commit, its code changed since, yields after its first test at
// the next; its record keeps the yield and, beside it, the pass before, and the record of what each lane owes says the
// one test left of two, at the yield's commit, whose oldest pass is the lane's pass before. Writing the yield had erased
// the pass, status said the cuda and model-journey lanes had passed nothing, and nothing kept what a lane owed.
func TestAYieldKeepsTheLanesLastPass(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "only/only.go", "// Package only is a fixture.\npackage only\n\n// Value is the fixture's value.\nfunc Value() int { return 1 }\n")
	testcheck.WriteTextFile(t, root, "only/only_test.go", "package only\n\nimport \"testing\"\n\n"+
		"func TestFirst(t *testing.T) { _ = Value() }\n\nfunc TestSecond(t *testing.T) { _ = Value() }\n")
	passed := commitFixture(t, root, "the fixture's lane")
	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	run := func(moved bool) error {
		standing := testcheck.Must(reachedStanding(t.Context(), root, trunk))(t)
		lanes := Plan{Suites: []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./only"}}},
			LanesKept: trunk, Standing: standing}
		if moved {
			yieldAfterTest(&lanes)
		}
		var out bytes.Buffer
		err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
		t.Log(out.String())
		return err
	}
	testcheck.NoError(t, run(false))
	testcheck.WriteTextFile(t, root, "only/only.go", "// Package only is a fixture.\npackage only\n\n// Value is the fixture's value.\nfunc Value() int { return 2 }\n")
	changed := commitFixture(t, root, "the lane's code changes")
	if err := run(true); !errors.Is(err, processcontrol.ErrIncompleteRun) {
		t.Fatalf("a run told after its first test that a newer commit is due ended %v; want it yielded", err)
	}
	// The record as the re-test keeps it, which status reads.
	var record struct {
		Tests map[string]struct {
			Commit   string `json:"commit"`
			Yielded  bool   `json:"yielded"`
			LastPass struct {
				Commit string `json:"commit"`
			} `json:"last_pass"`
		} `json:"tests"`
		Lanes map[string]struct {
			Commit     string `json:"commit"`
			Owed       int    `json:"owed"`
			FirstDue   string `json:"first_due"`
			Tests      int    `json:"tests"`
			OldestPass struct {
				Commit string `json:"commit"`
			} `json:"oldest_pass"`
		} `json:"lanes"`
	}
	testcheck.NoError(t, jsonfile.Decode(processlock.TestResults.Path(trunk), &record))
	if lane := record.Tests[plan.LaneTest("models")]; !lane.Yielded || lane.Commit != changed || lane.LastPass.Commit != passed {
		t.Errorf("the lane's record after a yield at %.12s is %+v; want the yield there and its last pass at %.12s kept", changed, lane, passed)
	}
	if owes := record.Lanes["models"]; owes.Commit != changed || owes.Owed != 1 || owes.Tests != 2 || owes.OldestPass.Commit != passed || !strings.Contains(owes.FirstDue, "only/only.go") {
		t.Errorf("what the lane owes after its yield is kept as %+v; want 1 of its 2 tests owed at %.12s, the oldest pass among them at %.12s", owes, changed, passed)
	}
}
