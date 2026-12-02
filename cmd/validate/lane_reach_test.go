package main

import (
	"errors"
	"maps"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// laneReachFixture builds a self-contained synthetic module tree for cycle-lane
// reach tests so ordinary cmd/validate runs never walk the live checkout
// (SQA-596).
func laneReachFixture(t *testing.T) string {
	t.Helper()
	root, _ := fixtureRepository(t)
	for name, content := range map[string]string{
		"go.mod":                                  "module overgo\n\ngo 1.26\n",
		"internal/latentimage/rotary_joint.go":    "package latentimage\n",
		"internal/latentimage/checkpoint_test.go": "//go:build modeltest\n\npackage latentimage\n\nimport \"testing\"\n\nfunc TestCheckpoint(t *testing.T) { t.Log(\"fixtures/moss/checkpoint.json\") }\n",
		"internal/mediacapability/cap.go":         "package mediacapability\n\nimport _ \"overgo/internal/latentimage\"\n",
		"internal/mediacapability/cap_test.go":    "//go:build modeltest\n\npackage mediacapability\n\nimport \"testing\"\n\nfunc TestCap(t *testing.T) {}\n",
		"internal/seq2seq/seq2seq.go":             "package seq2seq\n",
		"internal/seq2seq/needle_test.go":         "package seq2seq\n\nimport \"testing\"\n\nfunc TestNeedle(t *testing.T) { t.Log(\"fixtures/needle_upstream_calls.json\") }\n",
		"internal/overgodb/store.go":              "package overgodb\n",
		"internal/overgodb/long_test.go":          "//go:build integration\n\npackage overgodb\n\nimport \"testing\"\n\nfunc TestLongStoreLifecycles(t *testing.T) {}\n",
		"internal/audioparity/audio.go":           "package audioparity\n",
		"internal/server/server.go":               "package server\n",
		"fixtures/needle_upstream_calls.json":     "{}\n",
		"fixtures/moss/checkpoint.json":           "{}\n",
		"docs/plan.json":                          "{}\n",
		"docs/sqa_findings.json":                  "{}\n",
	} {
		testutil.WriteTextFile(t, filepath.Join(root, filepath.Dir(name)), filepath.Base(name), content, 0o600)
	}
	return root
}

// TestALaneTestRunsAgainOnlyWhenWhatItReadsChanged holds a close's run of the lanes to each test's own last result
// (lanes-record), read on a fixture tree (SQA-596): a test of the models lane that passed at a commit since which only
// the plan changed is left out, and one since which a file its package reads changed is taken; a failed test, a test
// with no result and a result at a commit whose changes cannot be read are taken; a lane run whole is left out on its
// own pass as a test is.
func TestALaneTestRunsAgainOnlyWhenWhatItReadsChanged(t *testing.T) {
	t.Parallel()
	root := laneReachFixture(t)
	results := map[string]plan.TestResult{
		testKey("./internal/latentimage", "TestQuiet"):      {Commit: "plan-only"},
		testKey("./internal/latentimage", "TestReached"):    {Commit: "moss-changed"},
		testKey("./internal/latentimage", "TestFailed"):     {Commit: "plan-only", Failed: true},
		testKey("./internal/latentimage", "TestUnreadable"): {Commit: "pruned"},
		testKey("", "sequences"):                            {Commit: "plan-only"},
		testKey("", "needle-reference"):                     {Commit: "moss-changed"},
	}
	current := stillCurrent(root, results, func(base string) ([]string, error) {
		switch base {
		case "plan-only":
			return []string{"docs/plan.json"}, nil
		case "moss-changed":
			return []string{"internal/latentimage/rotary_joint.go"}, nil
		}
		return nil, errors.New("unknown revision")
	})
	for test, want := range map[string]bool{"TestQuiet": true, "TestReached": false, "TestFailed": false, "TestUnreadable": false, "TestMissing": false} {
		if got := current("models", "./internal/latentimage", testKey("./internal/latentimage", test)); got != want {
			t.Errorf("the models lane's %s is current: %t; want %t", test, got, want)
		}
	}
	if !current("sequences", "", testKey("", "sequences")) {
		t.Error("the sequences lane, passed at a commit since which only the plan changed, is run again; want it left out")
	}
	if current("model-journey", "", testKey("", "model-journey")) {
		t.Error("the browser lane, with no result kept, is left out; want it run")
	}
}

// TestARepositoryDataFileReachesTheLanesThatReadIt holds a close's lanes to the checks that read a changed data file
// beneath no Go package (lanes-fixtures), read on a fixture tree (SQA-596): a change to
// fixtures/needle_upstream_calls.json runs the needle-reference lane, whose seq2seq tests read it, and neither the
// sequences nor the browser lane; a change to fixtures/moss/checkpoint.json runs the models lane's
// internal/latentimage, whose test reads it, and not internal/mediacapability, which imports latentimage and reads no
// fixture; and a change to the plan and the findings register runs no lane.
func TestARepositoryDataFileReachesTheLanesThatReadIt(t *testing.T) {
	t.Parallel()
	root := laneReachFixture(t)
	needle, moss := "fixtures/needle_upstream_calls.json", "fixtures/moss/checkpoint.json"
	lanes := testcheck.Must(landing.CycleLanesReached(root, map[string][]string{
		"needle-reference": {needle}, "models": {moss}, "sequences": {needle}, "model-journey": {needle, moss},
		"audio": {"docs/plan.json", "docs/sqa_findings.json"},
	}))(t)
	held := map[string][]string{}
	for _, lane := range lanes {
		held[lane.Name] = nil
		for _, arguments := range lane.Each {
			held[lane.Name] = append(held[lane.Name], arguments[len(arguments)-1])
		}
	}
	if _, ran := held["needle-reference"]; !ran {
		t.Errorf("a change to %s runs the lanes %v; want the needle-reference lane", needle, slices.Sorted(maps.Keys(held)))
	}
	if models, ran := held["models"]; !ran || !slices.Contains(models, "./internal/latentimage") || slices.Contains(models, "./internal/mediacapability") {
		t.Errorf("a change to %s runs the models lane's %v (run %t); want internal/latentimage, which reads it, and not internal/mediacapability", moss, models, ran)
	}
	for _, unread := range []string{"sequences", "model-journey", "audio"} {
		if _, ran := held[unread]; ran {
			t.Errorf("the %s lane runs for files none of its packages reads; want it left out", unread)
		}
	}
}

// TestADeletedFixtureRunsItsReaderAgain holds a close's lanes to a fixture deleted since a pass (SQA-415): the
// needle-reference lane's kept pass, at a commit since which only fixtures/needle_upstream_calls.json was deleted while
// its seq2seq test still names it, is not current, so the lane runs again; the deleted file had been in no census of the
// checkout, reached nothing, and left the pass current while the reader failed on the missing file. A deleted file no
// package names leaves the pass current.
func TestADeletedFixtureRunsItsReaderAgain(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	for name, content := range map[string]string{
		"go.mod":                      "module fixture\n\ngo 1.26\n",
		"internal/seq2seq/seq2seq.go": "// Package seq2seq is a fixture.\npackage seq2seq\n",
		"internal/seq2seq/needle_test.go": "package seq2seq\n\nimport \"testing\"\n\n" +
			"func TestNeedle(t *testing.T) { t.Log(\"fixtures/needle_upstream_calls.json\") }\n",
	} {
		testutil.WriteTextFile(t, filepath.Join(root, filepath.Dir(name)), filepath.Base(name), content, 0o600)
	}
	key := testKey("", "needle-reference")
	current := func(deleted string) bool {
		t.Helper()
		since := func(string) ([]string, error) { return []string{deleted}, nil }
		return stillCurrent(root, map[string]plan.TestResult{key: {Commit: "before"}}, since)("needle-reference", "", key)
	}
	if current("fixtures/needle_upstream_calls.json") {
		t.Error("the needle lane's pass, its fixture deleted since while its test names it, is current; want the lane run again")
	}
	if !current("fixtures/unnamed.json") {
		t.Error("the needle lane's pass, a file no package names deleted since, is not current; want it left current")
	}
}
