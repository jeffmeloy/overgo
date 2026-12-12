package main

import (
	"errors"
	"path/filepath"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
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
		"internal/seq2seq/needle_test.go":         "//go:build modeltest\n\npackage seq2seq\n\nimport \"testing\"\n\nfunc TestNeedle(t *testing.T) { t.Log(\"fixtures/needle_upstream_calls.json\") }\n",
		"internal/overgodb/store.go":              "package overgodb\n",
		"internal/overgodb/long_test.go":          "//go:build integration\n\npackage overgodb\n\nimport \"testing\"\n\nfunc TestLongStoreLifecycles(t *testing.T) {}\n",
		"internal/audioparity/audio.go":           "package audioparity\n",
		"internal/server/server.go":               "package server\n",
		"cmd/server/main.go":                      "package main\n\nfunc main() {}\n",
		"fixtures/needle_upstream_calls.json":     "{}\n",
		"fixtures/moss/checkpoint.json":           "{}\n",
		"docs/plan.json":                          "{}\n",
		"docs/sqa_findings.json":                  "{}\n",
	} {
		testcheck.WriteTextFile(t, filepath.Join(root, filepath.Dir(name)), filepath.Base(name), content, 0o600)
	}
	return root
}

// dataAt is a data root whose digest is digest, as the one rule reads it (landing.StillHolds).
func dataAt(digest string) func() (string, error) {
	return func() (string, error) { return digest, nil }
}

// TestALaneTestRunsAgainOnlyWhenWhatItReadsChanged holds a close's run of the
// lanes to each test's own last result and external data identity
// (lanes-record, SQA-631): a result of the models lane kept at a commit since
// which only the plan changed with matching external data still holds, a
// failure as a pass (SQA-679: the failure stands, and the rule over passes
// takes it, being no pass); one whose code or external data changed, that has
// no result, or that cannot be diffed does not; a lane run whole follows the
// same rule.
func TestALaneTestRunsAgainOnlyWhenWhatItReadsChanged(t *testing.T) {
	t.Parallel()
	root := laneReachFixture(t)
	const digest = "sha256:current"
	results := map[string]plan.TestResult{
		testKey("./internal/latentimage", "TestQuiet"):      {Commit: "plan-only", DataDigest: digest},
		testKey("./internal/latentimage", "TestStaleData"):  {Commit: "plan-only", DataDigest: "sha256:older"},
		testKey("./internal/latentimage", "TestReached"):    {Commit: "moss-changed", DataDigest: digest},
		testKey("./internal/latentimage", "TestFailed"):     {Commit: "plan-only", DataDigest: digest, Failed: true},
		testKey("./internal/latentimage", "TestUnreadable"): {Commit: "pruned", DataDigest: digest},
		testKey("", "model-journey"):                        {Commit: "plan-only", DataDigest: digest},
	}
	current := landing.StillHolds(t.Context(), root, results, dataAt(digest), func(base string) ([]string, error) {
		switch base {
		case "plan-only":
			return []string{"docs/plan.json"}, nil
		case "moss-changed":
			return []string{"internal/latentimage/rotary_joint.go"}, nil
		}
		return nil, errors.New("unknown revision")
	}, nil, nil)
	for test, want := range map[string]bool{
		"TestQuiet": true, "TestStaleData": false, "TestReached": false,
		"TestFailed": true, "TestUnreadable": false, "TestMissing": false,
	} {
		if got, _ := current("models", "./internal/latentimage", testKey("./internal/latentimage", test)); got != want {
			t.Errorf("the models lane's %s holds: %t; want %t", test, got, want)
		}
	}
	if held, _ := current("model-journey", "", testKey("", "model-journey")); !held {
		t.Error("model-journey, passed at a commit since which only the plan changed with matching data digest, is run again; want it left out")
	}
	// Changing external data invalidates the whole-lane pass even with no code diff.
	stale := landing.StillHolds(t.Context(), root, results, dataAt("sha256:changed"), func(string) ([]string, error) {
		return []string{"docs/plan.json"}, nil
	}, nil, nil)
	if held, _ := stale("model-journey", "", testKey("", "model-journey")); held {
		t.Error("model-journey stayed current after external data digest changed; want it run again")
	}
}

// TestARepositoryDataFileReachesTheLanesThatReadIt holds a close's lanes to
// the checks that read a changed data file beneath no Go package
// (lanes-fixtures), read on a fixture tree (SQA-596, SQA-631): a change to
// fixtures/needle_upstream_calls.json reaches models' ./internal/seq2seq, a
// change to fixtures/moss/checkpoint.json reaches models' ./internal/latentimage
// and not ./internal/mediacapability, and neither reaches model-journey.
func TestARepositoryDataFileReachesTheLanesThatReadIt(t *testing.T) {
	t.Parallel()
	root := laneReachFixture(t)
	needle, moss := "fixtures/needle_upstream_calls.json", "fixtures/moss/checkpoint.json"
	since := func(string) ([]string, error) { return []string{needle, moss}, nil }
	results := map[string]plan.TestResult{}
	for _, kept := range []string{testKey("./internal/seq2seq", "TestNeedle"), testKey("./internal/latentimage", "TestCheckpoint"),
		testKey("./internal/mediacapability", "TestCap"), testKey("", "model-journey")} {
		results[kept] = plan.TestResult{Commit: "before"}
	}
	current := landing.StillHolds(t.Context(), root, results, dataAt(""), since, nil, nil)
	for _, check := range []struct {
		pkg, test string
		current   bool
	}{{"./internal/seq2seq", "TestNeedle", false}, {"./internal/latentimage", "TestCheckpoint", false}, {"./internal/mediacapability", "TestCap", true}} {
		if got, _ := current("models", check.pkg, testKey(check.pkg, check.test)); got != check.current {
			t.Errorf("after a change to %s and %s, models' %s %s is current: %t, want %t", needle, moss, check.pkg, check.test, got, check.current)
		}
	}
	if held, _ := current("model-journey", "", testKey("", "model-journey")); !held {
		t.Error("model-journey's pass is not current after fixtures none of its packages reads changed; want it left current")
	}
}

// TestADeletedFixtureRunsItsReaderAgain holds a close's lanes to a fixture
// deleted since a pass (SQA-415): seq2seq's pass in models is not current when
// fixtures/needle_upstream_calls.json was deleted while its test still names
// it, and stays current when an unnamed file was deleted.
func TestADeletedFixtureRunsItsReaderAgain(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	for name, content := range map[string]string{
		"go.mod":                      "module fixture\n\ngo 1.26\n",
		"internal/seq2seq/seq2seq.go": "// Package seq2seq is a fixture.\npackage seq2seq\n",
		"internal/seq2seq/needle_test.go": "//go:build modeltest\n\npackage seq2seq\n\nimport \"testing\"\n\n" +
			"func TestNeedle(t *testing.T) { t.Log(\"fixtures/needle_upstream_calls.json\") }\n",
	} {
		testcheck.WriteTextFile(t, filepath.Join(root, filepath.Dir(name)), filepath.Base(name), content, 0o600)
	}
	key := testKey("./internal/seq2seq", "TestNeedle")
	current := func(deleted string) bool {
		t.Helper()
		since := func(string) ([]string, error) { return []string{deleted}, nil }
		held, _ := landing.StillHolds(t.Context(), root, map[string]plan.TestResult{key: {Commit: "before"}}, dataAt(""), since, nil, nil)("models", "./internal/seq2seq", key)
		return held
	}
	if current("fixtures/needle_upstream_calls.json") {
		t.Error("seq2seq's pass, its fixture deleted since while its test names it, is current; want it run again")
	}
	if !current("fixtures/unnamed.json") {
		t.Error("seq2seq's pass, a file no package names deleted since, is not current; want it left current")
	}
}
