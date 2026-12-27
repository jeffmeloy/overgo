package landing

import (
	"bytes"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// Scheduling, the gate and the check for a complete sweep must agree on
// ownership, including when a broken constraint would hide a required test.
func TestLaneSelectionUsesSharedScheduling(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const pkg = "./a"
	const source = "package a\nimport \"testing\"\nfunc TestVisible(t *testing.T) {}\nfunc TestFirstOnly(t *testing.T) {}\n"
	writeModule(t, root, map[string]string{
		"go.mod":         "module example.org/fixture\n\ngo 1.26\n",
		"a/a.go":         "package a\n",
		"a/a_test.go":    "//go:build device\n\n" + source,
		"a/host_test.go": "package a\nimport \"testing\"\nfunc TestHost(t *testing.T) {}\n",
	})
	first := CycleLane{Name: "first", Tags: "device", TestPrefix: "TestFirst", Packages: []string{pkg}}
	candidate := lane{name: "second", tags: "device", packages: first.Packages, ahead: []CycleLane{first}}
	cycle := candidate.cycle(retestRun)
	gate := &landing{Options: Options{Repo: root}}
	var log bytes.Buffer
	var seen []string
	current := func(lane, path, key string) bool {
		if path != pkg || lane != candidate.name {
			t.Fatalf("unexpected test %s %s", lane, path)
		}
		seen = append(seen, key)
		return false
	}
	names := testcheck.Must(cycle.Tests(root, pkg))(t)
	selected := testcheck.Must(gate.reachedTests(candidate, first.Packages, current))(t)
	err := LanesPassedAt(&log, root, []CycleLane{cycle}, "base", current)
	key := plan.PassedTest("example.org/fixture/a", "TestVisible")
	if err == nil || !slices.Equal(names, []string{"TestVisible"}) || !slices.Equal(selected[pkg], names) || !slices.Equal(seen, []string{key, key}) {
		t.Fatalf("selected %v, scheduled %v, keys %v: %v", selected, names, seen, err)
	}
	writeModule(t, root, map[string]string{"a/broken_test.go": "//go:build device &&\n\npackage a\n"})
	if _, err := cycle.Tests(root, pkg); err == nil {
		t.Error("scheduler silently omitted a broken test file")
	}
	if _, err := gate.reachedTests(candidate, first.Packages, current); err == nil {
		t.Error("gate silently omitted a broken test file")
	}
	log.Reset()
	if err := LanesPassedAt(&log, root, []CycleLane{cycle}, "base", func(string, string, string) bool { return true }); err == nil || !strings.Contains(log.String(), "broken_test.go") {
		t.Fatalf("credited incomplete inventory: %v %s", err, log.String())
	}
}
