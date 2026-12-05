//go:build wholetree

package landing

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestRealTreeCycleLaneAssignmentAndPerPackageModels holds the live repository's
// cycle-lane discovery in the whole-tree invariants suite (SQA-606, SQA-631) so
// ordinary internal/landing tests never walk internal/ and cmd/ and replay from
// Go's cache on unrelated edits.
func TestRealTreeCycleLaneAssignmentAndPerPackageModels(t *testing.T) {
	t.Parallel()
	repo := testcheck.RepoRoot(t)
	pkgs := testcheck.Must(modelsLanePackages(repo))(t)
	if len(pkgs) == 0 {
		t.Fatal("modelsLanePackages discovered no packages in the live repository")
	}
	for _, mustInclude := range []string{"./internal/audioparity", "./internal/overgodb", "./internal/seq2seq"} {
		if !slices.Contains(pkgs, mustInclude) {
			t.Fatalf("modelsLanePackages omitted %s: %v", mustInclude, pkgs)
		}
	}
	cycle := CycleLanes(repo)
	at := slices.IndexFunc(cycle, func(c CycleLane) bool { return c.Name == "models" })
	if at < 0 {
		t.Fatal("CycleLanes missing models")
	}
	models := cycle[at]
	if len(models.Each) != len(pkgs) {
		t.Fatalf("the models lane runs %d packages one by one; want its %d", len(models.Each), len(pkgs))
	}
	for position, arguments := range models.Each {
		if arguments[0] != "test" || !slices.Contains(arguments, CycleTags) || !slices.Contains(arguments, "-count=1") || arguments[len(arguments)-1] != pkgs[position] ||
			slices.ContainsFunc(pkgs, func(other string) bool { return other != pkgs[position] && slices.Contains(arguments, other) }) {
			t.Errorf("the models lane runs %s as %q; want it alone with the lane's flags and tags", pkgs[position], arguments)
		}
	}
}
