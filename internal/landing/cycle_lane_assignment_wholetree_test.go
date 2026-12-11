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
	modelPackagesRunAlone(t, testcheck.Must(RetestLanes(t.Context(), repo))(t), pkgs)
}
