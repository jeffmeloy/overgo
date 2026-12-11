package landing

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheModelLanesRunEachPackageAlone holds the re-test's model lanes to running their packages one by one, each alone
// with the lanes' flags and tags (lanes-turns): beside the models lane run as one, a commit was refused for memory and
// its lanes waited the lane's hours.
func TestTheModelLanesRunEachPackageAlone(t *testing.T) {
	t.Parallel()
	fixture := t.TempDir()
	for _, rel := range []string{"internal/alpha/alpha_model_test.go", "internal/beta/beta_model_test.go"} {
		full := filepath.Join(fixture, filepath.FromSlash(rel))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(full), 0o755))
		testcheck.NoError(t, os.WriteFile(full, []byte("//go:build modeltest\n\npackage fixture\n\nimport \"testing\"\n\nfunc TestModel(t *testing.T) {}\n"), 0o644))
	}
	modelPackagesRunAlone(t, testcheck.Must(RetestLanes(t.Context(), fixture))(t), testcheck.Must(modelsLanePackages(fixture))(t))
}

// modelPackagesRunAlone holds the re-test's model lanes, on the card and on the host, to running every package with a
// test file behind CycleTags, each alone, with the lanes' flags and tags.
func modelPackagesRunAlone(t *testing.T, cycle []CycleLane, packages []string) {
	t.Helper()
	ran := map[string][]string{}
	for _, lane := range cycle {
		if lane.Name != "models" && lane.Name != "models-host" {
			continue
		}
		for _, pkg := range lane.Packages {
			ran[pkg] = lane.Run(pkg, "")
		}
	}
	if len(packages) == 0 || len(ran) != len(packages) {
		t.Fatalf("the model lanes run %d packages one by one; want the %d with tagged tests", len(ran), len(packages))
	}
	for _, pkg := range packages {
		arguments := ran[pkg]
		if len(arguments) == 0 || arguments[0] != "test" || !slices.Contains(arguments, CycleTags) || !slices.Contains(arguments, "-count=1") ||
			slices.ContainsFunc(packages, func(other string) bool { return other != pkg && slices.Contains(arguments, other) }) {
			t.Errorf("the model lanes run %s as %q; want it alone with the lanes' flags and tags", pkg, arguments)
		}
	}
}
