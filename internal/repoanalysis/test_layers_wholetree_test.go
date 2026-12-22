//go:build wholetree

package repoanalysis

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestNoTestImportsAboveItsLayer holds each package's external tests to importing no package above it
// (testsAboveTheirLayer), each test that exercises a higher layer living in that layer's package (SQA-765). go test
// builds a package's tests with every package they import and keeps their pass until one changes: internal/overgodb's
// catalog-retention tests imported internal/modelrecipe and internal/dataset, 30 packages its own 12 do not reach, so
// the models-host lane ran TestLongStoreLifecycles again for 5 minutes on commits that changed none of them, and
// eight more packages' tests took in 11 to 67 packages from above. The layers are the import graph's own, so no list
// is kept: a fixture pins a test of a low package importing one above it, directly or through a helper, as refused,
// and one importing a package beside it or its own helper as held.
func TestNoTestImportsAboveItsLayer(t *testing.T) {
	t.Parallel()
	files := map[string]string{
		"internal/low/low.go":                 "package low\n",
		"internal/low/low_test.go":            "package low_test\n\nimport (\n\t_ \"overgo/internal/beside\"\n\t_ \"overgo/internal/low/lowtest\"\n)\n",
		"internal/low/lowtest/lowtest.go":     "package lowtest\n\nimport _ \"overgo/internal/low\"\n",
		"internal/beside/beside.go":           "package beside\n",
		"internal/high/high.go":               "package high\n\nimport _ \"overgo/internal/low\"\n",
		"internal/high/high_test.go":          "package high_test\n\nimport _ \"overgo/internal/higher/highertest\"\n",
		"internal/higher/higher.go":           "package higher\n\nimport _ \"overgo/internal/high\"\n",
		"internal/higher/highertest/ht.go":    "package highertest\n\nimport _ \"overgo/internal/higher\"\n",
		"internal/beside/beside_test.go":      "package beside_test\n\nimport _ \"overgo/internal/high\"\n",
		"internal/low/generate_ignored.go":    "//go:build ignore\n\npackage main\n\nimport _ \"overgo/internal/high\"\n",
		"internal/low/testdata/fixture.go":    "package fixture\n\nimport _ \"overgo/internal/high\"\n",
		"internal/low/upward_cuda_test.go":    "//go:build cudatest\n\npackage low_test\n\nimport _ \"overgo/internal/high\"\n",
		"cmd/tool/main.go":                    "package main\n\nimport _ \"overgo/internal/higher\"\n",
		"internal/high/high_internal_test.go": "package high\n\nimport _ \"overgo/internal/beside\"\n",
	}
	got := testsAboveTheirLayer(testcheck.Must(testLayers(fixtureSnapshot(t, files)))(t))
	want := []string{
		"overgo/internal/high's external tests import overgo/internal/higher/highertest, which reaches overgo/internal/higher above it",
		"overgo/internal/low's external tests import overgo/internal/high, which reaches overgo/internal/high above it",
	}
	if !slices.Equal(got, want) {
		t.Fatalf("the fixture's tests above their layer are\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}
