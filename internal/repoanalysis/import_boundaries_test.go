package repoanalysis

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// TestAnImportAcrossABoundaryIsRefusedWithItsChain holds the boundaries of the module's import graph (freeClosures and
// the three beside them) to a fixture that breaks each once and comes near each once, and to the tree.
//   - a breach is said with every import from the bounded package to the one it must not reach, so the edit is in the refusal
//   - a closure with tests opens with the package's own tests' imports, under any build, and takes in no other package's tests
//   - a closure without tests is not broken by a test, nor the study package's importers by one
//   - a file no build takes and a package the tree does not hold break nothing
//   - the tree holds every boundary, read from the files the rules stage reads when a change moves the import graph
func TestAnImportAcrossABoundaryIsRefusedWithItsChain(t *testing.T) {
	t.Parallel()
	imports := func(name string, imported ...string) string {
		source := "package " + name + "\n"
		for _, importPath := range imported {
			source += "\nimport _ \"overgo/" + importPath + "\"\n"
		}
		return source
	}
	files := map[string]string{
		// A kernel test reaches a run record through a helper, and a tagged device test reaches a model.
		"internal/cuda/kernel/kernel.go":           imports("kernel"),
		"internal/cuda/kernel/kernel_test.go":      imports("kernel", "internal/helper"),
		"internal/helper/helper.go":                imports("helper", "internal/runrecord"),
		"internal/helper/helper_test.go":           imports("helper", "internal/sampling"),
		"internal/cuda/device/device_cuda_test.go": "//go:build cudatest\n\n" + imports("device_test", "internal/model"),
		"internal/cuda/device/generate.go":         "//go:build ignore\n\n" + imports("main", "internal/latentvideo"),
		// The model reaches the helper, whose own test alone imports the sampler.
		"internal/model/model.go": imports("model", "internal/helper"),
		// The lane runner's production reaches the media package, and its test the runtime.
		"internal/lanerunner/runner.go":      imports("lanerunner", "internal/frames"),
		"internal/frames/frames.go":          imports("frames", "internal/media"),
		"internal/lanerunner/runner_test.go": imports("lanerunner", "internal/inference"),
		// The checks' helper reaches the rounding home and one package more.
		"internal/testcheck/check.go": imports("testcheck", "internal/roundoff", "internal/helper"),
		// The model opener holds no runtime.
		"internal/modelcli/open.go": imports("modelcli"),
		// A third command imports the study package, and a test of a fourth.
		"cmd/evaluate/main.go":        imports("main", "internal/pilot"),
		"cmd/third/main.go":           imports("main", "internal/pilot"),
		"cmd/fourth/main.go":          imports("main"),
		"cmd/fourth/main_test.go":     imports("main", "internal/pilot"),
		"internal/pilot/pilot.go":     imports("pilot"),
		"internal/sampling/sample.go": imports("sampling"),
	}
	got := brokenBoundaries(testcheck.Must(testLayers(fixtureSnapshot(t, files)))(t))
	want := []string{
		"cmd/third imports internal/pilot: no command but the study's own may reach the study code",
		"internal/cuda/device imports internal/model imports internal/helper imports internal/runrecord: a change to a run record, a sampler, a model or a command helper would run the kernel packages' cuda lane (SQA-588)",
		"internal/cuda/device imports internal/model: a change to a run record, a sampler, a model or a command helper would run the kernel packages' cuda lane (SQA-588)",
		"internal/cuda/kernel imports internal/helper imports internal/runrecord: a change to a run record, a sampler, a model or a command helper would run the kernel packages' cuda lane (SQA-588)",
		"internal/lanerunner imports internal/frames imports internal/media: a change to the model under test would rebuild the lane runner and interrupt a pinned sweep",
		"internal/modelcli no longer imports internal/inference: the model opener lost the runtime the generic commands leave to it",
		"internal/testcheck imports internal/helper imports internal/runrecord: every test's checks would import the module",
		"internal/testcheck imports internal/helper: every test's checks would import the module",
	}
	if !slices.Equal(got, want) {
		t.Fatalf("the fixture's broken boundaries are\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}

	packages := testcheck.Must(testLayers(testcheck.Must(gosyntax.DiscoverGo(checkoutRoot, "cmd", "internal"))(t)))(t)
	if packages[modelOpener] == nil {
		t.Fatalf("the tree's %d packages hold no %s, so its boundaries were read from nothing", len(packages), modelOpener)
	}
	if broken := brokenBoundaries(packages); len(broken) != 0 {
		t.Errorf("the tree breaks its import boundaries:\n%s", strings.Join(broken, "\n"))
	}
}
