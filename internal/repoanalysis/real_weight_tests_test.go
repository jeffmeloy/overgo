package repoanalysis

import (
	"slices"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// TestOnlyANumericCheckLoadsRealWeights refuses new real-weight loads and
// tests that lose their last reason to use them. Editing an existing test to
// reuse its inputs does not introduce a load.
func TestOnlyANumericCheckLoadsRealWeights(t *testing.T) {
	t.Parallel()
	tree := fixtureSnapshot(t, plantedRealWeightFiles())
	census := testcheck.Must(realWeightCensus(tree))(t)
	got := map[string][]string{}
	for _, test := range census {
		got[test.Name] = test.Reasons
	}
	want := map[string][]string{
		"TestPlumbing":        nil,
		"TestParity":          {reasonReference},
		"TestOnTheCard":       {reasonDevice},
		"TestTheCardsLedger":  {reasonDevice},
		"TestTheCardsCounts":  {reasonDevice},
		"TestTheCardsUploads": {reasonDevice},
		"TestThroughAHelper":  nil,
		"TestTheCommand":      {reasonIntegration},
		"TestResolvedModels":  {reasonReference},
		"TestIntegrationFile": {reasonIntegration},
		"TestUntagged":        nil,
	}
	for name, reasons := range want {
		if found, inCensus := got[name]; !inCensus || !slices.Equal(found, reasons) {
			t.Errorf("planted %s: in the census %t with reasons %v; want %v", name, inCensus, found, reasons)
		}
	}
	if _, inCensus := got["TestNoLoad"]; inCensus {
		t.Error("planted TestNoLoad is in the census; it opens no weights")
	}
	refused := testcheck.Map(testcheck.Must(unjustifiedLoads(gosyntax.Snapshot{}, tree))(t), func(test realWeightTest) string { return test.Name })
	if slices.Sort(refused); !slices.Equal(refused, []string{"TestPlumbing", "TestThroughAHelper"}) {
		t.Errorf("planted refusals %v; want TestPlumbing and TestThroughAHelper (TestUntagged cannot open the live root)", refused)
	}
}

// TestARequalifiedNameLeavesARealWeightTestUntouched distinguishes edits to
// setup, and one test that replaces two, from a new load, a changed model or
// loss of the reference check.
func TestARequalifiedNameLeavesARealWeightTestUntouched(t *testing.T) {
	t.Parallel()
	snapshot := func(body string) gosyntax.Snapshot {
		return fixtureSnapshot(t, map[string]string{"internal/p/load_model_test.go": "//go:build modeltest\n\npackage p\n" + body})
	}
	base := snapshot(`
func TestMoves(t *testing.T) { open(modeltest.GGUF(t, "a"), old.Options{}) }
func TestReuse(t *testing.T) { identify(modeltest.Directory(t, "m"), nil) }
func TestEdits(t *testing.T) { open(modeltest.GGUF(t, "c")) }
func TestTwice(t *testing.T) { open(modeltest.GGUF(t, "a")) }
func TestOneBlock(t *testing.T) { open(modeltest.GGUF(t, "g")) }
func TestOtherBlock(t *testing.T) { open(modeltest.GGUF(t, "g")) }
func TestLost(t *testing.T) { load(t); compare(testcheck.FixturePath(t, "fixtures/m.json")) }
func load(t *testing.T) { open(modeltest.GGUF(t, "m")) }
func TestFirstHalf(t *testing.T) { open(modeltest.GGUF(t, "h")) }
func TestSecondHalf(t *testing.T) { open(modeltest.GGUF(t, "h")) }
func TestDropsBesideAFold(t *testing.T) { open(modeltest.GGUF(t, "h")); compare(testcheck.FixturePath(t, "fixtures/h.json")) }
func TestNarrow(t *testing.T) { open(modeltest.GGUF(t, "w")) }
`)
	candidate := snapshot(`
func TestMoves(t *testing.T) { open(modeltest.GGUF(t, "a"), moved.Options{}) }
func TestReuse(t *testing.T) { identify(modeltest.Directory(t, "m"), memo.Identify) }
func TestEdits(t *testing.T) { open(modeltest.GGUF(t, "b")) }
func TestTwice(t *testing.T) { open(modeltest.GGUF(t, "a")); open(modeltest.GGUF(t, "a")) }
func TestEveryBlock(t *testing.T) { open(modeltest.GGUF(t, "g")) }
func TestLost(t *testing.T) { load(t) }
func TestNew(t *testing.T) { load(t) }
func load(t *testing.T) { open(modeltest.GGUF(t, "m")) }
func TestBothHalves(t *testing.T) { open(modeltest.GGUF(t, "h")) }
func TestDropsBesideAFold(t *testing.T) { open(modeltest.GGUF(t, "h")) }
func TestWider(t *testing.T) { open(modeltest.GGUF(t, "w")); open(modeltest.GGUF(t, "z")) }
func TestNarrowRenamed(t *testing.T) { open(modeltest.GGUF(t, "w")) }
`)
	refused := testcheck.Must(unjustifiedLoads(base, candidate))(t)
	names := testcheck.Map(refused, func(test realWeightTest) string { return test.Name })
	slices.Sort(names)
	if !slices.Equal(names, []string{"TestDropsBesideAFold", "TestEdits", "TestLost", "TestNew", "TestTwice", "TestWider"}) {
		t.Fatalf("new loads without a reason = %v", names)
	}
}

// plantedRealWeightFiles are test files the census's recognition is held to.
func plantedRealWeightFiles() map[string]string {
	return map[string]string{
		"internal/planted/plumbing_model_test.go": `//go:build modeltest

package planted

func TestPlumbing(t *testing.T)       { open(modeltest.GGUF(t, "qwen2")) }
func TestParity(t *testing.T)         { open(modeltest.Directory(t, "m")); compare(testcheck.FixturePath(t, "fixtures/m.json")) }
func TestOnTheCard(t *testing.T)      { open(modeltest.GGUF(t, "qwen2"), OpenOptions{DeviceOrdinal: 0}) }
func TestTheCardsLedger(t *testing.T) { open(modeltest.GGUF(t, "qwen2")); peak(worker.MemoryStats()) }
func TestTheCardsCounts(t *testing.T) { open(modeltest.GGUF(t, "qwen2")); launches(worker.ExecutionStats()) }
func TestTheCardsUploads(t *testing.T) {
	open(modeltest.Directory(t, "m"))
	copied(testcheck.Must(session.Stats())(t).Execution.HostToDeviceBytes)
}
func TestThroughAHelper(t *testing.T) { load(t) }
func load(t *testing.T)               { overgodbtest.StageModel(t, roots, "m") }
func TestTheCommand(t *testing.T)     { load(t); processcontrol.CombinedOutput(ctx, command) }
func TestResolvedModels(t *testing.T) {
	roots, _ := dataroot.Resolve()
	open(roots.Models, roots.References())
}
func TestNoLoad(t *testing.T) { roots, _ := dataroot.Resolve(); read(roots.Datasets) }
`,
		"internal/planted/lane_test.go": `//go:build integration

package planted

func TestIntegrationFile(t *testing.T) { open(modeltest.GGUF(t, "qwen2")) }
`,
		"internal/planted/untagged_test.go": `package planted

func TestUntagged(t *testing.T) { open(modeltest.GGUF(t, "qwen2")) }
`,
	}
}
