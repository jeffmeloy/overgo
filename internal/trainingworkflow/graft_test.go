package trainingworkflow

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingdata/trainingdatatest"
)

const synthesisComponentTensor = "model.layers.0.mlp.gate_proj.weight"

func TestCompositeSynthesisUsesComponentSessionLifetimes(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	targetDir, donorDir := filepath.Join(root, "target"), filepath.Join(root, "donor")
	writeSynthesisModel(t, targetDir, 3)
	writeSynthesisModel(t, donorDir, 5)
	target := testcheck.Must(identifyModel(targetDir))(t)
	donor := testcheck.Must(identifyModel(donorDir))(t)
	ranker := testcheck.Must(composition.TrainProposalRanker(nil, nil, nil))(t)
	// The donor's matching component is the one candidate; retrieval is not
	// what this test holds.
	candidates := []composition.BridgeCandidate{{Donor: donor, Component: synthesisComponentTensor}}
	proposal := testcheck.Must(composition.NewBridgeProposal(target, candidates, ranker,
		"go test ./internal/trainingworkflow -run '^TestCompositeSynthesisUsesComponentSessionLifetimes$' -count=1",
		"bridge requires measured held-out evidence"))(t)
	store := overgodbtest.Create(t, filepath.Join(root, "repodb"))
	rankerContent, _ := ranker.Content()
	proposalContent, _ := proposal.Content()
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "fixture/component-proposal", Contents: []artifact.Content{rankerContent, proposalContent},
		Artifacts: []artifact.Descriptor{{ID: target}, {ID: donor}},
		Lineage:   append(ranker.Lineage(), proposal.Lineage()...),
	}); err != nil {
		t.Fatal(err)
	}
	derivation := testutil.ArtifactID(t, artifact.KindEvidence, "synthesis decider")
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "fixture/synthesis-decider",
		Artifacts: []artifact.Descriptor{{ID: derivation}}}); err != nil {
		t.Fatal(err)
	}
	decider := recipe.Decider{CodeCommit: strings.Repeat("a", 40), Derivation: derivation}
	config := GraftConfig{
		TargetDir: targetDir, DonorDir: donorDir, GraftLayer: -1, DonorLayer: -1,
		Seeds: []int64{7}, Steps: 1, BaseLR: 0.01, Momentum: 0.9,
		Train: [][]int{{1, 2, 3, 4}, {2, 3, 4, 1}}, HeldOut: []int{1, 3, 2, 4},
	}
	raw := testcheck.Must(json.Marshal(config.Train))(t)
	trainingdatatest.Raw(t, store.DataRoots().Store, raw)
	source := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, raw))(t)
	testcheck.NoError(t, config.BindWindows(SessionAuthority{use: testcheck.Must(loadInputUse(t.Context(), store, source))(t)}))
	outcome := testcheck.Must(SynthesizeBridge(store, proposal, config, decider))(t)
	want := recipe.DecisionRefused
	if outcome.Result.Ship {
		want = recipe.DecisionAccepted
	}
	// The decision is bound to the proposal and its decider, and durable: the store gives back the decision it holds.
	if outcome.Decision.Subject != proposal.ID || outcome.Decision.Decider != decider {
		t.Fatalf("decision binding = %+v, want the proposal %s and decider %+v", outcome.Decision, proposal.ID, decider)
	}
	stored, found, err := artifact.ReadContent(t.Context(), store, outcome.Decision.ID)
	if err != nil || !found {
		t.Fatalf("the decision %s is not in the store: found=%t err=%v", outcome.Decision.ID, found, err)
	}
	if parsed, err := recipe.ParseDecision(stored.Data); err != nil || parsed.ID != outcome.Decision.ID {
		t.Fatalf("the stored decision reads back as %+v (%v), want %s", parsed, err, outcome.Decision.ID)
	}
	if outcome.Decision.Outcome != want || outcome.Record.TrainingPlan != outcome.Result.Recipe ||
		outcome.Record.Parents[0] != target || outcome.Result.DonorTensor != synthesisComponentTensor ||
		outcome.Result.SessionPlan.Identity.Kind() != artifact.KindProfile ||
		len(outcome.Result.SessionPlan.Components) != 2 ||
		outcome.Result.SessionPlan.Components[0].Model != donor ||
		outcome.Result.SessionPlan.Components[0].Session != recipe.SessionRequest ||
		outcome.Result.SessionPlan.Components[1].Model != target ||
		outcome.Result.SessionPlan.Components[1].Session != recipe.SessionCapacity {
		t.Fatalf("outcome=%+v", outcome)
	}
	if bridge := outcome.Result.Outcomes[0].Bridge; bridge == nil || bridge.Snapshot().Step != 1 {
		t.Fatalf("seed outcome carries bridge %v, want the one-step trained bridge its checkpoint publishes", bridge)
	}
	if _, found, err := artifact.ReadContent(t.Context(), store, outcome.Result.Recipe); err != nil || !found {
		t.Fatalf("compiled recipe absent: found=%t err=%v", found, err)
	}
	if _, found, err := artifact.ReadContent(t.Context(), store, outcome.Result.SessionPlan.Identity); err != nil || !found {
		t.Fatalf("component session evidence absent: found=%t err=%v", found, err)
	}
}

func TestComponentSynthesisLoadsOnlySelectedDonor(t *testing.T) {
	t.Parallel()
	directory := filepath.Join(t.TempDir(), "donor")
	writeSynthesisModel(t, directory, 11)
	component := testcheck.Must(loadDonorComponent(directory, -1, synthesisComponentTensor))(t)
	retained := len(component.gate) + len(component.up) + len(component.down)
	source := testcheck.Must(safetensors.OpenSource(directory))(t)
	defer source.Close()
	all := 0
	for _, tensor := range source.Tensors {
		all += int(tensor.Elements())
	}
	if component.gateName != synthesisComponentTensor || component.upName == "" || component.downName == "" ||
		len(component.gate) == 0 || len(component.up) == 0 || len(component.down) == 0 || retained >= all {
		t.Fatalf("selected donor = names %q/%q/%q geometry %dx%d retained %d of %d",
			component.gateName, component.upName, component.downName,
			component.hidden, component.intermediate, retained, all)
	}
}

func writeSynthesisModel(t *testing.T, directory string, seed int64) {
	t.Helper()
	weights, shapes := testutil.DenseCausalWeights(t, testutil.DenseCausalSpec{
		Vocab: 8, Hidden: 8, Heads: 2, HeadDim: 4, KVHeads: 1, Intermediate: 16, Layers: 1, Seed: seed,
	})
	writeModel(t, directory, weights, shapes)
}
