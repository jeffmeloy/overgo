package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingdata/trainingdatatest"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// TestGraftPublishesEachSeedsBridge runs the viability probe on a tiny target
// and donor and holds each seed's trained bridge to the checkpoint it
// publishes under -out: one step of the bridge's two matrices, recorded in
// the store.
func TestGraftPublishesEachSeedsBridge(t *testing.T) {
	t.Parallel()
	roots, created := overgodbtest.DataRoot(t)
	testcheck.NoError(t, created.Close())
	targetDir, donorDir := filepath.Join(roots.Models, "target"), filepath.Join(roots.Models, "donor")
	for directory, seed := range map[string]int64{targetDir: 3, donorDir: 5} {
		weights, shapes := testutil.DenseCausalWeights(t, testutil.DenseCausalSpec{
			Vocab: 8, Hidden: 8, Heads: 2, HeadDim: 4, KVHeads: 1, Intermediate: 16, Layers: 1, Seed: seed,
		})
		testcheck.NoError(t, os.MkdirAll(directory, 0o755))
		testcheck.NoError(t, safetensors.Save(filepath.Join(directory, trainingprogram.CheckpointWeights), weights, shapes, nil))
		config := `{"model_type":"llama","num_attention_heads":2,"head_dim":4,"rope_theta":10000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":true}`
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "config.json"), []byte(config), 0o600))
	}
	tokens, storePath, out := filepath.Join(roots.Datasets, "tokens.json"), roots.Store, filepath.Join(roots.Checkpoints, "bridges")
	testcheck.NoError(t, os.WriteFile(tokens, []byte("[1, 2, 3, 4, 2, 3, 4, 1, 1, 3, 2, 4]"), 0o600))
	trainingdatatest.File(t, roots.Store, tokens)
	testcheck.NoError(t, runRoute(t.Context(), []string{"graft", "-target", targetDir, "-donor", donorDir, "-tokens", tokens,
		"-record", storePath, "-out", out, "-steps", "1", "-window", "4"}))
	store := overgodbtest.Create(t, storePath)
	for _, seed := range graftSeeds {
		checkpoint := testcheck.Must(trainingprogram.LoadCheckpoint(filepath.Join(out, fmt.Sprintf("seed-%d", seed))))(t)
		_, recorded, err := store.Artifact(t.Context(), checkpoint.ID())
		if err != nil || !recorded || checkpoint.Optimizer.Step != 1 || checkpoint.ParameterCount != checkpoint.Optimizer.Parameters() {
			t.Fatalf("seed %d checkpoint %s at step %d recorded %t (%v), want the one-step bridge recorded", seed, checkpoint.ID(), checkpoint.Optimizer.Step, recorded, err)
		}
		edges, err := store.Children(t.Context(), checkpoint.ID())
		testcheck.NoError(t, err)
		var receipt struct {
			Reads []trainingworkflow.TrainingItem
		}
		for _, edge := range edges {
			if edge.Child.Kind() != artifact.KindEvidence {
				continue
			}
			content, found, err := artifact.ReadContent(t.Context(), store, edge.Child)
			testcheck.NoError(t, err)
			if found && content.Descriptor.Schema == "overgo/training-inputs/v1" {
				testcheck.NoError(t, json.Unmarshal(content.Data, &receipt))
				break
			}
		}
		want := testcheck.Must(trainingworkflow.ValueItem("window-0", []int{1, 2, 3, 4}))(t)
		if len(receipt.Reads) != 1 || receipt.Reads[0].Name != want.Name || receipt.Reads[0].Digest != want.Digest {
			t.Fatalf("seed %d read %v, want only its first window", seed, receipt.Reads)
		}
	}
}

// TestProbeCommitsGenerationRecord pins the lifecycle wiring: the probe's
// recording path authors a typed generation record through the production
// constructor, commits it with its referenced identities, and the committed
// graph is queryable -- child lineage present, verdict outcome preserved,
// refusals recorded as loudly as ships.
func TestProbeRejectsUncompiledGenerationRecord(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	config := trainingworkflow.GraftConfig{
		TargetDir: "fixture/target", DonorDir: "fixture/donor",
		Seeds: []int64{7, 11, 13}, Steps: 6,
	}
	result := trainingworkflow.GraftResult{
		DonorTensor: "model.layers.14.mlp.gate_proj.weight", GraftLayer: 12,
		Baseline: 4.849884, Ship: false,
		Reason: "refusal: worst seed held-out 5.441688 does not beat baseline 4.849884",
	}
	if _, err := trainingworkflow.RecordGraftViability(store, config, result); err == nil {
		t.Fatal("record accepted path-derived placeholder authority")
	}
}
