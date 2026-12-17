package compatibility

import (
	"encoding/json"
	"io"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestTrainingVerificationSpecs(t *testing.T) {
	t.Parallel()
	root := trainingFixture(t)
	if _, _, err := LoadTrainingVerifications(root); err != nil {
		t.Fatal(err)
	}
	testcheck.WriteTextFile(t, root, "docs/verification/base-training-run.txt", "changed evidence\n")
	if _, _, err := LoadTrainingVerifications(root); err == nil || !strings.Contains(err.Error(), "unclaimed") {
		t.Fatalf("changed evidence error = %v", err)
	}
}

func TestTrainingVerificationMatrix(t *testing.T) {
	t.Parallel()
	root := trainingFixture(t)
	data := testcheck.Must(generateTraining(root))(t)
	text := string(data)
	for _, required := range []string{
		"1 model artifacts, 2 strongest training claims.",
		"| `fixture-model` | `training` | `real-artifact-smoke` | 3 steps / 12 tokens |",
		"| `fixture-model` | `full-pipeline-training` | `real-artifact-smoke` | 2 steps / 8 tokens |",
		"- `fixture-model`: rank two at a small size",
		"does not imply convergence",
	} {
		if !strings.Contains(text, required) {
			t.Fatalf("training matrix missing %q:\n%s", required, text)
		}
	}
}

func trainingFixture(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	git := func(args ...string) string { return fixtureGit(t, root, args...) }
	git("init")
	testcheck.WriteTextFile(t, root, "marker", "fixture\n")
	git("add", "marker")
	git("commit", "-m", "fixture")
	commit := git("rev-parse", "HEAD")

	model := testutil.ArtifactID(t, artifact.KindModel, "model")
	datasetData := []byte("dataset\n")
	dataset := testutil.ArtifactID(t, artifact.KindDatasetShard, string(datasetData))
	testcheck.WriteTextFile(t, root, "docs/verification/dataset.txt", string(datasetData))
	baseEvidenceData := []byte("base training evidence\n")
	fullEvidenceData := []byte("full training evidence\n")
	baseEvidence := testutil.ArtifactID(t, artifact.KindEvidence, string(baseEvidenceData))
	fullEvidence := testutil.ArtifactID(t, artifact.KindEvidence, string(fullEvidenceData))
	testcheck.WriteTextFile(t, root, "docs/verification/base-training-run.txt", string(baseEvidenceData))
	testcheck.WriteTextFile(t, root, "docs/verification/full-training-run.txt", string(fullEvidenceData))
	specification := Specification{
		Model: model, Name: "fixture-model", Scope: "rank two at a small size",
		EvidenceFiles: []string{
			"docs/verification/base-training-run.txt",
			"docs/verification/full-training-run.txt",
		},
		DatasetFiles: []string{"docs/verification/dataset.txt"},
		Claims: []runrecord.CapabilityClaim{
			{
				Capability: "training", Tier: runrecord.TierRealArtifactSmoke, Commit: commit,
				Dataset: dataset, SpanSteps: 3, SpanTokens: 12, WallNS: 2_000_000,
				Evidence: []artifact.ID{baseEvidence},
			},
			{
				Capability: "full-pipeline-training", Tier: runrecord.TierRealArtifactSmoke, Commit: commit,
				Dataset: dataset, SpanSteps: 2, SpanTokens: 8, WallNS: 3_000_000,
				Evidence: []artifact.ID{fullEvidence},
			},
		},
	}
	data := testcheck.Must(json.MarshalIndent(specification, "", " "))(t)
	testcheck.WriteTextFile(t, root, filepath.FromSlash("docs/verification/fixture-training.json"), string(data)+"\n")
	return root
}

func TestClaimMatricesRejectStalePublications(t *testing.T) {
	t.Parallel()
	root := trainingFixture(t)
	source := writeEvidence(t, root, "feature.go", "package feature\nfunc Feature() {}\n", "func Feature(", roleSource)
	proof := writeEvidence(t, root, "feature_test.go", "package feature\nfunc TestFeature() {}\n", "func TestFeature(", roleArtifact)
	writeTestManifest(t, root, []claim{{ID: "feature", Summary: "Feature works.", EvidenceTier: tierContract, Evidence: []evidence{source, proof}}}, testModels())
	for _, path := range []string{matrixPath, trainingMatrixPath} {
		testcheck.NoError(t, Matrices(io.Discard, root, true))
		testcheck.NoError(t, Matrices(io.Discard, root, false))
		testcheck.WriteTextFile(t, root, path, "stale")
		if err := Matrices(io.Discard, root, false); err == nil || !strings.Contains(err.Error(), path+" is stale") {
			t.Fatalf("stale %s: %v", path, err)
		}
	}
}
