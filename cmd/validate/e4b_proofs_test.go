package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// e4bProtocol is E4B's committed protocol input, named by its path so the package's tests compile against a trunk
// that names no protocol input.
const e4bProtocol = "fixtures/e4b_protocol/cases.json"

// TestE4BProofsAreProducedByValidate holds the E4B projection proof to a producer of validate's own, no test
// (store-pins/producers): a projection recipe whose verification sent the committed protocol input is grounded on it,
// as one whose verification the serving producer published before names the native oracle its cases were drawn from,
// and its re-acquisition is recipe verify's protocol acceptance of that input against the projector the recipe binds,
// re-verifying the active recipe into the selected store; the media the input sends, the picture and the waveform held
// to the bytes the native oracle read, are what it reads beside it. The cell had re-acquired by go test over
// internal/server, the test publishing into the store.
func TestE4BProofsAreProducedByValidate(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root := testcheck.RepoRoot(t)
	inputBytes := testcheck.Must(os.ReadFile(filepath.Join(root, e4bProtocol)))(t)
	oracleBytes := testcheck.Must(os.ReadFile(filepath.Join(root, "fixtures", "e4b_multimodal_golden.json")))(t)
	inputSHA, oracleSHA := fmt.Sprintf("%x", sha256.Sum256(inputBytes)), fmt.Sprintf("%x", sha256.Sum256(oracleBytes))
	var oracle struct {
		Image string `json:"image_sha256"`
		Audio string `json:"audio_wav_sha256"`
	}
	var held struct {
		Media map[string]string `json:"media"`
	}
	testcheck.NoError(t, json.Unmarshal(oracleBytes, &oracle))
	testcheck.NoError(t, json.Unmarshal(inputBytes, &held))
	if held.Media["fixtures/e4b_vision/gemma4_mm_image.png"] != "file:sha256:"+oracle.Image || held.Media["fixtures/e4b_protocol/audio.wav"] != "file:sha256:"+oracle.Audio {
		t.Errorf("the protocol input holds its media to %q; want the picture and the waveform the native oracle read, sha256 %s and %s", held.Media, oracle.Image, oracle.Audio)
	}
	for name, evidence := range map[string]string{
		"protocol acceptance": "contract=protocol;input=" + inputSHA + ";observation=" + testutil.ArtifactID(t, artifact.KindEvidence, "observation").String() + ";cases=18",
		"serving producer":    "contract=e4b-http-modalities;oracle_sha256=" + oracleSHA + ";cases=18",
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			roots, store := overgodbtest.DataRoot(t)
			modelWeights, projectorWeights := []byte(name+" model"), []byte(name+" projector")
			modelComponent := testutil.ArtifactBytesID(t, artifact.KindTensorSet, modelWeights)
			projectorComponent := testutil.ArtifactBytesID(t, artifact.KindTensorSet, projectorWeights)
			modelPath, projectorPath := filepath.Join(roots.Models, "e4b.gguf"), filepath.Join(roots.Models, "mmproj.gguf")
			testcheck.NoError(t, os.WriteFile(modelPath, modelWeights, 0o600))
			testcheck.NoError(t, os.WriteFile(projectorPath, projectorWeights, 0o600))
			model := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: modelComponent}}))(t)
			projector := testcheck.Must(artifact.NewManifest(artifact.KindProjector, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: projectorComponent}}))(t)
			testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{
				Key:       "e4b/facts",
				Artifacts: []artifact.Descriptor{{ID: modelComponent, Size: uint64(len(modelWeights))}, {ID: projectorComponent, Size: uint64(len(projectorWeights))}},
				Manifests: []artifact.Manifest{model, projector},
				Locations: []artifact.LocationEvent{
					{Location: artifact.Location{Artifact: modelComponent, Kind: artifact.LocationFile, Value: modelPath}, Action: artifact.LocationAdd},
					{Location: artifact.Location{Artifact: projectorComponent, Kind: artifact.LocationFile, Value: projectorPath}, Action: artifact.LocationAdd},
				},
			}))(t)
			definition := testcheck.Must(modelrecipe.ProjectionDefinition(model.ID, projector.ID, artifact.ID{}, recipe.DataImage))(t)
			testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "e4b", definition))
			environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "e4b", OS: "test", Arch: "test", Device: "host", Backend: "go", Driver: "test"}))(t)
			testcheck.Must(artifact.CommitBatch(ctx, store, testcheck.Must(environment.Batch("e4b/environment"))(t)))(t)
			gate := testcheck.Must(runrecord.NewGateRecord(definition.ID, environment.ID, "0123456789abcdef0123456789abcdef01234567", runrecord.OutcomeSucceeded, "", 1,
				[]runrecord.GateStep{{Name: "candidate-execution", Phase: runrecord.PhaseTest, Outcome: runrecord.StepSucceeded, DurationNS: 1, Evidence: evidence}}))(t)
			testcheck.Must(artifact.CommitBatch(ctx, store, testcheck.Must(gate.Batch("e4b/gate"))(t)))(t)
			cells := []ModelValidation{{Model: model.ID, ModelName: "e4b", Location: modelPath, Kind: recipe.TaskProjection, Validation: projectionProof, Recipe: definition.ID}}
			testcheck.NoError(t, groundProjection(ctx, root, store, cells))
			if cells[0].Grounding != e4bProtocol || cells[0].Projector == "" {
				t.Fatalf("the proof is grounded on %q with the projector %q; want %s and the projector its recipe binds", cells[0].Grounding, cells[0].Projector, e4bProtocol)
			}
			command, args, environmentOf, err := cellCommand(cells[0], roots.Store)
			want := []string{"run", "./cmd/recipe", "verify", "-task", string(recipe.TaskProjection), "-protocol", "-projector", cells[0].Projector, "-input-file", e4bProtocol, "-reverify", modelPath}
			if err != nil || command != "go" || !slices.Equal(args, want) || !slices.Contains(environmentOf, dataroot.Env+"="+filepath.Dir(roots.Store)) {
				t.Fatalf("the proof re-acquires by %s %q under %q (%v); want go %q into the selected store", command, args, environmentOf, err, want)
			}
			reads := testcheck.Must(producerReads(root, cells[0]))(t)
			for _, medium := range []string{"fixtures/e4b_vision/gemma4_mm_image.png", "fixtures/e4b_protocol/audio.wav", "fixtures/e4b_protocol/flipped.png", "fixtures/e4b_protocol/frames.mkv"} {
				if !slices.Contains(reads, medium) {
					t.Errorf("the proof's producer reads %q beside its input; want %s among them", reads, medium)
				}
			}
		})
	}
}
