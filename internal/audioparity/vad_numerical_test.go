//go:build modeltest

package audioparity

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/dataset"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/speechactivity"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
)

type vadNumericalCase struct {
	Input          string                 `json:"input"`
	Frames         int                    `json:"frames"`
	Width          int                    `json:"feature_width"`
	SelectedFrames []int                  `json:"selected_frames"`
	Features       [][]float32            `json:"features"`
	Probabilities  []float32              `json:"probabilities"`
	Traces         map[string][][]float32 `json:"traces"`
	CacheChannels  []int                  `json:"cache_channels"`
	Caches         [][][]float32          `json:"caches"`
}

type vadNumericalModel struct {
	Checkpoint  string             `json:"checkpoint"`
	SHA256      string             `json:"sha256"`
	CMVNSHA256  string             `json:"cmvn_sha256"`
	Declaration string             `json:"declaration"`
	Cases       []vadNumericalCase `json:"cases"`
}

type vadNumericalReference struct {
	Schema         string              `json:"schema"`
	Source         string              `json:"source_commit"`
	FrontendSource string              `json:"frontend_source_commit"`
	Corpus         ctcTrainingRecord   `json:"corpus"`
	Models         []vadNumericalModel `json:"models"`
}

// This is an explicit integration-test numeric ceiling, not a runtime default.
const vadReferenceBytes = 32 << 20

func readAudioFixtureJSON(t *testing.T, path string, value any) {
	t.Helper()
	testcheck.NoError(t, jsonfile.Decode(path, value))
}

func loadVADReference(t *testing.T) (vadNumericalReference, media.DecodedAudio) {
	t.Helper()
	var reference vadNumericalReference
	readAudioFixtureJSON(t, "testdata/vad_reference.json", &reference)
	if reference.Schema != "overgo/vad-native-reference/v1" || reference.Source != "c30ec49e8cc69642b0ee65362eba11b9d11c6e54" ||
		reference.FrontendSource != "f68c6b43f739697d7ab02ff6debacee130e1d541" || len(reference.Models) != 2 {
		t.Fatal("VAD oracle identities or denominator differ")
	}
	var existing ctcTrainingRecord
	readAudioFixtureJSON(t, "testdata/ctc_training_record.json", &existing)
	record := reference.Corpus
	if record.ShardSHA256 != existing.ShardSHA256 || record.AudioSHA256 != existing.AudioSHA256 || record.RowID != existing.RowID || record.Row != existing.Row || record.Split != existing.Split || record.Shard != existing.Shard {
		t.Fatal("VAD source is not the pinned shared corpus row")
	}
	corpus := librispeechPath(t, "clean", record.Split, record.Shard)
	id := testcheck.Must(artifact.ParseID("file:sha256:" + record.ShardSHA256))(t)
	verifyASRFile(t, corpus, id, record.ShardBytes)
	// The existing Arrow/Parquet owner bounds source materialization separately.
	rows := testcheck.Must(dataset.OpenParquetRows(t.Context(), corpus, []string{"audio.bytes", "id"}, 512<<20))(t)
	defer rows.Close()
	row, err := rows.Read(t.Context(), record.Row)
	if err != nil || row["id"] == nil || *row["id"] != record.RowID || row["audio.bytes"] == nil {
		t.Fatalf("VAD corpus row: %v", err)
	}
	encoded := []byte(*row["audio.bytes"])
	id, err = artifact.IdentifyBytes(artifact.KindFile, encoded)
	if err != nil || id.DigestHex() != record.AudioSHA256 {
		t.Fatal("VAD encoded audio differs")
	}
	audio, _, err := media.DecodeAudio(t.Context(), encoded, record.Samples)
	testcheck.NoError(t, err)
	if uint64(len(audio.Samples)) != record.Samples || audio.Format.SampleRate != record.SampleRate || audio.Format.Channels != 1 {
		t.Fatal("VAD decoded geometry differs")
	}
	return reference, audio
}

func loadVADNetwork(t *testing.T, model vadNumericalModel) (*speechactivity.Network, speechactivity.Declaration) {
	t.Helper()
	_, _, checkpoint, declaration := loadVADArtifacts(t, model)
	network := testcheck.Must(speechactivity.LoadNetwork(t.Context(), checkpoint, declaration, 1, vadReferenceBytes))(t)
	return network, declaration
}

func loadVADArtifacts(t *testing.T, model vadNumericalModel) (modelartifact.Inventory, artifact.Content, string, speechactivity.Declaration) {
	t.Helper()
	return loadVADArtifactsFor(t, nil, model)
}

// loadVADArtifactsFor reads model's registration from testdata, its files and licence by name where the registration
// names its folder, staged into target's models root where target is given: the store had located the folder and held
// the licence.
func loadVADArtifactsFor(t *testing.T, target *overgodb.Store, model vadNumericalModel) (modelartifact.Inventory, artifact.Content, string, speechactivity.Declaration) {
	t.Helper()
	var registrations []struct {
		Model      artifact.ID              `json:"model"`
		Tensors    artifact.ID              `json:"tensor_inventory"`
		Components []modelartifact.FileSpec `json:"components"`
		License    struct {
			Artifact  artifact.ID `json:"artifact"`
			Path      string      `json:"path"`
			MediaType string      `json:"media_type"`
		} `json:"license"`
	}
	readAudioFixtureJSON(t, "testdata/registered_models.json", &registrations)
	for _, registration := range registrations {
		for _, component := range registration.Components {
			if component.Role != artifact.ComponentWeights || filepath.ToSlash(component.Path) != model.Checkpoint+"/model.pth.tar" {
				continue
			}
			root := speechrecognitiontest.ModelDirectory(t, registration.Model)
			data := testcheck.Must(os.ReadFile(filepath.Join(root, registration.License.Path)))(t)
			license := artifact.Content{Descriptor: artifact.Descriptor{ID: registration.License.Artifact, Size: uint64(len(data)), MediaType: registration.License.MediaType}, Data: data}
			if err := license.Validate(); err != nil || len(data) == 0 {
				t.Fatalf("VAD license differs: %v", err)
			}
			if target != nil {
				targetRoots := target.DataRoots()
				if _, managed, err := artifact.EncodeManagedLocation(targetRoots, root); err != nil || !managed {
					root = stageDirInRoot(t, filepath.Join(targetRoots.Models, filepath.Base(root)), root)
				}
			}
			components := slices.Clone(registration.Components)
			for i := range components {
				components[i].Path = filepath.Join(root, components[i].Path)
			}
			inventory, err := modelartifact.FromFiles(t.Context(), root, components, nil)
			if err != nil || inventory.Manifest.ID != registration.Model || inventory.TensorInventory.ID != registration.Tensors {
				t.Fatalf("VAD physical identity differs: %v", err)
			}
			checkpoint := filepath.Join(root, component.Path)
			id := testcheck.Must(artifact.ParseID("tensor-set:sha256:" + model.SHA256))(t)
			info := testcheck.Must(os.Stat(checkpoint))(t)
			verifyASRFile(t, checkpoint, id, uint64(info.Size()))
			var declaration speechactivity.Declaration
			readAudioFixtureJSON(t, model.Declaration, &declaration)
			return inventory, license, checkpoint, declaration
		}
	}
	t.Fatal("VAD model registration absent")
	return modelartifact.Inventory{}, artifact.Content{}, "", speechactivity.Declaration{}
}

// verifyVADNumericalReference runs once, as TestVADOfflineAcceptance's
// numerical-reference subtest.
func verifyVADNumericalReference(t *testing.T) {
	t.Parallel()
	reference, audio := loadVADReference(t)
	var config audiodsp.FrontendConfig
	readAudioFixtureJSON(t, "recipes/vad_frontend.json", &config)
	frontend := testcheck.Must(audiodsp.NewFrontend(config, vadReferenceBytes))(t)
	for _, model := range reference.Models {
		t.Run(model.Checkpoint, func(t *testing.T) {
			network, declaration := loadVADNetwork(t, model)
			if len(model.Cases) != 2 {
				t.Fatal("VAD case denominator differs")
			}
			for _, fixture := range model.Cases {
				t.Run(fixture.Input, func(t *testing.T) {
					wave := audio.Samples
					if fixture.Input == "zero-control" {
						wave = make([]float32, len(wave))
					} else if fixture.Input != "speech" {
						t.Fatal("unknown VAD case")
					}
					var fw audiodsp.Workspace
					features, frames, err := frontend.Process(t.Context(), [][]float32{wave}, int(audio.Format.SampleRate), &fw, audiodsp.ProcessOptions{})
					testcheck.NoError(t, err)
					if frames != fixture.Frames || network.InputWidth() != fixture.Width || len(fixture.Probabilities) != frames || len(fixture.SelectedFrames) != 3 || len(fixture.Features) != 3 {
						t.Fatal("VAD numerical denominator differs")
					}
					for index, frame := range fixture.SelectedFrames {
						assertASRBoundary(t, "vad/features", features[frame*fixture.Width:(frame+1)*fixture.Width], fixture.Features[index], config.FFTLength)
					}
					var nw speechactivity.Workspace
					seen := map[string]bool{}
					probabilities, caches, err := network.Evaluate(t.Context(), features, frames, nil, &nw, func(trace speechactivity.Trace) error {
						key := ""
						switch trace.Stage {
						case "expand":
							if trace.Index == 0 {
								key = "expanded"
							}
						case "project":
							if trace.Index == 0 {
								key = "projected"
							}
						case "memory":
							key = fmt.Sprintf("memory_%d", trace.Index)
						case "dense":
							key = "dense"
						case "logits":
							key = "logits"
						}
						if key == "" {
							return nil
						}
						golden, found := fixture.Traces[key]
						if !found || seen[key] || len(golden) != len(fixture.SelectedFrames) {
							return fmt.Errorf("VAD trace %s missing or repeated", key)
						}
						seen[key] = true
						for index, frame := range fixture.SelectedFrames {
							assertASRBoundary(t, "vad/"+key, trace.Values[frame*trace.Width:(frame+1)*trace.Width], golden[index], max(config.FFTLength, trace.Width))
						}
						return nil
					})
					testcheck.NoError(t, err)
					if len(seen) != len(fixture.Traces) || len(caches) != len(declaration.Blocks) || len(fixture.Caches) != len(caches) {
						t.Fatal("VAD execution or cache coverage incomplete")
					}
					assertASRBoundary(t, "vad/probabilities", probabilities, fixture.Probabilities, config.FFTLength)
					for layer, cache := range caches {
						if len(fixture.Caches[layer]) == 0 || len(cache)%len(fixture.Caches[layer]) != 0 {
							t.Fatal("VAD cache frame geometry differs")
						}
						width := len(cache) / len(fixture.Caches[layer])
						var got, want []float32
						for frame, values := range fixture.Caches[layer] {
							if len(values) != len(fixture.CacheChannels) {
								t.Fatal("VAD cache channel denominator differs")
							}
							for _, channel := range fixture.CacheChannels {
								if channel < 0 || channel >= width {
									t.Fatal("VAD cache channel outside state")
								}
								got = append(got, cache[frame*width+channel])
							}
							want = append(want, values...)
						}
						// Compare the layer state as one boundary, like probabilities and
						// other tensor traces. A three-channel row near cancellation is
						// not an independent scale for accumulated upstream roundoff.
						assertASRBoundary(t, fmt.Sprintf("vad/cache/%d", layer), got, want, config.FFTLength)
					}
					t.Logf("CPU VAD frames=%d; all probabilities, %d intermediate boundaries and %d memory blocks compared; no annotated quality or GPU claim", frames, len(seen), len(caches))
				})
			}
		})
	}
}
