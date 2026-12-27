//go:build modeltest

package mediacapability

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/servingtest"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestActivityDetectionHonoursRequestOverrides runs the catalog's activity
// detector end to end on recordings the model's own repository ships. The
// default policy is the one the model's tools ship and finds the speech its
// README publishes for one of them, to the hundredth of a second it is
// published to; a request that names a field replaces that field alone, and a
// stricter threshold keeps less of the recording; a field the policy does not
// have is refused rather than ignored; and weights no reviewed declaration
// answers for are refused before any tensor is bound. The model is read by
// name and held to the weights the reviewed policy names: the store had
// located them (store-pins/reasons-first).
func TestActivityDetectionHonoursRequestOverrides(t *testing.T) {
	repository := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	var policy struct {
		Source struct {
			Weights string `json:"offline_weights_sha256"`
		} `json:"source"`
	}
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(repository, "internal", "audioparity", "recipes", "firered_vad_policy.json"), &policy))
	weights := testcheck.Must(artifact.ParseID("tensor-set:sha256:" + policy.Source.Weights))(t)
	var published struct {
		Recording       string       `json:"recording"`
		RecordingSHA256 string       `json:"recording_sha256"`
		Resolution      float64      `json:"resolution_seconds"`
		Speech          [][2]float64 `json:"speech_seconds"`
	}
	testcheck.NoError(t, jsonfile.Decode(filepath.Join("testdata", "firered_vad_published.json"), &published))
	// The offline checkpoint, the recordings and the streaming checkpoint ship in one model repository.
	root := filepath.Join(roots.Models, "FireRedVAD")
	offline := filepath.Join(root, "VAD")
	recording := testcheck.Must(os.ReadFile(filepath.Join(root, "FireRedVAD", "assets", "hello_en.wav")))(t)
	store := overgodbtest.Open(t, t.TempDir())
	capability := Catalog()[recipe.TaskActivityDetection]
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	execute := func(t *testing.T, directory string, recording []byte, policy string) (any, error) {
		t.Helper()
		source := testcheck.Must(capability.Resolve(t.Context(), directory, memo.Identify))(t)
		definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskActivityDetection, source.Inventory.Manifest.ID))(t)
		program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
		request := testcheck.Must(json.Marshal(map[string]any{
			"audio": recording, "maximum_samples": len(recording), "memory_bytes": 64 << 20, "policy": json.RawMessage(policy),
		}))(t)
		return capability.Execute(t.Context(), store, directory, modelrecipe.CapabilityEvidenceSelection{Program: program}, string(request))
	}
	eventClip := testcheck.Must(os.ReadFile(filepath.Join(root, "FireRedVAD", "assets", "event.wav")))(t)
	var first artifact.ID
	for pass := range 2 {
		out := capabilityruntime.Unwrap(testcheck.Must(execute(t, filepath.Join(root, "AED"), eventClip, "{}"))(t))
		events, ok := out.(speechactivity.EventSegments)
		if !ok || len(events["speech"]) != 4 || len(events["singing"]) != 2 || len(events["music"]) != 2 {
			t.Fatalf("event output %T: %v", out, out)
		}
		content := testcheck.Must(OutputContent(out))(t)
		if pass == 0 {
			first = content.Descriptor.ID
		} else if first != content.Descriptor.ID {
			t.Fatal("stored event detection changed on replay")
		}
	}
	detectIn := func(t *testing.T, directory string, recording []byte, policy string) ([]recipecontract.ActivitySegment, error) {
		t.Helper()
		output, err := execute(t, directory, recording, policy)
		if err != nil {
			return nil, err
		}
		segments, ok := capabilityruntime.Unwrap(output).([]recipecontract.ActivitySegment)
		if !ok {
			t.Fatalf("activity output is %T", capabilityruntime.Unwrap(output))
		}
		return segments, nil
	}
	detect := func(t *testing.T, directory, policy string) ([]recipecontract.ActivitySegment, error) {
		t.Helper()
		return detectIn(t, directory, recording, policy)
	}
	speech := func(segments []recipecontract.ActivitySegment) uint64 {
		var total uint64
		for _, segment := range segments {
			total += segment.Span.End - segment.Span.Start
		}
		return total
	}
	defaults := testcheck.Must(detect(t, offline, `{}`))(t)
	if len(defaults) == 0 {
		t.Fatal("the shipped policy found no speech in a spoken greeting")
	}
	reference := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(published.Recording))))(t)
	if testutil.ArtifactBytesID(t, artifact.KindFile, reference).DigestHex() != published.RecordingSHA256 {
		t.Fatalf("%s is not the recording the README's result was published for", published.Recording)
	}
	// Each boundary is compared in the hundredths of a second the README prints.
	decoded, _, err := media.DecodeAudio(t.Context(), reference, uint64(len(reference)))
	testcheck.NoError(t, err)
	steps := func(seconds float64) int64 { return int64(math.Round(seconds / published.Resolution)) }
	var heard, publishedSteps [][2]int64
	for _, segment := range testcheck.Must(detectIn(t, offline, reference, `{}`))(t) {
		rate := float64(decoded.Format.SampleRate)
		heard = append(heard, [2]int64{steps(float64(segment.Span.Start) / rate), steps(float64(segment.Span.End) / rate)})
	}
	for _, span := range published.Speech {
		publishedSteps = append(publishedSteps, [2]int64{steps(span[0]), steps(span[1])})
	}
	if !slices.Equal(heard, publishedSteps) {
		t.Fatalf("the shipped policy heard speech at %v hundredths of a second in %s; the model's README publishes %v", heard, published.Recording, publishedSteps)
	}
	// A page's request names the recording where the store holds it, and is answered as the request that carries it
	// is (page-voice/hears-stop).
	kept := artifact.Content{Descriptor: artifact.Descriptor{ID: testutil.ArtifactBytesID(t, artifact.KindFile, recording), Size: uint64(len(recording)), MediaType: "audio/wav"}, Data: recording}
	testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "activity/recording", Contents: []artifact.Content{kept}}))(t)
	source := testcheck.Must(capability.Resolve(t.Context(), offline, memo.Identify))(t)
	if !slices.ContainsFunc(source.Inventory.Manifest.Components, func(component artifact.Component) bool { return component.Artifact == weights }) {
		t.Fatalf("%s holds no weights %s, the ones the reviewed policy answers for", offline, weights)
	}
	program := testcheck.Must(modelrecipe.CompileCapability(testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskActivityDetection, source.Inventory.Manifest.ID))(t)))(t)
	named := testcheck.Must(capability.Execute(t.Context(), store, offline, modelrecipe.CapabilityEvidenceSelection{Program: program}, `{"recording":"`+kept.Descriptor.ID.String()+`"}`))(t)
	if spans, _ := capabilityruntime.Unwrap(named).([]recipecontract.ActivitySegment); !slices.Equal(spans, defaults) {
		t.Fatalf("the request that names the stored recording heard %+v, and the one that carries it %+v", spans, defaults)
	}
	strict := testcheck.Must(detect(t, offline, `{"threshold":0.95}`))(t)
	if speech(strict) >= speech(defaults) {
		t.Fatalf("a stricter threshold kept %d samples of speech, the default %d", speech(strict), speech(defaults))
	}
	if _, err := detect(t, offline, `{"thresold":0.95}`); err == nil || !strings.Contains(err.Error(), "policy override") {
		t.Fatalf("a misspelled policy field was not refused: %v", err)
	}
	if _, err := detect(t, filepath.Join(root, "Stream-VAD"), `{}`); err == nil || !strings.Contains(err.Error(), "no reviewed declaration") {
		t.Fatalf("weights without a reviewed declaration were bound: %v", err)
	}
}
