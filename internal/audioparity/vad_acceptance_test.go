//go:build modeltest

package audioparity

import (
	"context"
	"errors"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
)

type vadLifecycle struct {
	audioPublication
	detector *speechactivity.Detector
	profile  speechactivity.Profile
	recipe   artifact.ID
}

func newVADLifecycle(t *testing.T, reference *overgodb.Store, model vadNumericalModel) *vadLifecycle {
	t.Helper()
	roots := newPrivateDataRoot(t)
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	t.Cleanup(func() { _ = store.Close() })
	return publishVADLifecycle(t, reference, model, store)
}

func publishVADLifecycle(t *testing.T, reference *overgodb.Store, model vadNumericalModel, store *overgodb.Store) *vadLifecycle {
	t.Helper()
	inventory, license, _, declaration := loadVADArtifactsFor(t, reference, store, model)
	l := &vadLifecycle{audioPublication: audioPublication{store: store}}
	batch, err := inventory.Batch("vad/model")
	l.commit(t, batch, err)
	l.commit(t, artifact.Batch{Key: "vad/license", Contents: []artifact.Content{license}, Lineage: artifact.DependencyLineage(inventory.Manifest.ID, license.Descriptor.ID)}, nil)
	var frontend audiodsp.FrontendConfig
	readAudioFixtureJSON(t, "recipes/vad_frontend.json", &frontend)
	profile := speechactivity.Profile{Model: inventory.Manifest.ID, Inventory: inventory.TensorInventory.ID, License: license.Descriptor.ID, Frontend: frontend, Network: declaration}
	// Use the pinned policy fixture, including its explicit non-default gap and
	// extension settings. Policy data is not duplicated as executable defaults.
	cases := vadBoundaryCases(t)
	c := cases[len(cases)-1]
	profile.Offline = &speechactivity.OfflineConfig{Smoothing: c.Config.Smoothing, Threshold: c.Config.Threshold, MinSpeech: int(c.Config.MinSpeech), MaxSpeech: int(c.Config.MaxSpeech), MinSilence: int(c.Config.MinSilence), MergeSilence: c.MergeSilence, ExtendSpeech: c.ExtendSpeech}
	profile.Version = artifact.InitialDocumentVersion
	content, err := artifact.JSONContent(artifact.DocumentContract{
		Kind: artifact.KindProfile, MediaType: "application/vnd.overgo.speech-activity-profile+json", Schema: "overgo/speech-activity-profile/v1",
	}, profile)
	testcheck.NoError(t, err)
	l.commit(t, artifact.Batch{Key: "vad/profile", Contents: []artifact.Content{content},
		Lineage: artifact.DependencyLineage(content.Descriptor.ID, profile.Model, profile.Inventory, profile.License)}, nil)
	l.profile = testcheck.Must(speechactivity.RequireProfile(t.Context(), store, content.Descriptor.ID))(t)
	definition, err := modelrecipe.ActivityDefinition(profile.Model, l.profile.ID, profile.Inventory)
	testcheck.NoError(t, err)
	content = testcheck.Must(definition.ArtifactContent())(t)
	l.commit(t, artifact.Batch{Key: "vad/recipe", Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(definition.ID, profile.Model, l.profile.ID, profile.Inventory)}, nil)
	l.recipe = definition.ID
	l.detector = testcheck.Must(speechactivity.LoadDetector(t.Context(), store, definition.ID, vadReferenceBytes))(t)
	return l
}

func (l *vadLifecycle) audio(t *testing.T, samples []float32, rate int) artifact.ID {
	t.Helper()
	encoded, err := media.EncodeWAVPCM16(samples, rate)
	testcheck.NoError(t, err)
	decoded, _, err := media.DecodeAudio(t.Context(), encoded, uint64(len(samples)))
	if err != nil || !slices.Equal(samples, decoded.Samples) {
		t.Fatal("test PCM materialization changed corpus samples")
	}
	id, err := artifact.IdentifyBytes(artifact.KindFile, encoded)
	testcheck.NoError(t, err)
	l.commit(t, artifact.Batch{Key: id.String(), Contents: []artifact.Content{{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(encoded)), MediaType: media.WAVMediaType}, Data: encoded}}}, nil)
	return id
}

func TestVADOfflineAcceptance(t *testing.T) {
	t.Parallel()
	t.Run("artifact-refusals", verifyVADArtifactRefusals)
	t.Run("numerical-reference", verifyVADNumericalReference)
	t.Run("boundary-reference", verifyVADOfflineBoundaries)
	reference, store, audio := loadVADReference(t)
	l := newVADLifecycle(t, store, reference.Models[0])
	for _, name := range []string{"speech", "silence"} {
		t.Run(name, func(t *testing.T) {
			wave := audio.Samples
			if name == "silence" {
				wave = make([]float32, len(wave))
			}
			source := recipecontract.AudioReference{Audio: l.audio(t, wave, int(audio.Format.SampleRate)), Profile: l.profile.ID}
			decoded := media.DecodedAudio{Format: audio.Format, Samples: wave}
			var workspace speechactivity.DetectionWorkspace
			result, id, err := l.detector.DetectDecoded(t.Context(), source, decoded, &workspace)
			testcheck.NoError(t, err)
			stored, err := speechactivity.RequireSegments(t.Context(), l.store, id)
			if err != nil || stored.Source != source || !slices.Equal(stored.Segments, result.Segments) {
				t.Fatal("offline publication differs")
			}
			if name == "speech" && len(result.Segments) == 0 || name == "silence" && len(result.Segments) != 0 {
				t.Fatal("speech/silence control differs")
			}
			ctx, cancel := context.WithCancelCause(t.Context())
			cancel(context.Canceled)
			if _, id, err := l.detector.DetectDecoded(ctx, source, decoded, &workspace); !errors.Is(err, context.Canceled) || id.Valid() {
				t.Fatal("canceled detection published a result")
			}
			t.Logf("CPU samples=%d published segments=%d; no annotated-quality or GPU claim", len(wave), len(result.Segments))
		})
	}
}
