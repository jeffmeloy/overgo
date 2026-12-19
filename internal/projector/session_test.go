package projector

import (
	"context"
	"errors"
	"image"
	"reflect"
	"testing"

	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

// The legacy prompt wrapper rule is held by the gate package
// (TestProjectorSessionOwnsNoPromptWrappers): a projector test that parsed
// Go made every projector test run a source reader of all roots.

func TestPromptRecipeProgramsCoverCatalog(t *testing.T) {
	seen := make(map[string]struct{}, len(projectorCatalog()))
	for _, descriptor := range projectorCatalog() {
		if _, duplicate := seen[descriptor.kind]; duplicate {
			t.Fatalf("duplicate projector recipe %q", descriptor.kind)
		}
		seen[descriptor.kind] = struct{}{}
		if len(descriptor.media) > 0 && descriptor.prompt == nil {
			t.Fatalf("media projector %q has no prompt recipe", descriptor.kind)
		}
	}
}

// TestCompiledSessionOwnsPromptDispatch checks session-only prompt entry points.
func TestCompiledSessionOwnsPromptDispatch(t *testing.T) {
	t.Run("nil source", func(t *testing.T) {
		if _, err := NewSession(nil); err == nil {
			t.Fatal("nil session source accepted")
		}
	})
	t.Run("cogvlm image prompt", func(t *testing.T) {
		runner := testcheck.Must(openImageProjectorAs[*cogVLMVisionRunner](writeTinyCogVLM(t, false), OpenOptions{}))(t)
		defer runner.Close()
		session := testSession(t, runner)
		tok := &cogVLMPromptTokenizer{}
		single := testcheck.Must(session.BuildImagePrompt(
			t.Context(), tok, image.NewRGBA(image.Rect(0, 0, 4, 4)), "before", "after", false,
		))(t)
		if tok.text != "Question: beforeafter Answer:" {
			t.Fatalf("session image prompt text = %q", tok.text)
		}
		multi := testcheck.Must(session.BuildImagesPrompt(
			t.Context(), tok, []image.Image{image.NewRGBA(image.Rect(0, 0, 4, 4))},
			[]string{"before", "after"}, modelapi.PromptOptions{},
		))(t)
		if !reflect.DeepEqual(single, multi) {
			t.Fatal("single-image session prompt differs from one-element images prompt")
		}
		if _, err := session.BuildVideoPrompt(
			t.Context(), tok, []image.Image{image.NewRGBA(image.Rect(0, 0, 4, 4))}, "", "q", 1, false,
		); err == nil {
			t.Fatal("video prompt accepted by an image-only session")
		}
		if _, err := session.BuildAudioPrompt(t.Context(), tok, []float32{0}, "", "q"); err == nil {
			t.Fatal("audio prompt accepted by an image-only session")
		}
		if _, err := session.BuildMediaHistoryPrompt(
			t.Context(), tok, []modelapi.MediaInput{modelapi.NewImageMediaInput(image.NewRGBA(image.Rect(0, 0, 4, 4)))}, []string{"a", "b"},
		); err == nil {
			t.Fatal("media history prompt accepted by an image-only session")
		}
	})
	t.Run("mimovl images prompt", func(t *testing.T) {
		runner := testcheck.Must(openImageProjectorAs[*miMoVLRunner](writeTinyMiMoVL(t, tinyMiMoVLTensors(false)), OpenOptions{}))(t)
		defer runner.Close()
		tok := &recordingPromptTokenizer{pad: qwen3VLImagePad}
		prompt := testcheck.Must(testSession(t, runner).BuildImagesPrompt(
			t.Context(), tok,
			[]image.Image{image.NewRGBA(image.Rect(0, 0, 4, 4)), image.NewRGBA(image.Rect(0, 0, 4, 4))},
			[]string{"a", "b", "c"}, modelapi.PromptOptions{},
		))(t)
		if prompt.EmbeddingWidth != 4 || len(prompt.EmbeddingTokenIndices) != 8 {
			t.Fatalf("session images prompt = width %d indices %v", prompt.EmbeddingWidth, prompt.EmbeddingTokenIndices)
		}
	})
}

// TestAudioSamplesAreTheRecordingsAtTheProjectorsRate holds a recording to what its projector reads: a mono one at its
// rate decodes to its samples, and one at another rate, one that is no recording, and one for a projector that reads no
// sound are refused.
func TestAudioSamplesAreTheRecordingsAtTheProjectorsRate(t *testing.T) {
	t.Parallel()
	session := &compiledSession{prompt: promptDispatch{audioSampleRate: func() (int, error) { return fixtureAudioSampleRate, nil }}}
	spoken := []float32{0, 0.5, -0.5, 0.25}
	recording := testcheck.Must(media.EncodeWAVPCM16(spoken, fixtureAudioSampleRate))(t)
	if samples := testcheck.Must(AudioSamples(t.Context(), session, recording))(t); !reflect.DeepEqual(samples, spoken) {
		t.Errorf("the recording reads as %v, want %v", samples, spoken)
	}
	for name, read := range map[string]func(context.Context) ([]float32, error){
		"another rate": func(ctx context.Context) ([]float32, error) {
			return AudioSamples(ctx, session, testcheck.Must(media.EncodeWAVPCM16(spoken, fixtureAudioSampleRate/2))(t))
		},
		"no recording": func(ctx context.Context) ([]float32, error) { return AudioSamples(ctx, session, []byte("words")) },
		"a projector that reads no sound": func(ctx context.Context) ([]float32, error) {
			deaf := &compiledSession{prompt: promptDispatch{audioSampleRate: func() (int, error) { return 0, errors.New("no sound") }}}
			return AudioSamples(ctx, deaf, recording)
		},
	} {
		if samples, err := read(t.Context()); err == nil {
			t.Errorf("%s read as %v", name, samples)
		}
	}
}
