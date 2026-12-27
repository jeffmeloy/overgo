package projector

import (
	"context"
	"errors"
	"image"
	"runtime"
	"slices"
	"testing"
	"weak"

	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestProjectorMediaMemoryBoundMatchesServerLimit(t *testing.T) {
	// Pin the public request contract independently of the cache implementation.
	const limit = 8
	ctx := t.Context()
	picture := func(shade byte) *image.Gray {
		p := image.NewGray(image.Rect(0, 0, 2, 2))
		p.Pix[0] = shade
		return p
	}
	var calls, audio int
	open := func(model float32, attention string) modelapi.ProjectorSession {
		profile := fixtureMediaAttention(t, attention).preprocess
		source := bindGemmaPromptAttention(gemmaPromptSource{
			width: 2,
			image: func(_ context.Context, p image.Image) (gemma4Output, error) {
				calls++
				return gemma4Output{Embeddings: reference.Value{Shape: tensor.MustShape(2, 1), Data: []float32{model, float32(p.(*image.Gray).Pix[0])}}}, nil
			},
			audio: func(context.Context, []float32) (gemma4AudioOutput, error) {
				audio++
				return gemma4AudioOutput{Embeddings: reference.Value{Shape: tensor.MustShape(2, 1), Data: []float32{3, 4}}}, nil
			},
		}, profile)
		programs := gemmaPrompts(func(s gemmaPromptSource) gemmaPromptSource { return s })
		return testSession(t, &encodedProjector{prompt: programs.compile(source)})
	}
	tok := gemma4PromptTokenizer{}
	s := open(1, "vision")
	pictures := make([]image.Image, limit)
	for i := range pictures {
		pictures[i] = picture(byte(i))
	}
	for n := 1; n <= limit; n++ {
		for range 2 {
			got := testcheck.Must(s.BuildImagesPrompt(ctx, tok, pictures[:n], make([]string, n+1), modelapi.PromptOptions{}))(t)
			if calls != n || len(got.Embeddings) != n*2 || got.Embeddings[1] != 0 || got.Embeddings[n*2-1] != float32(n-1) {
				t.Fatalf("repeating %d pictures took %d encodes, rows %v", n, calls, got.Embeddings)
			}
			got.Embeddings[1] = -1 // A caller cannot change the remembered rows.
		}
	}
	ask := func(session modelapi.ProjectorSession, p image.Image, want int) modelapi.MultimodalPrompt {
		t.Helper()
		got := testcheck.Must(session.BuildImagePrompt(ctx, tok, p, "", "describe", false))(t)
		if calls != want {
			t.Fatalf("encodes = %d, want %d", calls, want)
		}
		return got
	}
	// Touch the oldest through another image, then change a pixel in place.
	p := picture(0)
	ask(s, p, limit)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	for _, shade := range []byte{1, limit} {
		if _, err := s.BuildImagePrompt(cancelled, tok, picture(shade), "", "", false); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled shade %d: %v", shade, err)
		}
	}
	p.Pix[0] = limit
	if got := ask(s, p, limit+1); got.Embeddings[1] != limit {
		t.Fatalf("changed pixels returned %v", got.Embeddings)
	}
	ask(s, picture(0), limit+1)
	ask(s, picture(1), limit+2) // A cancelled hit must not have promoted this picture.
	for range 2 {
		mixed := testcheck.Must(s.BuildMediaHistoryPrompt(ctx, tok, []modelapi.MediaInput{
			modelapi.NewImageMediaInput(p), modelapi.NewAudioMediaInput([]float32{1}),
		}, []string{"", "", "describe"}))(t)
		if !slices.Equal(mixed.Embeddings, []float32{1, limit, 3, 4}) {
			t.Fatalf("mixed history rows %v", mixed.Embeddings)
		}
	}
	if calls != limit+2 || audio != 2 {
		t.Fatalf("mixed history encoded pictures %d times and audio %d times", calls, audio)
	}
	if got := ask(open(2, "vision"), p, limit+3); got.Embeddings[0] != 2 {
		t.Fatal("reused another model's encoding")
	}
	if got := ask(open(1, "causal"), p, limit+4); len(got.AttentionBlocks) != 0 {
		t.Fatal("reused another preprocessing profile")
	}
	ask(s, p, limit+4)
	t.Run("pressure", picturePressure)
}

func picturePressure(t *testing.T) {
	const pixels = 32 << 20 // The server's aggregate decoded pixel limit.
	ctx := t.Context()
	var cancel context.CancelFunc
	var evicted weak.Pointer[float32]
	var calls int
	var memory interface{ ImageMemory(bool) (uint64, uint64) }
	// Only touch one value per stream. Spare capacity still pins the allocation.
	stream := make([]float32, 1, pixels)
	encode := func(_ context.Context, source image.Image) (imagePromptItem, error) {
		calls++
		rows := make([]float32, 1, 8)
		item := imagePromptItem{Count: 1, Embeddings: rows, Deepstack: [][]float32{{1}}}
		switch source.Bounds().Dx() {
		case 1:
			evicted = weak.Make(&rows[0])
		case 2:
			item.Deepstack[0] = stream[: 1 : pixels-cap(rows)]
		case 3:
			item.Deepstack[0] = stream // Over budget even on its own.
		case 4:
			cancel()
		case 5:
			return imagePromptItem{}, errors.New("encoder failed")
		case 6:
			memory.ImageMemory(true) // Pressure during an encode.
		}
		return item, nil
	}
	program := compileDelimitedImagePromptProgram("picture", "<|image|>", 1, encode)
	s := testSession(t, &encodedProjector{prompt: dispatchPrograms(program, compiledMediaPromptProgram{})})
	memory = s.(interface{ ImageMemory(bool) (uint64, uint64) })
	read := func(ctx context.Context, width int) error {
		_, err := s.BuildImagePrompt(ctx, gemma4PromptTokenizer{}, image.NewNRGBA(image.Rect(0, 0, width, 1)), "", "?", false)
		return err
	}
	testcheck.NoError(t, read(ctx, 1))
	testcheck.NoError(t, read(ctx, 2))
	runtime.GC()
	if evicted.Value() != nil {
		t.Fatal("pressure left the evicted picture's rows reachable")
	}
	for range 2 {
		testcheck.NoError(t, read(ctx, 3))
		cancelled, stop := context.WithCancel(ctx)
		cancel = stop
		if err := read(cancelled, 4); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancel during encode: %v", err)
		}
		if err := read(ctx, 5); err == nil {
			t.Fatal("a failed encoding gave no error")
		}
		testcheck.NoError(t, read(ctx, 2))
	}
	if held, hits := memory.ImageMemory(false); held != pixels*4 || hits != 2 || calls != 8 {
		t.Fatalf("over-budget, cancelled or failed work displaced a picture: %d bytes, %d hits, %d calls", held, hits, calls)
	}
	testcheck.NoError(t, read(ctx, 6))
	if held, _ := memory.ImageMemory(false); held != 0 {
		t.Fatalf("in-flight encoder refilled %d bytes after release", held)
	}
	testcheck.NoError(t, read(ctx, 1))
	testcheck.NoError(t, s.Close())
	if held, _ := memory.ImageMemory(false); held != 0 || calls != 10 {
		t.Fatalf("after recovery and close: %d bytes, %d calls", held, calls)
	}
}
