package projector

import (
	"context"
	"image"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestActiveProjectorUsesTheWeightClaim(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	path := overgodbtest.StageModel(t, roots, writeTinyMiMoVL(t, tinyMiMoVLTensors(false)))
	inventory, media, profile, err := InspectProjection(ctx, path, nil)
	testcheck.NoError(t, err)
	model := testutil.ArtifactID(t, artifact.KindModel, "projector owner")
	testutil.PublishArtifact(t, store, model)
	batch := testcheck.Must(inventory.Batch("projector"))(t)
	var processor artifact.ID
	if profile != nil {
		processor = profile.ID
		batch.Contents = append(batch.Contents, testcheck.Must(profile.Content())(t))
	}
	testcheck.Must(artifact.CommitBatch(ctx, store, batch))(t)
	definition := testcheck.Must(modelrecipe.ProjectionDefinition(model, inventory.Manifest.ID, processor, media...))(t)
	testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "projection", definition))
	memo := discovery.NewMemo()
	_, _, err = memo.Identify(ctx, path, artifact.KindTensorSet)
	testcheck.NoError(t, err)
	hits := 0
	options := OpenOptions{Claim: func(name string) (artifact.ID, uint64, bool) {
		id, size, ok := memo.Claim(name)
		if ok {
			hits++
		}
		return id, size, ok
	}}
	session := testcheck.Must(OpenActiveSession(ctx, store, model, path, options))(t)
	testcheck.NoError(t, session.Close())
	if hits != 1 {
		t.Fatalf("matched %d projector claims, want one", hits)
	}
	data := testcheck.Must(os.ReadFile(path))(t)
	data[len(data)-1] ^= 1
	// An atomic replacement changes the file identity even on filesystems
	// with coarse modification times.
	testcheck.NoError(t, os.WriteFile(path+".new", data, 0o600))
	testcheck.NoError(t, os.Rename(path+".new", path))
	if _, err := OpenActiveSession(ctx, store, model, path, options); err == nil || !strings.Contains(err.Error(), "differs from active projection") {
		t.Fatalf("expected changed projector bytes to fail admission, got %v", err)
	}
}

func TestMediaHistoryChunkContract(t *testing.T) {
	imageChunk := modelapi.NewImageMediaInput(image.NewRGBA(image.Rect(0, 0, 1, 1)))
	audioChunk := modelapi.NewAudioMediaInput([]float32{0})
	testcheck.NoError(t, validateMediaHistoryInputs(
		gemma4PromptTokenizer{}, []modelapi.MediaInput{imageChunk, audioChunk}, []string{"a", "b", "c"}, "test",
	))
	invalid := []struct {
		name  string
		media []modelapi.MediaInput
		text  []string
	}{
		{name: "empty", text: []string{"x"}},
		{name: "text count", media: []modelapi.MediaInput{imageChunk}, text: []string{"x"}},
		{name: "nil image", media: []modelapi.MediaInput{{Kind: modelapi.MediaImage}}, text: []string{"", ""}},
		{name: "image audio", media: []modelapi.MediaInput{{Kind: modelapi.MediaImage, Image: imageChunk.Image, Audio: []float32{0}}}, text: []string{"", ""}},
		{name: "empty audio", media: []modelapi.MediaInput{{Kind: modelapi.MediaAudio}}, text: []string{"", ""}},
		{name: "audio image", media: []modelapi.MediaInput{{Kind: modelapi.MediaAudio, Audio: []float32{0}, Image: imageChunk.Image}}, text: []string{"", ""}},
		{name: "kind", media: []modelapi.MediaInput{{Kind: 99}}, text: []string{"", ""}},
	}
	for _, test := range invalid {
		t.Run(test.name, func(t *testing.T) {
			if err := validateMediaHistoryInputs(
				gemma4PromptTokenizer{}, test.media, test.text, "test",
			); err == nil {
				t.Fatal("invalid media history accepted")
			}
		})
	}
}

func TestMixedMediaPromptPlan(t *testing.T) {
	media := []modelapi.MediaInput{
		modelapi.NewImageMediaInput(image.NewRGBA(image.Rect(0, 0, 1, 1))),
		modelapi.NewAudioMediaInput([]float32{1}),
	}
	encode := func(count int) func(context.Context, modelapi.MediaInput) (imagePromptItem, error) {
		return func(context.Context, modelapi.MediaInput) (imagePromptItem, error) {
			return imagePromptItem{Embeddings: make([]float32, count*2), Count: count}, nil
		}
	}
	prompt := testcheck.Must(executeMixedMediaPromptPlan(
		t.Context(), gemma4PromptTokenizer{}, media, []string{"a", "b", "c"},
		mixedMediaPromptPlan{
			Family: "test", AddSpecial: true, EmbeddingWidth: 2, PromptLabel: "test history", Render: renderMixedMediaHistory,
			Kinds: map[modelapi.MediaKind]mixedMediaKindPlan{
				modelapi.MediaImage: {Placeholder: "<|image|>", PlaceholderLabel: "image placeholder", Open: "<i>", Close: "</i>", Attention: true, Encode: encode(2)},
				modelapi.MediaAudio: {Placeholder: "<|audio|>", PlaceholderLabel: "audio placeholder", Open: "<a>", Close: "</a>", Encode: encode(1)},
			},
		},
	))(t)
	if prompt.EmbeddingWidth != 2 || prompt.EmbeddingStart != 4 ||
		!slices.Equal(prompt.EmbeddingTokenIndices, []uint32{4, 5, 14}) ||
		!slices.Equal(prompt.AttentionBlocks, []modelapi.AttentionBlock{{Start: 4, End: 6}}) {
		t.Fatalf("mixed-media prompt = %+v", prompt)
	}
}

func TestCompiledImagePromptPrograms(t *testing.T) {
	plan := delimitedImagePromptPlan(
		"fixture", "<|image|>", "fixture image placeholder", true, 2, "<i>", "</i>",
	)
	prompt := testcheck.Must(executeImagePromptPlan(
		t.Context(), gemma4PromptTokenizer{},
		[]image.Image{image.NewRGBA(image.Rect(0, 0, 1, 1))}, []string{"a", "b"}, plan,
		func(context.Context, image.Image) (imagePromptItem, error) {
			return imagePromptItem{Embeddings: make([]float32, 4), Count: 2, RunCount: 2}, nil
		},
	))(t)
	if prompt.EmbeddingWidth != 2 || len(prompt.EmbeddingTokenIndices) != 2 || len(prompt.Embeddings) != 4 {
		t.Fatalf("compiled image prompt = %+v", prompt)
	}
}

func TestQwen35VideoPromptText(t *testing.T) {
	prompt := Qwen35VideoPromptText("", "Question", 2, 2, 24, true)
	want := "<|im_start|>user\n<|vision_start|>" +
		"<0.0 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>" +
		"<0.1 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>" +
		"<|vision_end|>Question<|im_end|>\n<|im_start|>assistant\n<think>\n"
	if prompt != want {
		t.Fatalf("video prompt = %q, want %q", prompt, want)
	}
}

func TestCompileMediaPromptRuns(t *testing.T) {
	runs := testcheck.Must(compileMediaPromptRuns(gemma4PromptTokenizer{}, mediaPromptRunPlan{
		Prompt: "a<|video|><|video|>b<|video|><|video|>", Placeholder: "<|video|>",
		Runs: 2, TokensPerRun: 2, PromptLabel: "video prompt",
		PlaceholderLabel: "video placeholder", RunsLabel: "video prompt",
	}))(t)
	if !slices.Equal(runs.Starts, []int{1, 4}) ||
		!slices.Equal(runs.Indices, []uint32{1, 2, 4, 5}) {
		t.Fatalf("media runs = starts %v indices %v", runs.Starts, runs.Indices)
	}
}

func TestSpatialPositionsGrid2D(t *testing.T) {
	positions := testcheck.Must(compileSpatialPositions(10, positionGrid2D, []spatialPositionChunk{{
		Start: 2, Extents: [tensor.TripleExtent]int{2, 2},
	}}))(t)
	want := [4][]uint32{
		{0, 1, 2, 2, 2, 2, 4, 5, 6, 7},
		{0, 1, 2, 2, 3, 3, 4, 5, 6, 7},
		{0, 1, 2, 3, 2, 3, 4, 5, 6, 7},
		{0, 1, 0, 0, 0, 0, 4, 5, 6, 7},
	}
	for axis := range positions {
		for index := range positions[axis] {
			if positions[axis][index] != want[axis][index] {
				t.Fatalf("axis %d position %d = %d, want %d", axis, index, positions[axis][index], want[axis][index])
			}
		}
	}
}

func TestSpatialPositionsMultipleGrid2D(t *testing.T) {
	positions := testcheck.Must(compileSpatialPositions(12, positionGrid2D, []spatialPositionChunk{
		{Start: 2, Extents: [tensor.TripleExtent]int{1, 2}},
		{Start: 8, Extents: [tensor.TripleExtent]int{1, 2}},
	}))(t)
	want := [4][]uint32{
		{0, 1, 2, 2, 4, 5, 6, 7, 8, 8, 10, 11},
		{0, 1, 2, 2, 4, 5, 6, 7, 8, 8, 10, 11},
		{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
		{0, 1, 0, 0, 4, 5, 6, 7, 0, 0, 10, 11},
	}
	for axis := range positions {
		for index := range positions[axis] {
			if positions[axis][index] != want[axis][index] {
				t.Fatalf("axis %d position %d = %d, want %d", axis, index, positions[axis][index], want[axis][index])
			}
		}
	}
}

func TestSpatialPositionsVariableGrid2D(t *testing.T) {
	positions := testcheck.Must(compileSpatialPositions(11, positionGrid2D, []spatialPositionChunk{
		{Start: 2, Extents: [tensor.TripleExtent]int{2, 2}},
		{Start: 7, Extents: [tensor.TripleExtent]int{1, 2}},
	}))(t)
	want := [4][]uint32{
		{0, 1, 2, 2, 2, 2, 4, 5, 5, 7, 8},
		{0, 1, 2, 2, 3, 3, 4, 5, 5, 7, 8},
		{0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8},
		{0, 1, 0, 0, 0, 0, 4, 0, 0, 7, 8},
	}
	for axis := range positions {
		if !slices.Equal(positions[axis], want[axis]) {
			t.Fatalf("axis %d positions = %v, want %v", axis, positions[axis], want[axis])
		}
	}
	if _, err := compileSpatialPositions(4, positionGrid2D, []spatialPositionChunk{{
		Start: 2, Extents: [tensor.TripleExtent]int{2, 2},
	}}); err == nil {
		t.Fatal("out-of-range variable chunk accepted")
	}
}
