//go:build modeltest

package inference

import (
	"context"
	"image"
	"image/color"
	"image/draw"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestQwen4EncoderMatchesOrdinaryPrefill compares each complete matrix
// to ordinary native prefill on the pinned trunk, with the BF16 projector for
// the image. The controls retained the raw residuals beside the normal output
// head at c3aa8197a on a 4090 D. The digests cover little-endian F32
// rows after an independent host mean in stream order.
// H3 qwen4_native.py at 8a38d362380bac49107579136ecf8ea12dced72e:
// layer zero is the embedding, layer N the learned mix before final norm.
func TestQwen4EncoderMatchesOrdinaryPrefill(t *testing.T) {
	const name = "Qwen4-35B-A3B"
	ctx := t.Context()
	paths := testcheck.Must(model.OpenPinnedRecipe(name, modeltest.Directory(t, name)))(t).Paths()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, paths[0], recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHybridNative))(t)
	r := testcheck.Must(OpenWithProgram(ctx, &loaded, OpenOptions{HoldExperts: true}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	path := testcheck.Must(r.Projections())(t)
	if path.Products != NativeProducts || r.Spec().HyperConnectionCount != 4 || r.Spec().BlockCount != 40 {
		t.Fatalf("unexpected encoder shape or arithmetic %v", path)
	}
	prompt := func(q string) string {
		return testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: q}}, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
	}
	// The native open requests cells where supported. The qualified run
	// realized F32 cache with native products. Require that exact pair.
	path.Cache = F32Cache
	text := prompt("Respond with just the capital of Germany.")
	tokens := testcheck.Must(r.TokenizeText(text, true, true))(t)
	layers := []int32{0, 1, 4, 20, 39, 40}
	width := int(r.Spec().EmbeddingLength)
	digest := func(row []float32) string { return artifact.SHA256Hex(binaryschema.LittleEndian.Float32s(row)) }
	type projectedEncoder interface {
		ExtractProjectedLayerInputs(context.Context, []tokenizer.TokenID, modelapi.ProjectedInputs, []int32) (reference.Value, error)
	}
	visual, supportsVision := any(r).(projectedEncoder)
	read := func(ids []tokenizer.TokenID, projection *modelapi.ProjectedInputs, taps []int32, want []string) uint64 {
		t.Helper()
		before := testcheck.Must(r.DeviceExecutionStats())(t)
		start := time.Now()
		var got reference.Value
		run := testcheck.Must(r.RunOnProjections(ctx, path, func() error {
			var err error
			if projection == nil {
				got, err = r.ExtractLayerInputs(ctx, ids, taps)
			} else {
				got, err = visual.ExtractProjectedLayerInputs(ctx, ids, *projection, taps)
			}
			return err
		}))(t)
		if slices.Max(taps) == 0 {
			for _, key := range run.Executed.Keys {
				if key.Op == tensor.OpMulMat || key.Op == tensor.OpMoE {
					t.Fatalf("embedding-only capture executed %s", key.Name)
				}
			}
		}
		elapsed := time.Since(start)
		launches := testcheck.Must(r.DeviceExecutionStats())(t).KernelLaunches - before.KernelLaunches
		t.Logf("%d tokens, taps %v, %s, %d launches, precision %s", len(ids), taps, elapsed, launches, run.Executed.Digest)
		if got.Shape != tensor.MustShape(uint64(width*len(taps)), uint64(len(ids))) || len(got.Data) != width*len(taps)*len(ids) {
			t.Fatalf("bad hidden extent %v", got.Shape)
		}
		for j, tap := range taps {
			data := make([]float32, 0, len(ids)*width)
			for i := range ids {
				start := (i*len(taps) + j) * width
				data = append(data, got.Data[start:start+width]...)
			}
			if h := digest(data); h != want[slices.Index(layers, tap)] {
				t.Errorf("layer %d differs from full prefill, digest %s", tap, h)
			}
		}
		return launches
	}
	textRows := []string{
		"f9a4cb9fb027de8e41360be332c47fb8d4e39f5ce0f263aaf067aab0aa9090e8",
		"32d402f37a399a4700258102cffce400ed9f8e2961e35aea95b15f7743d04545",
		"8b5cebc706421b7ce1ff6c9228d4da88717ee9e3f01658d931e72a300a77fdc1",
		"552a40600bec1dd1a9289b5d2ca017acb31eeb6fd4b44b4a187b2740cc2e5b3c",
		"05f7ecf3d8123ebd64f850058de9698dead42b0495377024b8d21216dce2f84a",
		"390875695d09b9c58edefb13940f99537ee6456416257f956780b2fa25f81620",
	}
	imageRows := []string{
		"e9b20be2334498ccebc6511c23128ac2ed22023be0062fd5cb8775638439989d",
		"fca87f907c521811602e0a7837d735e2d88844ba61a8bfab19a5509012f5a4fc",
		"497a01d6e33d24ec44af18ae3b75b4f03aa4c25bb26cb595ae9fb60970f0092f",
		"54b453c3f5518718e931f8ecc1a77e8b2dd0f2995062022cdaf5bb8bb4e0fbbd",
		"c9805d5a49c32e53a758ee1e430ccf300ef03ba793917522387e6423bc169b1d",
		"3e72c389aac03f97a61f7f2cc4b8ec1aac3fa5b08be1e86256d977c18702240e",
	}
	full := read(tokens, nil, layers, textRows)
	early := read(tokens, nil, []int32{4, 0, 1}, textRows)
	embedding := read(tokens, nil, []int32{0}, textRows)
	if embedding >= early || early >= full {
		t.Fatalf("embedding ran %d kernels, early exit %d, full %d", embedding, early, full)
	}
	for _, invalid := range [][]int32{nil, {-1}, {41}} {
		if _, err := r.ExtractLayerInputs(ctx, tokens, invalid); err == nil {
			t.Errorf("accepted invalid layers %v", invalid)
		}
	}
	if !supportsVision {
		t.Fatal("missing projected encoder")
	}
	file := paths[len(paths)-1]
	_, _, profile, err := projector.InspectProjection(ctx, file, nil)
	testcheck.NoError(t, err)
	vision := testcheck.Must(projector.OpenSession(ctx, file, projector.OpenOptions{CUDA: true, MediaPreprocess: profile}))(t)
	defer func() { testcheck.NoError(t, vision.Close()) }()
	before, after, _ := strings.Cut(prompt("<image>What color is this image? Answer with one word."), "<image>")
	im := image.NewRGBA(image.Rect(0, 0, 256, 256))
	draw.Draw(im, im.Bounds(), image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	encoded := testcheck.Must(vision.BuildImagesPrompt(ctx, r, []image.Image{im}, []string{before, after}, modelapi.PromptOptions{History: true}))(t)
	ids, projection, err := modelapi.CompileProjectedInputs(encoded, r.Spec().EmbeddingLength)
	testcheck.NoError(t, err)
	if projection.MultiAxisPositions == nil || len(projection.EmbeddingOverrides) == 0 || len(ids) != 100 || len(tokens) != 31 {
		t.Fatal("changed text or vision prompt")
	}
	read(ids, &projection, layers, imageRows)

	broken := projection
	axes := *projection.MultiAxisPositions
	axes[0] = axes[0][1:]
	broken.MultiAxisPositions = &axes
	if _, err := visual.ExtractProjectedLayerInputs(ctx, ids, broken, layers); err == nil {
		t.Fatal("accepted truncated grid")
	}
	broken = projection
	broken.BidirectionalAttentionBlocks = []modelapi.AttentionBlock{{End: uint32(len(ids) + 1)}}
	if _, err := visual.ExtractProjectedLayerInputs(ctx, ids, broken, layers); err == nil {
		t.Fatal("accepted invalid attention mask")
	}
	restore := testcheck.Must(r.ReleaseDevice(ctx))(t)
	if _, err := r.ExtractLayerInputs(ctx, tokens, layers); err == nil {
		t.Fatal("read from unloaded trunk")
	}
	testcheck.NoError(t, restore(ctx))
	read(ids, &projection, []int32{40, 20, 0}, imageRows)
	read(tokens, nil, layers, textRows)
}
