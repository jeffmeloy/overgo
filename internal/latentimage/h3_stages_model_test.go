//go:build modeltest

package latentimage

import (
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7's own values at the places an H3 graph's rounding is decided, recorded from the first step of
// MiniMax-H3-Image's red teapot (stage-rounding.py beside the fixture): eight tokens' heads into and out of
// comfy_kitchen's fused norm and rotation, eight patches into and out of video_patch_proj, with the weights the
// checkpoint holds for both, and the eight tokens' rows into and out of the first block's second feed-forward
// projection, whose int8 weight the checkpoint keeps. Nothing chaotic lies between a stage's input and its output,
// so a native stage in ComfyUI's order leaves it only where float32's error in the norm's sum, a product and an
// addition for each of a head's channels, carries a value across a BF16 rounding: the share of values it can carry
// is that error over a rounding step and each moves one step, so the whole moves at most the root of their product,
// 3.5e-4. Torch in that order sat at 4e-5 and the native head at 0, the projection at 7e-8. The nearest other
// rounding is far outside: a norm rounded before its weight or a head rotated unrounded sits 3e-3 away, and a
// projection whose weights stay as the file holds them 1.6e-3, which is how the image graph drew until this was
// recorded. ComfyUI's own eager fallback for the fused kernel sits 1.7e-3 from the kernel on these heads. The
// second projection's quantizer takes SwiGLU's product of a row's halves unrounded: the native rows sit at 0, and
// at 4.7e-3 where the activated half and the product are each rounded to BF16 first, which is how every H3 graph
// with int8 weights drew until this was recorded.
// The whole draw cannot tell the orders apart. From the same states (condition.safetensors, golden.py) its latent
// sat 6.4% from ComfyUI's at seed 42 and 3.4% at seed 43, and 6.6% and 4.6% in the older order, where ComfyUI's own
// draw with torch's other attention kernel sat 5.5% and 7.0%.
func TestH3StagesAgainstComfy(t *testing.T) {
	reach := math.Sqrt(roundoff.BF16Epsilon * testcheck.MixedRoundingBound(2*h3HeadWidth, 0, 1))
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	path := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-image-comfy", "rounding.safetensors")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != "e04e0350c433b27ccaea05849ecd5e9473eacc77a1101334d1644c10e7cd2c6e" {
		t.Fatalf("unexpected fixture %s", path)
	}
	source := testcheck.Must(safetensors.OpenFile(path))(t)
	defer source.Close()
	read := func(name string) []float32 { return testcheck.Must(safetensors.ReadF32(source.Tensors[name]))(t) }
	heads, patches := read("heads"), read("patches")
	g := newH3Graph(len(heads)/(h3HeadWidth*h3Heads), dtype.F32)
	b := g.b
	g.rope = b.Input("rotation", dtype.F32, tensor.MustShape(96, 1, g.sequence))
	rotation := g.round(g.rope)
	g.sine, g.cosine = g.part(rotation, 0, 48), g.part(rotation, 48, 48)
	head := b.Input("heads", dtype.F32, tensor.MustShape(h3HeadWidth, h3Heads, g.sequence))
	patch := b.Input("patches", dtype.F32, tensor.MustShape(h3Features, uint64(len(patches)/h3Features)))
	stages := map[string]*tensor.Tensor{
		"rotated":   g.rotateHead(g.norm("blocks.0.attn.q_norm", head, h3HeadWidth)),
		"projected": g.dense("video_patch_proj", patch, h3Hidden),
	}
	testcheck.NoError(t, b.Err())
	static := map[*tensor.Tensor][]float32{head: heads, patch: patches, g.rope: read("rotation")}
	for _, weight := range g.weights {
		static[weight] = read(weight.Name)
	}
	session := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, session.Close()) }()
	program := testcheck.Must(compileResidentStatic(ctx, session, "H3 stages", static, nil, stages["rotated"], stages["projected"]))(t)
	result := testcheck.Must(session.Execute(ctx, program, nil))(t)
	// The second projection reads its int8 weight from the checkpoint, in a graph of its own.
	gates := read("gates")
	feed := newH3Graph(len(gates)/(2*h3Feed), dtype.F32)
	feed.convRot = true
	row := feed.b.Input("gates", dtype.F32, tensor.MustShape(2*h3Feed, feed.sequence))
	stages["gated"] = feed.b.MulMat(feed.bind.InputOf(dtype.I8ConvRot, "blocks.0.mlp.fc2.weight", h3Feed, h3Hidden), feed.gated(row))
	testcheck.NoError(t, feed.b.Err())
	checkpoint := roots.References("bookstudio", "diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors")
	held := testcheck.Must(safetensors.OpenFile(checkpoint))(t)
	defer held.Close()
	second := testcheck.Must(feed.load(ctx, session, "H3 feed-forward", checkpoint, held, map[*tensor.Tensor][]float32{row: gates}, stages["gated"]))(t)
	result[stages["gated"]] = testcheck.Must(session.Execute(ctx, second, nil))(t)[stages["gated"]]
	for name, stage := range stages {
		if apart, _ := attentionAgreement(result[stage].Data, read(name)); !(apart < reach) {
			t.Errorf("%s sits %.3g from ComfyUI's; want under %g", name, apart, reach)
		} else {
			t.Logf("%s sits %.3g from ComfyUI's", name, apart)
		}
	}
}
