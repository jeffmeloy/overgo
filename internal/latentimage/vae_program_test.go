package latentimage

import (
	"fmt"
	"hash/fnv"
	"math"
	"slices"
	"testing"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// syntheticVAEDecoder builds a tiny but structurally faithful QwenImage spatial
// decoder (z=4, base=8, dim_mult [1,2] -> 2x spatial, 1 res block) with
// deterministic weights, so the decode graph can be validated op-for-op against
// the host vae.go reference with NO real checkpoint (CI path). It exercises
// every op kind: post_quant pointwise, causal conv, resnet (+shortcut path is
// absent here by construction, matching channel-preserving blocks), global
// spatial attention, nearest-2x resize-conv upsample, and the norm+SiLU+conv head.
func syntheticVAEDecoder(t *testing.T) *VAEDecoder {
	t.Helper()
	const z, base, outCh = 4, 8, 3
	dimMult := []int{1, 2}
	deepest := base * dimMult[len(dimMult)-1] // 16

	w := map[string][]float32{}
	put := func(name string, n int) {
		h := fnv.New64a()
		_, _ = h.Write([]byte(name))
		state := h.Sum64() | 1
		gamma := containsSub(name, "gamma")
		vals := make([]float32, n)
		for i := range vals {
			state = state*6364136223846793005 + 1442695040888963407
			u := float64(state>>11) / float64(1<<53) // [0,1)
			if gamma {
				vals[i] = float32(0.5 + u) // ~[0.5,1.5]
			} else {
				vals[i] = float32((u - 0.5) * 0.2) // ~[-0.1,0.1]
			}
		}
		w[name] = vals
	}
	conv := func(prefix string, cOut, cIn int) {
		put(prefix+".weight", cOut*cIn*27)
		put(prefix+".bias", cOut)
	}
	resnet := func(prefix string, cIn, cOut int) {
		put(prefix+".norm1.gamma", cIn)
		conv(prefix+".conv1", cOut, cIn)
		put(prefix+".norm2.gamma", cOut)
		conv(prefix+".conv2", cOut, cOut)
		if cIn != cOut {
			put(prefix+".conv_shortcut.weight", cOut*cIn)
			put(prefix+".conv_shortcut.bias", cOut)
		}
	}

	// post_quant + conv_in
	put("post_quant_conv.weight", z*z)
	put("post_quant_conv.bias", z)
	conv("decoder.conv_in", deepest, z)
	// mid: resnet, attention, resnet at deepest
	resnet("decoder.mid_block.resnets.0", deepest, deepest)
	put("decoder.mid_block.attentions.0.norm.gamma", deepest)
	put("decoder.mid_block.attentions.0.to_qkv.weight", 3*deepest*deepest)
	put("decoder.mid_block.attentions.0.to_qkv.bias", 3*deepest)
	put("decoder.mid_block.attentions.0.proj.weight", deepest*deepest)
	put("decoder.mid_block.attentions.0.proj.bias", deepest)
	resnet("decoder.mid_block.resnets.1", deepest, deepest)
	// up_blocks (dim_mult reversed): b0 blockOut=16 (2 resnets + upsampler 16->8),
	// b1 blockOut=8 (2 resnets, no upsampler).
	ch := deepest
	resnet("decoder.up_blocks.0.resnets.0", ch, 16)
	resnet("decoder.up_blocks.0.resnets.1", 16, 16)
	put("decoder.up_blocks.0.upsamplers.0.resample.1.weight", 8*16*9)
	put("decoder.up_blocks.0.upsamplers.0.resample.1.bias", 8)
	resnet("decoder.up_blocks.1.resnets.0", 8, 8)
	resnet("decoder.up_blocks.1.resnets.1", 8, 8)
	// head
	put("decoder.norm_out.gamma", 8)
	conv("decoder.conv_out", outCh, 8)

	mean := make([]float64, z)
	std := make([]float64, z)
	for i := range mean {
		mean[i] = 0.05 * float64(i-1)
		std[i] = 1.0 + 0.1*float64(i)
	}
	cfg := vaeConfigJSON{
		ClassName: "fixture-vae", BaseDim: base, DimMult: dimMult, ZDim: z,
		NumResBlks: 1, LatentsMean: mean, LatentsStd: std,
	}
	d := &VAEDecoder{ZDim: z, LatentsMean: dtype.Float64SliceToFloat32(mean), LatentsStd: dtype.Float64SliceToFloat32(std)}
	if err := d.build(w, cfg); err != nil {
		t.Fatalf("synthetic build: %v", err)
	}
	if d.SpatialScale != 2 || d.OutChannels != outCh {
		t.Fatalf("synthetic geometry scale=%d out=%d", d.SpatialScale, d.OutChannels)
	}
	return d
}

func containsSub(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

// TestVAEProgramReferenceMatchesHost proves the backend-agnostic decode graph
// reproduces the host vae.go reference op-for-op on the reference backend (both
// f64 accumulation). This is the CI oracle: no checkpoint, pure logic. It also
// holds the host decode to repeating itself bit for bit, for the real Krea
// decoder too (TestVAEDecodeCUDARealModelMatchesHost): the decode writes only
// buffers it allocates, and its convolution, resize, channel-mix and attention
// kernels fan out across the host's workers for the fixture's extents as for
// the real decoder's, so a decode that left state behind or a fan-out whose
// result depends on scheduling differs here between the two decodes.
func TestVAEProgramReferenceMatchesHost(t *testing.T) {
	d := syntheticVAEDecoder(t)
	const lh, lw = 6, 5
	z := make([]float32, d.ZDim*lh*lw)
	state := uint64(0x1234567)
	for i := range z {
		state = state*6364136223846793005 + 1442695040888963407
		z[i] = float32((float64(state>>11)/float64(1<<53) - 0.5) * 2)
	}

	wantPix, woh, wow, err := d.DecodeImage(z, lh, lw)
	if err != nil {
		t.Fatalf("host DecodeImage: %v", err)
	}
	againPix, _, _, err := d.DecodeImage(z, lh, lw)
	if err != nil {
		t.Fatalf("host DecodeImage, again: %v", err)
	}
	if !slices.EqualFunc(wantPix, againPix, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
		t.Fatal("the host decode of one latent differs between two decodes")
	}
	prog, err := CompileVAEProgram(d, lh, lw, dtype.F32)
	if err != nil {
		t.Fatalf("CompileVAEProgram: %v", err)
	}
	gotPix, goh, gow, err := prog.DecodeGraph(reference.Execute, d.LatentsMean, d.LatentsStd, z)
	if err != nil {
		t.Fatalf("DecodeGraph: %v", err)
	}
	if goh != woh || gow != wow {
		t.Fatalf("geometry graph %dx%d != host %dx%d", gow, goh, wow, woh)
	}
	if len(gotPix) != len(wantPix) {
		t.Fatalf("pixel count graph=%d host=%d", len(gotPix), len(wantPix))
	}
	maxAbs := 0.0
	u8Diff := 0
	for i := range wantPix {
		if a := math.Abs(float64(wantPix[i]) - float64(gotPix[i])); a > maxAbs {
			maxAbs = a
		}
		if media.SignedUnitF32ToU8(wantPix[i]) != media.SignedUnitF32ToU8(gotPix[i]) {
			u8Diff++
		}
	}
	t.Logf("graph vs host vae.go: max_abs=%.3e u8_diff=%d/%d (%dx%d RGB)", maxAbs, u8Diff, len(wantPix), gow, goh)
	if maxAbs > 1e-4 {
		t.Fatalf("graph/host divergence max_abs=%.3e exceeds 1e-4", maxAbs)
	}
	if u8Diff != 0 {
		t.Fatalf("graph/host u8 mismatch on %d pixels (must be bit-exact)", u8Diff)
	}
}

// DecodeGraph runs the compiled decode through run (reference.Execute for the
// host golden, the CUDA executor closure for the device). z is the CHW latent
// [ZDim][h][w] vae.go consumes; the returned pixels are planar CHW
// [OutChannels][OutH][OutW] in [-1,1], identical in shape to
// VAEDecoder.DecodeImage. mean/std are the per-channel denorm stats.
func (p *VAEProgram) DecodeGraph(run graphruntime.Runner, mean, std []float32, z []float32) (pixels []float32, outH, outW int, err error) {
	plane := p.H * p.W
	if err := checked.Length(z, p.ZDim, plane); err != nil {
		return nil, 0, 0, fmt.Errorf("vae program: latent: %w", err)
	}
	if err := media.ValidateChannelMoments(mean, std, p.ZDim); err != nil {
		return nil, 0, 0, fmt.Errorf("vae program: latent normalization: %w", err)
	}
	// denorm + CHW->HWC transpose: hwc[pos*ZDim+ch] = z[ch*plane+pos]*std+mean.
	hwc := make([]float32, len(z))
	for ch := range p.ZDim {
		m, s := mean[ch], std[ch]
		for pos := range plane {
			hwc[pos*p.ZDim+ch] = z[ch*plane+pos]*s + m
		}
	}
	feeds := make(map[*tensor.Tensor]reference.Value, len(p.feeds)+tensor.SingletonExtent)
	for _, f := range p.feeds {
		elements, _ := f.node.Shape.Elements()
		if !checked.Equal(uint64(len(f.data)), elements) {
			return nil, 0, 0, fmt.Errorf("vae program: feed len=%d want %d", len(f.data), elements)
		}
		feeds[f.node] = reference.Value{Shape: f.node.Shape, Data: f.data}
	}
	feeds[p.Latent] = reference.Value{Shape: p.Latent.Shape, Data: hwc}

	results, err := run([]*tensor.Tensor{p.Output}, feeds)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("vae program: run: %w", err)
	}
	out := results[p.Output].Data
	// HWC->CHW transpose back to the planar [C][H][W] vae.go returns.
	chw, err := media.UnpackPlanar(out, p.OutChannels, p.OutH, p.OutW, tensor.SingletonExtent, media.PatchChannelsLast)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("vae program: output: %w", err)
	}
	return chw, p.OutH, p.OutW, nil
}

// TestCompileVAEProgramRefusesUnrepresentableExtents holds the picture programs
// to an error, not a panic, for extents whose shapes overflow, plain and packed:
// such an extent reaches them from a request, on a goroutine nothing recovers.
func TestCompileVAEProgramRefusesUnrepresentableExtents(t *testing.T) {
	t.Parallel()
	const huge = 1 << 30
	plain := syntheticVAEDecoder(t)
	if _, err := CompileVAEProgram(plain, huge, huge, dtype.F32); err == nil {
		t.Fatal("plain decoder compiled an unrepresentable extent")
	}
	packed := *plain
	packed.patch = tensor.PairedExtent
	width := testcheck.Must(media.PatchVectorWidth(plain.ZDim, packed.patch))(t)
	packed.LatentsMean, packed.latentVariance = make([]float32, width), make([]float32, width)
	if _, err := CompileVAEProgram(&packed, huge, huge, dtype.F32); err == nil {
		t.Fatal("packed decoder compiled an unrepresentable extent")
	}
	const hugeGrid = 1 << 31
	if _, err := compileRotaryDenoiserProgram(denoiserSpec(), syntheticEpsilon, hugeGrid, hugeGrid, tensor.SingletonExtent, nil, dtype.F32, rotaryOptions{}); err == nil {
		t.Fatal("rotary denoiser compiled an unrepresentable extent")
	}
	if _, err := CompileDenoiserProgram(syntheticSpec(), syntheticEpsilon, []bool{true}, nil, hugeGrid, hugeGrid, dtype.F32, false); err == nil {
		t.Fatal("denoiser compiled an unrepresentable extent")
	}
}
