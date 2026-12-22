//go:build modeltest

package latentvideo

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/latentimage"
	"overgo/internal/quant"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestSDCppConditioningAndTurboLoRA(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	for _, sample := range []struct {
		model, revision, mode, seed, digest string
		refs                                int
	}{
		{"flux2-klein-4b", "004c5cd45fc1b6f0", "edits", "42", "52714b55e7eb0a5183001ef1f1aeea4b8dab3f071a253040995a1959ec2728cd", 1},
		{"flux2-klein-4b", "004c5cd45fc1b6f0", "edits", "43", "c76fa41356f454025e3f5c56f13eb3061ee53e077da4492d7e3a8e8640924201", 4},
		{"z-image-turbo", "f3474f68ad26d594", "init", "42", "e1720bdec203e23e789157b32f7b181fdb8e5006fafa7804d25b5863569691c9", 0},
	} {
		t.Run(sample.mode+sample.seed, func(t *testing.T) {
			files, p, err := latentimage.ResolvePackedFiles(roots.References(sample.model, sample.revision))
			testcheck.NoError(t, err)
			base := roots.References(sample.model, "532d2c15c4", sample.mode, sample.seed)
			var capture struct {
				Request struct {
					Width, Height int
					Seed          int64
					Prompt        string
					RefImages     [][]byte `json:"ref_images"`
					InitImage     []byte   `json:"init_image"`
					Strength      float64
				}
			}
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(artifact.ReadContentFile(base+".json"))(t), &capture))
			q := capture.Request
			decode := func(data []byte) image.Image { return testcheck.Must(png.Decode(bytes.NewReader(data)))(t) }
			in := latentimage.FlowInputs{Still: &p, Width: q.Width, Height: q.Height}
			for _, ref := range q.RefImages {
				in.RefImages = append(in.RefImages, decode(ref))
			}
			if len(q.InitImage) > 0 {
				in.InitImage = decode(q.InitImage)
			}
			c := testcheck.Must(latentimage.BindFlowConditioning(files, in))(t)
			want := testcheck.Must(artifact.ReadContentFile(base + ".png"))(t)
			t.Run("host", func(t *testing.T) {
				if len(c.Grids) != sample.refs || len(c.Pictures) != max(1, sample.refs) || c.Strength != q.Strength || (sample.refs == 0 && q.Strength != 0.7) {
					t.Fatal("picture slots or strength differ from sd-server")
				}
				for i, grid := range c.Grids {
					if grid != image.Pt(84, 48) || c.Pictures[i] != in.RefImages[i] {
						t.Fatalf("reference %d moved or resized to %v", i, grid)
					}
				}
				if sample.refs == 4 {
					in.RefImages = append(in.RefImages, in.RefImages[0])
					if _, err := latentimage.BindFlowConditioning(files, in); err == nil {
						t.Fatal("accepted five references")
					}
				}
				if artifact.SHA256Hex(want) != sample.digest {
					t.Fatal("sd-server reference changed")
				}
			})
			t.Run("device", func(t *testing.T) {
				ctx := t.Context()
				session := testcheck.Must(latentimage.NewFlowSession(ctx, files, p, q.Width, q.Height, c.Pictures...))(t)
				defer func() { testcheck.NoError(t, session.Close(ctx)) }()
				render := testcheck.Must(session.Draw(ctx, latentimage.Request{Prompt: q.Prompt, Seed: q.Seed, Width: q.Width, Height: q.Height, Steps: p.Sampling.DefaultSteps, Denoise: q.Strength}))(t)
				// As in the pinned still verdict, require a closer match to the server
				// than either image has to the unchanged input.
				rgba := func(src image.Image) *image.RGBA {
					dst := image.NewRGBA(src.Bounds())
					draw.Draw(dst, dst.Rect, src, image.Point{}, draw.Src)
					return dst
				}
				got, stock, src := rgba(decode(render.PNG)), rgba(decode(want)), rgba(c.Pictures[0])
				if got.Rect != stock.Rect || src.Rect != stock.Rect {
					t.Fatal("changed canvas")
				}
				distance := func(a, b []byte) int64 {
					var d int64
					for i, x := range a {
						v := int64(x) - int64(b[i])
						d += v * v
					}
					return d
				}
				if d := distance(got.Pix, stock.Pix); d >= distance(got.Pix, src.Pix) || d >= distance(stock.Pix, src.Pix) {
					t.Fatalf("edit does not match server better than input: %d", d)
				}
			})
		})
	}
	t.Run("FL2VA", func(t *testing.T) {
		root := roots.References("minimax-h3", "74f340a66930dc5c")
		files := latentimage.PackedFiles{Transformer: filepath.Join(root, "minimax_h3_fl2va_pruned-Q4_K_M.gguf"), VAE: filepath.Join(root, "vae/minimax_h3_video_vae_fp16.safetensors")}
		lora := latentimage.FlowLoRA{Path: filepath.Join(root, "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"), File: testcheck.Must(artifact.ParseID("file:sha256:c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc"))(t), Multiplier: 1}
		frame := func(blue byte) image.Image {
			img := image.NewRGBA(image.Rect(0, 0, 64, 64))
			for y := range 64 {
				for x := range 64 {
					img.SetRGBA(x, y, color.RGBA{R: byte(4 * x), G: byte(4 * y), B: blue, A: 255})
				}
			}
			return img
		}
		p := FL2VA(true, true, true)
		r := latentimage.FlowInputs{Video: p, Width: 64, Height: 64, Frames: 56, FPS: 24, Steps: p.Steps, Seed: 42, InitImage: frame(0), EndImage: frame(255), LoRA: &lora}
		c := testcheck.Must(latentimage.BindFlowConditioning(files, r))(t)
		t.Run("host", func(t *testing.T) {
			if !slices.Equal(c.Keyframes, []int{0, 55}) || !slices.Equal(c.Pictures, []image.Image{r.InitImage, r.EndImage}) {
				t.Fatal("keyframes differ from pipeline/video.cpp")
			}
			for _, change := range []func(*latentimage.FlowInputs){
				func(q *latentimage.FlowInputs) { q.LoRA = nil },
				func(q *latentimage.FlowInputs) { other := lora; other.Multiplier = 0; q.LoRA = &other },
				func(q *latentimage.FlowInputs) { q.Steps = 8 },
				func(q *latentimage.FlowInputs) { q.Frames = 55 },
				func(q *latentimage.FlowInputs) { q.RefImages = c.Pictures },
				func(q *latentimage.FlowInputs) { q.EndImage = image.NewRGBA(image.Rect(0, 0, 64, 32)) },
			} {
				bad := r
				change(&bad)
				if _, err := latentimage.BindFlowConditioning(files, bad); err == nil {
					t.Fatalf("accepted incompatible video inputs %+v", bad)
				}
			}
			// Compile every native site independently of the adapter's own catalog.
			for block := -2; block < 50; block++ {
				prefix := fmt.Sprintf("blocks.%d.", block)
				if block < 0 {
					prefix = fmt.Sprintf("token_refiner.blocks.%d.", block+2)
				}
				b := tensor.NewBuilder()
				var weights tensor.WeightBindings
				g := c.LoRA(tensor.WeightInputs{Builder: b, Bindings: &weights})
				var outputs []*tensor.Tensor
				for _, site := range []struct {
					name    string
					in, out uint64
				}{{"attn.qkv_proj", 5376, 21504}, {"attn.out_proj", 7168, 5376}, {"mlp.fc1", 5376, 28672}, {"mlp.fc2", 14336, 5376}} {
					x := b.Input(site.name, dtype.F32, tensor.MustShape(site.in, 1))
					y := testcheck.Must(g.Project(prefix+site.name, x))(t)
					if y.Shape != tensor.MustShape(site.out, 1) || weights.Node(prefix+site.name+".weight").Type != dtype.Q4K {
						t.Fatalf("bad projection %s%s", prefix, site.name)
					}
					outputs = append(outputs, y)
				}
				graph := testcheck.Must(tensor.CompileProgram(outputs...))(t)
				_ = testcheck.Must(graphruntime.CompileResidentProgram(prefix, nil, outputs))(t)
				factors := 0
				for _, n := range graph.Order() {
					if n.Op == tensor.OpInput && n.Type == dtype.BF16 {
						factors++
					}
				}
				if factors != 8 {
					t.Fatalf("%s has %d BF16 factors", prefix, factors)
				}
			}
		})
		// Raw planar ref_latents[0], ref_latents[1] after add_keyframe in
		// 532d2c15c4 pipeline/video.cpp, GGML eeda9ec48f CPU, six threads,
		// four-step Euler, CFG 1, seed 42 and the two RGB ramps above.
		golden := testcheck.Must(artifact.ReadContentFile("testdata/fl2va-532d2c15.f32"))(t)
		if artifact.SHA256Hex(golden) != "6de81ba3c74f4e5733873b207f5c95dc215968dc720e4184549330b0b17859d5" {
			t.Fatal("changed FL2VA capture")
		}
		var keyframes [2][24][4][4]float32
		testcheck.NoError(t, binary.Read(bytes.NewReader(golden), binary.LittleEndian, &keyframes))
		t.Run("device", func(t *testing.T) {
			for path, digest := range map[string]string{files.Transformer: "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10", files.VAE: "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"} {
				if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
					t.Fatalf("changed %s", path)
				}
			}
			checkTurboProjection(t, files.Transformer, lora.Path, c)
			rows := testcheck.Must(c.Encode(t.Context()))(t)
			if len(rows) != 2*4*96 {
				t.Fatalf("got %d keyframe values", len(rows))
			}
			for frame, planes := range keyframes {
				var diff, norm float64
				for ch, plane := range planes {
					for y, line := range plane {
						for x, v := range line {
							token := frame*4 + (y/2)*2 + x/2
							offset := ch*4 + (y%2)*2 + x%2
							d := float64(rows[token*96+offset]) - float64(v)
							diff += d * d
							norm += float64(v) * float64(v)
						}
					}
				}
				// The F64 host graph differs from the FP16 GGML convolutions
				// by 0.070% and 0.076% relative L2, each below one FP16
				// spacing at unity. Budget one spacing per implementation.
				spacing := float64(quant.Float16ToFloat32(quant.Float32ToFloat16(1)+1)) - 1
				if relative := math.Sqrt(diff / norm); !(relative <= 2*spacing) {
					t.Fatalf("frame %d relative L2 %g", frame, relative)
				}
			}
		})
	})
}

// checkTurboProjection compares a one-hot product with a column of W + BA.
// This reads the physical Q4_K and BF16 values independently of graph binding.
func checkTurboProjection(t *testing.T, path, adapter string, c latentimage.FlowConditioning) {
	const site = "blocks.0.attn.out_proj"
	const in, out, rank = 7168, 5376, 128
	ctx := t.Context()
	b := tensor.NewBuilder()
	var weights tensor.WeightBindings
	g := c.LoRA(tensor.WeightInputs{Builder: b, Bindings: &weights})
	x := b.Input("activation", dtype.F32, tensor.MustShape(in, 1))
	y := testcheck.Must(g.Project(site, x))(t)
	s := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, s.Close(ctx)) }()
	p := testcheck.Must(s.Compile(ctx, "turbo", nil, y))(t)
	testcheck.NoError(t, g.Bind(ctx, s, p))
	base := testcheck.Must(gguf.Open(path))(t)
	defer func() { testcheck.NoError(t, base.Close()) }()
	info, ok := base.Tensor(site + ".weight")
	if !ok {
		t.Fatal("missing base")
	}
	raw := make([]byte, info.Size)
	testcheck.NoError(t, base.ReadTensorData(info, raw))
	testcheck.NoError(t, s.Bind(ctx, p, path, info.Name, weights.Node(info.Name), func() ([]byte, error) { return raw, nil }))
	input := make([]float32, in)
	const col = in - 1
	input[col] = 1
	got := testcheck.Must(s.Execute(ctx, p, map[*tensor.Tensor]reference.Value{x: {Shape: x.Shape, Data: input}}))(t)[y].Data
	src := testcheck.Must(safetensors.OpenFile(adapter))(t)
	defer func() { testcheck.NoError(t, src.Close()) }()
	a := testcheck.Must(safetensors.ReadF32(src.Tensors["diffusion_model."+site+".lora_A.weight"]))(t)
	u := testcheck.Must(safetensors.ReadF32(src.Tensors["diffusion_model."+site+".lora_B.weight"]))(t)
	w := testcheck.Must(quant.Dequantize(dtype.Q4K, raw, in*out))(t)
	var peak, diff, delta float64
	for i := range out {
		var d float64
		for j := range rank {
			d += float64(a[j*in+col]) * float64(u[i*rank+j])
		}
		want := float64(w[i*in+col]) + d
		peak = max(peak, math.Abs(want))
		delta = max(delta, math.Abs(d))
		diff = max(diff, math.Abs(float64(got[i])-want))
	}
	// The existing unmerged F32 adapter bound also has to distinguish
	// this result from the unchanged quantized base.
	if !(diff <= peak*1e-4 && delta > peak*1e-4) {
		t.Fatalf("max error %g, signal %g, adapter change %g", diff, peak, delta)
	}
}
