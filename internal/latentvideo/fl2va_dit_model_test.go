//go:build modeltest

package latentvideo

import (
	"image"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/hostmath"
	"overgo/internal/latentimage"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestFL2VADiTWeights compiles both stages against the installed pruned
// GGUF and turbo pair catalog without allocating a device or running a clip.
func TestFL2VADiTWeights(t *testing.T) {
	root := testcheck.Must(dataroot.Resolve())(t).References("minimax-h3", "74f340a66930dc5c")
	files := latentimage.PackedFiles{Transformer: filepath.Join(root, "minimax_h3_fl2va_pruned-Q4_K_M.gguf")}
	lora := latentimage.FlowLoRA{Path: filepath.Join(root, "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"), File: testcheck.Must(artifact.ParseID("file:sha256:c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc"))(t), Multiplier: 1}
	file := testcheck.Must(gguf.Open(files.Transformer))(t)
	defer func() { testcheck.NoError(t, file.Close()) }()
	freq := testcheck.Must(fl2vaTable(file, "rope.inv_freq", 16))(t)
	table := testcheck.Must(fl2vaTable(file, "adaln_t_table", 8, 1025))(t)
	if freq[0] != 1 || len(table) != 8200 {
		t.Fatal("unexpected FL2VA rotary frequencies or clock")
	}
	r := latentimage.FlowInputs{Video: FL2VA(true, true, true), Width: 864, Height: 480, Frames: 124, FPS: 24, Steps: 4, LoRA: &lora}
	r.InitImage, r.EndImage = image.NewGray(image.Rect(0, 0, r.Width, r.Height)), image.NewGray(image.Rect(0, 0, r.Width, r.Height))
	c := testcheck.Must(latentimage.BindFlowConditioning(files, r))(t)
	checkFL2VAHeads(t, file, c, table)
	const text = 64
	refiner := testcheck.Must(compileFL2VARefiner(file, c, text))(t)
	if refiner.refined.Shape != tensor.MustShape(5376, text) {
		t.Fatal("wrong refined text shape")
	}
	for _, tc := range []struct{ frames, latent, ticks, refs int }{{56, 17, 93, 0}, {124, 37, 207, 2}} {
		layout := testcheck.Must(fl2vaSequence(r.Width, r.Height, tc.frames, text, nil, c.Keyframes[:tc.refs], freq))(t)
		g := testcheck.Must(compileFL2VADiT(file, c, layout))(t)
		if (g.refs == nil) != (tc.refs == 0) || g.videoOut.Shape != tensor.MustShape(96, uint64(27*15*tc.latent)) || g.audioOut.Shape != tensor.MustShape(uint64(2*tc.ticks), 32) {
			t.Fatalf("%d frames: video %v audio %v", tc.frames, g.videoOut.Shape, g.audioOut.Shape)
		}
		nodes := map[string]bool{"adaln_t_table": true, "rope.inv_freq": true}
		quantized := 0
		for _, stage := range []*fl2vaGraph{refiner, g} {
			// Each packed projection also consumes its own down/up pair.
			// One strength is shared across every pair in this graph.
			inputs := len(stage.weights) + 1
			for _, input := range []*tensor.Tensor{stage.text, stage.time, stage.rope, stage.video, stage.audio, stage.refs} {
				if input != nil {
					inputs++
				}
			}
			for _, w := range stage.weights {
				if _, ok := stage.program.Graph.InputSlot(w); !ok {
					t.Fatalf("unreachable weight %s", w.Name)
				}
				nodes[w.Name] = true
				if w.Type == dtype.Q4K {
					quantized++
					inputs += 2
				}
			}
			if len(stage.program.Inputs.Pointers) != inputs {
				t.Fatalf("compiled %d inputs, expected %d with turbo branches", len(stage.program.Inputs.Pointers), inputs)
			}
		}
		if len(nodes) != len(file.Tensors) || quantized != 208 {
			t.Fatalf("bound %d/%d weights with %d Q4_K matrices", len(nodes), len(file.Tensors), quantized)
		}
	}
}

// checkFL2VAHeads runs the actual output graph on the host with a short
// residual stream. Evaluate each target separately to check that the two
// clocks, the output signs and the audio transpose survive packing.
func checkFL2VAHeads(t *testing.T, file *gguf.File, c latentimage.FlowConditioning, table []float32) {
	const width = 5376
	p := fl2vaLayout{text: 2, refs: 1, audio: 4, video: 2}
	g := newFL2VAGraph(c, 9)
	g.time = g.b.Input("time", dtype.F32, tensor.MustShape(8, 3))
	x := g.b.Input("residual", dtype.F32, tensor.MustShape(width, 9))
	g.final(x, p)
	values := make([]float32, 9*width)
	for i := range values {
		values[i] = float32(i%113-56) / 32
	}
	d := fl2vaDiT{table: table}
	times, _, _, _ := d.conditioning(.5)
	feeds := map[*tensor.Tensor]reference.Value{x: {Shape: x.Shape, Data: values}, g.time: {Shape: g.time.Shape, Data: times}}
	weights := map[string][]float32{}
	for _, node := range g.weights {
		info, _ := file.Tensor(node.Name)
		raw := make([]byte, info.Size)
		testcheck.NoError(t, file.ReadTensorData(info, raw))
		weights[node.Name] = testcheck.Must(quant.Dequantize(info.Type, raw, testcheck.Must(info.ElementCount())(t)))(t)
		feeds[node] = reference.Value{Shape: node.Shape, Data: weights[node.Name]}
	}
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{g.videoOut, g.audioOut}, feeds))(t)
	project := func(name string, h []float32, rows, in, out int) []float32 {
		return hostmath.LinearF64New(h, weights["final_layer."+name+".weight"], weights["final_layer."+name+".bias"], rows, in, out)
	}
	for _, head := range []struct {
		name                         string
		start, rows, channels, clock int
		output                       *tensor.Tensor
	}{
		{"video_out", 7, 2, 96, 0, g.videoOut}, {"audio_out", 3, 4, 32, 8, g.audioOut},
	} {
		m := project("adaln_proj.linear", times[head.clock:], 1, 8, 2*width)
		h := make([]float32, width*head.rows)
		hostmath.RMSNormInto(h, values[head.start*width:], weights["final_layer.norm.weight"], head.rows, width, 1e-5)
		for i, v := range h {
			h[i] = v*(1+m[width+i%width]) + m[i%width]
		}
		want := project(head.name, h, head.rows, width, head.channels)
		var diff, norm float64
		for i, v := range want {
			j := i
			if head.output == g.audioOut {
				j = (i%32)*head.rows + i/32
			}
			delta := float64(out[head.output].Data[j] + v)
			diff += delta * delta
			norm += float64(v) * float64(v)
		}
		// Reference nodes round at each F32 operation. The host check
		// rounds only after each F64 dot, bias and normalization.
		if !(diff < 1e-12*norm) {
			t.Fatalf("%s relative squared error %g", head.name, diff/norm)
		}
	}
}
