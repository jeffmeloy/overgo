package latentimage

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

func TestZImageResidentCaptionChange(t *testing.T) {
	const w, h = 32, 16
	p := testcheck.Must(compileZImageDenoiser(w, h, 31, true, false))(t)
	program := testcheck.Must(graphruntime.CompileResidentProgram("Z-Image", nil, []*tensor.Tensor{p.velocity}))(t)
	// Give each weight a distinct address. Aligned captions omit cap_pad_token,
	// so the graph's slot order cannot stand in for the weight names.
	address := make(map[string]driver.DevicePtr)
	for i, node := range p.weights {
		address[node.Name] = driver.DevicePtr(i + 1)
		testcheck.NoError(t, program.Inputs.Set(node, address[node.Name]))
	}
	decoder := new(residentSpatialDecoder)
	d := &ZImageDenoiser{graph: p, program: program, decoder: decoder}
	profile := Profile{Turbo: &turboPolicy{Shift: 3}, Sage: true, Sampling: samplingPolicy{DefaultSteps: 4, TrainTimesteps: 1000}}
	s := &turboSession{profile: profile, width: w, height: h, denoiser: d}
	r := Request{Width: w, Height: h, Steps: profile.Sampling.DefaultSteps}
	for _, rows := range []int{17, 32, 64, 65, 31} {
		// Supply the new encoding directly so preparation needs no model or device.
		s.tokens, s.hidden = make([]int32, rows), make([]float32, rows*zImageTextWidth)
		draw := testcheck.Must(s.prepareFlow(t.Context(), r))(t)
		if s.denoiser != d || d.program != program || d.decoder != decoder || d.graph.text.Shape.RowCount() != uint64(rows) {
			t.Fatalf("caption of %d rows lost the placement or kept the wrong graph", rows)
		}
		for node := range testcheck.Must(d.graph.inputs(draw.Hidden, draw.Latent, 1))(t) {
			slot, ok := program.Graph.InputSlot(node)
			if !ok || program.Inputs.Pointers[slot] != 0 {
				t.Fatalf("caption of %d rows lost dynamic input %s", rows, node.Name)
			}
		}
		for _, node := range d.graph.weights {
			slot, ok := program.Graph.InputSlot(node)
			if !ok || address[node.Name] == 0 || program.Inputs.Pointers[slot] != address[node.Name] {
				t.Fatalf("caption of %d rows lost %s", rows, node.Name)
			}
		}
	}
}

func TestZImageWarmPackedRequest(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	for _, entry := range testcheck.Must(profileCatalog())(t) {
		if entry.Turbo != nil {
			path := filepath.Join(root, entry.Files.Transformer)
			testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0755))
			testcheck.NoError(t, os.WriteFile(path, nil, 0644))
			break
		}
	}
	_, profile, err := ResolvePackedFiles(root)
	testcheck.NoError(t, err)
	r := Request{Width: 32, Height: 16, Seed: 42, Steps: profile.Sampling.DefaultSteps, Prompt: "red cup"}
	g := testcheck.Must(loadPacked(ctx, root, profile, r))(t)
	defer func() { testcheck.NoError(t, g.Close(ctx)) }()
	s := g.flow.(*turboSession)

	// The staged graph gives up its device allocations for decode. Remove
	// the payloads between placements, while keeping the same file header.
	p := testcheck.Must(compileZImageDenoiser(16, 16, 1, false, true))(t)
	p.weights = tensor.WeightBindings{p.weights.Node("x_embedder.bias")}
	name := p.weights[0].Name
	data := bytes.Repeat([]byte{9}, 4*zImageHidden)
	source := func(data []byte) *safetensors.Source {
		bias := testcheck.Must(safetensors.NewTensor(name, "F32", []uint64{zImageHidden}, bytes.NewReader(data), 0, 4*zImageHidden))(t)
		return &safetensors.Source{Tensors: map[string]safetensors.Tensor{name: bias}}
	}
	read := func(data []byte) ([]byte, error) {
		reads := testcheck.Must(p.readers(source(data), s.hostWeights))(t)
		return reads[0]()
	}
	if _, err := read(nil); err == nil {
		t.Fatal("accepted missing weight on first read")
	}
	if !bytes.Equal(testcheck.Must(read(data))(t), data) {
		t.Fatal("first placement changed the upload")
	}
	testcheck.NoError(t, s.releasePlacement(ctx))
	if !bytes.Equal(testcheck.Must(read(nil))(t), data) {
		t.Fatal("warm placement changed the upload")
	}
	testcheck.NoError(t, g.Close(ctx))
	if _, err := read(nil); err == nil {
		t.Fatal("a closed session still supplies weights")
	}
}
