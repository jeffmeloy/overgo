package latentimage

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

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
