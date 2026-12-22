package latentimage

import (
	"errors"
	"image"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/roundoff"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestKleinDenoiserPackedGraph(t *testing.T) {
	for _, size := range [][3]int{{1344, 768, 4032}, {1024, 1024, 4096}} {
		p := testcheck.Must(compileKleinDenoiser(size[0], size[1], false))(t)
		plan := testcheck.Must(executor.CompileIndexed(p.velocity))(t)
		shape := tensor.MustShape(128, uint64(size[2]))
		if p.velocity.Shape != shape || p.latent.Shape != shape || p.text.Shape != tensor.MustShape(7680, 512) {
			t.Fatalf("%v: text %v, latent %v, velocity %v", size, p.text.Shape, p.latent.Shape, p.velocity.Shape)
		}
		count := map[dtype.Type]int{}
		for _, node := range p.weights {
			if _, ok := plan.Graph.InputSlot(node); !ok {
				t.Fatalf("unbound %s", node.Name)
			}
			count[node.Type]++
		}
		if len(p.weights) != 149 || count[dtype.Q8_0] != 80 || count[dtype.BF16] != 9 || count[dtype.F32] != 60 {
			t.Fatalf("unexpected Klein 4B projection and scale counts %v", count)
		}
	}
}

// TestKleinRotaryCoordinates checks the adjacent channel pairs against gen_flux_ids and rope at 532d2c15c4.
func TestKleinRotaryCoordinates(t *testing.T) {
	const tokens = 512 + 2*3 + 1 + 2
	b := tensor.NewBuilder()
	x := b.Input("head", dtype.F32, tensor.MustShape(128, 1, tokens))
	y := kleinRotary(b, 2, 3, image.Pt(1, 1), image.Pt(1, 2))(x)
	testcheck.NoError(t, b.Err())
	data := make([]float32, 128*tokens)
	for i := 0; i < len(data); i += 2 {
		data[i] = 1
	}
	out := testcheck.Must(reference.Execute([]*tensor.Tensor{y}, map[*tensor.Tensor]reference.Value{x: {Shape: x.Shape, Data: data}}))(t)
	for token, ids := range map[int][4]float64{3: {0, 0, 0, 3}, 512: {0, 0, 0, 0}, 517: {0, 1, 2, 0}, 518: {10, 0, 0, 0}, 520: {20, 1, 0, 0}} {
		for axis, position := range ids {
			for pair := range 16 {
				angle := position / math.Pow(2000, float64(pair)/16)
				offset := token*128 + axis*32 + pair*2
				cosine, sine := out[y].Data[offset], out[y].Data[offset+1]
				// Bound float32 rounding of frequency and angle, then
				// one unit at scale one for the sine or cosine.
				limit := roundoff.F32Epsilon * (2*math.Abs(angle) + 1)
				if math.Abs(float64(cosine)-math.Cos(angle)) > limit || math.Abs(float64(sine)-math.Sin(angle)) > limit {
					t.Fatalf("token %d axis %d pair %d: (%g,%g) for angle %g", token, axis, pair, cosine, sine, angle)
				}
			}
		}
	}
}

func TestKleinAndZImageSessionDispatch(t *testing.T) {
	for _, entry := range testcheck.Must(profileCatalog())(t) {
		if entry.Packed == nil && entry.Turbo == nil {
			continue
		}
		root := t.TempDir()
		path := filepath.Join(root, entry.Files.Transformer)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0755))
		testcheck.NoError(t, os.WriteFile(path, nil, 0644))
		files, p, err := ResolvePackedFiles(root)
		testcheck.NoError(t, err)
		fast := testcheck.Must(p.WithSageAttention())(t)
		if p.ID == fast.ID {
			t.Fatal("attention change kept the old profile")
		}
		if entry.Turbo != nil {
			s := testcheck.Must(NewFlowSession(t.Context(), files, fast, 128, 128))(t)
			testcheck.NoError(t, s.Close(t.Context()))
			pic := image.NewNRGBA(image.Rect(0, 0, 128, 128))
			for _, pictures := range [][]image.Image{{nil}, {pic, pic}, {image.NewNRGBA(image.Rect(0, 0, 128, 64))}} {
				if _, err := NewFlowSession(t.Context(), files, fast, 128, 128, pictures...); err == nil || errors.Is(err, os.ErrNotExist) {
					t.Fatalf("invalid Turbo init images reached VAE loading: %v", err)
				}
			}
			if _, err := NewFlowSession(t.Context(), files, fast, 128, 128, pic); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("expected the missing VAE for one matching Turbo init image, got %v", err)
			}
		} else if _, err := NewFlowSession(t.Context(), files, fast, 128, 128); err == nil {
			t.Fatal("Klein accepted an empty transformer")
		}
	}
}
