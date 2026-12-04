//go:build cudatest

package projector

import (
	"bytes"
	"encoding/binary"
	"image"
	"math"
	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/jsonfile"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"slices"
	"testing"
)

func TestQwen3VLDeepstackCUDAMatchesCPU(t *testing.T) {
	path := gguftest.TempGGUF(t, "mmproj.gguf", tinyQwen3VLDeepstackMetadata(), tinyQwen3VLDeepstackTensors())
	cpu, cuda := parityRunners[*Qwen3VLRunner](t, path, fixtureMediaPreprocessOptions(t, OpenOptions{}))
	input := image.NewRGBA(image.Rect(0, 0, 4, 4))
	options := qwen3VLPreprocessOptions{MinPixels: fixtureSmallPixelBudget, MaxPixels: fixtureSmallPixelBudget}
	want := testcheck.Must(cpu.EncodeImage(t.Context(), input, options))(t)
	got := testcheck.Must(cuda.EncodeImage(t.Context(), input, options))(t)
	if len(got.DeepstackEmbeddings) != 1 || len(want.DeepstackEmbeddings) != 1 {
		t.Fatalf("deepstack streams = %d/%d", len(got.DeepstackEmbeddings), len(want.DeepstackEmbeddings))
	}
	compareFloat32Tolerance(t, "Qwen3-VL deepstack", got.DeepstackEmbeddings[0].Data, want.DeepstackEmbeddings[0].Data, 2e-3)
}

// TestQwen3VLHalfMatricesEncodeAsF32 holds the CUDA projector's products to the same bits with its matrix weights
// stored at half precision as with them stored in F32: a fixture whose every weight takes values BF16 holds exactly
// encodes an image to the same embeddings either way, and the BF16 file's runtime keeps its matrices at their stored
// precision, the rest in F32.
func TestQwen3VLHalfMatricesEncodeAsF32(t *testing.T) {
	var spec qwen3VLSpec
	spec.Layers, spec.DeepstackLayers = 1, []bool{true}
	matrices := spec.matrixTensors()
	fixture := func(half bool) string {
		var tensors []gguf.TensorData
		for _, source := range tinyQwen3VLDeepstackTensors() {
			elements := 1
			for _, extent := range source.Shape {
				elements *= int(extent)
			}
			values := make([]float32, elements)
			for index := range values {
				values[index] = float32((index*37+len(source.Name))%17-8) / 16
			}
			if !half || !slices.Contains(matrices, source.Name) {
				tensors = append(tensors, f32Tensor(source.Name, source.Shape, values))
				continue
			}
			bits := make([]uint16, elements)
			for index, value := range values {
				bits[index] = uint16(math.Float32bits(value) >> 16)
			}
			var data bytes.Buffer
			_ = binary.Write(&data, binary.LittleEndian, bits)
			tensors = append(tensors, gguf.TensorData{Name: source.Name, Shape: source.Shape, Type: gguf.DTypeBF16, Data: bytes.NewReader(data.Bytes())})
		}
		return gguftest.TempGGUF(t, "mmproj.gguf", tinyQwen3VLDeepstackMetadata(), tensors)
	}
	// An image of 36 patches, 9 merged: every product has more than the four rows the executor's half-precision
	// kernel reads in place, summing in another order; more take the upconverted weight's SGEMM, the F32 one's.
	const side = 12
	input := image.NewRGBA(image.Rect(0, 0, side, side))
	for index := range input.Pix {
		input.Pix[index] = uint8(index * 29)
	}
	options := qwen3VLPreprocessOptions{MinPixels: side * side, MaxPixels: side * side}
	var outputs [2]qwen3VLOutput
	for index, half := range []bool{false, true} {
		runner, err := openImageProjectorAs[*Qwen3VLRunner](fixture(half), fixtureMediaPreprocessOptions(t, OpenOptions{CUDA: true}))
		testcheck.NoError(t, err)
		t.Cleanup(func() { _ = runner.Close() })
		if (runner.cuda.matrices != nil) != half {
			t.Fatalf("half=%t: the runtime holds matrices at their stored precision = %t", half, runner.cuda.matrices != nil)
		}
		for _, name := range matrices {
			if !half {
				break
			}
			if _, native := runner.cuda.matrices.Lookup(name); !native {
				t.Fatalf("the BF16 file's runtime holds %q in F32", name)
			}
		}
		if outputs[index], err = runner.EncodeImage(t.Context(), input, options); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(outputs[1].Embeddings.Data, outputs[0].Embeddings.Data) || len(outputs[1].DeepstackEmbeddings) != 1 ||
		!slices.Equal(outputs[1].DeepstackEmbeddings[0].Data, outputs[0].DeepstackEmbeddings[0].Data) {
		t.Fatalf("the BF16 matrices encode %v, the F32 ones %v", outputs[1].Embeddings.Data, outputs[0].Embeddings.Data)
	}
	if slices.Max(outputs[0].Embeddings.Data) == slices.Min(outputs[0].Embeddings.Data) {
		t.Fatalf("the fixture encodes constant embeddings %v", outputs[0].Embeddings.Data)
	}
}

func TestQwen3VLOriginalFixture(t *testing.T) {
	var fixture struct {
		Hidden, Intermediate, Heads, Layers uint32
		OutputHidden                        uint32 `json:"output_hidden"`
		PatchSize                           uint32 `json:"patch_size"`
		MergeSize                           uint32 `json:"merge_size"`
		ImageSize                           uint32 `json:"image_size"`
		Tolerance                           float32
		Weights                             map[string]struct {
			Shape []uint64
			Data  []float32
		}
		Cases []struct {
			Name           string
			Grid           []int
			Pixels, Output []float32
		}
	}
	testcheck.NoError(t, jsonfile.Decode("testdata/qwen4_vision.json", &fixture))
	metadata := tinyQwen3VLMetadata()
	dimensions := map[string]uint32{
		"clip.vision.image_size":           fixture.ImageSize,
		"clip.vision.patch_size":           fixture.PatchSize,
		"clip.vision.embedding_length":     fixture.Hidden,
		"clip.vision.feed_forward_length":  fixture.Intermediate,
		"clip.vision.projection_dim":       fixture.OutputHidden,
		"clip.vision.block_count":          fixture.Layers,
		"clip.vision.attention.head_count": fixture.Heads,
		visionSpatialMergeKey:              fixture.MergeSize,
	}
	for i := range metadata {
		if value, ok := dimensions[metadata[i].Key]; ok {
			metadata[i].Value.Data = value
		}
		if metadata[i].Key == "clip.vision.is_deepstack_layers" {
			metadata[i].Value.Data = make([]bool, fixture.Layers)
		}
	}
	var tensors []gguf.TensorData
	for name, value := range fixture.Weights {
		tensors = append(tensors, f32Tensor(name, value.Shape, value.Data))
	}
	path := gguftest.TempGGUF(t, "mmproj.gguf", metadata, tensors)
	for _, backend := range []struct {
		name string
		cuda bool
	}{{"host", false}, {"cuda", true}} {
		t.Run(backend.name, func(t *testing.T) {
			if backend.cuda {
			}
			runner := testcheck.Must(openImageProjectorAs[*Qwen3VLRunner](path, fixtureMediaPreprocessOptions(t, OpenOptions{CUDA: backend.cuda})))(t)
			t.Cleanup(func() {
				if err := runner.Close(); err != nil {
					t.Error(err)
				}
			})
			for _, test := range fixture.Cases {
				t.Run(test.Name, func(t *testing.T) {
					input := Qwen3VLImage{PixelValues: test.Pixels, GridT: test.Grid[0], GridH: test.Grid[1], GridW: test.Grid[2]}
					output := testcheck.Must(runner.encodeGraph(t.Context(), input))(t)
					rows := input.GridT * input.GridH * input.GridW / int(fixture.MergeSize*fixture.MergeSize)
					if output.Embeddings.Shape != tensor.MustShape(uint64(fixture.OutputHidden), uint64(rows)) ||
						len(output.DeepstackEmbeddings) != 0 {
						t.Fatalf("original vision output shape/streams = %v/%d", output.Embeddings.Shape, len(output.DeepstackEmbeddings))
					}
					compareFloat32Tolerance(t, test.Name, output.Embeddings.Data, test.Output, fixture.Tolerance)
					if input.GridT > 1 {
						// A video encoded a temporal group at a time gives the original's rows.
						chunked, err := runner.encodeTemporal(t.Context(), input, input.GridH*input.GridW)
						if err != nil || chunked.Embeddings.Shape != output.Embeddings.Shape || chunked.GridT != input.GridT {
							t.Fatalf("chunked vision output shape %v, groups %d: %v", chunked.Embeddings.Shape, chunked.GridT, err)
						}
						compareFloat32Tolerance(t, test.Name+" by group", chunked.Embeddings.Data, test.Output, fixture.Tolerance)
					}
				})
			}
		})
	}
}
