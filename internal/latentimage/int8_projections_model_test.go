//go:build modeltest

package latentimage

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/torchrng"
)

// int8LayerCapture is comfy_kitchen's CUDA int8_linear product over the workflow's own projections, as
// scripts/python_golden_references/moss_int8_linear_golden.py captured it on the card (mode layer).
type int8LayerCapture struct {
	Seed     int64 `json:"seed"`
	Outliers struct {
		Period int     `json:"period"`
		Phase  int     `json:"phase"`
		Gain   float32 `json:"gain"`
	} `json:"outliers"`
	Cases []struct {
		Case          string   `json:"case"`
		Rows          int      `json:"rows"`
		OutFeatures   int      `json:"out_features"`
		InFeatures    int      `json:"in_features"`
		InputSHA256   string   `json:"input_sha256"`
		ProductSHA256 string   `json:"product_sha256"`
		RowSHA256     []string `json:"row_sha256"`
	} `json:"cases"`
}

// TestMOSSMultipliesInEightBitsAsComfyKitchen holds MOSS's sampling on the MOSS Ultra workflow's int8 ConvRot file to
// multiplying its joint projections as ComfyUI does (samplingInt8, moss-int8): the projections it binds from the file
// multiply the capture's seeded input to comfy_kitchen's CUDA product, bit for bit, over layer 0's four and layer 41's
// qkv and feed-forward output (fixtures/comfy/moss-ultra/int8_linear.json; a fused qkv as its q, k and v thirds). How
// fast a pass runs with them is a measurement, not a check: a pass held to saving what brings its multiplies from 760 ms
// to 450 ms, on a lane that shares the machine, went (SQA-753). The sections drawn with int8 projections are held to their floors by TestUltraSectionsHoldTheirGoldenFloors, which draws
// the served path. A section's agreement with int8 projections against BF16's is no check (int8-section-noise): a
// difference at F32's rounding moves a six-step latent to about 30 dB from itself, which moves its agreement with a
// recording near 15.6 dB by about 0.2 dB, and at d0eaf0f9a image to image at denoise 0.6 kept 15.58 dB with int8
// against 15.81 with BF16 while three sections were ordered by 0.01 to 0.02 dB at 1 to 2 dB, an ordering noise decides;
// a fault in the int8 path is told at the product, held to comfy_kitchen bit for bit (holdInt8Layers).
func TestMOSSMultipliesInEightBitsAsComfyKitchen(t *testing.T) {
	root := ultraModelRoot(t)
	holdInt8Layers(t, filepath.Join(root, "transformer"))
}

// holdInt8Layers multiplies the capture's seeded input by each captured projection as sampling binds it from the
// transformer's file (dtype.I8ConvRot, residentPayload) and holds each product row's BF16 bits to the capture's.
func holdInt8Layers(t *testing.T, transformer string) {
	ctx := t.Context()
	var capture int8LayerCapture
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/comfy/moss-ultra/int8_linear.json")))(t), &capture))
	runtime := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, runtime.Close(context.WithoutCancel(ctx))) }()
	for _, captured := range capture.Cases {
		rows, in := captured.Rows, captured.InFeatures
		input := testcheck.Must(torchrng.CPUNormal(capture.Seed, rows*in))(t)
		for index := range input {
			if index%in%capture.Outliers.Period == capture.Outliers.Phase {
				input[index] *= capture.Outliers.Gain
			}
			if index/in == rows/2 {
				input[index] = 0
			}
			input[index] = dtype.RoundBF16(input[index])
		}
		if digest := bf16Bits(input); digest != captured.InputSHA256 {
			t.Fatalf("%s: the seeded input's BF16 bits read %s; the capture's %s", captured.Case, digest, captured.InputSHA256)
		}
		names := []string{captured.Case}
		if base, fused := strings.CutSuffix(captured.Case, ".qkv"); fused {
			names = []string{base + ".q", base + ".k", base + ".v"}
		}
		builder := tensor.NewBuilder()
		var weights tensor.WeightBindings
		bind := tensor.WeightInputs{Builder: builder, Bindings: &weights, MatrixType: dtype.BF16}
		x := builder.Input("x", dtype.F32, tensor.MustShape(uint64(in), uint64(rows)))
		var products []*tensor.Tensor
		part := uint64(captured.OutFeatures / len(names))
		for _, name := range names {
			products = append(products, builder.MulMat(bind.InputOf(dtype.I8ConvRot, name+".weight", uint64(in), part), x))
		}
		testcheck.NoError(t, builder.Err())
		program := testcheck.Must(compileResidentWeights(ctx, runtime, "int8 projections "+captured.Case, transformer, weights, []*tensor.Tensor{x}, products...))(t)
		got := testcheck.Must(runtime.Execute(ctx, program, map[*tensor.Tensor]reference.Value{x: {Shape: x.Shape, Data: input}}))(t)
		product := make([]float32, 0, rows*captured.OutFeatures)
		for row := range rows {
			for _, node := range products {
				product = append(product, got[node].Data[row*int(part):(row+1)*int(part)]...)
			}
		}
		testcheck.NoError(t, runtime.Release(context.WithoutCancel(ctx), program))
		// A value whose low 16 bits are set is no BF16 value the next node reads as one, and bf16Bits would digest its
		// rounding (SQA-420).
		if index := slices.IndexFunc(product, func(value float32) bool { return math.Float32bits(value)&0xffff != 0 }); index >= 0 {
			t.Fatalf("%s: product element %d holds the F32 bits %#08x, no BF16 value", captured.Case, index, math.Float32bits(product[index]))
		}
		var differ []int
		for row := range rows {
			if bf16Bits(product[row*captured.OutFeatures:(row+1)*captured.OutFeatures]) != captured.RowSHA256[row] {
				differ = append(differ, row)
			}
		}
		if digest := bf16Bits(product); digest != captured.ProductSHA256 || len(differ) > 0 {
			t.Errorf("%s: the product's BF16 bits read %s, comfy_kitchen's %s; rows %v differ", captured.Case, digest, captured.ProductSHA256, differ)
		}
	}
}

// bf16Bits is the SHA-256 of values' BF16 bits, little-endian, as the capture digests a bfloat16 tensor's bytes.
func bf16Bits(values []float32) string {
	bits := make([]byte, 2*len(values))
	for index, value := range values {
		binary.LittleEndian.PutUint16(bits[2*index:], dtype.Float32ToBF16(value))
	}
	sum := sha256.Sum256(bits)
	return hex.EncodeToString(sum[:])
}
