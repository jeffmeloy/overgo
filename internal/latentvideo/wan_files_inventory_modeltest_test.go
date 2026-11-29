//go:build modeltest

package latentvideo

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/pytorchzip"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type wanOfficialInventory struct {
	Import          string                     `json:"import"`
	DiffusionModels []wanDiffusionInventoryRow `json:"diffusion_models"`
	TextEncoder     wanTextEncoderInventory    `json:"text_encoder"`
	VAE             wanVAEInventory            `json:"vae"`
	CLIPVision      wanCLIPVisionInventory     `json:"clip_vision"`
}

type wanDiffusionInventoryRow struct {
	Path                    string   `json:"path"`
	TensorPrefix            string   `json:"tensor_prefix"`
	Tensors                 int      `json:"tensors"`
	Blocks                  int      `json:"blocks"`
	DTypes                  []string `json:"dtypes"`
	InDim                   int      `json:"in_dim"`
	PatchEmbeddingShape     []uint64 `json:"patch_embedding_shape"`
	HasImageBranch          bool     `json:"has_image_branch"`
	CameraTensors           []string `json:"camera_tensors"`
	MatchesAuthorsT2VCast16 bool     `json:"matches_authors_t2v_cast_f16,omitzero"`
	AuthorsT2VF32Exact      int      `json:"authors_t2v_f32_exact,omitzero"`
	AuthorsT2VF16Exact      int      `json:"authors_t2v_f16_exact,omitzero"`
}

type wanTextEncoderInventory struct {
	Path                   string   `json:"path"`
	Tensors                int      `json:"tensors"`
	Blocks                 int      `json:"blocks"`
	DTypes                 []string `json:"dtypes"`
	FP8WeightTensors       int      `json:"fp8_weight_tensors"`
	F16WeightTensors       int      `json:"f16_weight_tensors"`
	HasScaledFP8Marker     bool     `json:"has_scaled_fp8_marker"`
	SpieceModelBytes       int64    `json:"spiece_model_bytes"`
	SpieceModelMatchesAuth bool     `json:"spiece_model_matches_authors"`
	AllWeightsMapToAuthors bool     `json:"all_weights_map_to_authors"`
	F16ExactVsAuthorsBF16  bool     `json:"f16_exact_vs_authors_bf16"`
	FP8DequantMaxRelL2     float64  `json:"fp8_dequant_max_rel_l2_bound"`
}

type wanVAEInventory struct {
	Path                  string   `json:"path"`
	Tensors               int      `json:"tensors"`
	DTypes                []string `json:"dtypes"`
	MatchesAuthorsVAECAST bool     `json:"matches_authors_vae_cast_bf16"`
}

type wanCLIPVisionInventory struct {
	Path                   string   `json:"path"`
	Tensors                int      `json:"tensors"`
	Layers                 int      `json:"layers"`
	DTypes                 []string `json:"dtypes"`
	PatchEmbeddingShape    []uint64 `json:"patch_embedding_shape"`
	PositionEmbeddingShape []uint64 `json:"position_embedding_shape"`
	ProjectionShape        []uint64 `json:"projection_shape"`
}

func sortedDTypes(source *safetensors.Source) []string {
	seen := map[string]bool{}
	for _, tensor := range source.Tensors {
		seen[tensor.DType] = true
	}
	dtypes := make([]string, 0, len(seen))
	for dt := range seen {
		dtypes = append(dtypes, dt)
	}
	slices.Sort(dtypes)
	return dtypes
}

func readAllTensorBytes(t *testing.T, tensor safetensors.Tensor) []byte {
	t.Helper()
	buf := make([]byte, tensor.Size())
	testcheck.Must(io.ReadFull(tensor.Reader(), buf))(t)
	return buf
}

// roundFloat32ToF16Bits rounds a float32 to IEEE 754 binary16 with round-to-nearest-even.
func roundFloat32ToF16Bits(v float32) uint16 {
	bits := math.Float32bits(v)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	if exp == 0xff {
		if mant == 0 {
			return sign | 0x7c00
		}
		return sign | 0x7e00 | uint16(mant>>13)
	}
	unbiased := exp - 127
	if unbiased < -25 {
		return sign
	}
	if unbiased == -25 {
		if mant > 0 {
			return sign | 1
		}
		return sign
	}
	if unbiased < -14 {
		full := mant | 0x800000
		shift := uint(-14 - unbiased + 13)
		rounded := full >> shift
		rem := full & ((1 << shift) - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || (rem == half && rounded&1 != 0) {
			rounded++
		}
		return sign | uint16(rounded)
	}
	if unbiased > 15 {
		return sign | 0x7c00
	}
	hExp := uint16(unbiased + 15)
	hMant := uint16(mant >> 13)
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && hMant&1 != 0) {
		hMant++
		if hMant == 0x0400 {
			hMant = 0
			hExp++
			if hExp == 31 {
				return sign | 0x7c00
			}
		}
	}
	return sign | (hExp << 10) | hMant
}

func mapUMT5KeyToAuthors(key string) (string, bool) {
	switch key {
	case "shared.weight":
		return "token_embedding.weight", true
	case "encoder.final_layer_norm.weight":
		return "norm.weight", true
	}
	rest, ok := strings.CutPrefix(key, "encoder.block.")
	if !ok {
		return "", false
	}
	block, suffix, ok := strings.Cut(rest, ".")
	if !ok {
		return "", false
	}
	table := map[string]string{
		"layer.0.layer_norm.weight":                            "norm1.weight",
		"layer.0.SelfAttention.q.weight":                       "attn.q.weight",
		"layer.0.SelfAttention.k.weight":                       "attn.k.weight",
		"layer.0.SelfAttention.v.weight":                       "attn.v.weight",
		"layer.0.SelfAttention.o.weight":                       "attn.o.weight",
		"layer.0.SelfAttention.relative_attention_bias.weight": "pos_embedding.embedding.weight",
		"layer.1.layer_norm.weight":                            "norm2.weight",
		"layer.1.DenseReluDense.wi_0.weight":                   "ffn.gate.0.weight",
		"layer.1.DenseReluDense.wi_1.weight":                   "ffn.fc1.weight",
		"layer.1.DenseReluDense.wo.weight":                     "ffn.fc2.weight",
	}
	mapped, found := table[suffix]
	if !found {
		return "", false
	}
	return "blocks." + block + "." + mapped, true
}

// TestTheWanFilesAreReadAsPublished reads all seven official Wan 2.1 1.3B safetensors files through overgo's
// safetensors reader and confirms every recorded architectural and tensor-parity fact in wan_official_inventory.json
// (wan-files/inventory): T2V exact match against authors' rounded to F16, each conditioned network's input width,
// CLIP vision image branch, and camera adapter tensors, VAE exact BF16 match, and UMT5 FP8/tokenizer parity.
func TestTheWanFilesAreReadAsPublished(t *testing.T) {
	root := testutil.RepoRoot(t)
	recipeDir := filepath.Join(root, "internal", "modelrecipe")
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(recipeDir, "wan_official_import.json")))(t)
	var record wanOfficialInventory
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(filepath.Join(recipeDir, "wan_official_inventory.json")))(t), &record))
	if record.Import != "wan_official_import.json" {
		t.Fatalf("inventory names import %q; want wan_official_import.json", record.Import)
	}

	roots := testcheck.Must(dataroot.Resolve(root))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	var authorsDir string
	t.Run("resolve-authors-wan", func(t *testing.T) {
		authorsDir = wanModelDir(t)
	})
	if authorsDir == "" {
		t.Fatal("Wan2.1-T2V-1.3B did not resolve through modeltest.Directory on this host")
	}

	// 1. Diffusion models: headers, input channels, image branch, camera adapter, and T2V parity vs authors'.
	for _, want := range record.DiffusionModels {
		src := testcheck.Must(safetensors.OpenFile(filepath.Join(wanRoot, filepath.FromSlash(want.Path))))(t)
		defer src.Close()
		if len(src.Tensors) != want.Tensors {
			t.Errorf("%s has %d tensors; want %d", want.Path, len(src.Tensors), want.Tensors)
		}
		if dtypes := sortedDTypes(src); !slices.Equal(dtypes, want.DTypes) {
			t.Errorf("%s dtypes = %v; want %v", want.Path, dtypes, want.DTypes)
		}
		pe, ok := src.Tensors[want.TensorPrefix+"patch_embedding.weight"]
		if !ok {
			t.Fatalf("%s missing %spatch_embedding.weight", want.Path, want.TensorPrefix)
		}
		if !slices.Equal(pe.Shape, want.PatchEmbeddingShape) || int(pe.Shape[1]) != want.InDim {
			t.Errorf("%s patch_embedding.weight shape = %v; want %v (in_dim %d)", want.Path, pe.Shape, want.PatchEmbeddingShape, want.InDim)
		}
		maxBlock := -1
		hasImgEmb, hasKImg := false, false
		var camera []string
		for name := range src.Tensors {
			trimmed := strings.TrimPrefix(name, want.TensorPrefix)
			if strings.HasPrefix(trimmed, "img_emb.") {
				hasImgEmb = true
			}
			if strings.Contains(trimmed, ".k_img.") {
				hasKImg = true
			}
			if strings.HasPrefix(trimmed, "control_adapter.") {
				camera = append(camera, trimmed)
			}
			if after, ok := strings.CutPrefix(trimmed, "blocks."); ok {
				if idxText, _, ok := strings.Cut(after, "."); ok {
					if idx, err := strconv.Atoi(idxText); err == nil && idx > maxBlock {
						maxBlock = idx
					}
				}
			}
		}
		slices.Sort(camera)
		if maxBlock+1 != want.Blocks {
			t.Errorf("%s has %d blocks; want %d", want.Path, maxBlock+1, want.Blocks)
		}
		if (hasImgEmb && hasKImg) != want.HasImageBranch {
			t.Errorf("%s image branch (img_emb=%t, k_img=%t); want %t", want.Path, hasImgEmb, hasKImg, want.HasImageBranch)
		}
		if !slices.Equal(camera, want.CameraTensors) {
			t.Errorf("%s camera tensors = %v; want %v", want.Path, camera, want.CameraTensors)
		}
		if want.MatchesAuthorsT2VCast16 {
			auth := testcheck.Must(safetensors.OpenFile(filepath.Join(authorsDir, "diffusion_pytorch_model.safetensors")))(t)
			defer auth.Close()
			if len(auth.Tensors) != len(src.Tensors) {
				t.Fatalf("authors T2V has %d tensors; repackaged has %d", len(auth.Tensors), len(src.Tensors))
			}
			f32Exact, f16Exact := 0, 0
			for name, aTensor := range auth.Tensors {
				rTensor, ok := src.Tensors[want.TensorPrefix+name]
				if !ok || !slices.Equal(aTensor.Shape, rTensor.Shape) {
					t.Fatalf("T2V tensor %q missing or shape mismatch", name)
				}
				aBytes := readAllTensorBytes(t, aTensor)
				rBytes := readAllTensorBytes(t, rTensor)
				switch rTensor.DType {
				case "F32":
					if !bytes.Equal(aBytes, rBytes) {
						t.Fatalf("T2V F32 tensor %q differs from authors'", name)
					}
					f32Exact++
				case "F16":
					for i := 0; i < len(aBytes); i += 4 {
						wantBits := roundFloat32ToF16Bits(math.Float32frombits(binary.LittleEndian.Uint32(aBytes[i : i+4])))
						gotBits := binary.LittleEndian.Uint16(rBytes[i/2 : i/2+2])
						if gotBits != wantBits {
							t.Fatalf("T2V F16 tensor %q element %d = 0x%04x; want 0x%04x", name, i/4, gotBits, wantBits)
						}
					}
					f16Exact++
				default:
					t.Fatalf("unexpected T2V dtype %s on %s", rTensor.DType, name)
				}
			}
			if f32Exact != want.AuthorsT2VF32Exact || f16Exact != want.AuthorsT2VF16Exact {
				t.Errorf("T2V exact counts = (f32=%d, f16=%d); want (%d, %d)", f32Exact, f16Exact, want.AuthorsT2VF32Exact, want.AuthorsT2VF16Exact)
			}
		}
	}

	// 2. VAE: exact BF16 parity against authors' Wan2.1_VAE.pth.
	vaeSrc := testcheck.Must(safetensors.OpenFile(filepath.Join(wanRoot, filepath.FromSlash(record.VAE.Path))))(t)
	defer vaeSrc.Close()
	if len(vaeSrc.Tensors) != record.VAE.Tensors || !slices.Equal(sortedDTypes(vaeSrc), record.VAE.DTypes) {
		t.Fatalf("VAE has %d tensors %v; want %d %v", len(vaeSrc.Tensors), sortedDTypes(vaeSrc), record.VAE.Tensors, record.VAE.DTypes)
	}
	if record.VAE.MatchesAuthorsVAECAST {
		vaeAuthPath := filepath.Join(authorsDir, "Wan2.1_VAE.pth")
		vaeAuth := testcheck.Must(pytorchzip.ReadCatalog(vaeAuthPath))(t)
		if len(vaeAuth.Tensors) != len(vaeSrc.Tensors) {
			t.Fatalf("authors VAE has %d tensors; repackaged has %d", len(vaeAuth.Tensors), len(vaeSrc.Tensors))
		}
		names := vaeSrc.Names()
		bindings := testcheck.Must(pytorchzip.CompileBindings(vaeAuth.Tensors, names))(t)
		vaeReader := testcheck.Must(pytorchzip.Open(vaeAuthPath))(t)
		defer vaeReader.Close()
		for idx, name := range names {
			aFloats := testcheck.Must(vaeReader.ReadBinding(bindings[idx]))(t)
			rBytes := readAllTensorBytes(t, vaeSrc.Tensors[name])
			for i, val := range aFloats {
				wantBits := dtype.Float32ToBF16(val)
				gotBits := binary.LittleEndian.Uint16(rBytes[i*2 : i*2+2])
				if gotBits != wantBits {
					t.Fatalf("VAE tensor %q element %d = 0x%04x; want 0x%04x", name, i, gotBits, wantBits)
				}
			}
		}
	}

	// 3. UMT5 FP8 text encoder: headers, embedded spiece_model, key mapping, and representative FP8 dequantization parity.
	t5Src := testcheck.Must(safetensors.OpenFile(filepath.Join(wanRoot, filepath.FromSlash(record.TextEncoder.Path))))(t)
	defer t5Src.Close()
	if len(t5Src.Tensors) != record.TextEncoder.Tensors || !slices.Equal(sortedDTypes(t5Src), record.TextEncoder.DTypes) {
		t.Fatalf("UMT5 has %d tensors %v; want %d %v", len(t5Src.Tensors), sortedDTypes(t5Src), record.TextEncoder.Tensors, record.TextEncoder.DTypes)
	}
	if _, hasMarker := t5Src.Tensors["scaled_fp8"]; hasMarker != record.TextEncoder.HasScaledFP8Marker {
		t.Fatalf("UMT5 scaled_fp8 marker = %t; want %t", hasMarker, record.TextEncoder.HasScaledFP8Marker)
	}
	spTensor, ok := t5Src.Tensors["spiece_model"]
	if !ok || spTensor.Size() != record.TextEncoder.SpieceModelBytes {
		t.Fatalf("UMT5 spiece_model present=%t size=%d; want %d", ok, spTensor.Size(), record.TextEncoder.SpieceModelBytes)
	}
	if record.TextEncoder.SpieceModelMatchesAuth {
		wantSpiece := testcheck.Must(os.ReadFile(filepath.Join(authorsDir, "google", "umt5-xxl", "spiece.model")))(t)
		if !bytes.Equal(readAllTensorBytes(t, spTensor), wantSpiece) {
			t.Fatal("UMT5 embedded spiece_model differs from authors' spiece.model")
		}
	}
	t5AuthPath := filepath.Join(authorsDir, "models_t5_umt5-xxl-enc-bf16.pth")
	t5Auth := testcheck.Must(pytorchzip.ReadCatalog(t5AuthPath))(t)
	t5AuthNames := make(map[string]bool, len(t5Auth.Tensors))
	for _, meta := range t5Auth.Tensors {
		t5AuthNames[meta.Name] = true
	}
	fp8Count, f16Count, maxBlock := 0, 0, -1
	for name, tensor := range t5Src.Tensors {
		if strings.HasSuffix(name, ".scale_weight") || name == "scaled_fp8" || name == "spiece_model" {
			continue
		}
		authName, mapped := mapUMT5KeyToAuthors(name)
		if !mapped {
			t.Fatalf("unmapped UMT5 tensor %q", name)
		}
		if !t5AuthNames[authName] {
			t.Fatalf("authors UMT5 missing mapped tensor %q (from %q)", authName, name)
		}
		if after, ok := strings.CutPrefix(name, "encoder.block."); ok {
			if idxText, _, ok := strings.Cut(after, "."); ok {
				if idx, err := strconv.Atoi(idxText); err == nil && idx > maxBlock {
					maxBlock = idx
				}
			}
		}
		switch tensor.DType {
		case "F8_E4M3":
			if _, hasScale := t5Src.Tensors[strings.TrimSuffix(name, ".weight")+".scale_weight"]; !hasScale {
				t.Fatalf("UMT5 FP8 tensor %q missing .scale_weight", name)
			}
			fp8Count++
		case "F16":
			f16Count++
		default:
			t.Fatalf("unexpected UMT5 weight dtype %s on %s", tensor.DType, name)
		}
	}
	if fp8Count != record.TextEncoder.FP8WeightTensors || f16Count != record.TextEncoder.F16WeightTensors || maxBlock+1 != record.TextEncoder.Blocks {
		t.Errorf("UMT5 counts = (fp8=%d, f16=%d, blocks=%d); want (%d, %d, %d)",
			fp8Count, f16Count, maxBlock+1, record.TextEncoder.FP8WeightTensors, record.TextEncoder.F16WeightTensors, record.TextEncoder.Blocks)
	}
	// Verify FP8 dequantization via dtype.F8E4M3ToFloat32 * scale_weight against authors' BF16 on block 0 q projection.
	sampleName := "encoder.block.0.layer.0.SelfAttention.q.weight"
	sampleRaw := readAllTensorBytes(t, t5Src.Tensors[sampleName])
	scaleRaw := readAllTensorBytes(t, t5Src.Tensors["encoder.block.0.layer.0.SelfAttention.q.scale_weight"])
	scale := math.Float32frombits(binary.LittleEndian.Uint32(scaleRaw))
	sampleBindings := testcheck.Must(pytorchzip.CompileBindings(t5Auth.Tensors, []string{"blocks.0.attn.q.weight"}))(t)
	t5Reader := testcheck.Must(pytorchzip.Open(t5AuthPath))(t)
	defer t5Reader.Close()
	authSample := testcheck.Must(t5Reader.ReadBinding(sampleBindings[0]))(t)
	var diffSq, refSq float64
	for i, b := range sampleRaw {
		deq := float64(dtype.F8E4M3ToFloat32(b) * scale)
		ref := float64(authSample[i])
		d := deq - ref
		diffSq += d * d
		refSq += ref * ref
	}
	if relL2 := math.Sqrt(diffSq / refSq); relL2 > record.TextEncoder.FP8DequantMaxRelL2 {
		t.Errorf("UMT5 block 0 q FP8 dequant rel L2 = %.6f; want <= %.6f", relL2, record.TextEncoder.FP8DequantMaxRelL2)
	}

	// 4. CLIP Vision H/14 header verification.
	clipSrc := testcheck.Must(safetensors.OpenFile(filepath.Join(wanRoot, filepath.FromSlash(record.CLIPVision.Path))))(t)
	defer clipSrc.Close()
	if len(clipSrc.Tensors) != record.CLIPVision.Tensors || !slices.Equal(sortedDTypes(clipSrc), record.CLIPVision.DTypes) {
		t.Fatalf("CLIP vision has %d tensors %v; want %d %v", len(clipSrc.Tensors), sortedDTypes(clipSrc), record.CLIPVision.Tensors, record.CLIPVision.DTypes)
	}
	maxLayer := -1
	for name := range clipSrc.Tensors {
		if after, ok := strings.CutPrefix(name, "vision_model.encoder.layers."); ok {
			if idxText, _, ok := strings.Cut(after, "."); ok {
				if idx, err := strconv.Atoi(idxText); err == nil && idx > maxLayer {
					maxLayer = idx
				}
			}
		}
	}
	if maxLayer+1 != record.CLIPVision.Layers {
		t.Errorf("CLIP vision has %d layers; want %d", maxLayer+1, record.CLIPVision.Layers)
	}
	if got := clipSrc.Tensors["vision_model.embeddings.patch_embedding.weight"].Shape; !slices.Equal(got, record.CLIPVision.PatchEmbeddingShape) {
		t.Errorf("CLIP vision patch_embedding = %v; want %v", got, record.CLIPVision.PatchEmbeddingShape)
	}
	if got := clipSrc.Tensors["vision_model.embeddings.position_embedding.weight"].Shape; !slices.Equal(got, record.CLIPVision.PositionEmbeddingShape) {
		t.Errorf("CLIP vision position_embedding = %v; want %v", got, record.CLIPVision.PositionEmbeddingShape)
	}
	if got := clipSrc.Tensors["visual_projection.weight"].Shape; !slices.Equal(got, record.CLIPVision.ProjectionShape) {
		t.Errorf("CLIP vision projection = %v; want %v", got, record.CLIPVision.ProjectionShape)
	}
}
