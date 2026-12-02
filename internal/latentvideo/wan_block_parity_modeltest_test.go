//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/model"
	"overgo/internal/modelartifact"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type wanBlockCaptureReceipt struct {
	Workflow        string `json:"workflow"`
	BlockIndex      int    `json:"block_index"`
	GridSizes       []int  `json:"grid_sizes"`
	SafetensorsFile string `json:"safetensors_file"`
}

type wanOfficialInventoryDoc struct {
	DiffusionModels []struct {
		Path           string `json:"path"`
		InDim          int    `json:"in_dim"`
		HasImageBranch bool   `json:"has_image_branch"`
	} `json:"diffusion_models"`
}

func relativeUpdateL2(input, got, want []float32) float64 {
	var diffSq, refSq float64
	for i := range input {
		g := float64(got[i]) - float64(input[i])
		w := float64(want[i]) - float64(input[i])
		d := g - w
		diffSq += d * d
		refSq += w * w
	}
	if refSq == 0 {
		return math.Inf(1)
	}
	return math.Sqrt(diffSq / refSq)
}

// TestEachConditionedBlockMatchesComfyUIs loads each of the three conditioned
// Wan 2.1 Fun checkpoints (InP in_dim=36, Control in_dim=48, Camera in_dim=32)
// through the shared denoiser config/weight/program path and holds block 15's
// CUDA output (with both text and CLIP-vision image cross-attention) to
// ComfyUI's recorded capture.
func TestEachConditionedBlockMatchesComfyUIs(t *testing.T) {
	cudatest.Require(t)
	ctx := t.Context()
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.StoreModels, declared.Name)
	blocksRef := filepath.Join(roots.References(), "comfy", "wan-official", "blocks")
	profile := testcheck.Must(declaredProfile())(t)

	var inv wanOfficialInventoryDoc
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(root, "internal", "modelrecipe", "wan_official_inventory.json")))(t), &inv))
	invByPath := map[string]struct {
		inDim          int
		hasImageBranch bool
	}{}
	for _, m := range inv.DiffusionModels {
		invByPath[m.Path] = struct {
			inDim          int
			hasImageBranch bool
		}{inDim: m.InDim, hasImageBranch: m.HasImageBranch}
	}

	cases := []struct {
		workflow      string
		modelRel      string
		frames        int
		width, height int
	}{
		{"inp", "diffusion_models/wan2.1_fun_inp_1.3B_bf16.safetensors", 81, 480, 768},
		{"control", "diffusion_models/wan2.1_fun_control_1.3B_bf16.safetensors", 77, 960, 544},
		{"camera", "diffusion_models/wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors", 81, 832, 480},
	}

	session := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	t.Cleanup(func() { testcheck.NoError(t, session.Close(ctx)) })

	for _, tc := range cases {
		t.Run(tc.workflow, func(t *testing.T) {
			wantInv, ok := invByPath[tc.modelRel]
			if !ok {
				t.Fatalf("inventory missing %s", tc.modelRel)
			}
			ditPath := filepath.Join(wanRoot, filepath.FromSlash(tc.modelRel))
			cfg := testcheck.Must(LoadDenoiserConfig(ditPath, profile.Policy))(t)
			if cfg.InDim != wantInv.inDim || cfg.OutDim != 16 || cfg.HasImageBranch != wantInv.hasImageBranch {
				t.Fatalf("%s config = {InDim:%d OutDim:%d HasImageBranch:%t}; want {InDim:%d OutDim:16 HasImageBranch:%t}",
					tc.workflow, cfg.InDim, cfg.OutDim, cfg.HasImageBranch, wantInv.inDim, wantInv.hasImageBranch)
			}
			geom := testcheck.Must(cfg.CompileLatentGeometry(tc.frames, tc.width, tc.height))(t)
			if geom.Channels != 16 || geom.InputChannels != wantInv.inDim {
				t.Fatalf("%s geometry channels=%d inputChannels=%d; want 16, %d", tc.workflow, geom.Channels, geom.InputChannels, wantInv.inDim)
			}

			weights := testcheck.Must(openDenoiserWeights(ditPath, cfg))(t)
			t.Cleanup(func() { testcheck.NoError(t, weights.Close()) })

			// Confirm the full shared denoiser compiles cleanly for this conditioned
			// network's InDim and image cross-attention branch.
			fullProg := testcheck.Must(compileDenoiserProgram(
				cfg, weights, geom,
				DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage},
				denoiserHistory{}, sampling.NormalizedAttention{},
			))(t)
			if fullProg.Head == nil || len(fullProg.stepCrossKeys) != 2*cfg.NumLayers {
				t.Fatalf("%s compiled program missing head or image cross keys (got %d)", tc.workflow, len(fullProg.stepCrossKeys))
			}

			var receipt wanBlockCaptureReceipt
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testutil.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/blocks", tc.workflow+".json"))))(t), &receipt))
			grid := geom.Grid
			if len(receipt.GridSizes) == 3 {
				grid = [3]int{receipt.GridSizes[0], receipt.GridSizes[1], receipt.GridSizes[2]}
				if grid != geom.Grid {
					t.Fatalf("%s capture grid %v != compiled geometry grid %v", tc.workflow, grid, geom.Grid)
				}
			}

			capSrc := testcheck.Must(safetensors.OpenFile(filepath.Join(blocksRef, receipt.SafetensorsFile)))(t)
			t.Cleanup(func() { testcheck.NoError(t, capSrc.Close()) })
			blockIn := testcheck.Must(safetensors.ReadF32(capSrc.Tensors["block_input"]))(t)
			wantOut := testcheck.Must(safetensors.ReadF32(capSrc.Tensors["block_output"]))(t)
			ctxAll := testcheck.Must(safetensors.ReadF32(capSrc.Tensors["context"]))(t)
			modAll := testcheck.Must(safetensors.ReadF32(capSrc.Tensors["modulation"]))(t)

			const batch = uint64(2)
			d := uint64(cfg.Dim)
			heads := uint64(cfg.NumHeads)
			headWidth := d / heads
			seq := uint64(geom.Seq)
			textLen := uint64(cfg.TextLen)
			imgLen := uint64(cfg.ImageContextLen)

			opts := model.ConditionedDiffusionBlockOptions{
				Dim: d, Heads: heads, FFNDim: uint64(cfg.FFNDim), Epsilon: float32(cfg.Eps),
				RotaryBase:            float32(cfg.Policy.RotaryFrequencyBase),
				AxisChannels:          model.ThreeAxisRotaryChannels(headWidth),
				RoundAttentionStorage: profile.Precision.RoundAttentionStorage,
				Batch:                 batch,
			}
			for axis := range opts.AxisPositions {
				opts.AxisPositions[axis] = make([]uint32, geom.Seq)
			}
			spatial := grid[1] * grid[2]
			for tok := range geom.Seq {
				opts.AxisPositions[0][tok] = uint32(tok / spatial)
				opts.AxisPositions[1][tok] = uint32(tok % spatial / grid[2])
				opts.AxisPositions[2][tok] = uint32(tok % grid[2])
			}
			diffusion := testcheck.Must(model.CompileConditionedDiffusionProgram(opts))(t)

			builder := tensor.NewBuilder()
			builder.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
			var weightBindings tensor.WeightBindings
			bind := tensor.WeightInputs{Builder: builder, Bindings: &weightBindings, MatrixType: dtype.BF16}

			inNode := builder.Input("block_input", dtype.F32, tensor.MustShape(d, seq*batch))
			modNode := builder.Input("conditioning_block", dtype.F32, tensor.MustShape(uint64(media.PairedShiftScaleGateWidth(cfg.Dim))))
			txtCtxNode := builder.Input("text_context", dtype.F32, tensor.MustShape(d, textLen*batch))
			imgCtxNode := builder.Input("image_context", dtype.F32, tensor.MustShape(d, imgLen*batch))

			prefix := denoiserBlockPrefix(receipt.BlockIndex)
			txtKey, txtVal, err := diffusion.BuildCrossContext(builder, txtCtxNode, crossContextWeights(bind, prefix+"cross_attn.", "", d))
			testcheck.NoError(t, err)
			txtKey = builder.Reshape(txtKey, headWidth, heads, textLen, batch)
			txtVal = builder.Reshape(txtVal, headWidth, heads, textLen, batch)

			imgKey, imgVal, err := diffusion.BuildCrossContext(builder, imgCtxNode, crossContextWeights(bind, prefix+"cross_attn.", "_img", d))
			testcheck.NoError(t, err)
			imgKey = builder.Reshape(imgKey, headWidth, heads, imgLen, batch)
			imgVal = builder.Reshape(imgVal, headWidth, heads, imgLen, batch)

			blockWeights := model.ConditionedDiffusionBlockWeights{
				Modulation:      bind.Input(prefix+"modulation", uint64(media.PairedShiftScaleGateWidth(cfg.Dim))),
				SelfAttention:   selfAttentionWeights(bind, prefix+"self_attn.", d),
				CrossAttention:  attentionQueryOutputWeights(bind, prefix+"cross_attn.", d),
				CrossNormWeight: bind.Input(prefix+"norm3.weight", d),
				CrossNormBias:   bind.Input(prefix+"norm3.bias", d),
				FFNExpand:       bind.Input(prefix+"ffn.0.weight", d, uint64(cfg.FFNDim)),
				FFNExpandBias:   bind.Input(prefix+"ffn.0.bias", uint64(cfg.FFNDim)),
				FFNContract:     bind.Input(prefix+"ffn.2.weight", uint64(cfg.FFNDim), d),
				FFNContractBias: bind.Input(prefix+"ffn.2.bias", d),
			}
			res := testcheck.Must(diffusion.BuildBlockWithExtraCross(builder, inNode, modNode, txtKey, txtVal, imgKey, imgVal, blockWeights))(t)
			testcheck.NoError(t, builder.Err())

			prog := testcheck.Must(session.Compile(ctx, "wan-block-"+tc.workflow, nil, res.Output))(t)
			t.Cleanup(func() { testcheck.NoError(t, session.Release(ctx, prog)) })
			for _, node := range weightBindings {
				testcheck.NoError(t, session.Bind(ctx, prog, ditPath, node.Name, node, func() ([]byte, error) {
					vals, err := weights.decoded(node.Name)
					if err != nil {
						return nil, err
					}
					return encodeWeightPayload(vals, node.Type)
				}))
			}

			// Split ComfyUI's [2, 769, 1536] context into [2, 257, 1536] image and [2, 512, 1536] text.
			branchStride := (cfg.ImageContextLen + cfg.TextLen) * cfg.Dim
			imgElems := cfg.ImageContextLen * cfg.Dim
			txtElems := cfg.TextLen * cfg.Dim
			imgFeed := make([]float32, 0, 2*imgElems)
			txtFeed := make([]float32, 0, 2*txtElems)
			for b := range 2 {
				branch := ctxAll[b*branchStride : (b+1)*branchStride]
				imgFeed = append(imgFeed, branch[:imgElems]...)
				txtFeed = append(txtFeed, branch[imgElems:]...)
			}
			modSingle := modAll[:media.PairedShiftScaleGateWidth(cfg.Dim)]

			outputs := testcheck.Must(session.Execute(ctx, prog, map[*tensor.Tensor]reference.Value{
				inNode:     {Shape: inNode.Shape, Data: blockIn},
				modNode:    {Shape: modNode.Shape, Data: modSingle},
				txtCtxNode: {Shape: txtCtxNode.Shape, Data: txtFeed},
				imgCtxNode: {Shape: imgCtxNode.Shape, Data: imgFeed},
			}))(t)
			gotOut := outputs[res.Output].Data

			branchElems := geom.Seq * cfg.Dim
			for b := range 2 {
				inB := blockIn[b*branchElems : (b+1)*branchElems]
				gotB := gotOut[b*branchElems : (b+1)*branchElems]
				wantB := wantOut[b*branchElems : (b+1)*branchElems]
				db := testcheck.Must(testutil.LatentDecibels(gotB, wantB))(t)
				relUpdate := relativeUpdateL2(inB, gotB, wantB)
				t.Logf("%s block %d branch %d (in_dim=%d, grid=%v): output=%.2f dB, update relL2=%.5f",
					tc.workflow, receipt.BlockIndex, b, cfg.InDim, grid, db, relUpdate)
				if db < 50.0 || relUpdate > 0.01 {
					t.Errorf("%s block %d branch %d parity fell short: output=%.2f dB (want >= 50.0), update relL2=%.5f (want <= 0.01)",
						tc.workflow, receipt.BlockIndex, b, db, relUpdate)
				}
			}
		})
	}
}
