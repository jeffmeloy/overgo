//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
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
	SHA256          string `json:"safetensors_sha256"`
	Branches        []int  `json:"cond_or_uncond"`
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
	checkWanBlocks(t, nil)
}

func checkWanBlocks(t *testing.T, replay *wanAttentionReplay) {
	ctx := t.Context()
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	declared := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	wanRoot := filepath.Join(roots.Models, declared.Name)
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
		workflow string
		modelRel string
		preset   string
	}{
		{"t2v", "diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors", "comfy-official"},
		{"inp", "diffusion_models/wan2.1_fun_inp_1.3B_bf16.safetensors", OfficialPresetInP},
		{"control", "diffusion_models/wan2.1_fun_control_1.3B_bf16.safetensors", OfficialPresetControl},
		{"camera", "diffusion_models/wan2.1_fun_camera_v1.1_1.3B_bf16.safetensors", OfficialPresetCamera},
	}
	if replay == nil {
		cases = cases[1:]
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
			req := testcheck.Must(profile.complete(WanRequest{Preset: tc.preset}))(t)
			geom := testcheck.Must(cfg.CompileLatentGeometry(req.Frames, req.Width, req.Height))(t)
			if geom.Channels != 16 || geom.InputChannels != wantInv.inDim {
				t.Fatalf("%s geometry channels=%d inputChannels=%d; want 16, %d", tc.workflow, geom.Channels, geom.InputChannels, wantInv.inDim)
			}

			weights := testcheck.Must(openDenoiserWeights(ditPath, cfg))(t)
			t.Cleanup(func() { testcheck.NoError(t, weights.Close()) })

			// Confirm the full shared denoiser compiles cleanly for this conditioned
			// network's InDim and image cross-attention branch.
			fullProg := testcheck.Must(compileDenoiserProgram(
				cfg, weights, geom,
				DenoiserPrecision{MatmulWeights: dtype.BF16, RoundAttentionStorage: profile.Precision.RoundAttentionStorage, EightBitAttention: replay != nil},
				denoiserHistory{}, sampling.NormalizedAttention{},
			))(t)
			branches := 1
			if cfg.HasImageBranch {
				branches++
			}
			if fullProg.Head == nil || len(fullProg.stepCrossKeys) != branches*cfg.NumLayers {
				t.Fatalf("%s compiled program missing head or image cross keys (got %d)", tc.workflow, len(fullProg.stepCrossKeys))
			}

			var receipt wanBlockCaptureReceipt
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(testcheck.FixturePath(t, filepath.Join("fixtures/comfy/wan-official/blocks", tc.workflow+".json"))))(t), &receipt))
			grid := geom.Grid
			if len(receipt.GridSizes) == 3 {
				grid = [3]int{receipt.GridSizes[0], receipt.GridSizes[1], receipt.GridSizes[2]}
				if grid != geom.Grid {
					t.Fatalf("%s capture grid %v != compiled geometry grid %v", tc.workflow, grid, geom.Grid)
				}
			}

			path := filepath.Join(blocksRef, receipt.SafetensorsFile)
			if receipt.Workflow != tc.workflow || !slices.Equal(receipt.Branches, []int{1, 0}) || receipt.BlockIndex != 15 || testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != receipt.SHA256 {
				t.Fatal("wrong Wan block, guidance order or capture digest")
			}
			capSrc := testcheck.Must(safetensors.OpenFile(path))(t)
			t.Cleanup(func() { testcheck.NoError(t, capSrc.Close()) })
			blockIn := testcheck.Must(safetensors.ReadF32(capSrc.Tensors["block_input"]))(t)
			var wantOut, ctxAll []float32
			if replay == nil {
				wantOut = testcheck.Must(safetensors.ReadF32(capSrc.Tensors["block_output"]))(t)
				ctxAll = testcheck.Must(safetensors.ReadF32(capSrc.Tensors["context"]))(t)
			}
			modAll := testcheck.Must(safetensors.ReadF32(capSrc.Tensors["modulation"]))(t)

			d := uint64(cfg.Dim)
			seq := uint64(geom.Seq)
			textLen := uint64(cfg.TextLen)
			imgLen := uint64(cfg.ImageContextLen)

			diffusion := testcheck.Must(model.CompileConditionedDiffusionProgram(fullProg.blockOptions))(t)

			builder := tensor.NewBuilder()
			builder.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
			var weightBindings tensor.WeightBindings
			bind := tensor.WeightInputs{Builder: builder, Bindings: &weightBindings, MatrixType: dtype.BF16}

			inNode := builder.Input("block_input", dtype.F32, tensor.MustShape(d, seq))
			modNode := builder.Input("conditioning_block", dtype.F32, tensor.MustShape(uint64(media.PairedShiftScaleGateWidth(cfg.Dim))))
			txtCtxNode := builder.Input("text_context", dtype.F32, tensor.MustShape(d, textLen))

			prefix := denoiserBlockPrefix(receipt.BlockIndex)
			txtKey, txtVal, err := diffusion.BuildCrossContext(builder, txtCtxNode, crossContextWeights(bind, prefix+"cross_attn.", "", d))
			testcheck.NoError(t, err)
			var imgKey, imgVal, imgCtxNode *tensor.Tensor
			if cfg.HasImageBranch {
				imgCtxNode = builder.Input("image_context", dtype.F32, tensor.MustShape(d, imgLen))
				imgKey, imgVal, err = diffusion.BuildCrossContext(builder, imgCtxNode, crossContextWeights(bind, prefix+"cross_attn.", "_img", d))
				testcheck.NoError(t, err)
			}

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

			requested := []*tensor.Tensor{res.Output}
			if replay != nil {
				requested = []*tensor.Tensor{res.SelfQueryRotated, res.SelfKeyRotated, res.SelfValue, res.SelfAttention}
			}
			prog := testcheck.Must(session.Compile(ctx, "wan-block-"+tc.workflow, nil, requested...))(t)
			t.Cleanup(func() { testcheck.NoError(t, session.Release(ctx, prog)) })
			for _, node := range weightBindings {
				if _, used := prog.Graph.InputSlot(node); replay != nil && !used {
					continue
				}
				testcheck.NoError(t, session.Bind(ctx, prog, ditPath, node.Name, node, func() ([]byte, error) {
					vals, err := weights.decoded(node.Name)
					if err != nil {
						return nil, err
					}
					return encodeWeightPayload(vals, node.Type)
				}))
			}

			// Split ComfyUI's [2, 769, 1536] context into per-branch [257, 1536] image and [512, 1536] text.
			branchStride := (cfg.ImageContextLen + cfg.TextLen) * cfg.Dim
			imgElems := cfg.ImageContextLen * cfg.Dim
			modWidth := media.PairedShiftScaleGateWidth(cfg.Dim)
			branchElems := geom.Seq * cfg.Dim
			if len(blockIn) != 2*branchElems || len(modAll) != 2*modWidth {
				t.Fatal("missing Wan branch input or modulation")
			}
			for b := range 2 {
				inB := blockIn[b*branchElems : (b+1)*branchElems]
				feeds := map[*tensor.Tensor]reference.Value{
					inNode:  {Shape: inNode.Shape, Data: inB},
					modNode: {Shape: modNode.Shape, Data: modAll[b*modWidth : (b+1)*modWidth]},
				}
				if replay == nil {
					branch := ctxAll[b*branchStride : (b+1)*branchStride]
					feeds[txtCtxNode] = reference.Value{Shape: txtCtxNode.Shape, Data: branch[imgElems:]}
					feeds[imgCtxNode] = reference.Value{Shape: imgCtxNode.Shape, Data: branch[:imgElems]}
				}
				outputs := testcheck.Must(session.Execute(ctx, prog, feeds))(t)
				if replay != nil {
					replay.observe(t, receipt, b, cfg.NumHeads, geom.Seq, req.GuideScale, outputs[res.SelfQueryRotated].Data, outputs[res.SelfKeyRotated].Data, outputs[res.SelfValue].Data, outputs[res.SelfAttention].Data)
					continue
				}
				gotB := outputs[res.Output].Data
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
