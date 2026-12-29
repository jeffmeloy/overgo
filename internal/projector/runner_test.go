package projector

import (
	"context"
	"errors"
	"image"
	"image/color"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

func TestProjectorRunnerContracts(t *testing.T) {
	images := []recipe.DataKind{recipe.DataImage}
	video := []recipe.DataKind{recipe.DataImage, recipe.DataVideo}
	all := []recipe.DataKind{recipe.DataImage, recipe.DataAudio, recipe.DataVideo}
	// A 4x4 square gives a single cell after 2x2 patches and a 2x2 merge.
	// Hunyuan adds a newline per row and two boundary tokens. The OCR
	// overviews have one query, a separator and (only in v1) a newline.
	const cells = (4 / 2 / 2) * (4 / 2 / 2)
	towerMeta, towerTensors := tinyGemma4Tower()
	glimmerMeta := tinyQwen2VLMetadata()
	for i, m := range glimmerMeta {
		if m.Key == visionProjectorTypeKey {
			glimmerMeta[i] = gguftest.Entry(visionTowerTypeKey, "muse-glimmer-1.5")
		}
	}
	glimmerTensors := slices.DeleteFunc(tinyQwen2VLTensors(), func(t gguf.TensorData) bool {
		return strings.HasPrefix(t.Name, "mm.") && strings.HasSuffix(t.Name, ".bias")
	})
	glimmerTensors = append(glimmerTensors, f32Tensor("mm.1.weight", []uint64{16, 16}, nil), f32Tensor("v.position_embd.weight", []uint64{4, 4}, nil))
	for _, name := range []string{"v.pre_ln.weight", "v.pre_ln.bias", "v.post_ln.weight", "v.post_ln.bias"} {
		glimmerTensors = append(glimmerTensors, f32Tensor(name, []uint64{4}, nil))
	}
	cases := []struct {
		kind        string
		metadata    []gguf.Metadata
		tensors     []gguf.TensorData
		runner      Projector
		media       []recipe.DataKind
		tokenizer   modelapi.ImageTokenizer
		width, rows int
	}{
		{"deepseekocr", tinyDeepSeekOCRMetadata(), tinyDeepSeekOCRTensors(false), (*DeepSeekOCRRunner)(nil), images, &recordingPromptTokenizer{pad: "<image>"}, 3, 1 + 1 + 1},
		{"deepseekocr2", tinyDeepSeekOCR2Metadata(), tinyDeepSeekOCR2Tensors(false), (*deepSeekOCR2Runner)(nil), images, &recordingPromptTokenizer{pad: "<image>"}, 3, 1 + 1},
		{"cogvlm", tinyCogVLMMetadata(), tinyCogVLMTensors(false), (*cogVLMVisionRunner)(nil), images, &cogVLMPromptTokenizer{}, 4, (4/2)*(4/2) + 2},
		{"gemma3nv", tinyGemma3nVisionMetadata(), tinyGemma3nVisionTensors(false), (*gemma3nVisionRunner)(nil), images, &recordingPromptTokenizer{pad: "<image_soft_token>"}, 4, (256 / 16) * (256 / 16)},
		{"muse-glimmer-1.5", glimmerMeta, glimmerTensors, (*glimmerVisionRunner)(nil), images, &recordingPromptTokenizer{pad: "<|patch|>"}, 6, cells},
		{"mimovl", tinyMiMoVLMetadata(), tinyMiMoVLTensors(false), (*miMoVLRunner)(nil), images, &recordingPromptTokenizer{pad: "<|image_pad|>"}, 4, (4 / 2) * (4 / 2)},
		{"granite4_vision", tinyGranite4VisionMetadata(), tinyGranite4VisionTensors(), (*granite4VisionRunner)(nil), images, &recordingPromptTokenizer{pad: "<image>"}, 4, cells + 1},
		{"llama4", tinyLlama4VisionMetadata(), tinyLlama4VisionTensors(), (*llama4VisionRunner)(nil), images, &recordingPromptTokenizer{pad: "<|image|>"}, 6, cells},
		{"hunyuanvl", tinyHunyuanVLMetadata(), tinyHunyuanVLTensors(), (*hunyuanVLRunner)(nil), images, &recordingPromptTokenizer{pad: hunyuanVLImagePad}, 6, cells + 1 + 2},
		{"paddleocr", tinyPaddleOCRMetadata(), tinyPaddleOCRTensors(), (*paddleOCRRunner)(nil), images, &recordingPromptTokenizer{pad: "<|IMAGE_PLACEHOLDER|>"}, 6, cells},
		{"qwen2vl_merger", tinyQwen2VLMetadata(), tinyQwen2VLTensors(), (*qwen2VLRunner)(nil), video, &qwen2VLPromptTokenizer{}, 6, cells},
		{"qwen3vl_merger", tinyQwen3VLMetadata(), tinyQwen3VLTensors(), (*Qwen3VLRunner)(nil), video, &qwen2VLPromptTokenizer{}, 6, cells},
		{"gemma4uv", tinyGemma4Metadata(), tinyGemma4Tensors(), (*Gemma4Runner)(nil), all, gemma4PromptTokenizer{}, 2, 5 * 5}, // floor(sqrt(32)) patches per side
		{"gemma4ua", append(tinyGemma4Metadata(), gguftest.Entry("clip.projector_type", "gemma4ua")), tinyGemma4Tensors(), (*Gemma4Runner)(nil), all, gemma4PromptTokenizer{}, 2, 5 * 5},
		{"gemma4vision", towerMeta, towerTensors, (*Gemma4TowerRunner)(nil), all, gemma4PromptTokenizer{}, 2, (4 / 2) * (4 / 2)},
	}
	if len(cases) != len(projectorCatalog()) {
		t.Fatalf("%d fixtures for %d registered routes", len(cases), len(projectorCatalog()))
	}
	seen := make(map[string]bool)
	for _, tc := range cases {
		t.Run(tc.kind, func(t *testing.T) {
			if seen[tc.kind] {
				t.Fatalf("repeated route %q", tc.kind)
			}
			seen[tc.kind] = true
			path := writeProjectorFixture(t, "runner.gguf", tc.metadata, tc.tensors)
			file := testcheck.Must(gguf.Open(path))(t)
			descriptor := testcheck.Must(resolveProjectorDescriptor(file))(t)
			testcheck.NoError(t, file.Close())
			want := tc.kind
			if want == "gemma4ua" {
				want = "gemma4uv" // Both declarations select the unified vision and audio contract.
			}
			if descriptor.kind != want || !slices.Equal(descriptor.media, tc.media) {
				t.Errorf("route = %s %v, want %s %v", descriptor.kind, descriptor.media, want, tc.media)
			}
			hasVideo, hasAudio := slices.Contains(tc.media, recipe.DataVideo), slices.Contains(tc.media, recipe.DataAudio)
			options := OpenOptions{}
			if hasAudio {
				profile := fixtureMediaAttention(t, "vision").preprocess
				if tc.kind == "gemma4vision" {
					profile.AudioAttentionRopeFreqBase = fixtureRopeFrequency
					profile = testcheck.Must(mediaPreprocessProfileCodec().New(profile))(t)
				}
				options.MediaPreprocess = &profile
			} else if hasVideo {
				budget := mediaPixelBudget{MinPixels: 16, MaxPixels: 16}
				options.MediaPreprocess = &MediaPreprocessProfile{Image: budget, Video: budget}
			}
			runner := testcheck.Must(OpenAs[Projector](t.Context(), path, options))(t)
			defer runner.Close()
			if reflect.TypeOf(runner) != reflect.TypeOf(tc.runner) {
				t.Fatalf("runner = %T, want %T", runner, tc.runner)
			}
			session := testSession(t, runner)
			caps := modelapi.ProjectorCapabilities{Image: true, MultiImage: true, Video: hasVideo, Audio: hasAudio, MediaHistory: hasAudio}
			if got := session.Capabilities(); got != caps {
				t.Errorf("capabilities = %+v, want %+v", got, caps)
			}
			picture := image.NewRGBA(image.Rect(0, 0, 4, 4))
			prompt := testcheck.Must(session.BuildImagePrompt(t.Context(), tc.tokenizer, picture, "", "describe", false))(t)
			checkPromptShape(t, prompt, tc.width, tc.rows)
			clip, err := session.BuildVideoPrompt(t.Context(), tc.tokenizer, []image.Image{picture, picture}, "", "describe", 1, false)
			if hasVideo {
				testcheck.NoError(t, err)
				rows := cells // Qwen groups frame pairs. Both Gemma fixtures fit a 2x2 grid per frame.
				if hasAudio {
					rows = 2 * 2 * 2
				}
				checkPromptShape(t, clip, tc.width, rows)
			} else if err == nil || !strings.Contains(err.Error(), "does not build video") {
				t.Errorf("video refusal = %v", err)
			}
			if rate, err := AudioSampleRate(session); hasAudio && (err != nil || rate != fixtureAudioSampleRate) || !hasAudio && err == nil {
				t.Errorf("audio sample rate = %d, %v", rate, err)
			}
			audio, err := session.BuildAudioPrompt(t.Context(), tc.tokenizer, []float32{0, 0.25, -0.25, 0.5, -0.5, 0.25}, "", "describe")
			if hasAudio {
				testcheck.NoError(t, err)
				rows := 6 / 3 // Three samples per unified token.
				if tc.kind == "gemma4vision" {
					rows = 2 / 2 // Two frontend frames, one stride-two convolution.
				}
				checkPromptShape(t, audio, tc.width, rows)
			} else if err == nil || !strings.Contains(err.Error(), "does not build audio") {
				t.Errorf("audio refusal = %v", err)
			}
			switch r := runner.(type) {
			case *hunyuanVLRunner:
				checkRasterSample(t, r.plan, 59)
			case *paddleOCRRunner:
				checkRasterSample(t, r.plan, 64)
			}
			// The request can end during directory resolution. No route
			// should then start building graphs or loading host weights.
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			options.Directory = func(string) (*gguf.File, error) {
				file, err := gguf.Open(path)
				cancel()
				return file, err
			}
			if opened, err := OpenAs[Projector](ctx, t.TempDir(), options); opened != nil || !errors.Is(err, context.Canceled) {
				if opened != nil {
					opened.Close()
				}
				t.Errorf("canceled open = %T, %v", opened, err)
			}
			for i, entry := range tc.metadata {
				if entry.Key == "clip.has_vision_encoder" {
					tc.metadata[i].Value.Data = false
				}
			}
			disabled := writeProjectorFixture(t, "disabled.gguf", tc.metadata, nil)
			if refused, err := OpenAs[Projector](t.Context(), disabled, OpenOptions{}); err == nil || refused != nil || !strings.Contains(err.Error(), "vision encoder is disabled") {
				t.Errorf("disabled encoder = %T, %v", refused, err)
			}
		})
	}
	for _, tc := range []struct {
		name     string
		metadata []gguf.Metadata
		declared bool
		refusal  string
	}{
		{"undeclared", nil, false, "is unsupported"},
		{"unknown before known", append(tinyGemma4Metadata(), gguftest.Entry("clip.projector_type", "unknown")), true, `"unknown" is unsupported`},
		{"audio without vision", gguftest.Entries("clip", ".audio.projector_type", "gemma4ua"), true, "clip.vision.projector_type"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := writeProjectorFixture(t, "unusable.gguf", tc.metadata, nil)
			if got := testcheck.Must(DescribesProjection(path))(t); got != tc.declared {
				t.Errorf("declared = %t", got)
			}
			if runner, err := OpenAs[Projector](t.Context(), path, OpenOptions{}); runner != nil || err == nil || !strings.Contains(err.Error(), tc.refusal) {
				t.Errorf("open = %T, %v, want %q", runner, err, tc.refusal)
			}
		})
	}
}

func checkPromptShape(t *testing.T, prompt modelapi.MultimodalPrompt, width, rows int) {
	t.Helper()
	if prompt.EmbeddingWidth != width || len(prompt.EmbeddingTokenIndices) != rows || len(prompt.Embeddings) != width*rows {
		t.Errorf("prompt = %dx%d (%d values), want %dx%d", prompt.EmbeddingWidth, len(prompt.EmbeddingTokenIndices), len(prompt.Embeddings), width, rows)
	}
}

// At x=1 in a 2-to-4 resize the source coordinate is 1/4. The
// right-hand pixel contributes 1/4 bilinearly and 67/(225+67)
// with the clipped cubic kernel, rounded to 64 and 59 respectively.
func checkRasterSample(t *testing.T, plan rasterPatchPlan, red int) {
	t.Helper()
	input := patternedRGBA(2, 2, func(x, y int) color.RGBA { return color.RGBA{R: uint8(255 * x), A: 255} })
	patches := testcheck.Must(preprocessRasterPatches(input, plan, rasterPatchOptions{}))(t)
	if patches.GridH != 2 || patches.GridW != 2 || patches.PixelValues[1] != float32(red)/255 {
		t.Errorf("grid %dx%d, red = %g, want 2x2, %d/255", patches.GridH, patches.GridW, patches.PixelValues[1], red)
	}
}

// A single layer per modality, one head and four channels. The two
// towers project to the same two-wide text embeddings.
func tinyGemma4Tower() ([]gguf.Metadata, []gguf.TensorData) {
	meta := gguftest.Entries("clip",
		".vision.projector_type", "gemma4vision", ".audio.projector_type", "gemma4audio",
		".has_vision_encoder", true, ".has_audio_encoder", true,
		".vision.block_count", 1, ".vision.embedding_length", 4, ".vision.feed_forward_length", 4,
		".vision.attention.head_count", 1, ".vision.attention.head_count_kv", 1, ".vision.attention.key_length", 4,
		".vision.patch_size", 1, ".vision.projector_scale_factor", 2, ".vision.position_embedding_size", 4,
		".vision.projection_dim", 2, ".vision.max_soft_tokens", 4, ".vision.video_max_soft_tokens", 4,
		".vision.attention.layer_norm_epsilon", 1e-6, ".vision.rope.freq_base", fixtureRopeFrequency,
		".vision.hidden_activation", "gelu", ".vision.input_scale", []float32{1, 1, 1}, ".vision.input_bias", []float32{0, 0, 0},
		".audio.block_count", 1, ".audio.embedding_length", 4, ".audio.feed_forward_length", 4,
		".audio.attention.head_count", 1, ".audio.attention.chunk_size", 2, ".audio.attention.context_left", 3,
		".audio.attention.context_right", 0, ".audio.conv_kernel_size", 3, ".audio.output_projection_dim", 4,
		".audio.projection_dim", 2, ".audio.num_mel_bins", 4, ".audio.fft_length", 8, ".audio.frame_length", 4,
		".audio.hop_length", 2, ".audio.sample_rate", fixtureAudioSampleRate, ".audio.attention.layer_norm_epsilon", 1e-6,
		".audio.attention.logit_softcapping", 1.0, ".audio.residual_weight", 0.5, ".audio.min_frequency", 0.0,
		".audio.max_frequency", 8000.0, ".audio.mel_floor", 1e-6, ".audio.hidden_act", "silu", ".audio.subsampling_conv_channels", []uint32{2},
	)
	var tensors []gguf.TensorData
	add := func(name string, shape ...uint64) { tensors = append(tensors, f32Tensor(name, shape, nil)) }
	add("v.patch_embd.weight", 3, 4)
	add("v.position_embd.weight", 4, 4, 2)
	add("mm.input_projection.weight", 4, 2)
	add("a.conv.0.weight", 3, 3, 1, 2)
	add("a.conv.0.norm.weight", 2)
	add("a.input_proj.weight", 4, 4)
	add("a.output_proj.weight", 4, 4)
	add("a.output_proj.bias", 4)
	add("mm.a.input_projection.weight", 4, 2)
	add("a.blk.0.attn_rel_k.weight", 4, 4)
	add("a.blk.0.conv_dw.weight", 3, 1, 4)
	for _, prefix := range []string{"v.blk.0.", "a.blk.0."} {
		norms := "attn_norm post_attention_norm "
		linear := "attn_q attn_k attn_v attn_output "
		if prefix == "v.blk.0." {
			norms += "attn_q_norm attn_k_norm ffn_norm post_ffw_norm"
			linear += "ffn_gate ffn_up ffn_down"
		} else {
			norms += "out_norm ffn1_norm ffn1_post_norm ffn2_norm ffn2_post_norm conv_pre_norm conv_norm attn_per_dim_scale"
			linear += "ffn1_up ffn1_down ffn2_up ffn2_down conv_start conv_end"
		}
		for name := range strings.FieldsSeq(norms) {
			add(prefix+name+".weight", 4)
		}
		for name := range strings.FieldsSeq(linear) {
			width := uint64(4)
			if name == "conv_start" {
				width = 8
			}
			add(prefix+name+".weight", 4, width)
			for _, side := range []string{"input", "output"} {
				base := prefix + name + "." + side
				tensors = append(tensors, f32Tensor(base+"_min", []uint64{1}, []float32{-1}), f32Tensor(base+"_max", []uint64{1}, []float32{1}))
			}
		}
	}
	return meta, tensors
}
