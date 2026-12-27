package mediacapability

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/heldfile"
	"overgo/internal/latentvideo"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

func TestMiniMaxH3RecipeAndFiveSlotBinding(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	ctx, root := t.Context(), filepath.Join(roots.Models, "packed")
	const projection = "blocks.0.attn.out_proj"
	const embedding = "model.language_model.embed_tokens"
	const adapter = "diffusion_model." + projection
	const record = `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`
	write := func(name string, tensors ...safetensors.StreamingTensorSpec) string {
		t.Helper()
		path := filepath.Join(root, name)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
		dir := filepath.Join(t.TempDir(), "source")
		writer := testcheck.Must(safetensors.NewStreamingWriter(dir, safetensors.StreamingPlan{
			Shards: []safetensors.StreamingShardSpec{{Name: "model.safetensors", Tensors: tensors}},
		}))(t)
		for _, tensor := range tensors {
			n := testcheck.Must(safetensors.TensorBytes(tensor.DType, tensor.Shape))(t)
			data := make([]byte, n)
			if tensor.DType == "U8" {
				copy(data, record)
			}
			testcheck.NoError(t, writer.WriteTensor(tensor.Name, n, bytes.NewReader(data)))
		}
		testcheck.NoError(t, writer.Finalize())
		testcheck.NoError(t, os.Rename(filepath.Join(dir, "model.safetensors"), path))
		return path
	}
	writeLoRA := func(width uint64) string {
		return write("loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
			safetensors.StreamingTensorSpec{Name: adapter + ".lora_A.weight", DType: "BF16", Shape: []uint64{2, width}},
			safetensors.StreamingTensorSpec{Name: adapter + ".lora_B.weight", DType: "BF16", Shape: []uint64{4, 2}})
	}
	lora := writeLoRA(256)
	audio := write("vae/minimax_h3_audio_vae_fp32.safetensors", safetensors.StreamingTensorSpec{Name: "latents_mean", DType: "F32", Shape: []uint64{32}})
	video := write("vae/minimax_h3_video_vae_fp16.safetensors", safetensors.StreamingTensorSpec{Name: "latents_mean", DType: "F16", Shape: []uint64{24}})
	text := write("text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors",
		safetensors.StreamingTensorSpec{Name: embedding + ".weight", DType: "I8", Shape: []uint64{1, 2560}},
		safetensors.StreamingTensorSpec{Name: embedding + ".weight_scale", DType: "F32", Shape: []uint64{1, 1}},
		safetensors.StreamingTensorSpec{Name: embedding + ".comfy_quant", DType: "U8", Shape: []uint64{uint64(len(record))}})
	testcheck.NoError(t, gguf.WriteFileExclusive(filepath.Join(root, "minimax_h3_fl2va_pruned-Q4_K_M.gguf"), nil, []gguf.TensorData{
		{Name: projection + ".weight", Type: gguf.DTypeQ4K, Shape: []uint64{256, 4}, Data: bytes.NewReader(make([]byte, 144*4))},
	}, gguf.WriteOptions{}))
	resolve := Catalog()[recipe.TaskVideoGen].Resolve
	source := testcheck.Must(resolve(ctx, root, nil))(t)
	model, definition, err := PrepareSource(ctx, store, recipe.TaskVideoGen, source)
	testcheck.NoError(t, err)
	content := testcheck.Must(definition.ArtifactContent())(t)
	parsed := testcheck.Must(recipe.ParseDefinition(content.Data))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(parsed))(t)
	profile, ok := parsed.PrimaryDependency(recipe.DependencyProfile)
	if !ok {
		t.Fatal("missing FL2VA execution profile")
	}
	policy := testcheck.Must(artifact.RequireTypedContent(ctx, store, profile))(t)
	var p struct {
		Geometry                                  [3]int
		SizeMultiple, FrameOffset, FrameStep, FPS int
		Frames, Steps                             int
		Shift, CFG                                float32
		Prediction, Sampler, Schedule             string
		Audio, FlashAttention, TiledVAE           bool
	}
	testcheck.NoError(t, json.Unmarshal(policy.Data, &p))
	if p.Geometry != [3]int{2, 24, 3} || p.SizeMultiple != 32 || p.FrameOffset != 5 || p.FrameStep != 17 || p.FPS != 24 || p.Frames != 56 || p.Steps != 4 || p.Shift != 12 || p.CFG != 1 || !p.Audio || !p.FlashAttention || !p.TiledVAE || p.Prediction != "H3_AV_FLOW_PRED" || p.Sampler != "euler" || p.Schedule != "discrete" {
		t.Fatalf("wrong FL2VA policy: %+v", p)
	}
	if parsed.Model != model || program.Definition().ID != definition.ID || len(source.Manifests) != 5 || source.Inventory.TensorInventory.Format != modelartifact.TensorFormatMixed {
		t.Fatalf("unexpected packed video recipe %v", parsed)
	}
	for i, check := range []struct{ role, tensor, storage string }{
		{"text_encoder", embedding + ".weight", "i8"},
		{"transformer", projection + ".weight", "q4_k"},
		{"vae", "latents_mean", "f16"},
		{"audio_vae", "latents_mean", "f32"},
		{"lora", adapter + ".lora_A.weight", "bf16"},
	} {
		slot, role := uint32(i+1), recipe.DependencyModel
		if check.role == "lora" {
			slot, role = 0, recipe.DependencyAdapter
		}
		id, ok := parsed.Dependency(role, slot)
		if !ok || i < 3 && program.Stages()[i].Node.ModelSlot != slot {
			t.Fatalf("missing %s slot in %v", check.role, parsed)
		}
		group, found, err := store.Manifest(ctx, id)
		testcheck.NoError(t, err)
		name := check.role + "/weights"
		if !found || len(group.Components) != 1 || group.Components[0].Name != name || group.Components[0].Ordinal != 0 ||
			group.Components[0].Artifact != source.Inventory.Manifest.Components[i].Artifact {
			t.Fatalf("wrong %s binding %v", check.role, group)
		}
		fact, ok := source.Inventory.TensorInventory.Tensor(name + "/" + check.tensor)
		if !ok || fact.Storage != check.storage {
			t.Fatalf("%s tensor = %+v", check.role, fact)
		}
	}
	t.Run("warm prompt weights", func(t *testing.T) {
		// Declare the connector without materializing its matrix. The small
		// adapter stops each draw after binding and before any device work.
		profile := testcheck.Must(latentvideo.FL2VA(true, false, true).Content())(t)
		testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: t.Name(), Contents: []artifact.Content{profile}}))(t)
		bindings, _, err := stageBindings(source.Inventory.Manifest, latentStages, true)
		testcheck.NoError(t, err)
		def := testcheck.Must(modelrecipe.PackedVideoDefinition(model, bindings, profile.Descriptor.ID, source.Manifests[3].ID, source.Manifests[4].ID))(t)
		selection := testcheck.Must(modelrecipe.CompileCandidateExecution(ctx, store, testcheck.Must(modelrecipe.CompileCapability(def))(t)))(t)
		t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
		dir := roots.References("Qwen3-VL-Embedding-2B")
		tokenizer := map[string]string{
			"merges.txt":            "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
			"tokenizer_config.json": "355f2b4e5bad7b01f11ef6cb68ebc176f61b95c3276092ea225b1bea0e01e95c",
			"vocab.json":            "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
		}
		for name := range tokenizer {
			testcheck.WriteTextFile(t, dir, name, "")
		}
		hashes := map[string]int{}
		t.Cleanup(heldfile.Session.Use(func(f *os.File, _ os.FileInfo) (artifact.ID, error) {
			if filepath.Dir(f.Name()) == dir {
				return artifact.ParseID("file:sha256:" + tokenizer[filepath.Base(f.Name())])
			}
			if off, err := f.Seek(0, io.SeekCurrent); err != nil || off != 0 {
				t.Errorf("identify %s at %d: %v", f.Name(), off, err)
			}
			hashes[f.Name()]++
			id, _, err := artifact.Identify(artifact.KindFile, f)
			return id, err
		}))
		release := func() {
			_, err := capabilityruntime.ReleaseIdleSessions(ctx)
			testcheck.NoError(t, err)
		}
		defer release()
		draw := func(ctx context.Context, seed int) error {
			raw := testcheck.Must(json.Marshal(map[string]any{"prompt": "waves", "seed": seed}))(t)
			_, err := Catalog()[recipe.TaskVideoGen].Execute(ctx, store, root, selection, string(raw))
			return err
		}
		for _, seed := range []int{42, 43} {
			if err := draw(ctx, seed); err == nil || !strings.Contains(err.Error(), "incomplete turbo adapter") {
				t.Fatalf("seed %d: %v", seed, err)
			}
		}
		files, _ := latentvideo.FL2VAFiles(root)
		if hashes[text] != 1 || hashes[files.Transformer] != 1 || hashes[lora] != 1 {
			t.Fatalf("two distinct draws hashed weights %v, want once each", hashes)
		}
		cancelled, cancel := context.WithCancel(ctx)
		cancel()
		if err := draw(cancelled, 44); !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled draw: %v", err)
		}
		if !heldfile.RefusesWriters {
			data := testcheck.Must(os.ReadFile(files.Transformer))(t)
			stamp := testcheck.Must(os.Stat(files.Transformer))(t).ModTime()
			data[len(data)-1]++
			replacement := files.Transformer + ".new"
			testcheck.NoError(t, os.WriteFile(replacement, data, 0600))
			testcheck.NoError(t, os.Chtimes(replacement, stamp, stamp))
			testcheck.NoError(t, os.Rename(replacement, files.Transformer))
			if err := draw(ctx, 45); err == nil || !strings.Contains(err.Error(), "transformer/weights differs from binding") {
				t.Fatalf("replaced transformer: %v", err)
			}
			data[len(data)-1]--
			testcheck.NoError(t, os.WriteFile(files.Transformer, data, 0600))
		}
		release()
		if err := draw(ctx, 46); err == nil || !strings.Contains(err.Error(), "incomplete turbo adapter") || hashes[text] != 2 || hashes[lora] != 2 {
			t.Fatalf("after idle release: %v, hashes %v", err, hashes)
		}
		data := testcheck.Must(os.ReadFile(lora))(t)
		stamp := testcheck.Must(os.Stat(lora))(t).ModTime()
		data[len(data)-1]++
		testcheck.NoError(t, os.WriteFile(lora+".new", data, 0600))
		testcheck.NoError(t, os.Chtimes(lora+".new", stamp, stamp))
		testcheck.NoError(t, os.Rename(lora+".new", lora))
		if err := draw(ctx, 47); err == nil || !strings.Contains(err.Error(), "source bytes changed") {
			t.Fatalf("replaced adapter: %v", err)
		}
	})
	reject := func(reason string) {
		t.Helper()
		if _, err := resolve(ctx, root, nil); err == nil {
			t.Fatalf("accepted %s", reason)
		}
	}
	testcheck.NoError(t, os.Remove(lora))
	reject("missing LoRA")
	writeLoRA(255)
	reject("LoRA for another projection")
	writeLoRA(256)
	original := testcheck.Must(os.ReadFile(audio))(t)
	testcheck.NoError(t, os.WriteFile(audio, testcheck.Must(os.ReadFile(video))(t), 0o600))
	reject("video VAE in audio slot")
	write("vae/minimax_h3_audio_vae_fp32.safetensors", safetensors.StreamingTensorSpec{Name: "latents_std", DType: "F32", Shape: []uint64{32}})
	reject("audio slot without channel means")
	testcheck.NoError(t, os.Remove(audio))
	silent := testcheck.Must(resolve(ctx, root, nil))(t)
	def, _, err := silent.Define(silent.Inventory.Manifest.ID)
	testcheck.NoError(t, err)
	testcheck.Must(modelrecipe.CompileCapability(def))(t)
	if _, found := def.Dependency(recipe.DependencyModel, 4); found {
		t.Fatal("silent clip acquired an audio decoder")
	}
	if id, found := def.PrimaryDependency(recipe.DependencyProfile); !found || id == profile {
		t.Fatal("silent and audio profiles must differ")
	}
	testcheck.NoError(t, os.WriteFile(audio, original, 0o600))
	data := testcheck.Must(os.ReadFile(text))(t)
	testcheck.NoError(t, os.WriteFile(text, bytes.Replace(data, []byte("true"), []byte("null"), 1), 0o600))
	reject("non-ConvRot int8 encoder")
}

func TestFL2VALatentClip(t *testing.T) {
	for _, n := range []int{24 * 2 * 2 * 4, 24*2*2*4 - 1} {
		raw := testcheck.Must(json.Marshal(map[string]any{
			"video":        latentvideo.SourceVideo{Frames: 5, Channels: 3, Height: 32, Width: 64},
			"video_latent": make([]float32, n),
		}))(t)
		var clip latentvideo.FL2VAClip
		testcheck.NoError(t, strictjson.DecodeBytes(raw, &clip))
		if err := clip.Validate(); (err == nil) != (n == 384) {
			t.Fatalf("%d latent values: %v", n, err)
		}
		clip.Video.Pixels = make([]float32, 5*3*32*64)
		if clip.Validate() == nil {
			t.Fatal("ambiguous request accepted pixels alongside a latent")
		}
	}
}

func TestFL2VAPromptForm(t *testing.T) {

	var clip latentvideo.FL2VAClip
	testcheck.NoError(t, strictjson.DecodeBytes([]byte(`{"prompt":"waves breaking","seed":42,"video":{"frames":56,"width":864,"height":480,"channels":3},"output_format":"webm"}`), &clip))
	testcheck.NoError(t, clip.Validate())
	clip.AudioLatent = make([]float32, 93*64)
	if clip.Validate() == nil {
		t.Fatal("accepted a supplied latent on a prompt request")
	}
}

func TestFL2VAGenerationControls(t *testing.T) {
	root := t.TempDir()
	files, adapter := latentvideo.FL2VAFiles(root)
	testcheck.NoError(t, os.WriteFile(files.Transformer, nil, 0600))
	controls, refusal := Controls(modelrecipe.ModuleLatentVideoPrepare, root)
	if refusal != "" {
		t.Fatal(refusal)
	}
	fields := map[string]Control{}
	for _, c := range controls {
		fields[c.Name] = c
	}
	if fields["silent_shot"].Type != ControlBoolean || !fields["prompt"].Required || fields["seed"].Type != ControlInteger ||
		!slices.Equal(fields["output_format"].Choices, []string{"mp4", "webm"}) ||
		!slices.Equal(fields["turbo_adapter"].Choices, []string{filepath.Base(adapter)}) {
		t.Fatalf("unexpected clip controls %+v", controls)
	}
	raw := testcheck.Must(packedVideoInput(`{"prompt":"river","silent_shot":true,"output_format":"mp4","steps":4,"width":864,"height":480,"frames":56}`))(t)
	var clip struct {
		Silent bool `json:"silent_shot"`
	}
	testcheck.NoError(t, json.Unmarshal([]byte(raw), &clip))
	if !clip.Silent {
		t.Fatal("silent shot request lost before execution")
	}
	for _, name := range []string{"start_image", "end_image"} {
		slot := fields[name]
		if slot.Type != ControlArtifact || slot.Media != "image" || slot.Required {
			t.Errorf("bad %s: %+v", name, slot)
		}
	}
	for name, want := range map[string]Bounds{
		"width": {Default: 1344, Step: 32}, "height": {Default: 768, Step: 32},
		"frames": {Default: 56, Step: 17, Rate: 24}, "steps": {Default: 4, Step: 1},
	} {
		got := fields[name]
		if got.Type != ControlInteger || got.Bounds == nil || *got.Bounds != want {
			t.Errorf("%s: %+v, want %+v", name, got.Bounds, want)
		}
	}
}
