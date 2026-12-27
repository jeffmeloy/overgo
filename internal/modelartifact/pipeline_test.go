package modelartifact

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/quant"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestKandinskySuperResolutionBundles(t *testing.T) {
	const imageIndex = `{"_class_name":"KandinskyImageSRPipeline","transformer":["kandinsky_image_sr","KandinskyImageSRBakedTransformer3DModel"],"vae":["diffusers","AutoencoderKL"]}`
	const videoIndex = `{"_class_name":"Kandinsky6SRPipeline","transformer":["diffusers","Kandinsky6SRTransformer3DModel"],"vae":["diffusers","Kandinsky6SRVAE"],"scheduler":["diffusers","PiflowScheduler"],"latent_upscaler":["diffusers","Kandinsky6SRLatentUpscalerBank"]}`
	const projection = "visual_transformer_blocks.0.self_attention.to_query.weight"
	for _, tc := range []struct {
		arch, index, decoder string
		count                int
	}{
		{"kandinsky-imagesr", imageIndex, "decoder.conv_in.weight", 5},
		{"kandinsky-vsr", videoIndex, "decoder.conv_in.conv.weight", 8},
	} {
		t.Run(tc.arch, func(t *testing.T) {
			root := t.TempDir()
			pipelineWrite(t, root, "model_index.json", tc.index)
			const transformer = `{"model_dim":32,"in_visual_dim":1,"num_visual_blocks":1,"patch_size":[1,2,2]}`
			pipelineWrite(t, root, "transformer/config.json", transformer)
			writeTransformer := func(arch string) {
				data := testcheck.Must(quant.Quantize(gguf.DTypeQ8_0, make([]float32, 32*32)))(t)
				testcheck.NoError(t, gguf.WriteFileExclusive(filepath.Join(root, "sr.gguf"),
					[]gguf.Metadata{
						{Key: "general.architecture", Value: gguf.Value{Type: gguf.ValueTypeString, Data: arch}},
						{Key: arch + ".transformer_config", Value: gguf.Value{Type: gguf.ValueTypeString, Data: transformer}},
					},
					[]gguf.TensorData{{Name: projection, Shape: []uint64{32, 32}, Type: gguf.DTypeQ8_0, Data: bytes.NewReader(data)}}, gguf.WriteOptions{}))
			}
			companion := func(dir string, channels int, names ...string) {
				pipelineWrite(t, root, dir+"/config.json", "{}")
				values, shapes, types := map[string][]float32{}, map[string][]int{}, map[string]string{}
				for _, name := range names {
					shape, size := []int{1, channels, 3, 3}, channels*9
					if tc.index == videoIndex {
						shape, size = append(shape, 3), size*3
					}
					values[name], shapes[name], types[name] = make([]float32, size), shape, "BF16"
				}
				testcheck.NoError(t, safetensors.SaveTyped(filepath.Join(root, dir, "diffusion_pytorch_model.safetensors"), values, shapes, types, nil))
			}
			if tc.index == videoIndex {
				pipelineWrite(t, root, "scheduler/scheduler_config.json", `{"_class_name":"PiflowScheduler","nfe":2}`)
				companion("latent_upscaler", 1, "_models.0.input_proj.0.weight", "_models.1.input_proj.0.weight")
			}
			writeTransformer(tc.arch)
			companion("vae", 1, tc.decoder)
			inv := testcheck.Must(FromHFPath(root))(t)
			q, ok := inv.TensorInventory.Tensor("sr.gguf/" + projection)
			if !ok || q.Storage != "q8_0" || inv.TensorInventory.Format != TensorFormatMixed || len(inv.Components) != tc.count {
				t.Fatalf("wrong mixed bundle: %+v", inv)
			}
			reject := func(reason string) {
				t.Helper()
				if _, err := FromHFPath(root); err == nil {
					t.Fatal("accepted " + reason)
				}
			}
			pipelineWrite(t, root, "transformer/config.json", `{"model_dim":32,"in_visual_dim":1,"num_visual_blocks":1,"patch_size":[1,1,1]}`)
			reject("different patch geometry with matching projection shapes")
			pipelineWrite(t, root, "transformer/config.json", `{"_diffusers_version":"0.41.0", "patch_size":[1, 2, 2],"num_visual_blocks":1,"model_dim":32,"in_visual_dim":1}`)
			testcheck.Must(FromHFPath(root))(t)
			pipelineWrite(t, root, "transformer/config.json", transformer)
			pipelineWrite(t, root, "vae/config.json", `{"scaling_factor":0.5}`)
			if testcheck.Must(FromHFPath(root))(t).Manifest.ID == inv.Manifest.ID {
				t.Fatal("changed companion retained identity")
			}
			companion("vae", 2, tc.decoder)
			reject("incompatible VAE channels")
			companion("vae", 1, tc.decoder)
			writeSafetensor(t, filepath.Join(root, "transformer", "model.safetensors"), "extra")
			reject("two transformer sources")
			testcheck.NoError(t, os.Remove(filepath.Join(root, "transformer", "model.safetensors")))
			testcheck.NoError(t, os.Remove(filepath.Join(root, "sr.gguf")))
			reject("missing GGUF")
			writeTransformer("other")
			reject("wrong GGUF architecture")
		})
	}
}

func pipelineFixture(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	files := map[string]string{
		"model_index.json":                `{"_class_name":"MOSSImagePipeline","transformer":["pipeline_moss_image","MOSSImageTransformer"],"text_encoder":["transformers","Qwen3_5Model"],"scheduler":["pipeline_moss_image","MOSSImageScheduler"],"tokenizer":["transformers","Qwen2Tokenizer"],"optional":[null,null]}`,
		"pipeline_moss_image.py":          "raise RuntimeError('inventory must never execute source')",
		"transformer/config.json":         `{"_class_name":"MOSSImageTransformer","dim":1}`,
		"text_encoder/config.json":        `{"architectures":["Qwen3_5Model"],"hidden_size":1}`,
		"scheduler/scheduler_config.json": `{"_class_name":"MOSSImageScheduler","shift":5}`,
		"tokenizer/tokenizer_config.json": `{"tokenizer_class":"Qwen2Tokenizer"}`,
		"tokenizer/vocab.json":            `{"token":0}`,
		"tokenizer/merges.txt":            "#version: 0.2\n",
		"README.md":                       "fixture documentation",
	}
	for name, body := range files {
		pipelineWrite(t, root, name, body)
	}
	writeSafetensor(t, filepath.Join(root, "transformer", "diffusion_pytorch_model.safetensors"), "weight")
	writeSafetensor(t, filepath.Join(root, "text_encoder", "model.safetensors"), "weight")
	return root
}

func pipelineWrite(t *testing.T, root, name, body string) {
	t.Helper()
	testcheck.WriteTextFile(t, root, name, body, 0o600)
}

func TestPipelineInventoryDeterministic(t *testing.T) {
	firstRoot, secondRoot := pipelineFixture(t), pipelineFixture(t)
	first := testcheck.Must(FromHFPath(firstRoot))(t)
	second := testcheck.Must(FromHFPath(secondRoot))(t)
	if first.Manifest.ID != second.Manifest.ID || first.TensorInventory.ID != second.TensorInventory.ID {
		t.Fatal("relocation or creation order changes inventory identity")
	}
	if len(first.TensorInventory.Tensors) != 2 {
		t.Fatalf("tensor facts: %+v", first.TensorInventory.Tensors)
	}
	for _, name := range []string{"text_encoder/model.safetensors/weight", "transformer/diffusion_pytorch_model.safetensors/weight"} {
		fact, ok := first.TensorInventory.Tensor(name)
		if !ok || fact.Storage != "u8" || fact.Bytes != 1 {
			t.Fatalf("tensor %s = %+v, found=%v", name, fact, ok)
		}
	}
	roles := map[string]artifact.ComponentRole{}
	for _, component := range first.Manifest.Components {
		roles[component.Name] = component.Role
	}
	for _, component := range first.Manifest.Components {
		if component.Name != "pipeline_moss_image.py" {
			continue
		}
		for _, descriptor := range first.Components {
			if descriptor.ID == component.Artifact && descriptor.MediaType != "text/x-python" {
				t.Fatalf("source metadata conflicts with retained Python reference: %s", descriptor.MediaType)
			}
		}
	}
	for name, want := range map[string]artifact.ComponentRole{"model_index.json": artifact.ComponentConfig, "tokenizer/vocab.json": artifact.ComponentVocabulary, "tokenizer/merges.txt": artifact.ComponentMerges, "pipeline_moss_image.py": artifact.ComponentCompanion, "scheduler/scheduler_config.json": artifact.ComponentConfig} {
		if roles[name] != want {
			t.Fatalf("%s role = %v, want %v", name, roles[name], want)
		}
	}
	pipelineWrite(t, secondRoot, "scheduler/scheduler_config.json", `{"_class_name":"MOSSImageScheduler","shift":1}`)
	changed := testcheck.Must(FromHFPath(secondRoot))(t)
	if changed.Manifest.ID == first.Manifest.ID {
		t.Fatal("scheduler change retained source identity")
	}
}

func TestPipelineInventoryRefusesIncompleteOrEscapingComponents(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*testing.T, string)
	}{
		{"missing weights", func(t *testing.T, root string) {
			testcheck.NoError(t, os.Remove(filepath.Join(root, "transformer", "diffusion_pytorch_model.safetensors")))
		}},
		{"missing directory", func(t *testing.T, root string) {
			pipelineWrite(t, root, "model_index.json", `{"_class_name":"P","missing":["module","Model"]}`)
		}},
		{"escape", func(t *testing.T, root string) {
			pipelineWrite(t, root, "model_index.json", `{"_class_name":"P","../outside":["module","Model"]}`)
		}},
		{"half absent", func(t *testing.T, root string) {
			pipelineWrite(t, root, "model_index.json", `{"_class_name":"P","transformer":[null,"Model"]}`)
		}},
		{"wrong arity", func(t *testing.T, root string) {
			pipelineWrite(t, root, "model_index.json", `{"_class_name":"P","transformer":["module","Model","extra"]}`)
		}},
		{"corrupt shard", func(t *testing.T, root string) {
			pipelineWrite(t, root, "transformer/diffusion_pytorch_model.safetensors", "bad")
		}},
		{"missing indexed tensor", func(t *testing.T, root string) {
			pipelineWrite(t, root, "transformer/diffusion_pytorch_model.safetensors.index.json", `{"weight_map":{"missing":"diffusion_pytorch_model.safetensors"}}`)
		}},
		{"duplicate tensor", func(t *testing.T, root string) {
			writeSafetensor(t, filepath.Join(root, "transformer", "second.safetensors"), "weight")
			pipelineWrite(t, root, "transformer/diffusion_pytorch_model.safetensors.index.json", `{"weight_map":{"weight":"diffusion_pytorch_model.safetensors","other":"second.safetensors"}}`)
		}},
		{"invalid config", func(t *testing.T, root string) { pipelineWrite(t, root, "transformer/config.json", "{} {}") }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := pipelineFixture(t)
			tc.change(t, root)
			if _, err := FromHFPath(root); err == nil {
				t.Fatal("invalid pipeline accepted")
			}
		})
	}
}

func TestPipelineInventoryRetainsPolicyParameters(t *testing.T) {
	root := pipelineFixture(t)
	raw := testcheck.Must(os.ReadFile(filepath.Join(root, "model_index.json")))(t)
	var index map[string]any
	testcheck.NoError(t, json.Unmarshal(raw, &index))
	index["_class_name"] = "Krea2Pipeline"
	index["transformer"] = []string{"diffusers", "Krea2Transformer2DModel"}
	index["text_encoder"] = []string{"transformers", "Qwen3VLModel"}
	index["scheduler"] = []string{"diffusers", "FlowMatchEulerDiscreteScheduler"}
	index["text_encoder_select_layers"] = []int{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35}
	index["is_distilled"] = true
	index["patch_size"] = 2
	encoded := testcheck.Must(json.Marshal(index))(t)
	pipelineWrite(t, root, "model_index.json", string(encoded))
	inventory := testcheck.Must(FromHFPath(root))(t)
	if len(inventory.TensorInventory.Tensors) != 2 {
		t.Fatal("policy metadata changed component enumeration")
	}
	index["text_encoder_select_layers"] = []int{2, 5}
	encoded = testcheck.Must(json.Marshal(index))(t)
	pipelineWrite(t, root, "model_index.json", string(encoded))
	changed := testcheck.Must(FromHFPath(root))(t)
	if changed.Manifest.ID == inventory.Manifest.ID {
		t.Fatal("layer selection was excluded from model identity")
	}
}
