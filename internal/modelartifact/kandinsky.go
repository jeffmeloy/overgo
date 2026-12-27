package modelartifact

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/strictjson"
)

// The SR releases mix one root GGUF with unsharded BF16 companions.
// Leave the ordinary Diffusers releases on the safetensors path.
func kandinskyGGUF(ctx context.Context, directory, class string, components []PipelineComponent, identify Identifier) (Inventory, bool, error) {
	entries, err := os.ReadDir(readnotes.Path(directory))
	if err != nil {
		return Inventory{}, false, err
	}
	var transformer string
	var rootWeights bool
	for _, entry := range entries {
		rootWeights = rootWeights || strings.EqualFold(filepath.Ext(entry.Name()), ".safetensors")
		if strings.EqualFold(filepath.Ext(entry.Name()), ".gguf") {
			if transformer != "" {
				return Inventory{}, false, errors.New("model artifact: ambiguous Kandinsky transformer")
			}
			transformer = entry.Name()
		}
	}
	if transformer == "" {
		return Inventory{}, false, nil
	}
	architecture := "kandinsky-imagesr"
	want := []PipelineComponent{
		{"transformer", "kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"},
		{"vae", "diffusers", "AutoencoderKL"},
	}
	video := class == "Kandinsky6SRPipeline"
	if video {
		architecture = "kandinsky-vsr"
		want = []PipelineComponent{
			{"latent_upscaler", "diffusers", "Kandinsky6SRLatentUpscalerBank"},
			{"scheduler", "diffusers", "PiflowScheduler"},
			{"transformer", "diffusers", "Kandinsky6SRTransformer3DModel"},
			{"vae", "diffusers", "Kandinsky6SRVAE"},
		}
	}
	if rootWeights || !slices.Equal(components, want) {
		return Inventory{}, false, fmt.Errorf("model artifact: incompatible companions for %s", class)
	}
	specs := []FileSpec{
		{Name: transformer, Role: artifact.ComponentWeights, GGUFArchitecture: architecture},
		{Name: "model_index.json", Role: artifact.ComponentConfig},
	}
	var transformerConfig map[string]json.RawMessage
	for _, component := range components {
		name := component.Name
		config := name + "/config.json"
		if name == "scheduler" {
			config = name + "/scheduler_config.json"
		}
		data, err := pipelineConfig(filepath.Join(directory, config))
		if err != nil {
			return Inventory{}, false, err
		}
		if raw, ok := data["_class_name"]; ok {
			if declared, _, err := strictjson.String(raw); err != nil || declared != component.Class {
				return Inventory{}, false, errors.Join(err, fmt.Errorf("model artifact: expected %s in %s", component.Class, config))
			}
		}
		if name == "transformer" {
			transformerConfig = data
			specs[0].GGUFTransformerConfig = data
		}
		specs = append(specs, FileSpec{Name: config, Role: artifact.ComponentConfig})
		weights := ""
		if name == "vae" || name == "latent_upscaler" {
			weights = "diffusion_pytorch_model.safetensors"
			specs = append(specs, FileSpec{Name: name + "/" + weights, Role: artifact.ComponentWeights})
		}
		files, err := os.ReadDir(readnotes.Path(filepath.Join(directory, name)))
		if err != nil {
			return Inventory{}, false, err
		}
		for _, file := range files {
			base := strings.ToLower(file.Name())
			if file.Name() != weights && (strings.HasSuffix(base, ".gguf") || strings.HasSuffix(base, ".safetensors") || strings.HasSuffix(base, ".safetensors.index.json")) {
				return Inventory{}, false, fmt.Errorf("model artifact: unexpected Kandinsky weights %s/%s", name, file.Name())
			}
		}
	}
	slices.SortFunc(specs, func(a, b FileSpec) int { return strings.Compare(a.Name, b.Name) })
	for i := range specs {
		specs[i].Path = filepath.Join(directory, specs[i].Name)
	}
	inv, err := FromFiles(ctx, directory, specs, identify)
	if err != nil {
		return Inventory{}, false, err
	}
	if err := checkKandinskyShapes(transformer, video, transformerConfig, inv.TensorInventory); err != nil {
		return Inventory{}, false, err
	}
	return inv, true, nil
}

// Kandinsky embeds the transformer's public settings, omitting Diffusers'
// private keys. Compare nested objects independent of order and whitespace.
func checkTransformerConfig(raw string, external map[string]json.RawMessage) error {
	var stored map[string]json.RawMessage
	if err := strictjson.DecodeBytes([]byte(raw), &stored); err != nil {
		return fmt.Errorf("model artifact: missing or invalid GGUF transformer configuration: %w", err)
	}
	value := func(raw json.RawMessage) (any, error) {
		var v any
		d := json.NewDecoder(bytes.NewReader(raw))
		d.UseNumber()
		err := d.Decode(&v)
		return v, err
	}
	for key, setting := range external {
		if strings.HasPrefix(key, "_") {
			continue
		}
		want, err := value(setting)
		got, readErr := value(stored[key])
		if err != nil || readErr != nil || !reflect.DeepEqual(got, want) {
			return errors.Join(err, readErr, fmt.Errorf("model artifact: GGUF transformer setting %q differs from its configuration", key))
		}
		delete(stored, key)
	}
	if len(stored) != 0 {
		return errors.New("model artifact: unexpected GGUF transformer settings")
	}
	return nil
}

// Check the quantized projections and both sides of the shared latent
// channel dimension. GGUF extents are innermost first, safetensors outermost.
func checkKandinskyShapes(transformer string, video bool, config map[string]json.RawMessage, tensors TensorInventoryDocument) error {
	var width, channels, blocks uint64
	for field, target := range map[string]*uint64{"model_dim": &width, "in_visual_dim": &channels, "num_visual_blocks": &blocks} {
		if err := strictjson.DecodeBytes(config[field], target); err != nil || *target == 0 {
			return errors.Join(err, fmt.Errorf("model artifact: invalid Kandinsky %s", field))
		}
	}
	projections := uint64(0)
	for _, tensor := range tensors.Tensors {
		if strings.HasPrefix(tensor.Name, transformer+"/visual_transformer_blocks.") && strings.HasSuffix(tensor.Name, ".self_attention.to_query.weight") {
			projections++
		}
	}
	if projections != blocks {
		return fmt.Errorf("model artifact: Kandinsky declares %d blocks but has %d query projections", blocks, projections)
	}
	for i := range blocks {
		name := fmt.Sprintf("%s/visual_transformer_blocks.%d.self_attention.to_query.weight", transformer, i)
		q, ok := tensors.Tensor(name)
		if !ok || q.Storage != "q8_0" || !slices.Equal(q.Shape, []uint64{width, width}) {
			return fmt.Errorf("model artifact: incompatible Q8_0 projection %s", name)
		}
	}
	kernel := []uint64{channels, 3, 3}
	companions := []string{"vae/diffusion_pytorch_model.safetensors/decoder.conv_in.weight"}
	if video {
		kernel = append(kernel, 3)
		companions = []string{
			"vae/diffusion_pytorch_model.safetensors/decoder.conv_in.conv.weight",
			"latent_upscaler/diffusion_pytorch_model.safetensors/_models.0.input_proj.0.weight",
			"latent_upscaler/diffusion_pytorch_model.safetensors/_models.1.input_proj.0.weight",
		}
	}
	for _, name := range companions {
		t, ok := tensors.Tensor(name)
		if !ok || t.Storage != "bf16" || len(t.Shape) == 0 || !slices.Equal(t.Shape[1:], kernel) {
			return fmt.Errorf("model artifact: incompatible latent input %s", name)
		}
	}
	return nil
}
