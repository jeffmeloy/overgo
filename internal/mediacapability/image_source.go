package mediacapability

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/comfyquant"
	"overgo/internal/hfrepo"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/rae"
	"overgo/internal/recipe"
	"overgo/internal/routedlm"
	"overgo/internal/safetensors"
)

func resolveImageSource(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
	collection, held, err := rae.ResolveCollection(path)
	if err != nil {
		return Source{}, err
	}
	if held {
		return raeImageSource(ctx, path, collection, identify)
	}
	files, packed, err := latentimage.ResolvePackedFiles(path)
	if err != nil {
		return Source{}, err
	}
	if files.Transformer != "" {
		return packedImageSource(ctx, path, files, packed, identify)
	}
	identity, err := hfrepo.InspectIdentity(path)
	if err != nil {
		return Source{}, err
	}
	source, err := modelrecipe.ResolveGenerationSource(recipe.TaskImageGen, identity)
	if err != nil {
		return Source{}, err
	}

	var inventory modelartifact.Inventory
	switch source.Inventory {
	case modelrecipe.SourceInventoryHF:
		inventory, err = modelartifact.FromHFPathContext(ctx, path, identify)
	case modelrecipe.SourceInventoryRootSafetensors:
		inventory, err = modelartifact.FromSafetensorsDirectory(ctx, "image-gen", path, "config.json", identify)
	default:
		return Source{}, fmt.Errorf("image-gen: unsupported inventory strategy %q", source.Inventory)
	}
	if err != nil {
		return Source{}, err
	}

	var profileID artifact.ID
	var contents []artifact.Content
	switch source.Profile {
	case recipe.DependencyFlowProfile:
		profile, err := routedlm.InspectFlowProfile(path)
		if err != nil {
			return Source{}, err
		}
		profileID = profile.ID
		content, err := profile.Content()
		if err != nil {
			return Source{}, err
		}
		contents = []artifact.Content{content}
	case recipe.DependencyProfile:
		profile, err := latentimage.ResolveProfile(path)
		if err != nil {
			return Source{}, err
		}
		profileID = profile.ID
		content, err := profile.Content()
		if err != nil {
			return Source{}, err
		}
		contents = []artifact.Content{content}
	case "":
	default:
		return Source{}, fmt.Errorf("image-gen: unsupported profile strategy %q", source.Profile)
	}

	return imageSource(source, inventory, profileID, contents)
}

// ResolveSageImage selects the separately verified attention profile before binding the recipe.
func ResolveSageImage(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
	files, profile, err := latentimage.ResolvePackedFiles(path)
	if err != nil {
		return Source{}, err
	}
	if files.Transformer == "" {
		return Source{}, errors.New("image-gen: SageAttention serving requires a packed image recipe")
	}
	profile, err = profile.WithSageAttention()
	if err != nil {
		return Source{}, err
	}
	return packedImageSource(ctx, path, files, profile, identify)
}

func packedImageSource(ctx context.Context, path string, files latentimage.PackedFiles, profile latentimage.Profile, identify modelartifact.Identifier) (Source, error) {
	fileset := []modelartifact.FileSpec{
		{Path: files.TextEncoder, Name: "text_encoder/weights", Role: artifact.ComponentWeights, GGUFArchitecture: profile.Classes.TextEncoder},
		{Path: files.Transformer, Name: "transformer/weights", Role: artifact.ComponentWeights},
		{Path: files.VAE, Name: "vae/weights", Role: artifact.ComponentWeights},
	}
	if files.Tokenizer != "" {
		fileset[0].GGUFArchitecture = ""
		fileset = append(fileset, modelartifact.FileSpec{Path: files.Tokenizer, Name: "text_encoder/tokenizer", Role: artifact.ComponentTokenizer})
	}
	if profile.FluxDev != nil {
		fileset = append(fileset, modelartifact.FileSpec{Path: files.CLIP, Name: "text_encoder/clip", Role: artifact.ComponentWeights}, modelartifact.FileSpec{Path: files.CLIPMerges, Name: "text_encoder/merges", Role: artifact.ComponentTokenizer})
	}
	inventory, err := modelartifact.FromFiles(ctx, path, fileset, identify)
	if err != nil {
		return Source{}, err
	}
	if profile.Turbo != nil {
		weights, err := safetensors.OpenFile(files.Transformer)
		if err != nil {
			return Source{}, err
		}
		w, ok, err := comfyquant.Find(weights, "layers.0.feed_forward.w2.weight")
		if err := errors.Join(err, weights.Close()); err != nil {
			return Source{}, err
		}
		if !ok || w.Group() != comfyquant.Group {
			return Source{}, errors.New("image-gen: Z-Image expects ConvRot feed-forward weights")
		}
	}
	return PackedSource(inventory, profile)
}

// PackedSource checks stage boundaries even when rebinding an inventory
// for a different attention path without reopening the weights.
func PackedSource(inventory modelartifact.Inventory, profile latentimage.Profile) (Source, error) {
	content, err := profile.Content()
	if err != nil {
		return Source{}, err
	}
	if err := checkPackedStages(inventory, profile); err != nil {
		return Source{}, err
	}
	return imageSource(modelrecipe.GenerationSourceProfile{Prepare: modelrecipe.ModuleLatentImagePrepare}, inventory, profile.ID, []artifact.Content{content})
}

func checkPackedStages(inventory modelartifact.Inventory, profile latentimage.Profile) error {
	if profile.Turbo != nil || profile.FluxDev != nil {
		type boundary struct {
			name, storage string
			shape         []uint64
		}
		checks := []boundary{{"vae/weights/decoder.conv_in.weight", "f32", []uint64{512, 16, 3, 3}}}
		if profile.FluxDev != nil {
			checks = append(checks, boundary{"text_encoder/weights/shared.weight", "f16", []uint64{32128, 4096}}, boundary{"text_encoder/clip/text_model.embeddings.token_embedding.weight", "f16", []uint64{49408, 768}}, boundary{"transformer/weights/img_in.weight", "f8_e4m3", []uint64{3072, 64}})
		} else {
			embedding := boundary{"text_encoder/weights/token_embd.weight", "q8_0", []uint64{2560, 151936}}
			checks = append(checks, boundary{"vae/weights/decoder.conv_out.weight", "f32", []uint64{3, 128, 3, 3}})
			if profile.Classes.Scheduler == "Simple" {
				checks = append(checks, boundary{"text_encoder/weights/model.layers.0.self_attn.q_proj.weight", "f8_e4m3", []uint64{4096, 2560}})
				embedding = boundary{"text_encoder/weights/model.embed_tokens.weight", "bf16", []uint64{151936, 2560}}
			}
			checks = append(checks, embedding, boundary{"transformer/weights/layers.0.feed_forward.w2.weight", "i8", []uint64{3840, 10240}})
		}
		for _, check := range checks {
			fact, ok := inventory.TensorInventory.Tensor(check.name)
			if !ok || fact.Storage != check.storage || !slices.Equal(fact.Shape, check.shape) {
				return fmt.Errorf("image-gen: unexpected %s %s %v", check.name, fact.Storage, fact.Shape)
			}
		}
		return nil
	}
	policy := profile.Packed
	if policy == nil {
		return errors.New("image-gen: expected a packed image profile")
	}
	width, err := media.PatchVectorWidth(policy.Decoder.Latent, policy.Decoder.Patch[0])
	if err != nil {
		return err
	}
	// Check the input width and precision at each stage boundary. The
	// transformer GGUF has no architecture tag. Full graph checks belong
	// to the stage builders.
	for _, matrix := range []struct {
		name, storage string
		input         int
	}{
		{"text_encoder/weights/token_embd.weight", policy.TextStorage, policy.TextHidden},
		{"transformer/weights/double_blocks.0.img_attn.qkv.weight", policy.MatrixStorage, policy.Heads * policy.HeadWidth},
	} {
		fact, ok := inventory.TensorInventory.Tensor(matrix.name)
		if !ok || fact.Storage != matrix.storage || len(fact.Shape) != 2 || fact.Shape[0] != uint64(matrix.input) {
			return fmt.Errorf("image-gen: expected %s matrix %s with input width %d", matrix.storage, matrix.name, matrix.input)
		}
	}
	for _, name := range []string{"bn.running_mean", "bn.running_var"} {
		fact, ok := inventory.TensorInventory.Tensor("vae/weights/" + name)
		if !ok || fact.Storage != "f32" || !slices.Equal(fact.Shape, []uint64{uint64(width)}) {
			return fmt.Errorf("image-gen: expected %d F32 values for VAE %s", width, name)
		}
	}
	return nil
}

func imageSource(source modelrecipe.GenerationSourceProfile, inventory modelartifact.Inventory, profileID artifact.ID, contents []artifact.Content) (Source, error) {
	bindings, manifests, err := latentImageComponentBindings(source, inventory)
	if err != nil {
		return Source{}, err
	}
	return Source{Inventory: inventory, Manifests: manifests, Define: func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
		definition, err := modelrecipe.GenerationDefinitionWithComponents(source.Prepare, modelID, profileID, bindings)
		return definition, contents, err
	}}, nil
}

// raeImageSource is an RAE collection as the image-gen capability serves
// it: the DiT checkpoint, the decoder and the latent statistics its
// reviewed sampler reads, on the profile-free RAE topology. A collection
// carries no Hugging Face configuration, so it is recognized by the
// sampler's checkpoint rather than by a source profile's selector.
func raeImageSource(ctx context.Context, path string, collection rae.Collection, identify modelartifact.Identifier) (Source, error) {
	inventory, err := modelartifact.FromFiles(ctx, path, []modelartifact.FileSpec{
		{Path: collection.Checkpoint, Name: "dit", Role: artifact.ComponentWeights},
		{Path: collection.Decoder, Name: "decoder", Role: artifact.ComponentWeights},
		{Path: collection.Statistics, Name: "statistics", Role: artifact.ComponentWeights},
	}, identify)
	return definitionSource(inventory, err, func(modelID artifact.ID) (recipe.Definition, error) {
		return modelrecipe.GenerationDefinition(modelrecipe.ModuleRAEImagePrepare, modelID, artifact.ID{})
	})
}

// raeImage generates an RAE collection's image on the host, the same on
// every platform: the request's class and seed in, the decoded PNG out.
// The decoder normalizes by the image processor of the encoder beside the
// collection, which the inventory does not hold, so an answer is kept under
// that file too.
func raeImage() capabilityruntime.Executor {
	return capabilityruntime.Reading(capabilityruntime.JSONScalar[rae.Request, *rae.Generator, latentimage.EncodedImage](
		"image-gen", rae.ValidateRequest,
		capabilityruntime.IgnoreInput[rae.Request](rae.Load), rae.RegisterRuntime,
	), capabilityruntime.Contents(nil, func(_ context.Context, _ artifact.Repository, path string, _ modelrecipe.CapabilityEvidenceSelection, _ string) ([]string, error) {
		return rae.ProcessorFiles(path), nil
	}))
}

// latentImageComponentBindings slots the latent-image stages onto the
// named component groups: prepare on the text encoder,
// integrate on the transformer, decode on the VAE. Each group becomes
// its own content-identified model manifest, so a byte-identical
// component shared across models (a Flux-lineage VAE, for example)
// resolves to the same artifact everywhere. Sources with other
// inventory layouts stay on the composite slot.
func latentImageComponentBindings(
	source modelrecipe.GenerationSourceProfile,
	inventory modelartifact.Inventory,
) ([]modelrecipe.ComponentBinding, []artifact.Manifest, error) {
	if source.Prepare != modelrecipe.ModuleLatentImagePrepare {
		return nil, nil, nil
	}
	// Only the packed image and video layouts require single-file stages.
	// Other directories may mix safetensors and a PyTorch conditioning tensor.
	return stageBindings(inventory.Manifest, latentStages, inventory.TensorInventory.Format == modelartifact.TensorFormatMixed)
}

// The three stages shared by packed image and video recipes.
var latentStages = []stageGroup{
	{"prepare", "text_encoder"},
	{"integrate", "transformer"},
	{"decode", "vae"},
}

type stageGroup struct {
	node      recipe.NodeID
	directory string
}

func stageBindings(parent artifact.Manifest, groups []stageGroup, packed bool) ([]modelrecipe.ComponentBinding, []artifact.Manifest, error) {
	bindings := make([]modelrecipe.ComponentBinding, 0, len(groups))
	manifests := make([]artifact.Manifest, 0, len(groups))
	for _, group := range groups {
		manifest, err := componentManifest(parent, group.directory, artifact.KindModel, packed)
		if err != nil {
			return nil, nil, err
		}
		bindings = append(bindings, modelrecipe.ComponentBinding{Node: group.node, Model: manifest.ID})
		manifests = append(manifests, manifest)
	}
	return bindings, manifests, nil
}

func componentManifest(parent artifact.Manifest, directory string, kind artifact.Kind, packed bool) (artifact.Manifest, error) {
	var members []artifact.Component
	for _, component := range parent.Components {
		if strings.HasPrefix(component.Name, directory+"/") {
			members = append(members, component)
		}
	}
	if len(members) == 0 {
		return artifact.Manifest{}, fmt.Errorf("media: component group %q is empty", directory)
	}
	if packed && (len(members) != 1 || members[0].Role != artifact.ComponentWeights) {
		return artifact.Manifest{}, fmt.Errorf("media: expected one weights file for %s", directory)
	}
	slices.SortFunc(members, func(a, b artifact.Component) int { return strings.Compare(a.Name, b.Name) })
	ordinals := map[artifact.ComponentRole]uint32{}
	for i := range members {
		members[i].Ordinal = ordinals[members[i].Role]
		ordinals[members[i].Role]++
	}
	return artifact.NewManifest(kind, members)
}
