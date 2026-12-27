package mediacapability

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/comfyquant"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/hfrepo"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/pathidentity"
	"overgo/internal/rae"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/workflowruntime"
)

func resolveDeclaredVideoSource(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
	if latentvideo.IsRef2VA(path) {
		return ref2vaSource(ctx, path, identify)
	}
	packed, loraPath := latentvideo.FL2VAFiles(path)
	if _, held, err := pathidentity.Present(readnotes.Path(packed.Transformer)); err != nil {
		return Source{}, err
	} else if held {
		return fl2vaSource(ctx, path, packed, loraPath, identify)
	}
	identity, err := hfrepo.InspectIdentity(path)
	if err != nil {
		return Source{}, err
	}
	source, err := modelrecipe.ResolveGenerationSource(recipe.TaskVideoGen, identity)
	if err != nil {
		return Source{}, err
	}
	inventory, err := modelartifact.FromSafetensorsDirectory(ctx, "image-gen", path, "config.json", identify)
	if err != nil {
		return Source{}, err
	}
	return Source{Inventory: inventory, Define: func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
		definition, err := modelrecipe.GenerationDefinition(source.Prepare, modelID, artifact.ID{})
		return definition, nil, err
	}}, nil
}

// ref2vaSource reads the MiniMax H3 Ref2VA fileset a two-pass shot draws from: the 32B encoder, the PRISM
// transformer, the two decoders and the latent upscaler. The tokenizer is a link out of the root, read where it lies
// and held by no inventory. The transformer's card ships no licence text, so a file of other bytes is refused and the
// recipe is defined by the shot's profile alone, with no component of its own bound to a stage.
func ref2vaSource(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
	files, upscaler := latentvideo.Ref2VAFiles(path)
	inventory, err := modelartifact.FromFiles(ctx, path, []modelartifact.FileSpec{
		{Path: files.TextEncoder, Name: "text_encoder/weights", Role: artifact.ComponentWeights},
		{Path: files.Transformer, Name: "transformer/weights", Role: artifact.ComponentWeights},
		{Path: files.VAE, Name: "vae/weights", Role: artifact.ComponentWeights},
		{Path: latentvideo.FL2VAAudioPath(path), Name: "audio_vae/weights", Role: artifact.ComponentWeights},
		{Path: upscaler, Name: "latent_upscaler/weights", Role: artifact.ComponentWeights},
	}, identify)
	if err != nil {
		return Source{}, err
	}
	p := latentvideo.Ref2VA()
	if !slices.ContainsFunc(inventory.Manifest.Components, func(c artifact.Component) bool {
		return c.Name == "transformer/weights" && c.Artifact.DigestHex() == p.Transformer
	}) {
		return Source{}, errors.New("video-gen: Ref2VA expects the PRISM DMAD/PDMD int8 transformer")
	}
	profile, err := p.Content()
	if err != nil {
		return Source{}, err
	}
	return Source{Inventory: inventory, Define: func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
		definition, err := modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, modelID, profile.Descriptor.ID)
		return definition, []artifact.Content{profile}, err
	}}, nil
}

// fl2vaSource reads the standalone MiniMax H3 FL2VA fileset. Both decoders
// live under vae and declare latents_mean, but have distinct precisions and widths.
func fl2vaSource(ctx context.Context, path string, packed latentimage.PackedFiles, loraPath string, identify modelartifact.Identifier) (Source, error) {
	encoder := packed.TextEncoder
	files := []modelartifact.FileSpec{
		{Path: encoder, Name: "text_encoder/weights", Role: artifact.ComponentWeights},
		{Path: packed.Transformer, Name: "transformer/weights", Role: artifact.ComponentWeights},
		{Path: packed.VAE, Name: "vae/weights", Role: artifact.ComponentWeights},
	}
	audioPath := latentvideo.FL2VAAudioPath(path)
	_, hasAudio, err := pathidentity.Present(readnotes.Path(audioPath))
	if err != nil {
		return Source{}, err
	}
	if hasAudio {
		files = append(files, modelartifact.FileSpec{Path: audioPath, Name: "audio_vae/weights", Role: artifact.ComponentWeights})
	}
	files = append(files, modelartifact.FileSpec{Path: loraPath, Name: "lora/weights", Role: artifact.ComponentWeights})
	inventory, err := modelartifact.FromFiles(ctx, path, files, identify)
	if err != nil {
		return Source{}, err
	}
	if err := checkFL2VABoundaries(inventory.TensorInventory, encoder, hasAudio); err != nil {
		return Source{}, err
	}
	bindings, manifests, err := stageBindings(inventory.Manifest, latentStages, true)
	if err != nil {
		return Source{}, err
	}
	var audio artifact.Manifest
	if hasAudio {
		audio, err = componentManifest(inventory.Manifest, "audio_vae", artifact.KindModel, true)
		if err != nil {
			return Source{}, err
		}
		manifests = append(manifests, audio)
	}
	lora, err := componentManifest(inventory.Manifest, "lora", artifact.KindAdapter, true)
	if err != nil {
		return Source{}, err
	}
	vision, v := inventory.TensorInventory.Tensor("text_encoder/weights/model.visual.patch_embed.proj.weight")
	connector, c := inventory.TensorInventory.Tensor("text_encoder/weights/text_connector.proj.weight")
	if v && (vision.Storage != "bf16" || !slices.Equal(vision.Shape, []uint64{1024, 3, 2, 16, 16})) || c && (connector.Storage != "f32" || !slices.Equal(connector.Shape, []uint64{5120, 12800})) {
		return Source{}, errors.New("video-gen: unexpected P-H3 vision or text connector geometry")
	}
	profile, err := latentvideo.FL2VA(hasAudio, v, c).Content()
	if err != nil {
		return Source{}, err
	}
	return Source{Inventory: inventory, Manifests: append(manifests, lora), Define: func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
		definition, err := modelrecipe.PackedVideoDefinition(modelID, bindings, profile.Descriptor.ID, audio.ID, lora.ID)
		return definition, []artifact.Content{profile}, err
	}}, nil
}

func checkFL2VABoundaries(facts modelartifact.TensorInventoryDocument, encoder string, hasAudio bool) error {
	video, _ := facts.Tensor("vae/weights/latents_mean")
	audio, found := facts.Tensor("audio_vae/weights/latents_mean")
	if video.Storage != "f16" || !slices.Equal(video.Shape, []uint64{24}) || hasAudio != found || found && (audio.Storage != "f32" || !slices.Equal(audio.Shape, []uint64{32})) {
		return errors.New("video-gen: FL2VA requires a 24-channel FP16 video VAE and a 32-channel FP32 audio VAE")
	}
	// The Q4_K_M GGUF has no architecture tag. Match the first adapter
	// pair against its target in GGUF's input-first dimension order.
	const projection = "blocks.0.attn.out_proj"
	const adapter = "lora/weights/diffusion_model." + projection
	base, _ := facts.Tensor("transformer/weights/" + projection + ".weight")
	down, _ := facts.Tensor(adapter + ".lora_A.weight")
	up, _ := facts.Tensor(adapter + ".lora_B.weight")
	if base.Storage != "q4_k" || down.Storage != "bf16" || up.Storage != "bf16" ||
		len(base.Shape) != 2 || len(down.Shape) != 2 || len(up.Shape) != 2 ||
		down.Shape[1] != base.Shape[0] || up.Shape[0] != base.Shape[1] || down.Shape[0] != up.Shape[1] {
		return errors.New("video-gen: FL2VA expects a BF16 turbo LoRA matching the Q4_K attention projection")
	}
	source, err := safetensors.OpenFile(encoder)
	if err != nil {
		return err
	}
	weight, quantized, err := comfyquant.Find(source, "model.language_model.embed_tokens.weight")
	if err := errors.Join(err, source.Close()); err != nil {
		return err
	}
	if !quantized || weight.Group() != comfyquant.Group || weight.Shape()[1] != 2560 {
		return errors.New("video-gen: FL2VA expects 2560-wide ConvRot text embeddings")
	}
	return nil
}

// Autoencoder is an installed autoencoder held open for many round trips,
// which is what an evaluation asks of one: a clip in, the clip that comes
// back, and the extent of the latent between them.
type Autoencoder interface {
	RoundTrip(ctx context.Context, source latentvideo.SourceVideo) (latentvideo.SourceVideo, latentvideo.SourceVideoShape, error)
	Close() error
}

// autoencoderInventory reads the one file an autoencoder is, whichever
// generator's directory it sits in: the round trip loads nothing else.
func autoencoderInventory(ctx context.Context, path string, identify modelartifact.Identifier) (modelartifact.Inventory, error) {
	return modelartifact.FromFiles(ctx, path, []modelartifact.FileSpec{
		{Path: latentvideo.AutoencoderWeights(path), Name: "vae/weights", Role: artifact.ComponentWeights},
	}, identify)
}

// resolveAutoencoder reads a directory as the autoencoder it holds, on the
// host topology: a bridged pair or a representation autoencoder's collection,
// by the files rae names it by. Any other directory is read as a Wan
// release's one autoencoder file, on the device topology.
func resolveAutoencoder(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
	inventory, held, err := rae.PairInventory(ctx, path, identify)
	if err != nil {
		return Source{}, err
	}
	if !held {
		inventory, err := autoencoderInventory(ctx, path, identify)
		return Source{Inventory: inventory}, err
	}
	return definitionSource(inventory, nil, modelrecipe.RepresentationReconstructionDefinition)
}

// hostPair is a representation autoencoder as the host runs one, the
// collection's own pair or a bridged one: a square picture of its side in and
// out, through a latent of its channels over its grid.
type hostPair interface {
	Side() int
	Latent() (channels, grid int)
	RoundTrip(ctx context.Context, picture []float32) ([]float32, error)
	Reconstruct(ctx context.Context, encoded []byte) (latentimage.EncodedImage, error)
}

// loadHostPair loads the pair a directory holds: a bridged pair where the
// directory holds a bridge, else the collection's own.
func loadHostPair(path string) (hostPair, error) {
	if _, bridged, err := rae.ResolveBridgedPair(path); err != nil {
		return nil, err
	} else if bridged {
		return rae.LoadBridgedAutoencoder(path)
	}
	return rae.LoadAutoencoder(path)
}

// representationReconstruction passes a picture through a representation
// autoencoder on the host, the same on every platform.
func representationReconstruction() capabilityruntime.Executor {
	return capabilityruntime.JSONScalar[latentvideo.ReconstructionRequest, hostPair, latentimage.EncodedImage](
		"reconstruction", latentvideo.ValidateReconstructionRequest,
		capabilityruntime.IgnoreInput[latentvideo.ReconstructionRequest](loadHostPair),
		func(runtime *workflowruntime.Runtime, modelID artifact.ID, pair hostPair) error {
			return workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleReconstructRepresentation, modelID,
				func(ctx context.Context, request latentvideo.ReconstructionRequest) (latentimage.EncodedImage, error) {
					return pair.Reconstruct(ctx, request.Image)
				}, latentimage.PNGContent)
		},
	)
}

// reconstructionCapability runs each autoencoder where it runs: a
// representation autoencoder on the host, a Wan release's on the device.
func reconstructionCapability() Capability {
	return Capability{
		Resolve: resolveAutoencoder,
		Execute: capabilityruntime.ExecutorCatalog{
			modelrecipe.ModuleReconstructImage:          lazyExecutor(deviceReconstruction),
			modelrecipe.ModuleReconstructRepresentation: lazyExecutor(representationReconstruction),
		}.Execute,
	}
}

// OpenAutoencoder loads the autoencoder a directory holds and keeps it until
// the caller closes it. An autoencoder on the card loads, as it opens, the
// library the clips it round-trips convolve through
// (latentvideo.AutoencoderRuntime.UseLibrary), so an evaluation named once it
// opens names the cuDNN and cuBLAS its clips run on, where it had named the
// card with neither, and its answers outlived a cuDNN or cuBLAS upgrade
// (evaluators-name-libraries).
func OpenAutoencoder(ctx context.Context, path string) (Autoencoder, error) {
	_, bridged, err := rae.ResolveBridgedPair(path)
	if err != nil {
		return nil, err
	}
	if _, held, err := rae.ResolveCollection(path); err != nil {
		return nil, err
	} else if !held && !bridged {
		runtime, err := latentvideo.LoadAutoencoderRuntime(path)
		if err != nil {
			return nil, err
		}
		if err := runtime.UseLibrary(ctx); err != nil {
			return nil, errors.Join(err, runtime.Close())
		}
		return runtime, nil
	}
	pair, err := loadHostPair(path)
	if err != nil {
		return nil, err
	}
	return representationAutoencoder{pair: pair}, nil
}

// representationAutoencoder is a representation autoencoder as an
// evaluation holds one: it takes a single picture of the pair's own size, in
// the signed unit range clips are held in.
type representationAutoencoder struct{ pair hostPair }

// RoundTrip passes the one picture through the pair.
func (a representationAutoencoder) RoundTrip(ctx context.Context, source latentvideo.SourceVideo) (latentvideo.SourceVideo, latentvideo.SourceVideoShape, error) {
	side := a.pair.Side()
	if source.Channels != media.RGBChannels || source.Frames != tensor.SingletonExtent || source.Height != side || source.Width != side {
		return latentvideo.SourceVideo{}, latentvideo.SourceVideoShape{}, fmt.Errorf(
			"media capability: this autoencoder takes one picture of %d by %d, and was given %d frames of %d by %d", side, side, source.Frames, source.Height, source.Width)
	}
	// The pair works in [0, 1]; a clip is held in [-1, 1].
	picture := make([]float32, len(source.Pixels))
	for index, value := range source.Pixels {
		picture[index] = (value + tensor.SingletonExtent) / tensor.PairedExtent
	}
	back, err := a.pair.RoundTrip(ctx, picture)
	if err != nil {
		return latentvideo.SourceVideo{}, latentvideo.SourceVideoShape{}, err
	}
	for index, value := range back {
		back[index] = tensor.PairedExtent*value - tensor.SingletonExtent
	}
	channels, grid := a.pair.Latent()
	output := source
	output.Pixels = back
	return output, latentvideo.SourceVideoShape{Channels: channels, Frames: tensor.SingletonExtent, Height: grid, Width: grid}, nil
}

// Close releases nothing: the pair holds no device.
func (representationAutoencoder) Close() error { return nil }
