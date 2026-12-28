package mediacapability

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/oscillatorimage"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
	"overgo/internal/vitencoder"
	"overgo/internal/workflowruntime"
)

// StillDepth reads the full picture on the host. The MOSS preview crops it to the generator canvas.
func StillDepth(pic image.Image) ([]float32, error) {
	size := pic.Bounds().Size()
	// The encoder scales the short side up to its training size. Bound
	// the token grid to four training squares even for a one-row input.
	if max(size.X, size.Y) > 4*min(size.X, size.Y) {
		return nil, errors.New("crop the picture to at most 4:1 before selecting by depth")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return nil, err
	}
	const name = "depth_anything_v2_vits.pth"
	path := roots.ResolveModelPath(filepath.Join("moss-ultra", "depth", name))
	if !filepath.IsAbs(path) {
		path = roots.ResolveModelPath(filepath.Join("depth-anything-v2-small", name))
	}
	if !filepath.IsAbs(path) {
		return nil, errors.New("install Depth Anything V2 Small to select by depth")
	}
	m, err := vitencoder.LoadDepthAnything(path)
	if err != nil {
		return nil, err
	}
	unit, err := media.ScaleBilinearLikeComfyUI(pic, size.X, size.Y)
	if err != nil {
		return nil, err
	}
	return m.RawDepth(unit, size.Y, size.X)
}

// FinishClip prepares the same finish used by generated clips.
func FinishClip(ctx context.Context, e media.ClipEnhancement, fps int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
	finish := latentvideo.ClipFinish{Upscale: e.Upscale, UpscaleLevel: latentvideo.UpscaleLevel(e.UpscaleLevel), Denoise: e.Denoise, Deblur: e.Deblur}
	return finish.PrepareStoredClip(ctx, e, fps)
}

// FinishStill dispatches a project image to the selected device effect.
func FinishStill(ctx context.Context, source image.Image, e media.StillEnhancement) ([]byte, error) {
	if e.Method == "imagesr" {
		level, err := e.ImageSRLevel()
		if err != nil {
			return nil, err
		}
		roots, err := dataroot.Resolve()
		if err != nil {
			return nil, err
		}
		return latentimage.KandinskyImageSR(ctx, filepath.Join(roots.Models, "Kandinsky-ImageSR-2.0-GGUF"), source, e.Scale, level)
	}
	if e.Method != "rtx" || e.Creativity != nil {
		return nil, errors.New("choose NVIDIA RTX or Kandinsky ImageSR and matching settings")
	}
	finish := latentvideo.ClipFinish{UpscaleLevel: latentvideo.UpscaleLevel(e.UpscaleLevel), Denoise: e.Denoise, Deblur: e.Deblur}
	if e.Scale != 1 {
		finish.Upscale = e.Scale
	}
	return finish.FinishStill(ctx, source, e.Sharpen)
}

// latentVideoGeneration selects a reference shot's fileset or packed output before opening a Wan text pipeline. A
// shot's recipe binds no component, as a Wan recipe binds none, so its fileset tells it apart.
func latentVideoGeneration() capabilityruntime.Executor {
	wanSessions := wanFactory(latentvideo.LoadWanRuntime, latentvideo.RegisterWanRuntime)
	studentSessions := wanFactory(latentvideo.LoadWanStudentRuntime, latentvideo.RegisterWanStudentRuntime)

	wan := wanVideoExecutor(generationExecutor(lazyWan(wanSessions), lazyWan(studentSessions)), heldfile.Session)
	packed := lazyExecutor(packedVideoExecutor)
	shot := lazyExecutor(ref2vaShotExecutor)
	return func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		if latentvideo.IsRef2VA(path) {
			return shot(ctx, store, path, selection, raw)
		}
		if _, bound := selection.Program.Definition().Dependency(recipe.DependencyModel, 3); bound {
			raw, err := packedVideoInput(raw)
			if err != nil {
				return nil, err
			}
			return packed(ctx, store, path, selection, raw)
		}
		return wan(ctx, store, path, selection, raw)
	}
}

// Keep the component leased through sampling. JSONScalar still checks
// for a stored answer before leasing and binds each request to its own store.
func packedVideoExecutor() capabilityruntime.Executor {
	files, initErr := capabilityruntime.NewComponentSessionDirector[*latentvideo.FL2VAWeights]("video-gen", imageDevice, imageSessionCapacity)
	return func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		if initErr != nil {
			return nil, initErr
		}
		var active *capabilityruntime.SessionLease[*latentvideo.FL2VAWeights]
		load := func(ctx context.Context, store artifact.Repository, path string, program recipe.Program, clip latentvideo.FL2VAClip) (latentvideo.FL2VAOutput, error) {
			components := selection.Resources.Components
			if len(components) == 0 {
				return latentvideo.LoadFL2VAOutput(ctx, store, path, program, clip)
			}
			lease, err := files.LeaseComponent(ctx, components[0], func(context.Context) (*latentvideo.FL2VAWeights, error) {
				return new(latentvideo.FL2VAWeights), nil
			})
			if err != nil {
				return latentvideo.FL2VAOutput{}, err
			}
			active = lease
			return lease.Model().Load(ctx, store, path, program, clip)
		}
		execute := capabilityruntime.JSONScalar[latentvideo.FL2VAClip, latentvideo.FL2VAOutput, latentvideo.EncodedVideo](
			"video-gen", latentvideo.FL2VAClip.Validate, load, latentvideo.RegisterFL2VAOutput)
		output, err := execute(ctx, store, path, selection, raw)
		if active != nil {
			if err != nil {
				err = errors.Join(err, active.Model().DropTransformer())
			}
			err = errors.Join(err, active.Release())
		}
		return output, err
	}
}

// ref2vaShotExecutor serves two-pass reference shots. A shot opens each model it reads on the card in turn and keeps
// none there, and its refinement fills the card, so shots take turns and each first has every other model's idle
// sessions give the card back. The turn is taken where a shot loads: a request that is refused, or that the store
// already answers, waits on no shot being drawn, and a queued shot's load time counts its wait.
func ref2vaShotExecutor() capabilityruntime.Executor {
	sessions, initErr := capabilityruntime.NewComponentSessionDirector[*latentvideo.Ref2VASession]("video-gen", imageDevice, imageSessionCapacity)
	return func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, raw string) (output any, err error) {
		if initErr != nil {
			return nil, initErr
		}
		var active *capabilityruntime.SessionLease[*latentvideo.Ref2VASession]
		execute := capabilityruntime.JSONScalar[latentvideo.Ref2VAShot, *latentvideo.Ref2VARuntime, latentvideo.EncodedVideo](
			"video-gen", latentvideo.Ref2VAShot.Validate,
			func(ctx context.Context, store artifact.Repository, path string, program recipe.Program, _ latentvideo.Ref2VAShot) (*latentvideo.Ref2VARuntime, error) {
				// Lease before giving back idle sessions, so this shot keeps its predecessor's host tensors.
				if len(selection.Resources.Components) == 0 {
					return nil, errors.New("Ref2VA: missing prepare component")
				}
				lease, err := sessions.LeaseComponent(ctx, selection.Resources.Components[0], func(context.Context) (*latentvideo.Ref2VASession, error) {
					return new(latentvideo.Ref2VASession), nil
				})
				if err != nil {
					return nil, err
				}
				active = lease
				// A request given up while it waited takes nothing from the models that are idle.
				if err := context.Cause(ctx); err != nil {
					return nil, err
				}
				if _, err := capabilityruntime.ReleaseIdleSessions(ctx); err != nil {
					return nil, err
				}
				return lease.Model().Load(store, path, program, selection.Identity)
			}, latentvideo.RegisterRef2VAShot)
		defer func() {
			if active != nil {
				err = errors.Join(err, active.Release())
			}
		}()
		return execute(ctx, store, path, selection, raw)
	}
}

// Construct only the director chosen for this request, once per model family.
func lazyWan[M any](sessions func() (*capabilityruntime.ModelSessionDirector[latentvideo.WanRequest, M, latentvideo.EncodedVideo], error)) capabilityruntime.Executor {
	return lazyExecutor(func() capabilityruntime.Executor { return sessionExecutor(sessions()) })
}

func videoEdit() capabilityruntime.Executor {
	return editVideoExecutor(editExecutor(editSessions()), heldfile.Session)
}

func oscillatorVideoExecutor() capabilityruntime.Executor {
	return capabilityruntime.JSONScalar[oscillatorimage.VideoRequest, *oscillatorimage.Model, oscillatorimage.EncodedVideo](
		"video-gen", oscillatorimage.ValidateVideoRequest,
		func(_ context.Context, _ artifact.Repository, path string, _ recipe.Program, _ oscillatorimage.VideoRequest) (*oscillatorimage.Model, error) {
			return oscillatorimage.Load(path)
		}, oscillatorimage.RegisterRuntime,
	)
}

func videoCapability() Capability {
	return Capability{
		Resolve: resolveVideoSource,
		Avatar:  latentvideo.RealitaRenderer(),
		Execute: capabilityruntime.ExecutorCatalog{
			modelrecipe.ModuleLatentVideoPrepare:     lazyExecutor(latentVideoGeneration),
			modelrecipe.ModuleReferenceVideoPrepare:  lazyExecutor(videoEdit),
			modelrecipe.ModuleOscillatorVideoPrepare: lazyExecutor(oscillatorVideoExecutor),
		}.Execute,
	}
}

// wanVideoExecutor wraps a Wan or Wan-student executor so prompt-form requests
// name and hold their text pipeline files through held (heldfile.Session).
func wanVideoExecutor(execute capabilityruntime.Executor, held *heldfile.Set) capabilityruntime.Executor {
	return capabilityruntime.Reading(execute, capabilityruntime.Contents(held, wanVideoFiles))
}

// editVideoExecutor wraps a LiveEdit executor so clip-form requests name and
// hold their base model's text pipeline files through held (heldfile.Session).
func editVideoExecutor(execute capabilityruntime.Executor, held *heldfile.Set) capabilityruntime.Executor {
	return capabilityruntime.Reading(execute, capabilityruntime.Contents(held, editVideoFiles))
}

// wanVideoFiles lists the files a Wan or Wan-student request reads beside its
// model's inventory; an invalid or tensor-form request names none and says why,
// and is answered afresh, where the session refuses it (capabilityruntime.Reading).
func wanVideoFiles(_ context.Context, _ artifact.Repository, path string, _ modelrecipe.CapabilityEvidenceSelection, raw string) ([]string, error) {
	var request latentvideo.WanRequest
	if err := strictjson.DecodeBytes([]byte(raw), &request); err != nil {
		return nil, fmt.Errorf("media capability: the Wan request: %w", err)
	}
	if err := latentvideo.ValidateWanRequestForm(request); err != nil {
		return nil, err
	}
	return request.Beside(path)
}

// editVideoFiles lists the files a LiveEdit request reads beside its model's
// inventory; an invalid or resolved tensor-form request names none and says
// why, and is answered afresh, where the session refuses it
// (capabilityruntime.Reading).
func editVideoFiles(_ context.Context, _ artifact.Repository, path string, _ modelrecipe.CapabilityEvidenceSelection, raw string) ([]string, error) {
	var request latentvideo.ReferenceEditRequest
	if err := strictjson.DecodeBytes([]byte(raw), &request); err != nil {
		return nil, fmt.Errorf("media capability: the edit request: %w", err)
	}
	if request.ClipForm() {
		if request.Seed < 0 {
			return nil, fmt.Errorf("media capability: the edit request's seed %d is negative", request.Seed)
		}
		if err := request.Format.Validate(); err != nil {
			return nil, err
		}
	}
	return request.Beside(path)
}

// resetVideo checks cancellation before asking a resident model to admit
// another request. Each model decides which changes require a reload.
func resetVideo[Input any, Model interface{ Reset(Input) error }](ctx context.Context, model Model, input Input) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return model.Reset(input)
}

// wanDirector directs sessions of a Wan model.
type wanDirector = capabilityruntime.ModelSessionDirector[latentvideo.WanRequest, *latentvideo.WanRuntime, latentvideo.EncodedVideo]

// Both Wan families use the same request contract and reset policy.
func wanFactory[M interface {
	Reset(latentvideo.WanRequest) error
}](
	load func(context.Context, artifact.Repository, string, recipe.Program, latentvideo.WanRequest) (M, error),
	bind func(*workflowruntime.Runtime, artifact.ID, M) error,
) func() (*capabilityruntime.ModelSessionDirector[latentvideo.WanRequest, M, latentvideo.EncodedVideo], error) {
	return func() (*capabilityruntime.ModelSessionDirector[latentvideo.WanRequest, M, latentvideo.EncodedVideo], error) {
		return capabilityruntime.NewModelSessionDirector[latentvideo.WanRequest, M, latentvideo.EncodedVideo](
			"video-gen", imageDevice, imageSessionCapacity, latentvideo.ValidateWanRequestForm, load, resetVideo, bind)
	}
}

// generationExecutor serves a text-to-video request by the model it names: a few-step student of Wan through its own
// sessions, any other Wan model through the base's.
func generationExecutor(wan, student capabilityruntime.Executor) capabilityruntime.Executor {
	return func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, input string) (any, error) {
		if latentvideo.IsWanStudent(path) {
			return student(ctx, store, path, selection, input)
		}
		return wan(ctx, store, path, selection, input)
	}
}

// editDirector directs sessions of a LiveEdit model.
type editDirector = capabilityruntime.ModelSessionDirector[latentvideo.ReferenceEditRequest, *latentvideo.LiveEditRuntime, latentvideo.EncodedVideo]

// editSessions makes a director of LiveEdit sessions. A session is compiled
// for a clip's shape and an edit's schedule, and serves any instruction and
// seed (latentvideo ReferenceEditRequest.SessionKey).
func editSessions() (*editDirector, error) {
	return capabilityruntime.NewMappedModelSessionDirector[latentvideo.ReferenceEditRequest, *latentvideo.LiveEditRuntime, latentvideo.EncodedVideo](
		"video-gen", imageDevice, imageSessionCapacity,
		latentvideo.ValidateReferenceEditRequest,
		func(ctx context.Context, store artifact.Repository, path string, program recipe.Program, request latentvideo.ReferenceEditRequest) (*latentvideo.LiveEditRuntime, error) {
			return latentvideo.LoadLiveEditRuntime(ctx, store, path, program, request)
		},
		resetVideo,
		latentvideo.RegisterLiveEditRuntime,
		latentvideo.ReferenceEditRequest.Inputs,
	)
}

// editExecutor serves LiveEdit requests through a director: a clip-form
// request resolved and handed over as the value it is, a resolved one as the
// text it arrived as.
func editExecutor(director *editDirector, err error) capabilityruntime.Executor {
	return resolveEditForm(latentvideo.ResolveClipRequest, sessionExecutor(director, err),
		func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, request latentvideo.ReferenceEditRequest, kept artifact.Content) (any, error) {
			if err != nil {
				return nil, err
			}
			return director.ExecuteInput(ctx, store, path, selection, request, kept)
		})
}

func resolveVideoSource(ctx context.Context, path string, identify modelartifact.Identifier) (Source, error) {
	generation := func(modelID, profileID artifact.ID) (recipe.Definition, error) {
		return modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, modelID, profileID)
	}
	if latentvideo.IsWanStudent(path) {
		// A student is the base's DiT distilled: it reads its own weights and the base's configuration and
		// autoencoder, and generates from words alone, as the base does.
		wan, checkpoint, err := latentvideo.WanStudentArtifacts(path)
		if err != nil {
			return Source{}, err
		}
		return compositeSource(ctx, path, sharedDirectory(path, wan), identify, []modelartifact.FileSpec{
			{Path: checkpoint, Name: "student/weights", Role: artifact.ComponentWeights},
			{Path: filepath.Join(wan, "config.json"), Name: "wan/config", Role: artifact.ComponentConfig},
			{Path: latentvideo.AutoencoderWeights(wan), Name: "wan/vae", Role: artifact.ComponentWeights},
		}, profiledDefinition(path, generation))
	}
	if latentvideo.IsLiveEdit(path) {
		wan, checkpoint := latentvideo.LiveEditArtifacts(path)
		// The edit composite genuinely spans two sibling repositories --
		// the LiveEdit weights and the Wan denoiser they condition on --
		// so the inventory roots at their common parent.
		return compositeSource(ctx, path, filepath.Dir(path), identify, []modelartifact.FileSpec{
			{Path: checkpoint, Name: "liveedit/weights", Role: artifact.ComponentWeights},
			{Path: filepath.Join(wan, "config.json"), Name: "wan/config", Role: artifact.ComponentConfig},
			{Path: filepath.Join(wan, "diffusion_pytorch_model.safetensors"), Name: "wan/weights", Role: artifact.ComponentWeights},
			{Path: latentvideo.AutoencoderWeights(wan), Name: "wan/vae", Role: artifact.ComponentWeights},
		}, profiledDefinition(wan, modelrecipe.ReferenceVideoEditDefinition))
	}
	if latentvideo.IsWanOfficial(path) {
		specs := []modelartifact.FileSpec{
			{Path: latentvideo.AutoencoderWeights(path), Name: "vae/weights", Role: artifact.ComponentWeights},
		}
		var related []modelartifact.Inventory
		for _, file := range latentvideo.OfficialModelFiles(path) {
			spec := modelartifact.FileSpec{Path: file.Path, Name: file.Name, Role: artifact.ComponentWeights}
			if !file.Related {
				specs = append(specs, spec)
				continue
			}
			inventory, err := modelartifact.FromFiles(ctx, filepath.Dir(file.Path), []modelartifact.FileSpec{spec}, identify)
			if err != nil {
				return Source{}, err
			}
			related = append(related, inventory)
		}
		inventory, err := modelartifact.FromFiles(ctx, path, specs, identify)
		return Source{Inventory: inventory, Related: related, Define: profiledDefinition(path, generation)}, err
	}
	if latentvideo.IsWan(path) {
		inventory, err := modelartifact.FromFiles(ctx, path, []modelartifact.FileSpec{
			{Path: filepath.Join(path, "config.json"), Name: "config", Role: artifact.ComponentConfig},
			{Path: filepath.Join(path, "diffusion_pytorch_model.safetensors"), Name: "denoiser/weights", Role: artifact.ComponentWeights},
			{Path: latentvideo.AutoencoderWeights(path), Name: "vae/weights", Role: artifact.ComponentWeights},
		}, identify)
		return Source{Inventory: inventory, Define: profiledDefinition(path, generation)}, err
	}
	return resolveDeclaredVideoSource(ctx, path, identify)
}

// compositeSource inventories a model whose files span its own directory and its base's, rooted at root, which holds
// both. The capability resolves only from the model's own directory, so that is recorded beside the root; the
// identity is the components' alone.
func compositeSource(ctx context.Context, path, root string, identify modelartifact.Identifier, specs []modelartifact.FileSpec, define func(artifact.ID) (recipe.Definition, []artifact.Content, error)) (Source, error) {
	inventory, err := modelartifact.FromFiles(ctx, root, specs, identify)
	if err == nil {
		var own artifact.Location
		own, err = artifact.CanonicalLocalLocation(inventory.Manifest.ID, artifact.LocationDirectory, path)
		inventory.Locations = append(inventory.Locations, own)
	}
	return Source{Inventory: inventory, Define: define}, err
}

// sharedDirectory is the deepest directory holding both paths: a student and its base may sit in different models
// directories.
func sharedDirectory(left, right string) string {
	directory := filepath.Dir(left)
	for directory != filepath.Dir(directory) && !pathidentity.Within(directory, right) {
		directory = filepath.Dir(directory)
	}
	return directory
}

// profiledDefinition defines a model by the video profile the directory resolves to, published beside it.
func profiledDefinition(directory string, define func(modelID, profileID artifact.ID) (recipe.Definition, error)) func(artifact.ID) (recipe.Definition, []artifact.Content, error) {
	return func(modelID artifact.ID) (recipe.Definition, []artifact.Content, error) {
		profile, err := latentvideo.ResolveProfile(directory)
		if err != nil {
			return recipe.Definition{}, nil, err
		}
		content, err := profile.Content()
		if err != nil {
			return recipe.Definition{}, nil, err
		}
		definition, err := define(modelID, profile.ID)
		return definition, []artifact.Content{content}, err
	}
}

// deviceReconstruction keeps a Wan autoencoder resident on the device and
// passes each request's picture through it.
func deviceReconstruction() capabilityruntime.Executor {
	director, err := capabilityruntime.NewModelSessionDirector[latentvideo.ReconstructionRequest, *latentvideo.AutoencoderRuntime, latentimage.EncodedImage](
		"reconstruction", imageDevice, imageSessionCapacity,
		latentvideo.ValidateReconstructionRequest,
		capabilityruntime.IgnoreInput[latentvideo.ReconstructionRequest](latentvideo.LoadAutoencoderRuntime),
		resetVideo,
		latentvideo.RegisterAutoencoderRuntime,
	)
	return sessionExecutor(director, err)
}

// EncodeAvatar writes the silent picture track while the live renderer
// still owns each frame. BookStudio keeps the original audio separately.
func (Capability) EncodeAvatar(ctx context.Context, fps, height, width int, stream func(func(media.AvatarFrame) error) error) ([]byte, error) {
	clip, err := latentvideo.WriteClip(ctx, "mp4", latentvideo.ClipFinish{}, fps, latentvideo.SignedUnitPixels, func(encode latentvideo.VideoFrameSink) error {
		return stream(func(frame media.AvatarFrame) error {
			return encode(frame.Index, frame.RGB, height, width)
		})
	})
	if err != nil {
		return nil, err
	}
	// A fragmented MP4 with an empty initial moov starts after the B-frame
	// reorder delay (two frames for x264). Write the edit list once the
	// timestamps are known, keeping the encoded pictures unchanged.
	ffmpeg, err := media.FFmpeg()
	if err != nil {
		return nil, err
	}
	return processcontrol.Output(ctx, processcontrol.Command{
		Path: ffmpeg, Stdin: bytes.NewReader(clip.Data),
		Args: []string{"-nostdin", "-loglevel", "error", "-i", "pipe:0", "-c", "copy", "-movflags", "+frag_keyframe+delay_moov", "-f", "mp4", "pipe:1"},
	})
}
