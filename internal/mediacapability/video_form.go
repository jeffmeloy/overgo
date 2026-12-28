package mediacapability

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"reflect"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/strictjson"
)

// editInput serves a LiveEdit request held as a value, recorded as the
// content given (capabilityruntime ModelSessionDirector.ExecuteInput).
type editInput func(
	context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection,
	latentvideo.ReferenceEditRequest, artifact.Content,
) (any, error)

// resolveEditForm completes a clip-form LiveEdit request before the session
// director sees it: the page names a prompt, a seed and a source clip
// artifact, and the runtime's request carries the compiled condition and
// the decoded pixels. A request already in that form passes through as the
// text it arrived as. The resolved request is handed to the director as the
// value it is, and the run keeps the clip form as its request: it names the
// edit exactly, resolves again to the same one, and is small, where the
// resolved request is hundreds of megabytes as text and over the bound a run
// retains whole.
func resolveEditForm(
	resolve func(context.Context, artifact.Reader, string, latentvideo.ReferenceEditRequest) (latentvideo.ReferenceEditRequest, error),
	next capabilityruntime.Executor,
	serve editInput,
) capabilityruntime.Executor {
	return func(ctx context.Context, store artifact.Repository, path string, selection modelrecipe.CapabilityEvidenceSelection, input string) (any, error) {
		var request latentvideo.ReferenceEditRequest
		if err := json.Unmarshal([]byte(input), &request); err != nil {
			return nil, err
		}
		if !request.ClipForm() {
			return next(ctx, store, path, selection, input)
		}
		resolved, err := resolve(ctx, store, path, request)
		if err != nil {
			return nil, err
		}
		kept, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.video-gen-input.v1"}, request)
		if err != nil {
			return nil, err
		}
		return serve(ctx, store, path, selection, resolved, kept)
	}
}

// fl2vaForm is the native video page request. The other wire form holds
// the explicit video geometry and optional replay tensors.
type fl2vaForm struct {
	Prompt  string                 `json:"prompt" role:"prompt"`
	Width   int                    `json:"width,omitempty" role:"width"`
	Height  int                    `json:"height,omitempty" role:"height"`
	Frames  int                    `json:"frames,omitempty" role:"frames"`
	Steps   int                    `json:"steps,omitempty" role:"steps"`
	Seed    int64                  `json:"seed,omitempty" role:"seed"`
	First   artifact.ID            `json:"start_image,omitzero" label:"start picture" media:"image"`
	Last    artifact.ID            `json:"end_image,omitzero" label:"end picture" media:"image"`
	Format  latentvideo.ClipFormat `json:"output_format,omitempty" role:"format"`
	Silent  bool                   `json:"silent_shot,omitempty"`
	Adapter string                 `json:"turbo_adapter,omitempty"`
}

func fl2vaControls(adapter string) ([]Control, error) {
	controls, reason := describe(reflect.TypeFor[fl2vaForm]())
	if reason != "" {
		return nil, errors.New(reason)
	}
	p := latentvideo.FL2VA(true, true, true)
	applyBounds(controls, map[string]Bounds{
		"width": {Default: p.Width, Step: p.SizeMultiple}, "height": {Default: p.Height, Step: p.SizeMultiple},
		"frames": {Default: p.Frames, Step: p.FrameStep, Rate: p.FPS}, "steps": {Default: p.Steps, Step: 1},
	})
	for i := range controls {
		switch c := &controls[i]; c.Name {
		case "frames":
			c.NativeModel = "minimax-h3-fl2va"
		case "steps":
			c.Fixed = float64(p.Steps)
		case "output_format":
			c.Choices = []string{"mp4", "webm"}
		case "turbo_adapter":
			c.Choices = []string{filepath.Base(adapter)}
			c.Default = c.Choices[0]
		}
	}
	return controls, nil
}

// ref2vaControls are the two-pass reference shot's page controls: the request's own fields on the profile's grid, its
// step counts and refinement strength shown and fixed at the recipe's, and an MP4 the one form its clip is written in.
func ref2vaControls() ([]Control, error) {
	controls, reason := describe(reflect.TypeFor[latentvideo.Ref2VAShot]())
	if reason != "" {
		return nil, errors.New(reason)
	}
	p := latentvideo.Ref2VA()
	steps := len(p.Sigmas) - 1
	applyBounds(controls, map[string]Bounds{
		"width": {Default: p.Width, Step: p.SizeMultiple}, "height": {Default: p.Height, Step: p.SizeMultiple},
		"refine_width": {Default: p.RefineWidth, Step: p.SizeMultiple}, "refine_height": {Default: p.RefineHeight, Step: p.SizeMultiple},
		"frames": {Default: p.Frames, Step: p.FrameStep, Rate: p.FPS},
		"steps":  {Default: steps, Step: 1}, "refine_steps": {Default: p.RefineSteps, Step: 1},
	})
	for i := range controls {
		switch c := &controls[i]; c.Name {
		case "frames":
			c.NativeModel = "minimax-h3-ref2va"
		case "preset":
			c.Choices, c.Default = []string{"final", "draft"}, "final"
			c.Help = "Final refines the shot. Draft delivers the first pass. Match both output dimensions to the first pass for native size or increase both for a resized preview. Only Final can save or continue a tail."
		case "driving_audio":
			c.Help = "Animate one portrait in reference_1 to this recording and keep it as the soundtrack. Omit frames, reference sounds, silent mode, continuation and save_tail."
		case "prompt":
			c.CheckRequest = func(raw json.RawMessage) error {
				var shot latentvideo.Ref2VAShot
				if err := json.Unmarshal(raw, &shot); err != nil {
					return err
				}
				return shot.Validate()
			}
		case "steps":
			c.Fixed = float64(steps)
		case "refine_steps":
			c.Fixed = float64(p.RefineSteps)
		case "refine_denoise":
			c.Fixed, c.Default = p.RefineDenoise, p.RefineDenoise
		case "output_format":
			c.Choices = []string{"mp4"}
		}
	}
	return controls, nil
}

func packedVideoInput(raw string) (string, error) {
	var form fl2vaForm
	if err := strictjson.DecodeBytes([]byte(raw), &form); err != nil {
		// The scalar executor strictly decodes the original nested form.
		var legacy struct {
			Video *struct{} `json:"video"`
		}
		if probeErr := json.Unmarshal([]byte(raw), &legacy); probeErr != nil || legacy.Video == nil {
			return "", errors.Join(err, probeErr)
		}
		return raw, nil
	}
	p := latentvideo.FL2VA(true, true, true)
	_, adapter := latentvideo.FL2VAFiles("")
	if form.Steps != 0 && form.Steps != p.Steps || form.Adapter != "" && form.Adapter != filepath.Base(adapter) {
		return "", errors.New("FL2VA: expected the installed four-step turbo adapter")
	}
	v := latentvideo.SourceVideo{Channels: media.RGBChannels, Width: cmp.Or(form.Width, p.Width), Height: cmp.Or(form.Height, p.Height), Frames: cmp.Or(form.Frames, p.Frames)}
	clip := latentvideo.FL2VAClip{Prompt: form.Prompt, Seed: form.Seed, Format: form.Format, Silent: form.Silent, Video: v}
	if form.First.Valid() {
		clip.InitImage = form.First.String()
	}
	if form.Last.Valid() {
		clip.EndImage = form.Last.String()
	}
	if err := clip.Validate(); err != nil {
		return "", err
	}
	data, err := json.Marshal(clip)
	return string(data), err
}
