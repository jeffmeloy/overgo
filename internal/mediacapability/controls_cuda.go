package mediacapability

import (
	"encoding/json"
	"fmt"
	"overgo/internal/latentimage"
	"overgo/internal/sampling"
	"overgo/internal/sensenovarecipe"
	"slices"
	"strings"
)

// SenseNova-U1 draws, asked for nothing else, its app's first text-to-image resolution, 2048 x 2048, in 50 steps
// (SenseNova-U1/apps/comfyui: T2I_RESOLUTIONS "1:1", num_steps).
// The reference uses a 32-pixel token patch, CFG 4 and shift 3 (fixtures/sensenova/generation_oracle_256.json).
const routedImageSide, routedImageSteps, routedImagePatch = 2048, 50, 32

// routedImageControls offers SenseNova's own defaults as the page's, and its presets as the preset control's choices.
func routedImageControls(_ string, controls []Control) ([]Control, error) {
	applyBounds(controls, map[string]Bounds{
		"width": {Default: routedImageSide, Step: routedImagePatch}, "height": {Default: routedImageSide, Step: routedImagePatch}, "steps": {Default: routedImageSteps, Step: 1},
		"cfg_scale": {Default: 4}, "timestep_shift": {Default: 3},
	})
	presets, err := sensenovarecipe.PresetNames()
	if err != nil {
		return nil, err
	}
	return offerPresets(controls, senseNovaModel, presets)
}

// The request fields that name an image model's adapter and its strength (latentimage.Request.Adapter), and the
// adapters it stacks, each with its strength (Request.Adapters).
const (
	adapterNameControl     = "adapter"
	adapterStrengthControl = "adapter_strength"
	adaptersControl        = "adapters"
)

// adapterControl says the control names an adapter or its strength, or the adapters a request stacks.
func adapterControl(c Control) bool {
	return c.Name == adapterNameControl || c.Name == adapterStrengthControl || c.Name == adaptersControl
}

// rotaryControls are the controls only a rotary profile takes, of the MOSS Ultra workflow's sections: a request's
// picture to sample from, which a page attaches, and its denoise (moss-ultra-sections/img2img), its sampler and
// scheduler, its canvas, its depth control and prompt mode 3's layout. The prompt mode that asks mode 2's enhancing or
// mode 3's builder is the request's prompt_mode, which a flow profile's page offers none of. Its sharpening is every
// profile's, a finish of the pixels alone (sharpen-any-model).
var rotaryControls = []string{"image", "denoise", "schedule", "canvas", "control", "layout"}

// part is the field of an object control, or of a list control's object item, that the name names; nil where none.
func part(control *Control, name string) *Control {
	fields := control.Fields
	if control.Item != nil {
		fields = control.Item.Fields
	}
	if at := slices.IndexFunc(fields, func(c Control) bool { return c.Name == name }); at >= 0 {
		return &fields[at]
	}
	return nil
}

func imageControls(directory string, controls []Control) ([]Control, error) {
	files, packed, err := latentimage.ResolvePackedFiles(directory)
	if err != nil {
		return nil, err
	}
	if files.Transformer != "" {
		controls = slices.DeleteFunc(controls, func(c Control) bool {
			switch c.Name {
			case "prompt", "width", "height", "steps", "seed", "guidance_scale":
				return false
			case "reference_1":
				if packed.FluxDev != nil {
					return !packed.FluxDev.Kontext
				}
			case "image", "denoise":
				return packed.Turbo == nil || packed.Classes.Scheduler != "DiscreteFlow"
			}
			return packed.Packed == nil || !strings.HasPrefix(c.Name, "reference_")
		})
		for i := range controls {
			if controls[i].Name == "steps" {
				controls[i].Fixed = float64(packed.Sampling.DefaultSteps)
			}
			if controls[i].Name == "guidance_scale" {
				controls[i].Help = fmt.Sprintf("This recipe uses fixed guidance %g.", packed.PackedGuidance())
				controls[i].Default = packed.PackedGuidance()
				controls[i].Fixed = float64(packed.PackedGuidance())
				if packed.FluxDev != nil {
					controls[i].NativeModel = "flux-krea-dev"
					if packed.FluxDev.Kontext {
						controls[i].NativeModel = "flux-kontext-dev"
					}
				}
			}
			if controls[i].Name == "reference_1" && packed.FluxDev != nil {
				controls[i].Required = true
			}
			if controls[i].Name == "denoise" {
				controls[i].With = "image"
				controls[i].Default = latentimage.ZImageInitStrength
			}
		}
		applyBounds(controls, map[string]Bounds{"width": {Default: 1024, Step: 64}, "height": {Default: 1024, Step: 64}, "steps": {Default: packed.Sampling.DefaultSteps, Step: 1}})
		return controls, nil
	}
	controls = slices.DeleteFunc(controls, func(c Control) bool { return strings.HasPrefix(c.Name, "reference_") })
	profile, err := latentimage.ResolveProfile(directory)
	if err != nil {
		return nil, err
	}
	presets, err := latentimage.PresetNames(directory)
	if err != nil {
		return nil, err
	}
	model, err := latentimage.ModelName(directory)
	if err != nil {
		return nil, err
	}
	if controls, err = offerPresets(controls, model, presets); err != nil {
		return nil, err
	}
	// The preset control carries what each preset it offers fills, so a page choosing one shows it.
	settings, err := latentimage.PresetSettings(directory)
	if err != nil {
		return nil, err
	}
	// Each preset the catalog names plainly is offered by that name; a model whose presets are its workflow's sections
	// offers them as the section, the choice its page leads with, its sections first in the workflow's order.
	names, sectioned, err := latentimage.PresetPlainNames(directory)
	if err != nil {
		return nil, err
	}
	// A section shows the fields it runs that another does not, and hides those it does not run (moss-page/groups).
	shows, multiples, err := latentimage.SectionControls(directory)
	if err != nil {
		return nil, err
	}
	for index := range controls {
		if control := &controls[index]; control.Name == presetControl {
			control.Settings = make(map[string]json.RawMessage, len(control.Choices))
			for _, choice := range control.Choices {
				control.Settings[choice] = settings[choice]
				if name, named := names[choice]; named {
					if control.Names == nil {
						control.Names = map[string]string{}
					}
					control.Names[choice] = name
				}
			}
			if sectioned {
				control.Role = sectionRole
				control.Shows = map[string][]string{}
				control.CanvasMultiples = make(map[string]int)
				for _, choice := range control.Choices {
					if fields, section := shows[choice]; section {
						control.Shows[choice] = fields
						if step := multiples[choice]; step > 0 {
							control.CanvasMultiples[choice] = step
						}
					}
				}
			}
		}
	}
	if profile.Rotary == nil {
		// A flow model offers the side its publisher draws (latentimage.PersonGeometry).
		side, stride, err := latentimage.PersonGeometry(directory)
		if err != nil {
			return nil, err
		}
		applyBounds(controls, map[string]Bounds{
			"width": {Default: side, Step: stride}, "height": {Default: side, Step: stride}, "steps": {Default: profile.Sampling.DefaultSteps, Step: 1},
			"num_train_timesteps": {Default: profile.Sampling.TrainTimesteps},
		})
		// It runs unguided, so it takes a negative prompt only where it honours one by normalized attention guidance.
		guided, err := latentimage.NegativeGuided(directory)
		if err != nil {
			return nil, err
		}
		return slices.DeleteFunc(controls, func(c Control) bool {
			return c.Name == "negative_prompt" && !guided || c.Name == "guidance_scale" || c.Name == "prompt_mode" || adapterControl(c) || slices.Contains(rotaryControls, c.Name)
		}), nil
	}
	// A rotary model draws from an empty prompt, as the MOSS Ultra workflow's sections are saved and recorded, and a
	// layout's request (prompt mode 3) gives none: its page asks no prompt, where the page had refused each section's
	// request as its section's test draws it (moss-section-requests).
	for index := range controls {
		if controls[index].Name == "prompt" {
			controls[index].Required = false
		}
	}
	// A rotary model offers the adapters it holds, applied unmerged at a strength of 1 unless the person states one,
	// and no adapter control where it holds none.
	adapters, err := latentimage.AdapterNames(directory)
	if err != nil {
		return nil, err
	}
	if len(adapters) == 0 {
		controls = slices.DeleteFunc(controls, adapterControl)
	}
	// A rotary page offers the model's adapters, and the samplers and schedulers its schedule may name, as choices.
	for index := range controls {
		control := &controls[index]
		switch control.Name {
		case adapterNameControl:
			control.Choices = adapters
		case adaptersControl:
			applyBounds(control.Item.Fields, map[string]Bounds{"strength": {Default: 1}})
			if name := part(control, "name"); name != nil {
				name.Choices = adapters
			}
		case "control":
			applyBounds(control.Fields, map[string]Bounds{"strength": {Default: 1}, "end": {Default: 1}})
		case "canvas", "sharpen":
			for i := range control.Fields {
				control.Fields[i].Required = control.Fields[i].Name != "alpha"
			}
		case "schedule":
			for field, choices := range map[string][]string{"sampler": sampling.SamplerNames(), "name": sampling.ScheduleNames()} {
				if named := part(control, field); named != nil {
					named.Choices = choices
				}
			}
			// The schedule's name is its scheduler's, which a page names it by (moss-page/faults).
			if named := part(control, "name"); named != nil {
				named.Label = "scheduler"
			}
		}
	}
	applyBounds(controls, map[string]Bounds{adapterStrengthControl: {Default: 1}, "denoise": {Default: 1}})
	policy := profile.Rotary
	if policy.DefaultSize <= 0 || float32(int(policy.Guidance)) != policy.Guidance {
		return nil, fmt.Errorf("image controls: source default extent or guidance cannot be represented")
	}
	controls = slices.DeleteFunc(controls, func(c Control) bool { return c.Name == "mu" || c.Name == "num_train_timesteps" })
	applyBounds(controls, map[string]Bounds{
		"width":          {Default: policy.DefaultSize, Step: policy.SpatialScale},
		"height":         {Default: policy.DefaultSize, Step: policy.SpatialScale},
		"steps":          {Default: profile.Sampling.DefaultSteps, Step: 1},
		"guidance_scale": {Default: int(policy.Guidance)},
	})
	return controls, nil
}
