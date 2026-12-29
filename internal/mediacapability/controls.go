package mediacapability

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/audioparity"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/diffusionimage"
	"overgo/internal/drama3"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/latentmusic"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/oscillatorimage"
	"overgo/internal/pathidentity"
	"overgo/internal/rae"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/sampling"
	"overgo/internal/sensenovarecipe"
	"overgo/internal/speechactivity"
	"overgo/internal/speechsynth"
	"overgo/internal/strictjson"
	"overgo/internal/tabularicl"
	"overgo/internal/vqaserve"
)

// Control is one typed field of a capability's request as a page can offer it: the request struct's own JSON field
// names and Go types are the declaration, so no capability lists its fields twice.
type Control = media.Control

// Bounds is a numeric control's declared default, step and rate.
type Bounds = media.Bounds

// controlRoles are the controls every media page offers under one name each, in the order a page lists them (the
// owner's direction of 2026-11-16: one set of controls for every model); those from steps on are tuning, behind the
// page's disclosure on every page alike. A model whose presets are its workflow's sections offers its preset as the
// section, the choice its page leads with (moss-page/sections).
var controlRoles = []string{"section", "prompt", "class", "source", "negative prompt", "width", "height", "frames", "steps", "guidance", "seed", "preset", "format"}

// tuningRoles is where the tuning roles begin in controlRoles.
var tuningRoles = slices.Index(controlRoles, "steps")

// byRole lists a page's controls in the roles' order, its tuning roles and every field with no role behind the
// disclosure; a request whose fields name no role (speech, VQA) keeps its order, the controls a page sets part by
// part after the ones it types: a form's typed fields stand under one another, and a list between two of them
// parts them, as a table model's cells and answers stood between its task and its counts.
func byRole(controls []Control) []Control {
	if !slices.ContainsFunc(controls, func(c Control) bool { return c.Role != "" }) {
		parts := func(control Control) int {
			if control.Type == ControlObject || control.Type == ControlList {
				return 1
			}
			return 0
		}
		slices.SortStableFunc(controls, func(a, b Control) int { return parts(a) - parts(b) })
		return controls
	}
	pageDefaults(controls)
	rank := func(control Control) int {
		if at := slices.Index(controlRoles, control.Role); at >= 0 {
			return at
		}
		return len(controlRoles)
	}
	slices.SortStableFunc(controls, func(a, b Control) int { return rank(a) - rank(b) })
	for index := range controls {
		controls[index].Advanced = rank(controls[index]) >= tuningRoles
	}
	return controls
}

const (
	ControlArtifact = media.ControlArtifact
	ControlText     = media.ControlText
	ControlInteger  = media.ControlInteger
	ControlNumber   = media.ControlNumber
	ControlBoolean  = media.ControlBoolean
	ControlObject   = media.ControlObject
	ControlList     = media.ControlList
)

// requestTypes binds each entry module to the zero value of the request its
// executor decodes.
var requestTypes = map[recipe.ModuleID]any{
	modelrecipe.ModuleLatentImagePrepare:     latentimage.Request{},
	modelrecipe.ModuleRoutedImagePrepare:     sensenovarecipe.GenerationRequest{},
	modelrecipe.ModuleOscillatorImagePrepare: oscillatorimage.Request{},
	modelrecipe.ModuleOscillatorVideoPrepare: oscillatorimage.VideoRequest{},
	modelrecipe.ModuleDiffusionImagePrepare:  diffusionimage.Request{},
	modelrecipe.ModuleRAEImagePrepare:        rae.Request{},
	modelrecipe.ModuleLatentVideoPrepare:     latentvideo.WanRequest{},
	modelrecipe.ModuleReferenceVideoPrepare:  latentvideo.ReferenceEditRequest{},
	modelrecipe.ModuleSpeechTokenize:         speechsynth.SynthesisRequest{},
	modelrecipe.ModuleACEStepPlan:            latentmusic.Request{},
	modelrecipe.ModuleCodecSpeechSpeak:       drama3.Request{},
	modelrecipe.ModuleVQAPrepare:             vqaserve.Request{},
	modelrecipe.ModuleTabularPredict:         tabularicl.Request{},
	modelrecipe.ModuleDetectActivity:         speechactivity.RecordingRequest{},
}

// wholeRequests are the requests that are one value and no object of fields, each as the one control a page sets it
// by: a forecast's is its series, a list of numbers. The control says it is the whole request (Whole).
var wholeRequests = map[recipe.ModuleID]Control{
	modelrecipe.ModuleForecastSeries: {Name: "series", Type: ControlList, Item: &Control{Name: "series", Type: ControlNumber}, Required: true, Whole: true},
}

// Controls describes the request the entry module's executor decodes as
// page controls, with the choices the model directory exports for a field.
// A request carrying a field no page can type (a tensor, a nested
// document) is reported as the refusal reason instead, so the capability
// lists with why the page cannot run it rather than as a form that could
// never be submitted; a directory whose exported choices cannot be read
// is reported the same way.
func Controls(entry recipe.ModuleID, directory string) ([]Control, string) {
	// JSON encodes the image bytes of vitencoder.EmbeddingRequest as base64.
	if entry == modelrecipe.ModuleEmbedImage {
		return []Control{{Name: "image", Type: ControlText, Required: true, Help: "Base64-encoded PNG or JPEG image."}}, ""
	}
	if whole, held := wholeRequests[entry]; held {
		return []Control{whole}, ""
	}
	request, ok := requestTypes[entry]
	if !ok {
		return nil, fmt.Sprintf("entry module %s declares no page request", entry)
	}
	controls, refusal := describe(reflect.TypeOf(request))
	if entry == modelrecipe.ModuleACEStepPlan {
		for i := range controls {
			switch controls[i].Name {
			case "caption":
				controls[i].CheckRequest = func(raw json.RawMessage) error {
					var r latentmusic.Request
					if err := strictjson.DecodeBytes(raw, &r); err != nil {
						return err
					}
					return r.Validate()
				}
			case "duration":
				controls[i].Required = true
				controls[i].Bounds = &Bounds{Default: latentmusic.DefaultDuration, Step: 1}
				controls[i].Help = fmt.Sprintf("Length in seconds, 1 through %d.", latentmusic.MaxDuration)
			case "planner":
				controls[i].Advanced = true
				controls[i].Help = "Sample vocal codes from the seed. Greedy matches the reference but can repeat silent codes. Instrumentals and supplied codes skip planning."
			case "audio_codes":
				controls[i].Advanced = true
				controls[i].Help = "Optional planned vocal codes, five per second, separated by commas."
			}
		}
	}
	if refusal != "" || directory == "" {
		return byRole(controls), refusal
	}
	if provider, provides := controlProviders[entry]; provides {
		declared, err := provider(directory, controls)
		if err != nil {
			return nil, fmt.Sprintf("the model controls are unavailable: %v", err)
		}
		controls = declared
	}
	return byRole(controls), ""
}

// controlProviders apply source-declared choices, bounds and supported fields.
var controlProviders = map[recipe.ModuleID]func(string, []Control) ([]Control, error){
	modelrecipe.ModuleLatentImagePrepare: imageControls,
	modelrecipe.ModuleRoutedImagePrepare: routedImageControls,
	// An activity detector reads sound of one rate in one channel, which its reviewed frontend names, within the
	// bounds a page's request is given (page-voice/hears-stop): a page records what it asks the detector of at that rate.
	modelrecipe.ModuleDetectActivity: func(_ string, controls []Control) ([]Control, error) {
		frontend, err := audioparity.ActivityFrontend()
		if err != nil {
			return nil, err
		}
		for i := range controls {
			if controls[i].Name == "recording" {
				controls[i].Audio = &media.AudioRequirements{Format: recipecontract.AudioFormat{SampleRate: uint64(frontend.SampleRate), Channels: 1, Encoding: "pcm-f32le"},
					MaximumSamples: speechactivity.PageSamples, MaximumEncodedBytes: speechactivity.PageMemoryBytes}
			}
		}
		return controls, nil
	},
	// A table model's task is one of the heads it holds, offered as a choice and not typed.
	modelrecipe.ModuleTabularPredict: func(_ string, controls []Control) ([]Control, error) {
		for i := range controls {
			if controls[i].Name == "task" {
				controls[i].Choices = tabularicl.Tasks()
			}
		}
		return controls, nil
	},
	modelrecipe.ModuleSpeechTokenize: func(directory string, controls []Control) ([]Control, error) {
		voices, err := speechsynth.ListVoices(directory)
		if err != nil {
			return nil, err
		}
		for i := range controls {
			if controls[i].Name == "voice" {
				controls[i].Choices = voices
			}
		}
		return controls, nil
	},
	modelrecipe.ModuleOscillatorVideoPrepare: oscillatorControls,
	modelrecipe.ModuleOscillatorImagePrepare: oscillatorControls,
	modelrecipe.ModuleRAEImagePrepare: func(_ string, controls []Control) ([]Control, error) {
		side, steps, err := rae.GenerationDefaults()
		if err != nil {
			return nil, err
		}
		applyBounds(controls, map[string]Bounds{"steps": {Default: steps, Step: 1}})
		classShape(controls, side, side)
		return controls, nil
	},
	modelrecipe.ModuleDiffusionImagePrepare: func(directory string, controls []Control) ([]Control, error) {
		tile, err := diffusionimage.ImageTile(directory)
		if err != nil {
			return nil, err
		}
		// Use the author's 256-square, 50-step request (train.py sample), aligned to the checkpoint tile.
		const sampleSide = 256
		side := ((sampleSide-1)/tile + 1) * tile
		applyBounds(controls, map[string]Bounds{"width": {Default: side, Step: tile}, "height": {Default: side, Step: tile}, "steps": {Default: 50, Step: 1}, "batch": {Default: 1, Step: 1}})
		return controls, nil
	},
	modelrecipe.ModuleReferenceVideoPrepare: func(directory string, controls []Control) ([]Control, error) {
		shape, err := latentvideo.EditShape(directory)
		if err != nil {
			return nil, err
		}
		for i := range controls {
			switch controls[i].Role {
			case "source":
				controls[i].Shape = &shape
				controls[i].Required = true
			case "prompt":
				controls[i].Required = true
			}
		}
		return controls, nil
	},
	modelrecipe.ModuleLatentVideoPrepare: func(directory string, controls []Control) ([]Control, error) {
		if latentvideo.IsRef2VA(directory) {
			return ref2vaControls()
		}
		files, adapter := latentvideo.FL2VAFiles(directory)
		if _, held, err := pathidentity.Present(readnotes.Path(files.Transformer)); err != nil {
			return nil, err
		} else if held {
			return fl2vaControls(adapter)
		}
		declared, err := latentvideo.ControlBounds(directory)
		if err != nil {
			return nil, err
		}
		for i := range controls {
			c := &controls[i]
			if c.Name == "frames" {
				c.NativeModel = "overgo-wan"
			}
			if b, ok := declared[c.Name]; ok {
				if b.Text != "" {
					c.Default = b.Text
				} else {
					c.Bounds = &Bounds{Default: b.Default, Step: b.Step, Rate: b.Rate}
				}
			}
		}
		presets, err := latentvideo.PresetNames(directory)
		if err != nil {
			return nil, err
		}
		controls, err = offerPresets(controls, videoModel(directory), presets)
		if err != nil {
			return nil, err
		}
		settings, err := latentvideo.PresetSettings(directory)
		if err != nil {
			return nil, err
		}
		hasInP := latentvideo.HasOfficialInP(directory)
		hasControl := latentvideo.HasOfficialControl(directory)
		hasCamera := latentvideo.HasOfficialCamera(directory)
		student := latentvideo.IsWanStudent(directory)
		controls = slices.DeleteFunc(controls, func(c Control) bool {
			switch c.Name {
			case "start_image":
				return !hasInP && !hasControl && !hasCamera
			case "end_image":
				return !hasInP
			case "source_clip", "control_clip":
				return !hasControl
			case "guide_scale", "sampler", "schedule", "shift":
				return student
			case "camera_move", "camera_speed":
				return !hasCamera
			default:
				return false
			}
		})
		for index := range controls {
			switch control := &controls[index]; control.Name {
			case presetControl:
				control.Settings = make(map[string]json.RawMessage, len(control.Choices))
				for _, choice := range control.Choices {
					control.Settings[choice] = settings[choice]
				}
				if hasInP || hasControl || hasCamera {
					shows := map[string][]string{"comfy-official": {}}
					if hasInP {
						shows[latentvideo.OfficialPresetInP] = []string{"start_image", "end_image"}
					}
					if hasControl {
						shows[latentvideo.OfficialPresetControl] = []string{"source_clip", "control_clip", "start_image"}
					}
					if hasCamera {
						shows[latentvideo.OfficialPresetCamera] = []string{"start_image", "camera_move", "camera_speed"}
					}
					control.Shows = shows
				}
			case "prompt":
				control.Required = true
			case "start_image":
				control.Role = "source"
				preset := declared["preset"].Text
				control.Required = preset == latentvideo.OfficialPresetInP || preset == latentvideo.OfficialPresetCamera
			case "camera_speed":
				control.Bounds = &Bounds{Default: 1}
			case "camera_move":
				control.Choices = latentvideo.WanCameraMoves()
				control.Default = control.Choices[0]
			case "sampler":
				control.Choices = []string{latentvideo.WanSamplerFlowUniPC, latentvideo.WanSamplerComfyUniPC}
			case "schedule":
				control.Choices = []string{sampling.ScheduleSimple}
			}
		}
		return controls, nil
	},
}

// The published models a page's preset readings are recorded under (presetRecord), where their packages name none.
const (
	wanModel        = "Wan2.1-T2V-1.3B"
	wanStudentModel = "Self-Forcing"
	senseNovaModel  = "SenseNova-U1-8B-MoT-Infographic-V3"
)

// videoModel is the published Wan model in directory: its few-step student, or the base.
func videoModel(directory string) string {
	if latentvideo.IsWanStudent(directory) {
		return wanStudentModel
	}
	return wanModel
}

// presetControl is the request field that names a recipe of the model's presets.
const presetControl = "preset"

// sectionRole is the role of a preset control whose presets are the model's workflow's sections (controlRoles).
const sectionRole = "section"

// offerPresets gives the preset control the declared presets of the named model as its choices, a tuning control
// beside the authors' recipe, each one under reading only once its verdict admits it (offeredPresets), and removes the
// control from a model that offers none.
func offerPresets(controls []Control, model string, presets []string) ([]Control, error) {
	readings, err := presetReadings()
	if err != nil {
		return nil, err
	}
	if presets = offeredPresets(readings, model, presets); len(presets) == 0 {
		return slices.DeleteFunc(controls, func(c Control) bool { return c.Name == presetControl }), nil
	}
	for index := range controls {
		if controls[index].Name == presetControl {
			controls[index].Choices = presets
		}
	}
	return controls, nil
}

// applyBounds binds each declared bound to the control of its name.
func applyBounds(controls []Control, bounds map[string]Bounds) {
	for index := range controls {
		if bound, declared := bounds[controls[index].Name]; declared {
			controls[index].Bounds = &bound
		}
	}
}

// describe derives the page's controls from the request's exported JSON
// fields. A scalar field is a typed control; a field the page cannot type
// (a tensor, a plan) is omitted when the request marks it optional, since
// the runtime resolves it from the typed fields, and refuses the whole
// request when it is required.
func describe(request reflect.Type) ([]Control, string) {
	var controls []Control
	for field := range request.Fields() {
		name, options, _ := strings.Cut(field.Tag.Get("json"), ",")
		// An embedded struct with no name of its own holds fields a request carries at its own level, as encoding/json
		// reads them (a clip's finish, latentvideo.ClipFinish), so each is a control of the request.
		if field.Anonymous && name == "" && field.Type.Kind() == reflect.Struct {
			embedded, refusal := describe(field.Type)
			if refusal != "" {
				return nil, refusal
			}
			controls = append(controls, embedded...)
			continue
		}
		if name == "" || name == "-" {
			continue
		}
		optional := strings.Contains(options, "omitzero") || strings.Contains(options, "omitempty")
		control := Control{Name: name, With: field.Tag.Get("with"), Role: field.Tag.Get("role"), Group: field.Tag.Get("group")}
		// An artifact id names something the store holds (a clip a page
		// attaches), which a page fills from a media card rather than types;
		// so does a field of media a request may carry as its bytes, which a
		// page names by the stored file it attached (a MOSS picture).
		if field.Type == reflect.TypeFor[artifact.ID]() || field.Type.Kind() == reflect.String && field.Tag.Get("media") != "" {
			control.Type, control.Required = ControlArtifact, !optional
			control.Label, control.Media = field.Tag.Get("label"), field.Tag.Get("media")
			controls = append(controls, control)
			continue
		}
		// A field whose type names its values (a clip's format) offers them as choices.
		declared := reflect.Zero(field.Type).Interface()
		if values, named := declared.(interface{ Choices() []string }); named {
			control.Choices = values.Choices()
		}
		control.Fill, _ = declared.(interface{ Default() string })
		if shows, named := declared.(interface{ Shows() map[string][]string }); named {
			control.Shows = shows.Shows()
		}
		if help, named := declared.(interface{ Help() string }); named {
			control.Help = help.Help()
		}
		typed := field.Type
		if typed.Kind() == reflect.Pointer {
			typed = typed.Elem()
		}
		// A field tagged controls:"fields" is a control of its own fields, the settings a request holds as an object
		// or a list (a MOSS section's schedule, the adapters it stacks), which a page sets part by part.
		if field.Tag.Get("controls") == "fields" {
			parts, refusal := nested(typed)
			if refusal != "" {
				return nil, fmt.Sprintf("field %s: %s", name, refusal)
			}
			control.Type, control.Fields, control.Item, control.Required = parts.Type, parts.Fields, parts.Item, !optional
			control.Label = field.Tag.Get("label")
			controls = append(controls, control)
			continue
		}
		switch control.Type = scalar(typed); control.Type {
		case ControlText:
			control.Required = !optional
		case "":
			if optional {
				continue
			}
			return nil, fmt.Sprintf("field %s needs %s the page cannot type", name, field.Type.Kind())
		}
		controls = append(controls, control)
	}
	if request == reflect.TypeFor[latentvideo.ClipFinish]() {
		latentvideo.FinishControls(controls)
	}
	return controls, ""
}

// scalar is the control a page types a value of the type as, empty for a type it cannot type.
func scalar(typed reflect.Type) media.ControlType {
	switch typed.Kind() {
	case reflect.String:
		return ControlText
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return ControlInteger
	case reflect.Float32, reflect.Float64:
		return ControlNumber
	case reflect.Bool:
		return ControlBoolean
	}
	return ""
}

// nested is the control of a field a page sets part by part: an object of a struct's fields, each a control as a
// request's field is, or a list of a slice's items, each a scalar, a list or an object of a struct's fields.
func nested(typed reflect.Type) (Control, string) {
	switch typed.Kind() {
	case reflect.Struct:
		fields, refusal := describe(typed)
		return Control{Type: ControlObject, Fields: fields}, refusal
	case reflect.Slice:
		element := typed.Elem()
		if element.Kind() == reflect.Pointer {
			element = element.Elem()
		}
		if element.Kind() == reflect.Struct || element.Kind() == reflect.Slice {
			item, refusal := nested(element)
			return Control{Type: ControlList, Item: &item}, refusal
		}
		if kind := scalar(element); kind != "" {
			return Control{Type: ControlList, Item: &Control{Type: kind}}, ""
		}
	}
	return Control{}, fmt.Sprintf("a page cannot set %s part by part", typed)
}

func classShape(controls []Control, width, height int) {
	for i := range controls {
		if controls[i].Role == "class" {
			controls[i].Shape = &media.FrameShape{Width: width, Height: height}
		}
	}
}

func oscillatorControls(directory string, controls []Control) ([]Control, error) {
	frames, scale, rate := oscillatorimage.VideoDefaults()
	applyBounds(controls, map[string]Bounds{"frames": {Default: frames, Rate: rate}, "scale": {Default: scale}})
	var config oscillatorimage.Config
	found, err := jsonfile.DecodeKept(filepath.Join(directory, "config.json"), &config)
	if err != nil {
		return nil, err
	}
	if found {
		classShape(controls, config.OutW(), config.OutH())
	}
	return controls, nil
}

// pageDefaults exposes omitted values without supplying them as overrides of a preset.
func pageDefaults(controls []Control) {
	for i := range controls {
		c := &controls[i]
		pageDefaults(c.Fields)
		if c.Item != nil {
			pageDefaults(c.Item.Fields)
		}
		if c.Required || c.Bounds != nil || c.Default != nil {
			continue
		}
		// A missing override is distinct from an explicit zero or false.
		c.Default = json.RawMessage("null")
	}
}
