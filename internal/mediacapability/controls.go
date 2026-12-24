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
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/oscillatorimage"
	"overgo/internal/pathidentity"
	"overgo/internal/rae"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/sensenovarecipe"
	"overgo/internal/speechactivity"
	"overgo/internal/speechsynth"
	"overgo/internal/tabularicl"
	"overgo/internal/vqaserve"
)

// Control is one typed field of a capability's request as a page can
// offer it: the request struct's own JSON field names and Go types are the
// declaration, so no capability lists its fields twice.
type Control struct {
	Name     string
	Type     string
	Required bool
	// Advanced places optional tuning fields behind the page's disclosure.
	Advanced bool
	Help     string
	// Choices are the values the model's own artifact exports for the
	// field (a speech model's voices); empty when any value may be typed.
	Choices []string
	// Resolve the default only when a consumer needs it. A dynamic default
	// can read data that is unrelated to the other controls, such as the
	// machine's upscale measurement.
	fill interface{ Default() string }
	// With names the field the control applies with (the field's with tag: a clip's upscale level applies with its
	// upscale), so a request is given its default only where it asks for that field; empty where it applies
	// alone.
	With string
	// Label names an artifact slot the way a page shows it (the request
	// field's label tag); Media is the kind of artifact it takes (the
	// media tag: image, video or audio), so a page offers the right stored
	// files and routes an attachment to the slot of its kind.
	Label, Media string
	// Bounds are a numeric field's declared default, step and rate (the
	// model's profile and strides), from which a page derives its presets.
	Bounds      *Bounds
	shape       *media.FrameShape
	initial     any
	nativeModel string
	fixed       float64
	// Role is the common control the field is on every media page (its role tag, one of controlRoles), whatever its
	// own JSON name: guidance strength is guidance_scale, cfg_scale or guide_scale by model, and "guidance" on each.
	Role string
	// Fields are an object control's own controls, as a request's fields are its controls (a MOSS section's schedule:
	// its sampler and scheduler); Item is a list control's one item, a control a page repeats (an adapter of those a
	// section stacks). Both are none for a scalar.
	Fields []Control
	Item   *Control
	// Settings are what each of a preset control's choices fills in a request that sets nothing, each a JSON object of
	// the request's fields (latentimage.PresetSettings), so a page choosing one shows what it fills.
	Settings map[string]json.RawMessage
	// Shows are, for each of a choice control's choices, the controls it shows (the field's type's Shows): a control one
	// choice names is shown, and sent, only while a choice naming it is chosen, so a page offers the chosen mode's fields
	// alone (a MOSS prompt mode, moss-prompt-mode); none where every choice shows every control.
	Shows map[string][]string
	// Names are the plain names a page offers a choice control's choices by (a MOSS Ultra section's, "Depth control
	// (Turbo)"), each its value the choice; a choice with none is offered as written (moss-page/sections).
	Names map[string]string
	// Whole says the control's value is the whole request and no field of an object that holds it: a forecast's request
	// is its series, a list of numbers. A page sets it as it sets any control, and the server gives the executor the
	// value alone, so the request the model takes is the one it took before a page could make it.
	Whole bool
	// Group is the group of tuning a page shows the control in behind its disclosure (the field's group tag: a MOSS
	// request's steps, seed, guidance and schedule are its sampling), none where it stands alone (moss-page/groups).
	Group string
	// Sound is the sound an audio control's model reads, where it reads one kind alone (an activity detector's
	// reviewed frontend): a page records at its rate, and offers no file of another. Nil where the model declares none.
	Sound *Sound
}

// Sound is the sound a model reads: its rate, channels and sample encoding as decoded, and the longest recording it
// takes, in samples and in bytes of its file.
type Sound struct {
	SampleRate                          uint64
	Channels                            uint32
	Encoding                            string
	MaximumSamples, MaximumEncodedBytes uint64
}

// Sounded reports the sound an audio control's model reads; a rate of zero says it declares none.
func (control Control) Sounded() (rate uint64, channels uint32, encoding string, samples, size uint64) {
	if control.Sound == nil {
		return 0, 0, "", 0, 0
	}
	return control.Sound.SampleRate, control.Sound.Channels, control.Sound.Encoding, control.Sound.MaximumSamples, control.Sound.MaximumEncodedBytes
}

// Grouped reports the group of tuning a page shows the control in, none where it stands alone.
func (control Control) Grouped() string { return control.Group }

// ChoiceShows reports the controls each of the control's choices shows, none where its choices hide nothing.
func (control Control) ChoiceShows() map[string][]string { return control.Shows }

// ChoiceNames reports the plain name a page offers each of the control's choices by, none where it offers them as
// written.
func (control Control) ChoiceNames() map[string]string { return control.Names }

// ChoiceSettings reports what each of the control's choices fills, none where its choices fill nothing.
func (control Control) ChoiceSettings() map[string]json.RawMessage { return control.Settings }

// Nested reports an object control's fields, a []Control, and a list control's item, a *Control, none for a scalar.
func (control Control) Nested() (fields, item any) { return control.Fields, control.Item }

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

// Labelled reports the name a page shows a control by: its role where it has one, empty where the page names it.
func (control Control) Labelled() string { return control.Role }

// NativeBinding identifies the profile by its native client name and a
// sampling value the executor fixes (zero for an adjustable setting).
func (control Control) NativeBinding() (string, float64) { return control.nativeModel, control.fixed }

// Bounds is a numeric control's declared default, the step a valid value
// moves by (zero when any value is valid) and, for a frame count, the
// frames one second holds.
type Bounds struct {
	Default, Step, Rate int
}

// FrameShape reports a native class output size or the geometry an editor fits its source clip to.
func (control Control) FrameShape() *media.FrameShape { return control.shape }

// Bounded reports a control's bounds as one tuple; declared is false for a
// control without them.
func (control Control) Bounded() (defaultValue, step, rate int, declared bool) {
	if control.Bounds == nil {
		var none Bounds
		return none.Default, none.Step, none.Rate, false
	}
	return control.Bounds.Default, control.Bounds.Step, control.Bounds.Rate, true
}

// Declared reports the control's fields as one tuple, so a consumer with
// its own control type binds the declaration without naming this one.
func (control Control) Declared() (name, kind string, required bool, choices []string) {
	return control.Name, control.Type, control.Required, control.Choices
}

// Entire reports whether the control's value is the whole request (Whole).
func (control Control) Entire() bool { return control.Whole }

// Defaulted reports the value a request taken in that leaves the field out is given, empty where none is declared.
func (control Control) Defaulted() string {
	if control.fill == nil {
		return ""
	}
	return control.fill.Default()
}

// PageDefault reports the intake default or the value a page shows when a request omits this field.
func (control Control) PageDefault() (value any, hint bool) {
	if value := control.Defaulted(); value != "" {
		return value, false
	}
	return control.initial, true
}

// Accompanies reports the field the control applies with, empty where it applies alone.
func (control Control) Accompanies() string { return control.With }

// Slot reports an artifact control's label and media kind (empty for a typed field).
func (control Control) Slot() (label, media string) { return control.Label, control.Media }

// Secondary reports whether a page should collapse this tuning control.
func (control Control) Secondary() bool { return control.Advanced }

// Guidance supplies explanatory text for an optional control.
func (control Control) Guidance() string { return control.Help }

const (
	// ControlArtifact is a request field naming an artifact the store holds,
	// which a page fills from a media card's stored id.
	ControlArtifact = "artifact"
	// ControlText is a request field a page types as free text.
	ControlText = "text"
	// ControlInteger is a request field a page types as a whole number.
	ControlInteger = "integer"
	// ControlNumber is a request field a page types as a real number.
	ControlNumber = "number"
	// ControlBoolean is a request field a page sets true or false.
	ControlBoolean = "boolean"
	// ControlObject is a request field whose own fields a page sets, each a control (Control.Fields).
	ControlObject = "object"
	// ControlList is a request field a page sets as items it adds and removes, each the one control Control.Item.
	ControlList = "list"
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
	if whole, held := wholeRequests[entry]; held {
		return []Control{whole}, ""
	}
	request, ok := requestTypes[entry]
	if !ok {
		return nil, fmt.Sprintf("entry module %s declares no page request", entry)
	}
	controls, refusal := describe(reflect.TypeOf(request))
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
				controls[i].Sound = &Sound{SampleRate: uint64(frontend.SampleRate), Channels: 1, Encoding: "pcm-f32le",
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
				controls[i].shape = &shape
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
				c.nativeModel = "overgo-wan"
			}
			if b, ok := declared[c.Name]; ok {
				if b.Text != "" {
					c.initial = b.Text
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
				control.initial = control.Choices[0]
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
		control.fill, _ = declared.(interface{ Default() string })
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
	return controls, ""
}

// scalar is the control a page types a value of the type as, empty for a type it cannot type.
func scalar(typed reflect.Type) string {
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
// request's field is, or a list of a slice's items, each a scalar or an object of a struct's fields.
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
		if element.Kind() == reflect.Struct {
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
			controls[i].shape = &media.FrameShape{Width: width, Height: height}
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
		if c.Required || c.Bounds != nil || c.initial != nil {
			continue
		}
		// A missing override is distinct from an explicit zero or false.
		c.initial = json.RawMessage("null")
	}
}
