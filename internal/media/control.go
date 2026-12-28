package media

import (
	"encoding/json"

	"overgo/internal/recipecontract"
)

// ControlType is the kind of value a page sets a control to.
type ControlType string

const (
	// ControlArtifact is a request field naming an artifact the store holds, which a page fills from a media card's
	// stored id rather than typing it.
	ControlArtifact ControlType = "artifact"
	ControlText     ControlType = "text"
	ControlInteger  ControlType = "integer"
	ControlNumber   ControlType = "number"
	ControlBoolean  ControlType = "boolean"
	// ControlObject is a field whose own fields a page sets, each one of Control.Fields; ControlList is one a page sets
	// as items it adds and removes, each the one control Control.Item.
	ControlObject ControlType = "object"
	ControlList   ControlType = "list"
)

// Control is one typed field of a request as a page offers it. A capability declares it from its request's own JSON
// fields and Go types, and the server serves it as the page's wire; the fields tagged "-" cross from the declaration
// to the server and never reach the page.
type Control struct {
	Name     string      `json:"name"`
	Type     ControlType `json:"type"`
	Required bool        `json:"required,omitzero"`
	// Advanced places optional tuning fields behind the page's disclosure.
	Advanced bool   `json:"advanced,omitzero"`
	Help     string `json:"help,omitzero"`
	// Unavailable explains why an optional control cannot run on this installation.
	Unavailable string `json:"unavailable,omitzero"`
	// Choices are the values the model's artifact exports for the field (a speech model's voices); a page offers them
	// instead of a free input.
	Choices []string `json:"choices,omitempty"`
	// Default describes the field left unset. A hint shows a recipe default that a preset may override. A null
	// default leaves the field to the model or selected preset.
	Default any `json:"default,omitempty"`
	// Fill resolves the intake default only when the server asks for the controls (Defaulted): a dynamic default can
	// read data unrelated to the other controls, such as the machine's upscale measurement.
	Fill interface{ Default() string } `json:"-"`
	Hint bool                          `json:"-"`
	// NativeModel and Fixed identify the profile by its native client name and a sampling value the executor fixes
	// (zero for an adjustable setting).
	NativeModel string  `json:"-"`
	Fixed       float64 `json:"-"`
	// CheckRequest checks the combination of fields a selection allows before the server submits the operation.
	// It receives the whole request only when this control is present.
	CheckRequest func(json.RawMessage) error `json:"-"`
	// Shape is a native class output size or the geometry an editor fits its source clip to.
	Shape *FrameShape `json:"shape,omitempty"`
	// With names the field the control applies with (a clip's upscale level, its upscale): a request is given Default
	// only where it asks for that field, and a page may offer the control beside it.
	With string `json:"with,omitzero"`
	// Label and Media describe an artifact slot: what a page calls it and the kind of stored file it takes (image,
	// video, audio), so the page lists matching intakes beside it and routes an attachment to it.
	Label string `json:"label,omitzero"`
	Media string `json:"media,omitzero"`
	// Format is the catalog format a dataset control takes: a page offers the catalogued datasets that hold it by
	// name. A dataset control with none takes an identity typed in, as a dataset the catalog does not hold needs.
	Format string `json:"format,omitzero"`
	// Bounds are a numeric control's declared default, step and rate (the model's profile and strides), from which a
	// page derives its presets (aspect ratios, durations).
	Bounds *Bounds `json:"bounds,omitempty"`
	// Audio is the sound an audio control's model reads, where it reads one kind alone (an activity detector's
	// reviewed frontend): a page records at its rate, and offers no file of another. Nil where the model declares none.
	Audio *AudioRequirements `json:"audio,omitempty"`
	// Role is the common control the field is on every media page (guidance strength is "guidance" whatever the
	// model's request calls it), the name a page shows it by where it has no label.
	Role string `json:"role,omitzero"`
	// Fields are an object control's own controls and Item a list control's one item, which a page sets as it sets a
	// request's fields and which a value is validated by part by part.
	Fields []Control `json:"fields,omitempty"`
	Item   *Control  `json:"item,omitempty"`
	// Settings are what each of the control's choices fills in a request that sets nothing (a preset's steps,
	// schedule and size), each an object of the request's fields, which a page sets its controls to on the choice.
	Settings map[string]json.RawMessage `json:"settings,omitempty"`
	// Shows are, for each of a choice control's choices, the controls it shows: a control a choice names is shown and
	// sent only while a choice naming it is chosen (a MOSS prompt mode's fields, moss-prompt-mode).
	Shows map[string][]string `json:"shows,omitempty"`
	// CanvasMultiples gives the alignment of each section's canvas before
	// preset settings resolve its aspect ratio to a width and height.
	CanvasMultiples map[string]int `json:"canvas_multiples,omitempty"`
	// Whole says the control's value is the whole request (a forecast's series): a page sends it among its controls as
	// any other, and the request the executor is given is the value alone.
	Whole bool `json:"whole,omitzero"`
	// Names are the plain names a page offers a choice control's choices by (a MOSS Ultra section's), each its value the
	// choice; a choice with none is offered as written (moss-page/sections).
	Names map[string]string `json:"names,omitempty"`
	// Group is the group of tuning a page shows the control in behind its disclosure (a MOSS request's sampling), none
	// where it stands alone (moss-page/groups).
	Group string `json:"group,omitzero"`
}

// Bounds is a numeric control's declared default, the step a valid value moves by (zero when any value is valid)
// and, for a frame count, the frames one second holds.
type Bounds struct {
	Default int `json:"default"`
	Step    int `json:"step,omitzero"`
	Rate    int `json:"rate,omitzero"`
}

// AudioRequirements tells audio producers a model's decoded format and the intake's bounds, before they record or
// submit audio.
type AudioRequirements struct {
	Format              recipecontract.AudioFormat `json:"format"`
	MaximumEncodedBytes uint64                     `json:"maximum_encoded_bytes"`
	MaximumSamples      uint64                     `json:"maximum_samples"`
}

// Defaulted reports the value a request taken in that leaves the field out is given, empty where none is declared.
func (control Control) Defaulted() string {
	if control.Fill == nil {
		return ""
	}
	return control.Fill.Default()
}

// Resolved is the controls as the server serves them: each control's intake default resolved from its Fill, and the
// declared Default kept as a hint where none is, an object's fields and a list's item each resolved as a control is.
func Resolved(declared []Control) []Control {
	resolved := make([]Control, 0, len(declared))
	for _, control := range declared {
		if value := control.Defaulted(); value != "" {
			control.Default = value
		} else {
			control.Hint = true
		}
		if len(control.Fields) > 0 {
			control.Fields = Resolved(control.Fields)
		}
		if control.Item != nil {
			control.Item = &Resolved([]Control{*control.Item})[0]
		}
		resolved = append(resolved, control)
	}
	return resolved
}
