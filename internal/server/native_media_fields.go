package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
)

// BookStudio paths belong to the client. Only stored identities enter a
// workflow's controls.
type nativeReferences struct {
	h   *Handler
	ctx context.Context
}

func nativeControl(controls []workflowControl, name string) workflowControl {
	for _, c := range controls {
		if c.Name == name {
			return c
		}
	}
	return workflowControl{}
}

func (r *nativeReferences) bind(fields map[string]json.RawMessage, slot workflowControl, raw json.RawMessage, kind string, roles ...string) error {
	if slot.Type != workflowControlArtifact || slot.Media != kind || r.h.repository == nil {
		return fmt.Errorf("selected recipe has no %s slot for %s", kind, roles[0])
	}
	var ref struct {
		Role   string `json:"role"`
		Label  string `json:"label"`
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	}
	if err := strictjson.DecodeBytes(raw, &ref); err != nil {
		return err
	}
	if !slices.Contains(roles, ref.Role) {
		return fmt.Errorf("unsupported role %q for %s", ref.Role, slot.Name)
	}
	id, err := artifact.ParseID("file:sha256:" + ref.SHA256)
	if err != nil {
		return err
	}
	return r.store(fields, slot.Name, id, kind+"/")
}

// Tail and latent names are project-relative strings, without a digest.
// Resolve a previously registered store alias once and retain its exact ID.
func (r *nativeReferences) document(fields map[string]json.RawMessage, controls []workflowControl, name, mediaType string) error {
	raw := fields[name]
	if raw == nil {
		return nil
	}
	key, _, err := strictjson.String(raw)
	if err != nil || key == "" || nativeControl(controls, name).Type != workflowControlArtifact || r.h.repository == nil {
		return errors.Join(err, fmt.Errorf("%s requires a stored artifact slot", name))
	}
	id, found, err := r.h.repository.ResolveAlias(r.ctx, key)
	if err != nil || !found || id.Kind() != artifact.KindFile && id.Kind() != artifact.KindOutput {
		return errors.Join(err, fmt.Errorf("%s is unavailable", name))
	}
	return r.store(fields, name, id, mediaType)
}

// store binds a reference to its slot where the stored file is of the slot's kind; that the file is stored
// with its content is held for every artifact control as the run is prepared (prepareWorkflowInput).
func (r *nativeReferences) store(fields map[string]json.RawMessage, name string, id artifact.ID, mediaType string) error {
	desc, _, err := r.h.repository.Artifact(r.ctx, id)
	if err != nil {
		return err
	}
	matches := desc.MediaType == mediaType
	if strings.HasSuffix(mediaType, "/") {
		matches = strings.HasPrefix(desc.MediaType, mediaType)
	}
	if !matches {
		return fmt.Errorf("%s requires stored %s content", name, mediaType)
	}
	fields[name], err = json.Marshal(id)
	return err
}

func (r *nativeReferences) visualFields(task recipe.Task, controls []workflowControl, fields map[string]json.RawMessage) error {
	driven := task == recipe.TaskVideoGen && (fields["driving_audio"] != nil || fields["microphone_wav"] != nil)
	for _, c := range controls {
		raw := fields[c.Name]
		if task == recipe.TaskVideoGen && raw != nil {
			switch {
			case driven && c.Name == "frames":
				return errors.New("omit frames when driving_audio sets the shot duration")
			case driven && (c.Name == "reference_1" || c.Name == "driving_audio"), c.Name == "reference_video", c.Name == "reference_video_audio", c.Name == "location_reference":
				if err := r.shotReference(fields, c, raw); err != nil {
					return err
				}
			}
		}
		if c.Fixed > 0 && strictjson.HasValue(raw) {
			var value float64
			if err := json.Unmarshal(raw, &value); err != nil || value != c.Fixed {
				return errors.Join(err, fmt.Errorf("selected recipe requires %s %g", c.Name, c.Fixed))
			}
		}
		if c.Name == "seed" && strictjson.HasValue(raw) {
			var seed int64
			if err := json.Unmarshal(raw, &seed); err != nil || seed < 0 {
				return errors.Join(err, errors.New("seed must be nonnegative"))
			}
		}
	}
	roles := []string{"identity_ref"}
	if task == recipe.TaskVideoGen {
		roles = append(roles, "character", "location", "prop")
	}
	if err := r.list(fields, controls, "reference_images", "reference_", "image", roles...); err != nil {
		return err
	}
	if err := r.list(fields, controls, "reference_audios", "reference_audio_", "audio", "reference_audio"); err != nil {
		return err
	}
	if string(fields["silent_shot"]) == "true" && strictjson.HasValue(fields["reference_audio_1"]) {
		return errors.New("silent shot cannot take reference audio")
	}
	return nil
}

// Native audio and video attachments and catalog IDs must resolve to the
// same stored media kinds. Portrait attachments go through reference_images.
func (r *nativeReferences) shotReference(fields map[string]json.RawMessage, slot workflowControl, raw json.RawMessage) error {
	if slot.Name != "reference_1" && strictjson.Kind(raw) == strictjson.KindObject {
		return r.bind(fields, slot, raw, slot.Media, slot.Name)
	}
	if slot.Type != workflowControlArtifact || slot.Media == "" || r.h.repository == nil {
		return fmt.Errorf("selected recipe has no %s slot", slot.Name)
	}
	var id artifact.ID
	if err := json.Unmarshal(raw, &id); err != nil {
		return err
	}
	return r.store(fields, slot.Name, id, slot.Media+"/")
}

// list binds each element of a list of references to the recipe's numbered slot of its place (reference_1,
// reference_audio_1): BookStudio sends its pictures as a list, reference_audios is the same list for the sounds its
// graph wires, and a recipe declares the slots it takes.
func (r *nativeReferences) list(fields map[string]json.RawMessage, controls []workflowControl, field, slot, kind string, roles ...string) error {
	raw, ok := fields[field]
	if !ok {
		return nil
	}
	delete(fields, field)
	var refs []json.RawMessage
	if err := strictjson.DecodeBytes(raw, &refs); err != nil {
		return err
	}
	for i, ref := range refs {
		name := slot + strconv.Itoa(i+1)
		if _, ok := fields[name]; ok {
			return fmt.Errorf("%s conflicts with %s", field, name)
		}
		if err := r.bind(fields, nativeControl(controls, name), ref, kind, roles...); err != nil {
			return err
		}
	}
	return nil
}

func (r *nativeReferences) videoFields(controls []workflowControl, fields map[string]json.RawMessage) error {
	if fields["engine"] == nil && fields["mode"] == nil {
		return nil
	}
	frames := nativeControl(controls, "frames")
	if fields["engine"] != nil {
		engine, err := takeNativeString(fields, "engine")
		if err != nil || engine != frames.NativeModel {
			return errors.Join(err, errors.New("shot engine differs from the selected recipe"))
		}
	}
	mode, err := takeNativeString(fields, "mode")
	if err != nil {
		return err
	}
	if raw := fields["silent_shot"]; raw != nil && strictjson.Kind(raw) != strictjson.KindBool {
		return errors.New("silent_shot must be a boolean")
	}
	switch frames.NativeModel {
	case "overgo-wan":
		// Wan produces only video.
		delete(fields, "silent_shot")
		if mode != "t2v" && mode != "i2v" {
			return fmt.Errorf("unsupported Wan mode %q", mode)
		}
	case "minimax-h3-fl2va", "minimax-h3-ref2va":
	default:
		return errors.New("unsupported video engine")
	}
	if raw, ok := fields["fps"]; ok {
		if frames.Bounds == nil || frames.Bounds.Rate <= 0 || string(raw) != strconv.Itoa(frames.Bounds.Rate) {
			return errors.New("shot fps differs from the selected recipe")
		}
		delete(fields, "fps")
	}
	for _, c := range controls {
		if c.Role == "format" && c.Name != "format" && fields["format"] != nil {
			if _, dup := fields[c.Name]; dup {
				return fmt.Errorf("format conflicts with %s", c.Name)
			}
			fields[c.Name] = fields["format"]
			delete(fields, "format")
		}
		if (c.Role == "format" || c.Name == "turbo_adapter") && len(c.Choices) != 0 && fields[c.Name] != nil {
			value, ok, err := strictjson.String(fields[c.Name])
			if err != nil || !ok || !slices.Contains(c.Choices, value) {
				return errors.Join(err, fmt.Errorf("unsupported %s", c.Name))
			}
		}
	}
	continued := strictjson.HasValue(fields["tail_state"]) || strictjson.HasValue(fields["continuation_latent_id"])
	if mode != "continue" && (fields["tail_state"] != nil || fields["continuation_latent_id"] != nil) {
		return errors.New("tail_state and continuation_latent_id require a continuation")
	}
	if err := r.document(fields, controls, "tail_state", artifact.JSONMediaType); err != nil {
		return err
	}
	if audio := fields["guide_audio"]; audio != nil {
		if string(fields["silent_shot"]) == "true" || frames.NativeModel == "overgo-wan" {
			return errors.New("silent shot cannot take an audio guide")
		}
		if err := r.bind(fields, nativeControl(controls, "guide_audio"), audio, "audio", "guide_audio"); err != nil {
			return err
		}
	}
	guide, overlap := fields["guide_video"], fields["guide_overlap_frames"]
	if overlap != nil {
		n, err := strconv.Atoi(string(overlap))
		if err != nil || n < 1 || guide == nil {
			return errors.Join(err, errors.New("overlap requires a video guide and a positive frame count"))
		}
	}
	if guide != nil {
		if fields["start_image"] != nil {
			return errors.New("guide_video conflicts with start_image")
		}
		slot := nativeControl(controls, "guide_video")
		// The client calls the parent's last PNG a video guide. An
		// endpoint-only recipe can honor exactly a one-frame handoff.
		if slot.Name == "" && (mode == "i2v" || mode == "continue") {
			if string(overlap) != "1" && (mode == "continue" || overlap != nil) {
				return errors.New("selected recipe supports only a one-frame guide")
			}
			slot = nativeControl(controls, "start_image")
			delete(fields, "guide_video")
			delete(fields, "guide_overlap_frames")
		}
		if slot.Media != "video" && slot.Media != "image" {
			return errors.New("selected recipe takes no video guide")
		}
		if err := r.bind(fields, slot, guide, slot.Media, "guide_video"); err != nil {
			return err
		}
	}
	start, end := strictjson.HasValue(fields["start_image"]), strictjson.HasValue(fields["end_image"])
	if (mode == "range_patch") != (fields["range_patch"] != nil) || (mode == "face_refine") != (fields["face_refine"] != nil) {
		return errors.New("shot mode and edit disagree")
	}
	switch mode {
	case "t2v", "i2v":
		if (mode == "i2v") != (start || guide != nil) || mode == "t2v" && end {
			return errors.New("shot mode and endpoint pictures disagree")
		}
	case "continue":
		if guide == nil && !continued {
			return errors.New("continuation requires a guide or tail")
		}
	case "range_patch", "face_refine":
		if start || end {
			return errors.New("shot edit cannot replace endpoints")
		}
		if err := r.edit(fields, nativeControl(controls, mode), frames.Bounds); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unsupported shot mode %q", mode)
	}
	return nativeLoRAs(controls, fields)
}

// Preserve the edit's nested controls. In particular a face redraw can omit
// the face image, and the client sends frames=0 to retain the source length.
func (r *nativeReferences) edit(fields map[string]json.RawMessage, edit workflowControl, frames *workflowControlBounds) error {
	if edit.Type != workflowControlObject {
		return errors.New("selected recipe takes no such edit")
	}
	var spec map[string]json.RawMessage
	if err := strictjson.DecodeBytes(fields[edit.Name], &spec); err != nil {
		return err
	}
	if err := r.bind(spec, nativeControl(edit.Fields, "source_video"), spec["source_video"], "video", "guide_video"); err != nil {
		return err
	}
	picture, role := "face_image", "identity_ref"
	if edit.Name == "range_patch" {
		picture, role = "fix_frame", "fix_frame"
		if err := r.document(spec, edit.Fields, "source_latent", "application/octet-stream"); err != nil {
			return err
		}
		first, firstErr := strconv.Atoi(string(spec["in_frame"]))
		last, lastErr := strconv.Atoi(string(spec["out_frame"]))
		exit, _, err := strictjson.String(spec["exit_mode"])
		// BookStudio's SnapRangeToH3Grid uses an exclusive end and a 17k+5 span.
		if firstErr != nil || lastErr != nil || err != nil || first < 0 || last <= first || frames == nil || frames.Step <= 0 ||
			last-first < frames.Step || (last-first)%frames.Step != frames.Default%frames.Step || exit != "keep_ending" && exit != "continue_to_end" {
			return errors.Join(firstErr, lastErr, err, errors.New("invalid shot range or exit mode"))
		}
	} else if raw := spec["strength"]; raw != nil {
		var strength float64
		if err := json.Unmarshal(raw, &strength); err != nil || strength <= 0 || strength > 1 {
			return errors.Join(err, errors.New("face strength must be in (0, 1]"))
		}
	}
	if raw := spec[picture]; raw != nil {
		if err := r.bind(spec, nativeControl(edit.Fields, picture), raw, "image", role); err != nil {
			return err
		}
	}
	raw, err := json.Marshal(spec)
	fields[edit.Name] = raw
	return err
}

// An installed turbo adapter is fixed at unit strength. An adjustable stack
// must name the exact choices the selected recipe offers, in request order.
func nativeLoRAs(controls []workflowControl, fields map[string]json.RawMessage) error {
	raw := fields["loras"]
	if raw == nil {
		return nil
	}
	var selections []struct {
		ID       string  `json:"id"`
		Strength float64 `json:"strength"`
	}
	if err := strictjson.DecodeBytes(raw, &selections); err != nil {
		return err
	}
	if len(selections) == 0 || len(selections) > 3 || fields["turbo_adapter"] != nil || fields["adapters"] != nil {
		return errors.New("expected one to three LoRAs and no other adapter selection")
	}
	delete(fields, "loras")
	if len(selections) == 1 && selections[0].Strength == 1 && slices.Contains(nativeControl(controls, "turbo_adapter").Choices, selections[0].ID) {
		value, err := json.Marshal(selections[0].ID)
		fields["turbo_adapter"] = value
		return err
	}
	stack := nativeControl(controls, "adapters")
	if stack.Item == nil {
		return errors.New("selected recipe has no adjustable adapters")
	}
	choices := nativeControl(stack.Item.Fields, "name").Choices
	var adapters []map[string]any
	for _, sel := range selections {
		if !slices.Contains(choices, sel.ID) || sel.Strength <= 0 {
			return fmt.Errorf("unavailable LoRA or invalid strength for %q", sel.ID)
		}
		adapters = append(adapters, map[string]any{"name": sel.ID, "strength": sel.Strength})
	}
	value, err := json.Marshal(adapters)
	fields["adapters"] = value
	return err
}
