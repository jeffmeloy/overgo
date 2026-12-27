package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"reflect"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// A finish lives beside its source. Neither selecting a preview nor exporting
// replaces the take whose continuation uses the model's original latent tail.
type clipExport struct {
	Request  media.ClipEnhancement `json:"request"`
	Encoding media.Encoding        `json:"encoding"`
	Clip     artifact.ID           `json:"clip"`
	FPS      int                   `json:"fps"`
	Frames   int                   `json:"frames"`
}

var clipExportRecord = artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/clip-export/v1"}

func (st *Studio) finishClip(ctx context.Context, ask media.ClipEnhancement) (clipExport, error) {
	var result clipExport
	if st.FinishClip == nil {
		return result, errors.New("video finishing is unavailable on this server")
	}
	if !ask.Source.Valid() || ask.Source.Kind() != artifact.KindFile && ask.Source.Kind() != artifact.KindOutput {
		return result, errors.New("choose a saved MP4")
	}
	data, kind, err := st.file(ctx, ask.Source)
	if err != nil {
		return result, err
	}
	if kind != media.MP4MediaType {
		return result, errors.New("choose a saved MP4")
	}
	shape, err := media.MP4FrameGrid(data)
	if err != nil {
		return result, err
	}
	count := shape.Frames
	if ask.From != 0 || ask.To != 0 {
		if ask.From < 0 || ask.To <= ask.From || ask.To > count {
			return result, errors.New("choose a preview range within the clip")
		}
		count = ask.To - ask.From
	}
	identity, render, err := st.FinishClip(ctx, ask, shape.FPS)
	if err != nil {
		return result, err
	}
	if identity.Finish == nil || !identity.Tool.Valid() || render == nil {
		return result, errors.New("video finish is missing its encoder or effects")
	}
	key, err := digest(clipExportRecord.Schema, ask, identity)
	if err != nil {
		return result, err
	}
	alias := "bookstudio/clip-export/" + key
	known, found, err := st.Store.ResolveAlias(ctx, alias)
	if err != nil {
		return result, err
	}
	if found {
		record, err := artifact.RequireJSON[clipExport](ctx, st.Store, clipExportRecord, known)
		if err != nil {
			return result, err
		}
		if record.Request != ask || record.Encoding.Tool != identity.Tool || !reflect.DeepEqual(record.Encoding.Finish, identity.Finish) || record.Frames != count || record.FPS != shape.FPS {
			return result, errors.New("saved clip export disagrees with its request")
		}
		ok, err := st.Store.HasContent(ctx, record.Clip)
		if err != nil || !ok {
			return result, errors.Join(err, errors.New("saved clip export is missing"))
		}
		return record, nil
	}
	finished, encoding, err := render(data)
	if err != nil {
		return result, err
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if encoding.Tool != identity.Tool || !reflect.DeepEqual(encoding.Finish, identity.Finish) {
		return result, errors.New("video effects or encoder changed during export")
	}
	grid, err := media.MP4FrameGrid(finished)
	if err != nil || grid.Frames != count || grid.FPS != shape.FPS {
		return result, errors.Join(err, errors.New("video finish changed the frame count or frame rate"))
	}
	file, err := st.attachment(ctx, finished, media.MP4MediaType)
	if err != nil {
		return result, err
	}
	clip := file.Descriptor.ID
	result = clipExport{Request: ask, Encoding: encoding, Clip: clip, FPS: shape.FPS, Frames: count}
	record, err := artifact.JSONContent(clipExportRecord, result)
	if err != nil {
		return result, err
	}
	return result, st.publishFinish(ctx, alias, ask.Source, file, record)
}

func (st *Studio) publishFinish(ctx context.Context, alias string, source artifact.ID, file, record artifact.Content) error {
	id, output := record.Descriptor.ID, file.Descriptor.ID
	links := artifact.UniqueDependencyLineage(id, output, source)
	if output != source {
		links = append(links, artifact.Lineage{Child: output, Parent: source, Relation: artifact.RelationDerivedFrom})
	}
	batch, err := artifact.NewDocumentBatch(alias, []artifact.Content{file, record}, links, []artifact.AliasBinding{artifact.AliasMove(alias, id, artifact.ID{})})
	if err != nil {
		return err
	}
	_, err = artifact.Publish(ctx, st.Store, batch)
	return err
}

// OutputFinish applies to the approved picture of each timeline occurrence.
// The original clip still supplies its sound, timing and subtitle cues.
type OutputFinish struct {
	Default string            `json:"default" says:"none, denoise, deblur, rtx-2 or vsr-2."`
	Shots   map[string]string `json:"shots,omitzero" says:"Override the default by timeline shot. Use none to leave a take untouched."`
}

func finishPreset(name string) (media.ClipEnhancement, error) {
	switch name {
	case "none":
		return media.ClipEnhancement{}, nil
	case "denoise":
		return media.ClipEnhancement{Denoise: 2}, nil
	case "deblur":
		return media.ClipEnhancement{Deblur: 2}, nil
	case "rtx-2":
		return media.ClipEnhancement{Upscale: 2, UpscaleLevel: "clean-high"}, nil
	case "vsr-2":
		return media.ClipEnhancement{VideoSR: 2}, nil
	default:
		return media.ClipEnhancement{}, errors.New("choose an available output finish")
	}
}

func (f *OutputFinish) check(screens []Screen) error {
	if _, err := finishPreset(f.Default); err != nil {
		return err
	}
	known := make(map[string]bool)
	for _, s := range screens {
		if s.Clip.Valid() {
			known[s.Shot] = true
		}
	}
	for shot, name := range f.Shots {
		if !known[shot] {
			return fmt.Errorf("no video take for shot %s", shot)
		}
		if _, err := finishPreset(name); err != nil {
			return err
		}
	}
	return nil
}

// Both the source and its export are parents of the immutable receipt.
// Only its output should be protected from a second round of processing.
func (st *Studio) alreadyFinished(ctx context.Context, source artifact.ID) (bool, error) {
	links, err := st.Store.Children(ctx, source)
	if err != nil {
		return false, err
	}
	for _, link := range links {
		if link.Child.Kind() != artifact.KindCheckpoint {
			continue
		}
		d, found, err := st.Store.Artifact(ctx, link.Child)
		if err != nil {
			return false, err
		}
		if !found || d.Schema != clipExportRecord.Schema {
			continue
		}
		record, err := artifact.RequireJSON[clipExport](ctx, st.Store, clipExportRecord, link.Child)
		if err != nil {
			return false, err
		}
		if record.Clip == source && record.Request.Source != source {
			return true, nil
		}
	}
	return false, nil
}

// Render full takes once, even for a selection. Adjacent ranges, held
// frames and a resumed final export reuse the same temporal context.
func (st *Studio) finishOutput(ctx context.Context, r *rendition, say func(string)) error {
	done := make(map[media.ClipEnhancement]artifact.ID)
	apply := func(shot string, source artifact.ID, target *artifact.ID) error {
		if shot == "" || !source.Valid() {
			return nil
		}
		name := cmp.Or(r.Finish.Shots[shot], r.Finish.Default)
		if name == "none" {
			return nil
		}
		ask, err := finishPreset(name)
		if err != nil {
			return err
		}
		ask.Source = source
		if id, ok := done[ask]; ok {
			*target = id
			return nil
		}
		used, err := st.alreadyFinished(ctx, source)
		if err != nil {
			return err
		}
		if used {
			say("Kept finished take " + shot)
			done[ask] = source
			return nil
		}
		say("Finishing take " + shot)
		export, err := st.finishClip(ctx, ask)
		if err != nil {
			return fmt.Errorf("shot %s: %w", shot, err)
		}
		done[ask], *target = export.Clip, export.Clip
		return nil
	}
	for _, p := range r.chapters {
		for i := range p.shots {
			s := &p.shots[i]
			if p.shows(*s) {
				source := s.picture
				if !source.Valid() {
					source = s.clip
				}
				if err := apply(s.id, source, &s.picture); err != nil {
					return err
				}
			}
		}
	}
	for i := range r.pictures {
		p := &r.pictures[i]
		for _, l := range []*layer{&p.base, &p.speaker} {
			if err := apply(l.shot, l.file, &l.file); err != nil {
				return err
			}
		}
	}
	return nil
}
