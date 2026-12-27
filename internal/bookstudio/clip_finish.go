package bookstudio

import (
	"context"
	"errors"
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
