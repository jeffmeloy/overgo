package main

import (
	"context"
	"errors"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
)

func (o *evaluationTools) edits(ctx context.Context) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	if o.editForecasts != "" {
		store, err := overgodb.OpenReadOnly(roots.Store)
		if err != nil {
			return err
		}
		report, err := evaluation.ReadEditForecasts(ctx, store, o.editForecasts)
		if err = errors.Join(err, store.Close()); err != nil {
			return err
		}
		return clioptions.WriteJSON(os.Stdout, report)
	}
	var record interface {
		Record(context.Context, *overgodb.Store) (artifact.ID, error)
	}
	path := o.editForecast
	if path != "" {
		record = &evaluation.EditForecast{}
	} else {
		path, record = o.editVerdict, &evaluation.EditVerdict{}
	}
	if err := jsonfile.DecodeStrict(path, record); err != nil {
		return err
	}
	store, err := overgodb.OpenContext(ctx, roots.Store)
	if err != nil {
		return err
	}
	id, err := record.Record(ctx, store)
	if err = errors.Join(err, store.Close()); err != nil {
		return err
	}
	return clioptions.WriteJSON(os.Stdout, id)
}
