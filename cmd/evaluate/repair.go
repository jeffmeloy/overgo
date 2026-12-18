package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
	"overgo/internal/pilot"
	"overgo/internal/runrecord"
)

func repairPanel(ctx context.Context, through, replay string) (err error) {
	var receipt artifact.ID
	if replay != "" {
		receipt, err = artifact.ParseID(replay)
		if err != nil || receipt.Kind() != artifact.KindEvidence {
			return errors.New("evaluate: expected repair evidence ID")
		}
	} else if !gitauthority.ValidObjectID(through) {
		return errors.New("evaluate: expected full history commit")
	}
	build, err := runrecord.ExecutableCodeCommit(".")
	if err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	summary, err := pilot.FreezeRepairs(ctx, store, ".", through, build, receipt)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(summary)
}
