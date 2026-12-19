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
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	var summary pilot.RepairSummary
	if receipt.Valid() {
		summary, err = pilot.ReplayRepairs(ctx, store, ".", receipt)
	} else {
		build, buildErr := runrecord.ExecutableCodeCommit(".")
		if buildErr != nil {
			return buildErr
		}
		summary, err = pilot.FreezeRepairs(ctx, store, ".", through, build)
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(summary)
}
