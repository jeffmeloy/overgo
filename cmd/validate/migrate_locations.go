package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
)

type locationMigrationSpec struct {
	Mappings []artifact.LegacyPathMapping `json:"mappings"`
	Write    bool                         `json:"write"`
}

type locationMigrationReport struct {
	Migrated int      `json:"migrated"`
	Verified int      `json:"verified"`
	Written  bool     `json:"written"`
	Changes  []string `json:"changes,omitempty"`
}

func runMigrateLocations(ctx context.Context, root, repositoryFlag, specPath string, output io.Writer) error {
	var spec locationMigrationSpec
	if err := jsonfile.DecodeStrict(specPath, &spec); err != nil {
		return fmt.Errorf("validate: read location migration spec: %w", err)
	}
	roots, err := dataroot.Resolve(root)
	if err != nil {
		return err
	}
	storeRoot, err := dataroot.StoreRoot(repositoryFlag)
	if err != nil {
		return err
	}
	var store *overgodb.Store
	if spec.Write {
		store, err = overgodb.Open(storeRoot)
	} else {
		store, err = overgodb.OpenReadOnly(storeRoot)
	}
	if err != nil {
		return err
	}
	defer store.Close()

	queried, err := store.Query(ctx, overgodb.Query{MaxResults: catalogLimit, Projection: overgodb.ProjectArtifacts})
	if err != nil {
		return err
	}
	if queried.Truncated {
		return errors.New("validate: artifact query truncated during location migration")
	}

	var report locationMigrationReport
	var events []artifact.LocationEvent
	for _, descriptor := range queried.Artifacts {
		locations, err := store.Locations(ctx, descriptor.ID)
		if err != nil {
			return err
		}
		for _, loc := range locations {
			if loc.Kind != artifact.LocationFile && loc.Kind != artifact.LocationDirectory {
				continue
			}
			if _, ok := artifact.ParseManagedLocation(loc.Value); ok {
				if _, err := artifact.ResolveRecordedLocation(roots, loc.Value); err != nil {
					return err
				}
				report.Verified++
				continue
			}
			var target artifact.Location
			if _, ok := artifact.MapLegacyPath(loc.Value, spec.Mappings); ok {
				migrated, err := artifact.MigrateLegacyLocation(roots, loc, spec.Mappings)
				if err != nil {
					return err
				}
				target = migrated
			} else if _, ok := artifact.EncodeManagedLocation(roots, loc.Value); ok {
				portable, err := artifact.CanonicalManagedLocation(roots, loc.Artifact, loc.Kind, loc.Value)
				if err != nil {
					return err
				}
				target = portable
			} else {
				continue
			}
			if target.Value == loc.Value {
				continue
			}
			report.Migrated++
			report.Changes = append(report.Changes, fmt.Sprintf("%s: %s -> %s", loc.Artifact, loc.Value, target.Value))
			events = append(events,
				artifact.LocationEvent{Location: target, Action: artifact.LocationAdd},
				artifact.LocationEvent{Location: loc, Action: artifact.LocationRemove},
			)
		}
	}
	if spec.Write && len(events) > 0 {
		if _, err := store.Commit(ctx, artifact.Batch{
			Key:       "validate/migrate-locations",
			Locations: events,
		}); err != nil {
			return err
		}
		report.Written = true
	}
	encoded, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(output, string(encoded))
	return err
}
