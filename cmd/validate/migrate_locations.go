package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
)

type locationMigrationSpec struct {
	Mappings []artifact.LegacyPathMapping `json:"mappings"`
	Write    bool                         `json:"write"`
}

type locationMigrationReport struct {
	Migrated   int      `json:"migrated"`
	Verified   int      `json:"verified"`
	Written    bool     `json:"written"`
	Changes    []string `json:"changes,omitempty"`
	Superseded []string `json:"superseded,omitempty"`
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
	return migrateLocations(ctx, roots, storeRoot, spec, catalogLimit, nil, output)
}

func migrateLocations(
	ctx context.Context,
	roots dataroot.Roots,
	storeRoot string,
	spec locationMigrationSpec,
	pageSize int,
	directoryWeights func(string) (artifact.ID, error),
	output io.Writer,
) error {
	var store *overgodb.Store
	var err error
	if spec.Write {
		store, err = overgodb.Open(storeRoot)
	} else {
		store, err = overgodb.OpenReadOnly(storeRoot)
	}
	if err != nil {
		return err
	}
	defer store.Close()

	if directoryWeights == nil {
		memo := discovery.LoadMemo(ctx, store)
		directoryWeights = func(path string) (artifact.ID, error) {
			return discovery.WeightsIdentity(path, memo)
		}
	}

	var descriptors []artifact.Descriptor
	query := overgodb.Query{MaxResults: pageSize, Projection: overgodb.ProjectArtifacts}
	for {
		queried, err := store.Query(ctx, query)
		if err != nil {
			return err
		}
		descriptors = append(descriptors, queried.Artifacts...)
		if query.Cursor = queried.Next; query.Cursor == nil {
			break
		}
	}

	// Collect all file/directory locations up front so an overwritten-in-place
	// historical artifact is distinguished from tampering or a bad mapping.
	allLocations := make([][]artifact.Location, len(descriptors))
	digestsAtPath := map[string]map[string]bool{}
	for i, descriptor := range descriptors {
		locations, err := store.RawLocations(ctx, descriptor.ID)
		if err != nil {
			return err
		}
		allLocations[i] = locations
		for _, loc := range locations {
			if loc.Kind != artifact.LocationFile && loc.Kind != artifact.LocationDirectory {
				continue
			}
			key := normalizedMigrationPath(loc.Value)
			if digestsAtPath[key] == nil {
				digestsAtPath[key] = map[string]bool{}
			}
			digestsAtPath[key][loc.Artifact.DigestHex()] = true
		}
	}

	fileDigestCache := map[string]string{}
	addedLocations := map[artifact.Location]bool{}
	removedLocations := map[artifact.Location]bool{}
	var report locationMigrationReport
	var events []artifact.LocationEvent
	for _, locations := range allLocations {
		existing := make(map[artifact.Location]bool, len(locations))
		for _, loc := range locations {
			existing[loc] = true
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
			target, superseded, ok, err := migratedTargetLocation(roots, loc, spec.Mappings, directoryWeights, digestsAtPath, fileDigestCache)
			if err != nil {
				return err
			}
			if superseded {
				report.Superseded = append(report.Superseded, fmt.Sprintf("%s (%s): %s", loc.Artifact, loc.Kind, loc.Value))
				continue
			}
			if !ok || target == loc {
				continue
			}
			report.Migrated++
			report.Changes = append(report.Changes, fmt.Sprintf("%s (%s -> %s): %s -> %s", loc.Artifact, loc.Kind, target.Kind, loc.Value, target.Value))
			if !existing[target] && !addedLocations[target] {
				addedLocations[target] = true
				events = append(events, artifact.LocationEvent{Location: target, Action: artifact.LocationAdd})
			}
			if !removedLocations[loc] {
				removedLocations[loc] = true
				events = append(events, artifact.LocationEvent{Location: loc, Action: artifact.LocationRemove})
			}
		}
	}
	if spec.Write && len(events) > 0 {
		sorted := slices.Clone(report.Changes)
		slices.Sort(sorted)
		digest := sha256.Sum256([]byte(strings.Join(sorted, "\n")))
		if _, err := store.Commit(ctx, artifact.Batch{
			Key:       "validate/migrate-locations/" + hex.EncodeToString(digest[:8]),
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

func normalizedMigrationPath(raw string) string {
	return strings.ToLower(strings.TrimRight(artifact.NormalizeSlashes(strings.TrimSpace(raw)), "/"))
}

func migratedTargetLocation(
	roots dataroot.Roots,
	loc artifact.Location,
	mappings []artifact.LegacyPathMapping,
	directoryWeights func(string) (artifact.ID, error),
	digestsAtPath map[string]map[string]bool,
	fileDigestCache map[string]string,
) (artifact.Location, bool, bool, error) {
	managed, matched := artifact.MapLegacyPath(loc.Value, mappings)
	mappedLegacy := matched
	if !matched {
		managed, matched = artifact.EncodeManagedLocation(roots, loc.Value)
	}
	if !matched {
		return artifact.Location{}, false, false, nil
	}
	resolved, err := managed.Resolve(roots)
	if err != nil {
		return artifact.Location{}, false, false, fmt.Errorf("validate: migrate %q: %w", loc.Value, err)
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return artifact.Location{}, false, false, fmt.Errorf("validate: inspect migrated location %q -> %q: %w", loc.Value, resolved, err)
	}
	if info.IsDir() {
		if loc.Kind == artifact.LocationDirectory {
			target := artifact.Location{Artifact: loc.Artifact, Kind: artifact.LocationDirectory, Value: managed.String()}
			return target, false, true, target.Validate()
		}
		target, dirErr := migrateDirectoryViewLocation(loc, managed, resolved, directoryWeights)
		if dirErr != nil {
			return artifact.Location{}, false, false, dirErr
		}
		return target, false, true, nil
	}
	if loc.Kind != artifact.LocationFile {
		return artifact.Location{}, false, false, fmt.Errorf("validate: migrated location %q -> %q kind differs from %s", loc.Value, resolved, loc.Kind)
	}
	actualDigest, cached := fileDigestCache[resolved]
	if !cached {
		if mappedLegacy {
			if migrated, migErr := artifact.MigrateLegacyLocation(roots, loc, mappings); migErr == nil {
				fileDigestCache[resolved] = loc.Artifact.DigestHex()
				return migrated, false, true, nil
			}
		}
		actualID, idErr := artifact.IdentifyFile(loc.Artifact.Kind(), resolved)
		if idErr != nil {
			return artifact.Location{}, false, false, fmt.Errorf("validate: verify migrated location %q -> %q: %w", loc.Value, resolved, idErr)
		}
		actualDigest = actualID.DigestHex()
		fileDigestCache[resolved] = actualDigest
	}
	if actualDigest != loc.Artifact.DigestHex() {
		if digestsAtPath[normalizedMigrationPath(loc.Value)][actualDigest] {
			return artifact.Location{}, true, false, nil
		}
		return artifact.Location{}, false, false, fmt.Errorf("validate: migrated location %q -> %q identity mismatch: have %s want %s", loc.Value, resolved, actualDigest, loc.Artifact.DigestHex())
	}
	if mappedLegacy {
		target := artifact.Location{Artifact: loc.Artifact, Kind: artifact.LocationFile, Value: managed.String()}
		return target, false, true, target.Validate()
	}
	portable, err := artifact.CanonicalManagedLocation(roots, loc.Artifact, loc.Kind, loc.Value)
	return portable, false, err == nil, err
}

func migrateDirectoryViewLocation(
	loc artifact.Location,
	managed artifact.ManagedLocation,
	resolved string,
	directoryWeights func(string) (artifact.ID, error),
) (artifact.Location, error) {
	if loc.Artifact.Kind() != artifact.KindModel && loc.Artifact.Kind() != artifact.KindTensorSet {
		return artifact.Location{}, fmt.Errorf("validate: migrated location %q -> %q kind differs from %s", loc.Value, resolved, loc.Kind)
	}
	actualID, err := directoryWeights(resolved)
	if err != nil {
		return artifact.Location{}, fmt.Errorf("validate: verify migrated directory view %q -> %q: %w", loc.Value, resolved, err)
	}
	if actualID.DigestHex() != loc.Artifact.DigestHex() {
		return artifact.Location{}, fmt.Errorf("validate: migrated directory view %q -> %q identity mismatch: have %s want %s", loc.Value, resolved, actualID, loc.Artifact)
	}
	target := artifact.Location{Artifact: loc.Artifact, Kind: artifact.LocationDirectory, Value: managed.String()}
	if err := target.Validate(); err != nil {
		return artifact.Location{}, err
	}
	return target, nil
}
