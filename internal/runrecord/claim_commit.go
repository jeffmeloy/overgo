package runrecord

import (
	"context"
	"errors"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/pathidentity"
)

// CommitVerificationClaim lands one verification record with everything
// its claims stand on: the evidence document commits by content when
// the store does not already hold it, and the weights file registers
// with its on-disk location when the model is new to the store. Every
// claim path -- the compatibility CLI, the benchmark publisher --
// shares this landing so a claim can never reference evidence or a
// model the store cannot produce.
func CommitVerificationClaim(
	ctx context.Context,
	store artifact.Repository,
	record ModelVerification,
	evidenceData []byte,
	evidence artifact.ID,
	modelFile string,
) error {
	if len(record.Claims) == 0 {
		return errors.New("run record: verification record carries no claims")
	}
	batch, err := record.Batch("verification/" + record.ID.String())
	if err != nil {
		return err
	}
	if _, ok, err := artifact.ReadContent(ctx, store, evidence); err != nil {
		return err
	} else if !ok {
		batch.Contents = append(batch.Contents, artifact.Content{
			Descriptor: artifact.Descriptor{ID: evidence, Size: uint64(len(evidenceData))}, Data: evidenceData,
		})
	}
	if _, ok, err := store.Artifact(ctx, record.Model); err != nil {
		return err
	} else if !ok {
		var loc artifact.Location
		var size uint64
		if managed, ok := artifact.ParseManagedLocation(modelFile); ok {
			loc = artifact.Location{Artifact: record.Model, Kind: artifact.LocationFile, Value: managed.String()}
			if provider, hasRoots := store.(artifact.DataRootProvider); hasRoots {
				resolved, err := managed.Resolve(provider.DataRoots())
				if err != nil {
					return err
				}
				// A managed file this machine does not hold keeps no size.
				info, held, err := pathidentity.Present(resolved)
				if err != nil {
					return err
				}
				if held {
					size = uint64(info.Size())
					if info.IsDir() {
						loc.Kind = artifact.LocationDirectory
					}
				}
			}
		} else {
			info, err := os.Stat(modelFile)
			if err != nil {
				return err
			}
			size = uint64(info.Size())
			kind := artifact.LocationFile
			if info.IsDir() {
				kind = artifact.LocationDirectory
			}
			loc, err = artifact.CanonicalManagedFor(store, record.Model, kind, modelFile)
			if err != nil {
				return err
			}
		}
		batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: record.Model, Size: size})
		batch.Locations = append(batch.Locations, artifact.LocationEvent{
			Location: loc,
			Action:   artifact.LocationAdd,
		})
	}
	_, err = store.Commit(ctx, batch)
	return err
}
