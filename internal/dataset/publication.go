package dataset

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/fsatomic"
)

// PublishGeneration publishes the files populate writes as one generation of the dataset name under root, with the
// declared primary modality. A generation is a directory of root/name named by the identity of its inventory, so
// two sources published under one name are two directories and two versions, never one folder of both, and no file
// a version lists is written again.
//
// populate writes into a hidden stage under root/name; the stage becomes the generation by one rename, and only
// then is the version registered, the name's alias moving in the store's batch against the version it resolved to.
// An interruption at any step before that commit leaves the name resolving to the version it did, every file of it
// as it was. A generation already on disk, from an earlier publish or an interrupted one, is kept as it stands and
// reused, refused unless its files are exactly the stage's; republishing the generation the name resolves to
// changes nothing. No generation is removed: the one the name resolved to stays readable through its version.
func PublishGeneration(ctx context.Context, repository artifact.Repository, name, root, modality string, populate func(stage string) error) (RegisteredDataset, error) {
	if err := fsatomic.PathComponent(name); err != nil {
		return RegisteredDataset{}, fmt.Errorf("dataset: name %w", err)
	}
	folder, err := filepath.Abs(filepath.Join(root, name))
	if err != nil {
		return RegisteredDataset{}, err
	}
	if err := os.MkdirAll(folder, fsatomic.DirectoryMode); err != nil {
		return RegisteredDataset{}, err
	}
	stage, err := os.MkdirTemp(folder, ".stage-")
	if err != nil {
		return RegisteredDataset{}, err
	}
	// Once renamed the stage is gone and removing it removes nothing.
	defer os.RemoveAll(stage)
	if err := errors.Join(os.Chmod(stage, fsatomic.DirectoryMode), populate(stage)); err != nil {
		return RegisteredDataset{}, err
	}
	inventory, formats, totalBytes, err := directoryInventory(stage)
	if err != nil {
		return RegisteredDataset{}, err
	}
	generation := filepath.Join(folder, inventory.ID.DigestHex())
	if err := fsatomic.Replace(stage, generation); errors.Is(err, fs.ErrExist) {
		held, _, _, err := directoryInventory(generation)
		if err != nil {
			return RegisteredDataset{}, err
		}
		if held.ID != inventory.ID {
			return RegisteredDataset{}, fmt.Errorf("dataset: %s holds other files than the generation it is named for; nothing was published", generation)
		}
	} else if err != nil {
		return RegisteredDataset{}, err
	}
	return registerInventory(ctx, repository, name, generation, inventory, formats, totalBytes, modality)
}
