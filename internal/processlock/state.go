package processlock

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
)

const (
	// stateDirectoryMode keeps a checkout's process state private to its owner.
	stateDirectoryMode fs.FileMode = 0o700
	// stateIgnoreRule makes the state directory ignore everything in it, itself included (StateIgnore).
	stateIgnoreRule = "*\n"
)

// ensureStateDirectory creates the state directory of the checkout at root
// on first use, as every writer's StateEntry.Place does. The directory
// ignores itself: a checkout of a commit older than the directory, or a
// repository with an ignore file of its own, must not see a lock as an
// untracked change, so no ignore file outside the directory is relied on.
func ensureStateDirectory(root string) error {
	directory := filepath.Join(root, StateDirectory)
	if err := os.MkdirAll(directory, stateDirectoryMode); err != nil {
		return fmt.Errorf("process state: create directory: %w", err)
	}
	ignore := StateIgnore.Path(root)
	if _, placed, err := pathidentity.PresentLink(ignore); placed || err != nil {
		return err
	}
	err := placeIgnoreRule(directory, ignore)
	if err == nil {
		return nil
	}
	// Another process racing to the same first use may have placed the rule.
	if _, placed, statErr := pathidentity.PresentLink(ignore); placed || statErr != nil {
		return statErr
	}
	return fmt.Errorf("process state: write ignore rule: %w", err)
}

// placeIgnoreRule stages the rule and renames it into place, so git never
// reads a rule file that is half written.
func placeIgnoreRule(directory, ignore string) error {
	staged, err := os.CreateTemp(directory, pendingIgnore.Name("*"))
	if err != nil {
		return err
	}
	_, err = staged.WriteString(stateIgnoreRule)
	if err = errors.Join(err, staged.Close()); err != nil {
		return errors.Join(err, os.Remove(staged.Name()))
	}
	if err := os.Rename(staged.Name(), ignore); err != nil {
		return errors.Join(err, os.Remove(staged.Name()))
	}
	return nil
}

// Trunk is the trunk's checkout of a repository (gitauthority.TrunkCheckout), the one home of what its landings, lanes
// and loop keep (TrunkEntry). Only TrunkOf and RepositoryTrunkOf make one, so a path of such state is never built from
// the directory a process happens to stand in.
type Trunk struct{ checkout string }

// TrunkOf resolves the trunk's checkout of the repository root is a checkout of; outside a repository, root is its own.
func TrunkOf(ctx context.Context, root string) (Trunk, error) {
	repository, err := RepositoryTrunkOf(ctx, root)
	if err != nil {
		return Trunk{}, err
	}
	checkout, err := filepath.Abs(cmp.Or(repository.Checkout(), root))
	return Trunk{checkout: checkout}, err
}

// RepositoryTrunkOf resolves the trunk's checkout of the repository root is a checkout of, as TrunkOf does, and none
// outside a repository: the zero Trunk, whose Checkout is empty, for a run that keeps no record of its tests there, as
// a validate run outside one keeps none.
func RepositoryTrunkOf(ctx context.Context, root string) (Trunk, error) {
	// Fixtures keep records only in their own checkout. A bare scratch
	// folder can be nested in a developer's repository through TMPDIR.
	// Both ordinary and linked fixture checkouts have their own .git entry.
	if testing.Testing() {
		if _, err := os.Lstat(filepath.Join(root, ".git")); errors.Is(err, fs.ErrNotExist) {
			return Trunk{}, nil
		} else if err != nil {
			return Trunk{}, err
		}
	}
	checkout, err := gitauthority.TrunkCheckout(ctx, root)
	if err != nil || checkout == "" {
		return Trunk{}, err
	}
	checkout, err = filepath.Abs(checkout)
	return Trunk{checkout: checkout}, err
}

// Checkout is the directory of the trunk's checkout.
func (trunk Trunk) Checkout() string { return trunk.checkout }
