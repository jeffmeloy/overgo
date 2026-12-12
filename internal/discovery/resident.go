package discovery

import (
	"context"
	"errors"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/fsatomic"
)

// IdentifyLoading is Identify for a model about to be loaded: the file it names is made resident in memory (resident)
// before it answers, so the load that follows reads it from memory. A remembered identity reads nothing of the file,
// and a load timed after it had read its weights from disk wherever earlier work had pushed them out: needle's load
// rose from 19 to 40 ms, Un-0's, timesfm's and seven more 1.4 to 2.3 times, once 793695fbd let the memo answer for
// the hash that had read them just before the load (resident-load). Whoever names a model to load it names it so;
// a judging that loads nothing (cmd/validate's consumedFiles) stays on Identify and reads nothing.
func (m *Memo) IdentifyLoading(ctx context.Context, path string, kind artifact.Kind) (artifact.ID, uint64, error) {
	id, size, err := m.Identify(ctx, path, kind)
	if err != nil {
		return id, size, err
	}
	return id, size, resident(path)
}

// ClaimLoading is Claim for a model about to be loaded: what it claims is made resident in memory (resident) before
// it answers, as IdentifyLoading's file is. A claim whose files cannot be read in is no claim, so its reader hashes the
// file and names what it cannot read.
func (m *Memo) ClaimLoading(path string) (artifact.ID, uint64, bool) {
	id, size, claimed := m.Claim(path)
	return id, size, claimed && resident(path) == nil
}

// resident makes the regular file at path resident in memory, or, for a directory, each regular file it holds, the
// files its signature covers (directorySignature), each by fsatomic.MakeResident: the pages of it the page cache lacks
// are read and discarded, so a file already resident costs a residency check alone (3 to 12 ms a GiB measured; reading it whole
// costs 28) and one that is not costs its read from disk once (155 to 210 ms a GiB here), as the hash it stands for
// did. A file larger than memory is read through once and keeps what memory holds of it, as after that hash.
func resident(path string) error {
	info, err := os.Stat(path)
	if err != nil || !info.IsDir() {
		return errors.Join(err, fsatomic.MakeResident(path))
	}
	entries, err := os.ReadDir(path)
	for _, entry := range entries {
		if entry.Type().IsRegular() {
			err = errors.Join(err, fsatomic.MakeResident(filepath.Join(path, entry.Name())))
		}
	}
	return err
}
