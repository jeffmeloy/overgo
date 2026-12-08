package plan

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// externalDataTrees are the subdirectories under OVERGO_DATA_ROOT whose files
// model and integration tests read. Mutable runtime output directories
// (scratch, scorecards, experiments, overgodb-store logs) are excluded so
// recording a measurement does not invalidate unchanged model test passes.
var externalDataTrees = []string{"models", "datasets", "references", "checkpoints", "fixtures"}

// externalDataFiles are individual configuration files under OVERGO_DATA_ROOT
// whose contents affect external data resolution.
var externalDataFiles = []string{
	"overgodb-store/location-roots.json",
	"transcription_policy.json",
}

// DataDigest returns a deterministic content-and-metadata fingerprint of the
// external data root at base (OVERGO_DATA_ROOT) so recorded test passes
// invalidate whenever an external model, dataset, reference, checkpoint, or
// fixture file is added, removed, resized, or modified (SQA-315, SQA-631).
// Returns "" when base is empty or does not exist.
func DataDigest(base string) (string, error) {
	base = strings.TrimSpace(base)
	if base == "" {
		return "", nil
	}
	info, err := os.Stat(base)
	if errors.Is(err, fs.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", nil
	}
	var entries []string
	for _, tree := range externalDataTrees {
		root := filepath.Join(base, tree)
		if _, err := os.Stat(root); errors.Is(err, fs.ErrNotExist) {
			continue
		} else if err != nil {
			return "", err
		}
		err := filepath.WalkDir(root, func(full string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				if errors.Is(walkErr, fs.ErrNotExist) {
					return nil
				}
				return walkErr
			}
			if entry.IsDir() {
				return nil
			}
			st, err := entry.Info()
			if err != nil {
				if errors.Is(err, fs.ErrNotExist) {
					return nil
				}
				return err
			}
			rel, err := filepath.Rel(base, full)
			if err != nil {
				return err
			}
			entries = append(entries, filepath.ToSlash(rel)+"\x00"+strconv.FormatInt(st.Size(), 10)+"\x00"+strconv.FormatInt(st.ModTime().UnixNano(), 10))
			return nil
		})
		if err != nil {
			return "", err
		}
	}
	slices.Sort(entries)
	hasher := sha256.New()
	for _, entry := range entries {
		hasher.Write([]byte(entry))
		hasher.Write([]byte{'\n'})
	}
	for _, rel := range externalDataFiles {
		data, err := os.ReadFile(filepath.Join(base, filepath.FromSlash(rel)))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		hasher.Write([]byte("file:" + rel + "\x00"))
		hasher.Write(data)
		hasher.Write([]byte{'\n'})
	}
	return "sha256:" + hex.EncodeToString(hasher.Sum(nil)), nil
}

// CurrentDataDigest returns DataDigest for the process's OVERGO_DATA_ROOT: none where it is unset or absent, and an
// error where it is there and cannot be read. An unreadable root had read as none, which the one rule takes as no data
// to compare, so every pass kept at any data stayed current (implicit-invariants).
func CurrentDataDigest() (string, error) {
	return DataDigest(os.Getenv("OVERGO_DATA_ROOT"))
}
