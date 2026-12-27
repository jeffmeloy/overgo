package main

import (
	"cmp"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
)

type sealStatus struct {
	AgeSeconds float64 `json:"seal_age_seconds"`
	SameVolume bool    `json:"same_volume_as_store"`
}

func describeSeal(repository, backup string, seal overgodb.BackupSeal) (*sealStatus, error) {
	same, err := processcontrol.SameVolume(repository, backup)
	if err != nil {
		return nil, err
	}
	return &sealStatus{AgeSeconds: time.Since(seal.Modified).Seconds(), SameVolume: same}, nil
}

// leftover is one directory a store operation left behind: a store a swap
// superseded, or a sealed backup. A clone shares its blobs with the backup it
// came from by hard link, and a hard link is one of several equal names for
// the same bytes, so removing any leftover removes none of the blobs the store
// in service names. What a leftover is kept for is going back, which is why
// the newest of each kind is marked and the rest are not.
type leftover struct {
	*sealStatus
	Path     string    `json:"path"`
	Kind     string    `json:"kind"`
	Sequence uint64    `json:"sequence,omitzero"`
	Modified time.Time `json:"modified"`
	Packed   bool      `json:"packed"`
	Keep     bool      `json:"keep"`
}

const (
	leftoverSuperseded = "superseded-store"
	leftoverBackup     = "sealed-backup"
)

// listLeftovers reports the superseded stores beside the store in service and
// the sealed backups under the backup directory, newest first within each
// kind, marking the newest of each to keep. It removes nothing.
func listLeftovers(repository, backups string) ([]leftover, error) {
	superseded, err := filepath.Glob(filepath.Clean(repository) + ".superseded-*")
	if err != nil {
		return nil, err
	}
	sealed, err := filepath.Glob(filepath.Join(backups, "*"))
	if err != nil {
		return nil, err
	}
	var found []leftover
	for _, path := range slices.Concat(superseded, sealed) {
		info, err := os.Stat(path)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			continue
		}
		entry := leftover{Path: path, Kind: leftoverSuperseded, Modified: info.ModTime()}
		if filepath.Dir(path) == filepath.Clean(backups) {
			if strings.HasSuffix(path, ".partial") {
				continue
			}
			seal, err := overgodb.ReadBackupSeal(path)
			// A folder of the backups that holds no seal is no backup a restore reads, and is left as it lies.
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err != nil {
				return nil, err
			}
			entry.Kind, entry.Sequence, entry.Modified = leftoverBackup, seal.Sequence, seal.Modified
			entry.sealStatus, err = describeSeal(repository, path, seal)
			if err != nil {
				return nil, err
			}
		}
		_, packErr := os.Stat(filepath.Join(path, "blobs", "small.pack"))
		entry.Packed = packErr == nil
		found = append(found, entry)
	}
	slices.SortFunc(found, func(left, right leftover) int {
		return cmp.Or(cmp.Compare(left.Kind, right.Kind), cmp.Compare(right.Sequence, left.Sequence), right.Modified.Compare(left.Modified))
	})
	seen := map[string]bool{}
	for index := range found {
		found[index].Keep, seen[found[index].Kind] = !seen[found[index].Kind], true
	}
	return found, nil
}
