package plan

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/dataroot"
)

// DataDigest returns a deterministic content-and-metadata fingerprint of the
// external data root at base (OVERGO_DATA_ROOT) so recorded test passes
// invalidate whenever a file of the data root's inputs (dataroot.Inputs: its
// models, datasets, references, checkpoints, libraries and runtimes, by size and
// time, and its files, by content) is added, removed, resized, or modified
// (SQA-315, SQA-631, SQA-734). What runs write there, the store, scratch,
// scorecards and experiments, is none, so recording a measurement does not
// invalidate unchanged model test passes. Returns "" when base is empty or does
// not exist.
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
	trees, files := dataroot.Inputs()
	var entries []string
	for _, tree := range trees {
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
	for _, rel := range files {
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
	base := os.Getenv(dataroot.Env)
	// An untagged test may not digest the live data root (dataroot.Admit, SQA-725).
	if err := dataroot.Admit(base); err != nil {
		return "", err
	}
	return DataDigest(base)
}

// IsDataRead says path, absolute, is a file or folder of the data root at base that a test's pass depends on: under one
// of its input trees or one of its input files (dataroot.Inputs); a test's scratch, the store and what the system holds
// are none.
func IsDataRead(base, path string) bool {
	if base == "" {
		return false
	}
	relative, err := filepath.Rel(filepath.Clean(base), filepath.Clean(path))
	if err != nil || relative == "." || strings.HasPrefix(relative, "..") {
		return false
	}
	relative = filepath.ToSlash(relative)
	top, _, _ := strings.Cut(relative, "/")
	trees, files := dataroot.Inputs()
	return slices.Contains(trees, top) || slices.Contains(files, relative)
}

// DataReadDigest is what a pass that opened path, absolute, holds it by: a file by its size and time, as DataDigest
// holds the whole root, so a check reads none of its content; a folder, which the test listed, by its listing, each
// entry by its name, size and time; "absent" where nothing is there; and the error where the path cannot be read, which
// no kept digest equals. A file's content had been hashed, and each new process hashed again what it read, hundreds of
// gigabytes of models a run (SQA-718). A path the test only looked at is held by LookedReadDigest.
func DataReadDigest(path string) string { return readDigest(path, true) }

// LookedDirectory is what a pass holds a folder by that its test only looked at (stat, lstat), never opening or listing
// it: that it is a folder, whatever it holds, as go test's cache keys a test on a folder's listing only where the test
// opened it (SQA-745: the models folder, stat'd on the way to one model's files, had been held by its listing, and 318
// of 462 real-model tests were owed a rerun by any model added beside theirs).
const LookedDirectory = "dir"

// LookedReadDigest is what a pass that only looked at path, absolute, holds it by: a folder as one (LookedDirectory),
// and a file, an absent path or an unreadable one as DataReadDigest holds it.
func LookedReadDigest(path string) string { return readDigest(path, false) }

// HeldReadDigest is path's digest now, read as the pass that kept held read it: a folder it only looked at as one
// (LookedReadDigest), and any other path as it was opened (DataReadDigest), so a folder kept by its listing, as a pass
// kept before SQA-745 did, holds by it still.
func HeldReadDigest(path, held string) string { return readDigest(path, held != LookedDirectory) }

// readDigest is what a pass holds path by, a folder by its listing where the test listed it and as a folder where it
// only looked at it.
func readDigest(path string, listed bool) string {
	info, err := os.Stat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return "absent"
	}
	if err != nil {
		return "unreadable: " + err.Error()
	}
	if !info.IsDir() {
		return fmt.Sprintf("file:%d:%d", info.Size(), info.ModTime().UnixNano())
	}
	if !listed {
		return LookedDirectory
	}
	entries, err := os.ReadDir(path)
	if err != nil {
		return "unreadable: " + err.Error()
	}
	hasher := sha256.New()
	for _, entry := range entries {
		if entryInfo, err := entry.Info(); err == nil {
			fmt.Fprintf(hasher, "%s\x00%d\x00%d\n", entry.Name(), entryInfo.Size(), entryInfo.ModTime().UnixNano())
		}
	}
	return "listing:" + hex.EncodeToString(hasher.Sum(nil))
}
