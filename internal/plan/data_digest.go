package plan

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/elf"
	"encoding/hex"
	"errors"
	"fmt"
	"hash"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/fsatomic"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
)

// DataDigest returns a deterministic content-and-metadata fingerprint of the
// external data root at base (OVERGO_DATA_ROOT) so recorded test passes
// invalidate whenever a file of the data root's inputs (dataroot.Inputs: its
// models, datasets, references, checkpoints, libraries and runtimes, by file version, and its files, by content) is added, removed, resized, or modified
// (SQA-315, SQA-631, SQA-734). What runs write there, the store, scratch,
// scorecards and experiments, is none, so recording a measurement does not
// invalidate unchanged model test passes; nor is a checkout's administration
// under the trees (dataroot.WalkData), which a fetch changes and no reader
// reads (SQA-752). Returns "" when base is empty or does not exist.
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
		held, err := treeEntries(base, tree, nil)
		if err != nil {
			return "", err
		}
		entries = append(entries, held...)
	}
	hasher := entriesHasher(entries)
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

// TreeDigest is what DataDigest holds the data root at base's input tree by, alone: each file under it, a checkout's
// administration left out, by its name and file version, so a file added, removed, resized or modified under it changes
// it and one under another tree does not. A cycle's cell is held by each tree its binding does not judge itself
// (cmd/validate's cellCredit), where it had been held by the whole data root (SQA-757).
func TreeDigest(base, tree string) (string, error) {
	return treeDigest(base, tree, nil)
}

func treeDigest(base, tree string, prior *time.Time) (string, error) {
	entries, err := treeEntries(base, tree, prior)
	if err != nil {
		return "", err
	}
	return "sha256:" + hex.EncodeToString(entriesHasher(entries).Sum(nil)), nil
}

// treeEntries are the files under the data root at base's tree, its checkout's administration left out
// (dataroot.IsAdmin), each by its slash-separated name under base and file version; none where the tree is absent, or
// for a file gone while it is walked. Links are followed (pathidentity.WalkFiles): a linked file is held by the size
// and time of the file it names, a linked folder by every file under it, named under the link, and a link that names
// nothing readable by that (linkFailure). A link had been held by its own name's file version, so the Wan
// reference's link to its model's folder held none of the model's files (SQA-924).
func treeEntries(base, tree string, prior *time.Time) ([]string, error) {
	root := filepath.Join(base, tree)
	if _, err := os.Stat(root); errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}
	var entries []string
	err := pathidentity.WalkFiles(root, dataroot.IsAdmin, func(full string, entry fs.DirEntry, walkErr error) error {
		rel, err := filepath.Rel(base, full)
		if err != nil {
			return err
		}
		if walkErr != nil {
			switch {
			case entry != nil && entry.Type()&fs.ModeSymlink != 0:
				entries = append(entries, filepath.ToSlash(rel)+"\x00"+linkFailure(walkErr))
				return nil
			case errors.Is(walkErr, fs.ErrNotExist):
				return nil
			}
			return walkErr
		}
		st, err := entry.Info()
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return nil
			}
			return err
		}
		entries = append(entries, filepath.ToSlash(rel)+"\x00"+inputVersion(st, "\x00", prior))
		return nil
	})
	return entries, err
}

// linkFailure is what a link that names nothing readable is held by: why asking failed, without the path asked, so the
// digest moves when the link's target comes to be and stands while it does not.
func linkFailure(err error) string {
	if failed, ok := errors.AsType[*fs.PathError](err); ok {
		err = failed.Err
	}
	return "unreadable: " + err.Error()
}

// entriesHasher is a hash of entries, in order, a line each.
func entriesHasher(entries []string) hash.Hash {
	slices.Sort(entries)
	hasher := sha256.New()
	for _, entry := range entries {
		hasher.Write([]byte(entry))
		hasher.Write([]byte{'\n'})
	}
	return hasher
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
// of its input trees or one of its input files (dataroot.Inputs), or under the experiments, where the recordings tests
// compare with are kept beside what runs write (SQA-1034); a test's scratch, the store, what the system holds
// and a checkout's administration under the trees (dataroot.IsAdmin) are none.
func IsDataRead(base, path string) bool {
	if base == "" {
		return false
	}
	relative, within := pathidentity.Relative(base, path)
	if !within || relative == "." {
		return false
	}
	segments := strings.Split(filepath.ToSlash(relative), "/")
	trees, files := dataroot.Inputs()
	trees = append(trees, string(dataroot.RoleExperiments))
	return !slices.ContainsFunc(segments, dataroot.IsAdmin) && (slices.Contains(trees, segments[0]) || slices.Contains(files, strings.Join(segments, "/")))
}

// DataReadDigest is what a pass that opened path, absolute, holds it by: a file by its version, as DataDigest
// holds the whole root, so a check reads none of its content; a folder, which the test listed, by its listing, each
// entry by its name and file version, a checkout's administration left out (dataroot.IsAdmin), whose time a fetch changes; "absent" where nothing is there; and the error where the path cannot be read, which
// no kept digest equals. A file's content had been hashed, and each new process hashed again what it read, hundreds of
// gigabytes of models a run (SQA-718). A path the test only looked at is held by LookedReadDigest.
func DataReadDigest(path string) string { return readDigest(path, true, nil) }

// LookedDirectory is what a pass holds a folder by that its test only looked at (stat, lstat), never opening or listing
// it: that it is a folder, whatever it holds, as go test's cache keys a test on a folder's listing only where the test
// opened it (SQA-745: the models folder, stat'd on the way to one model's files, had been held by its listing, and 318
// of 462 real-model tests were owed a rerun by any model added beside theirs).
const LookedDirectory = "dir"

// LookedReadDigest is what a pass that only looked at path, absolute, holds it by: a folder as one (LookedDirectory),
// and a file, an absent path or an unreadable one as DataReadDigest holds it.
func LookedReadDigest(path string) string { return readDigest(path, false, nil) }

// NotedPath validates a data read supplied by a command or a covered test
// before its relative name is used to hold a file or a whole directory. A
// program or runtime it noted (readnotes.Runtime) is its absolute path.
func NotedPath(base, name string) (string, error) {
	if path, runtime := readnotes.NotedRuntime(name); runtime {
		if !filepath.IsAbs(path) || filepath.Clean(path) != path || strings.ContainsAny(path, "\x00\r\n") {
			return "", fmt.Errorf("its run noted the runtime %q, which is no absolute path", path)
		}
		return path, nil
	}
	path := filepath.Join(base, filepath.FromSlash(name))
	if !fs.ValidPath(name) || strings.ContainsAny(name, "\\\x00\r\n") ||
		!dataroot.NotedInput(name) || !IsDataRead(base, path) {
		return "", fmt.Errorf("its run noted %q, which is no input of the data root", name)
	}
	return path, nil
}

// TreeReadDigest holds a directory named by a child by its entire subtree.
// Its absolute key lets the next check use the same parent as the hash base.
// A missing input differs from an empty directory.
func TreeReadDigest(path string) (string, error) {
	return InputTreeDigest(filepath.Dir(path), filepath.Base(path), "")
}

// InputTreeDigest retains the hash base of a noted subtree. A test's key
// is absolute. A cell's key is relative to the data root, and old cells
// recorded a missing top-level tree as an empty tree.
func InputTreeDigest(base, name, held string) (string, error) {
	path := filepath.Join(base, filepath.FromSlash(name))
	stamp := LookedReadDigest(path)
	if stamp == LookedDirectory || stamp == "absent" && !strings.Contains(name, "/") && strings.HasPrefix(held, "sha256:") {
		return TreeDigest(base, name)
	}
	if strings.HasPrefix(stamp, "unreadable:") {
		return "", fmt.Errorf("input %s is %s", path, stamp)
	}
	return stamp, nil
}

// runtimeDigest begins what a pass or a cell holds a program or runtime by (RuntimeDigest).
const runtimeDigest = "runtime:"

// RuntimeDigest is what a pass or a cell that ran the program at path, or loaded the runtime in the directory path,
// holds it by: the file a link resolves to and every library the system's loader binds it to, each by its path, size
// and time, so an upgrade of either moves it and one of another program does not. A program no loader binds, a script
// or one linked whole, is held by itself, and a directory by each file under it. One that cannot be read, or whose
// libraries the loader will not say, is an error, which holds nothing.
func RuntimeDigest(path string) (string, error) { return runtimeVersion(path, nil) }
func runtimeVersion(path string, prior *time.Time) (string, error) {
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return "", err
	}
	if info.IsDir() {
		digest, err := treeDigest(filepath.Dir(resolved), filepath.Base(resolved), prior)
		return runtimeDigest + digest, err
	}
	libraries, err := boundLibraries(resolved)
	if err != nil {
		return "", err
	}
	entries := make([]string, 0, len(libraries)+1)
	for _, file := range append(libraries, resolved) {
		held := "absent"
		if filepath.IsAbs(file) {
			if held = readDigest(file, true, prior); strings.HasPrefix(held, "unreadable:") {
				return "", fmt.Errorf("the runtime %s needs %s, which is %s", path, file, held)
			}
		}
		entries = append(entries, file+"\x00"+held)
	}
	return runtimeDigest + hex.EncodeToString(entriesHasher(entries).Sum(nil)), nil
}

// boundLibraries are the libraries the loader the program at path names binds it to, by path, as that loader lists
// them without running it, and by name alone where it finds none; none for a file that names no loader.
func boundLibraries(path string) ([]string, error) {
	program, err := elf.Open(path)
	if _, other := errors.AsType[*elf.FormatError](err); other || errors.Is(err, io.EOF) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer program.Close()
	at := slices.IndexFunc(program.Progs, func(segment *elf.Prog) bool { return segment.Type == elf.PT_INTERP })
	if at < 0 {
		return nil, nil
	}
	loader, err := io.ReadAll(program.Progs[at].Open())
	if err != nil {
		return nil, err
	}
	var listed, said bytes.Buffer
	receipt, err := processcontrol.Run(context.Background(), processcontrol.Command{Path: strings.TrimRight(string(loader), "\x00"), Args: []string{"--list", path}, Stdout: &listed, Stderr: &said})
	if err == nil && receipt.ExitCode != 0 {
		err = fmt.Errorf("exit %d: %s", receipt.ExitCode, strings.TrimSpace(said.String()))
	}
	if err != nil {
		return nil, fmt.Errorf("the libraries of %s: %w", path, err)
	}
	var libraries []string
	for line := range strings.Lines(listed.String()) {
		// "name => path (address)", "name => not found", or the loader's own path and the kernel's page alone.
		switch fields := strings.Fields(line); {
		case len(fields) > 2 && fields[1] == "=>" && filepath.IsAbs(fields[2]):
			libraries = append(libraries, fields[2])
		case len(fields) > 2 && fields[1] == "=>":
			libraries = append(libraries, fields[0])
		case len(fields) > 0 && filepath.IsAbs(fields[0]):
			libraries = append(libraries, fields[0])
		}
	}
	return libraries, nil
}

// HeldReadDigest checks a path under the same observation as the test
// that kept it, distinguishing a stat, a listing, a whole subtree and a
// program or runtime the test ran.
func HeldReadDigest(path, held string) string {
	return heldRead(path, held, nil)
}

// PreviousRead checks pre-version stamps without granting an old observation
// to a replacement. Its newest change must predate the test that kept it, by
// more than the lag a change is dated with (fsatomic.ChangedBefore).
func PreviousRead(path, held string) (string, time.Time) {
	var latest time.Time
	digest := heldRead(path, held, &latest)
	return digest, latest
}

// PreviousInputMatches keeps pre-version cell reads only while every
// contributing file predates the observation. Unlike test reads, nested
// cell trees were hashed relative to the data root.
func PreviousInputMatches(base, name, held string, before time.Time) (bool, error) {
	if before.IsZero() || held == "" {
		return false, nil
	}
	var digest string
	var latest time.Time
	path := filepath.Join(base, name)
	if !slices.Contains(dataroot.WholeInputTrees(), name) {
		var err error
		path, err = NotedPath(base, name)
		if err != nil {
			return false, err
		}
	}
	if strings.HasPrefix(held, "sha256:") {
		var err error
		digest, err = treeDigest(base, name, &latest)
		if err != nil {
			return false, err
		}
	} else {
		digest, latest = PreviousRead(path, held)
	}
	return digest == held && fsatomic.ChangedBefore(latest, before), nil
}

func inputVersion(info os.FileInfo, sep string, prior *time.Time) string {
	if prior == nil {
		return fsatomic.FileVersion(info)
	}
	changed := fsatomic.ChangedAt(info)
	if changed.IsZero() {
		return "unknown"
	}
	if changed.After(*prior) {
		*prior = changed
	}
	return fmt.Sprintf("%d%s%d", info.Size(), sep, info.ModTime().UnixNano())
}

func heldRead(path, held string, prior *time.Time) string {
	var digest string
	var err error
	switch {
	case strings.HasPrefix(held, runtimeDigest):
		digest, err = runtimeVersion(path, prior)
	case strings.HasPrefix(held, "sha256:"):
		if stamp := readDigest(path, false, prior); stamp != LookedDirectory {
			return stamp
		}
		digest, err = treeDigest(filepath.Dir(path), filepath.Base(path), prior)
	default:
		return readDigest(path, held != LookedDirectory, prior)
	}
	if err != nil {
		return "unreadable: " + err.Error()
	}
	return digest
}

// readDigest is what a pass holds path by, a folder by its listing where the test listed it and as a folder where it
// only looked at it.
func readDigest(path string, listed bool, prior *time.Time) string {
	info, present, err := pathidentity.Present(path)
	if err != nil {
		return "unreadable: " + err.Error()
	}
	if !present {
		return "absent"
	}
	if !info.IsDir() {
		return "file:" + inputVersion(info, ":", prior)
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
		if dataroot.IsAdmin(entry.Name()) {
			continue
		}
		// A link is held by what it names, as a file read by its own path is (pathidentity.Present); an entry that is no
		// link costs no call more. An entry that cannot be read is held by its failure, so the digest moves with it.
		stat := entry.Info
		if entry.Type()&fs.ModeSymlink != 0 {
			stat = func() (fs.FileInfo, error) { return os.Stat(filepath.Join(path, entry.Name())) }
		}
		if entryInfo, err := stat(); err != nil {
			fmt.Fprintf(hasher, "%s\x00unreadable: %v\n", entry.Name(), err)
		} else {
			fmt.Fprintf(hasher, "%s\x00%s\n", entry.Name(), inputVersion(entryInfo, "\x00", prior))
		}
	}
	return "listing:" + hex.EncodeToString(hasher.Sum(nil))
}
