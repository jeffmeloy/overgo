package landing

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/repoanalysis"
)

// fileBackup holds the exact state of a checkout file before a landing stage
// modifies it, plus the bytes the gate last wrote, so an aborted or refused
// landing restores only files that still hold the gate's bytes and never
// overwrites later edits made after the checkout was freed (SQA-532).
type fileBackup struct {
	existed      bool
	mode         fs.FileMode
	data         []byte
	writtenKnown bool
	written      []byte
}

// recordGateWritten records the bytes a landing stage just wrote into rel so
// restoreWrites can verify on abort that nobody edited rel in the meantime.
func (l *landing) recordGateWritten(rel string, data []byte) {
	rel = filepath.ToSlash(rel)
	if l.backups == nil {
		return
	}
	entry, ok := l.backups[rel]
	if !ok {
		return
	}
	entry.writtenKnown = true
	entry.written = slices.Clone(data)
	l.backups[rel] = entry
}

// gateWrote says the gate's own stages wrote path into the checkout after the landing's first capture: gofmt or go fix
// (recordWrites), a rename's citations or a lowered ceiling (noteWrite), or a generator (derived).
func (l *landing) gateWrote(path string) bool {
	return l.wrote[path] || slices.Contains(l.derived, path)
}

// noteWrite keeps that the gate wrote path, from the checkout's root, into the checkout.
func (l *landing) noteWrite(path string) {
	if l.wrote == nil {
		l.wrote = map[string]bool{}
	}
	l.wrote[filepath.ToSlash(path)] = true
}

// backupPath saves the checkout's pre-landing contents for rel (relative to
// l.Repo) the first time a landing stage is about to modify it.
func (l *landing) backupPath(rel string) {
	rel = filepath.ToSlash(rel)
	if l.backups == nil {
		l.backups = map[string]fileBackup{}
	}
	if _, saved := l.backups[rel]; saved {
		return
	}
	full := filepath.Join(l.Repo, filepath.FromSlash(rel))
	info, err := os.Stat(full)
	if errors.Is(err, fs.ErrNotExist) {
		l.backups[rel] = fileBackup{existed: false}
		return
	}
	if err != nil {
		return
	}
	data, err := os.ReadFile(full)
	if err != nil {
		return
	}
	l.backups[rel] = fileBackup{existed: true, mode: info.Mode().Perm(), data: data}
}

// restoreWrites restores every file the landing wrote into l.Repo back to the
// bytes (or absence) the checkout held before the landing began, provided the
// file still holds the bytes the gate wrote. A file edited after the gate's
// write (for example while a landing waited on a lane after freeing the
// checkout) is left as edited and named in l.Log (SQA-532).
func (l *landing) restoreWrites() error {
	var err error
	for _, rel := range slices.Sorted(maps.Keys(l.backups)) {
		orig := l.backups[rel]
		full := filepath.Join(l.Repo, filepath.FromSlash(rel))
		if orig.writtenKnown {
			current, readErr := os.ReadFile(full)
			if readErr != nil || !bytes.Equal(current, orig.written) {
				if l.Log != nil {
					fmt.Fprintf(l.Log, "land: %s changed after the gate wrote it, so leaving it as edited instead of restoring pre-landing bytes\n", rel)
				}
				continue
			}
		}
		if !orig.existed {
			if rmErr := os.Remove(full); rmErr != nil && !errors.Is(rmErr, fs.ErrNotExist) {
				err = errors.Join(err, rmErr)
			}
			continue
		}
		mode := orig.mode
		if mode == 0 {
			mode = clioptions.OutputFileMode
		}
		if writeErr := os.WriteFile(full, orig.data, mode); writeErr != nil {
			err = errors.Join(err, writeErr)
		}
	}
	return err
}

// sinceFirst keeps of a later capture's changed paths those the first capture held or the gate's own stages wrote.
// Any other was changed after the first capture by something else: it is left in the checkout for its own step and
// named once (landing-snapshot, SQA-494).
func (l *landing) sinceFirst(entries []repoanalysis.DirtyPath) []repoanalysis.DirtyPath {
	owned := func(path string) bool { return path != "" && (slices.Contains(l.written, path) || l.gateWrote(path)) }
	var kept []repoanalysis.DirtyPath
	for _, entry := range entries {
		if owned(entry.Path) || owned(entry.OriginalPath) {
			kept = append(kept, entry)
			continue
		}
		if !slices.Contains(l.later, entry.Path) {
			l.later = append(l.later, entry.Path)
		}
	}
	if len(l.later) > 0 && !l.laterNamed {
		fmt.Fprintf(l.Log, "land: changed after this landing's first capture, so left in the checkout for its own step: %s\n", strings.Join(l.later, ", "))
		l.laterNamed = true
	}
	return kept
}

// recordWrites runs stage, which rewrites whole packages in the checkout (gofmt, go fix), and keeps each Go file of
// directories, as goPackages names them, whose content it changed as one the gate wrote (noteWrite) alongside a backup
// of its pre-stage bytes so an aborted landing restores the checkout as it found it.
func (l *landing) recordWrites(directories []string, stage func() error) error {
	before := l.goFileSnapshots(directories)
	stageErr := stage()
	for name, after := range l.goFileSnapshots(directories) {
		orig, found := before[name]
		if !found || !bytes.Equal(orig.data, after.data) {
			if l.backups == nil {
				l.backups = map[string]fileBackup{}
			}
			if _, saved := l.backups[name]; !saved {
				if found {
					l.backups[name] = orig
				} else {
					l.backups[name] = fileBackup{existed: false}
				}
			}
			l.recordGateWritten(name, after.data)
			l.noteWrite(name)
		}
	}
	return stageErr
}

// goFileSnapshots captures the current contents and permissions of all Go files
// in directories, keyed by slash path from l.Repo.
func (l *landing) goFileSnapshots(directories []string) map[string]fileBackup {
	snapshots := map[string]fileBackup{}
	for _, directory := range directories {
		names, err := filepath.Glob(filepath.Join(l.Repo, filepath.FromSlash(strings.TrimPrefix(directory, "./")), "*.go"))
		if err != nil {
			continue
		}
		for _, name := range names {
			info, err := os.Stat(name)
			if err != nil {
				continue
			}
			data, err := os.ReadFile(name)
			if err != nil {
				continue
			}
			if relative, err := filepath.Rel(l.Repo, name); err == nil {
				snapshots[filepath.ToSlash(relative)] = fileBackup{existed: true, mode: info.Mode().Perm(), data: data}
			}
		}
	}
	return snapshots
}
