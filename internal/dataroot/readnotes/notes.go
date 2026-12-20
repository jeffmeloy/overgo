// Package readnotes records file reads without resolving or opening a data store.
package readnotes

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/envsetting"
	"overgo/internal/pathidentity"
)

const (
	// Models names the model tree.
	Models = "models"
	// Checkpoints names the checkpoint tree.
	Checkpoints = "checkpoints"
	// Datasets names the dataset tree.
	Datasets = "datasets"
	// References names the reference tree.
	References = "references"
)

// readLog holds the monitored base and the names this process has
// already appended. Each command or test receives a fresh log path.
type readLog struct {
	base  string
	names sync.Map
}

var logs sync.Map

// Input reports whether name identifies bulk data or an additional named file.
// Weights may name one model or checkpoint, never the installation tree.
func Input(name string, files ...string) bool {
	root, child, _ := strings.Cut(name, "/")
	switch root {
	case Models, Checkpoints:
		return child != ""
	case Datasets, References:
		return true
	}
	return slices.Contains(files, name)
}

// runtimePrefix begins the note of a program or runtime the machine holds, its absolute path after it. No input of the
// data root is named so (Input).
const runtimePrefix = "runtime:"

// Runtime notes the program, or the directory of a runtime, at path, which its caller chose to run or load, and returns
// path: FFmpeg, a browser and an effects runtime lie outside the data root, so a run that used one had nothing in its
// record that moved with it, and a system upgrade of FFmpeg left every pass and cell made with the old one standing
// (SQA-938).
func Runtime(path string) string {
	if log, notes, absolute := opened(path); log != nil {
		log.note(notes, runtimePrefix+filepath.Clean(absolute))
	}
	return path
}

// NotedRuntime is the path of the program or runtime a note names, and whether it names one (Runtime).
func NotedRuntime(name string) (path string, runtime bool) {
	return strings.CutPrefix(name, runtimePrefix)
}

// Path notes an input under the monitored root and returns its original spelling.
// A missing candidate counts too. Bulk readers need no installation settings.
func Path(path string, files ...string) string {
	log, notes, input := opened(path)
	if log == nil {
		return path
	}
	if rel, ok := pathidentity.Relative(log.base, input); ok {
		name := filepath.ToSlash(rel)
		if Input(name, files...) {
			log.note(notes, name)
		}
	}
	return path
}

// opened is the log this process notes its reads in, the file it is kept in and path made absolute; no log where none
// is asked for or where it cannot be read, its partial notes discarded.
func opened(path string) (log *readLog, notes, absolute string) {
	notes = envsetting.Neutral(envsetting.DataReads, "names the file recording reads of the monitored data root")
	if notes == "" || path == "" {
		return nil, "", ""
	}
	// Resolve a relative input against the reader's working directory.
	// Preserve the original spelling for the open and its diagnostics.
	input := path
	if !filepath.IsAbs(input) {
		resolved, err := filepath.Abs(input)
		if err != nil {
			discardNotes(notes, err)
			return nil, "", ""
		}
		input = resolved
	}
	value, ok := logs.Load(notes)
	if !ok {
		data, err := os.ReadFile(notes)
		base, _, bound := strings.Cut(string(data), "\n")
		if err != nil || !bound || !filepath.IsAbs(base) {
			discardNotes(notes, errors.Join(err, errors.New("missing data root header")))
			return nil, "", ""
		}
		value, _ = logs.LoadOrStore(notes, &readLog{base: base})
	}
	return value.(*readLog), notes, input
}

// note appends one complete relative name once per process.
func (l *readLog) note(notes, name string) {
	if _, added := l.names.LoadOrStore(name, true); added {
		return
	}
	log, err := os.OpenFile(notes, os.O_WRONLY|os.O_APPEND, 0)
	if err == nil {
		if strings.ContainsAny(name, "\r\n") {
			err = fmt.Errorf("input path %q cannot be noted on one line", name)
		} else {
			_, err = log.WriteString(name + "\n")
		}
		err = errors.Join(err, log.Close())
	}
	if err != nil {
		discardNotes(notes, err)
	}
}

// discardNotes prevents a partial set of reads earning credit.
func discardNotes(notes string, err error) {
	fmt.Fprintf(os.Stderr, "dataroot: discarding incomplete read notes %s: %v\n", notes, errors.Join(err, os.Remove(notes)))
}
