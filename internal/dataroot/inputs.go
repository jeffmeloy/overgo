package dataroot

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/envsetting"
	"overgo/internal/pathidentity"
)

// The data root's directories, beside its store, that are no role a location names (Role): the libraries and runtimes
// overgo loads code from where the machine holds them on no search path, and the scratch tests and runs write in.
const (
	librariesTree = "libraries"
	runtimesTree  = "runtimes"
	scratchTree   = "scratch"
)

// inputTrees are the data root's directories every file under which a test's pass depends on: the models, datasets and
// checkpoints it loads (Roots.Models, Datasets, Checkpoints), the references it is compared with (References), the
// libraries it loads (Libraries), and the runtimes unpacked there, which the clip runtimes' record names (ClipRuntimes).
// What else is under the root, the store, scratch, experiments and scorecards, is written by runs, and no pass is held
// by it.
var inputTrees = []string{string(RoleModels), string(RoleDatasets), string(RoleCheckpoints), string(RoleReferences), librariesTree, runtimesTree}

// DataFile is a file of the data root, beside its store, that a test's pass depends on. Its readers find it through
// Roots.File, which takes no other name, and Inputs holds every one, so no file a reader names is left out of what a
// recorded pass is held by (plan.DataDigest, plan.IsDataRead): runtimes/, clip-runtimes.json and upscale-reading.json
// had been read by the lanes' card tests and held by none of their passes (SQA-734).
type DataFile int

const (
	// ClipRuntimes is the record of where the machine holds the runtimes a clip is encoded and finished with
	// (media.ClipRuntimes).
	ClipRuntimes DataFile = iota
	// UpscaleReading is the reading of RTX Video Super Resolution's levels an upscale naming none runs at the best of
	// (latentvideo.UpscaleReading).
	UpscaleReading
	// TranscriptionPolicy is the transcription policy a server finds beside its store and serves without the flag
	// (cmd/server).
	TranscriptionPolicy
	// dataFiles counts the files declared before it.
	dataFiles
)

// dataFileNames are the files' names beside the store, one for each DataFile.
var dataFileNames = [dataFiles]string{
	ClipRuntimes:        "clip-runtimes.json",
	UpscaleReading:      "upscale-reading.json",
	TranscriptionPolicy: "transcription_policy.json",
}

// ReadsEnvironment names a file a process notes each of the data root's files it reads in, its name a line (File), as
// do the processes it starts, which inherit it: what a cycle's cell read of the data root is what the cycle's credit of
// it is held by (cmd/validate's cellCredit), so a file no run of the cell read changes none of its credit. Every cell
// had been held by the whole data root, and the upscale reading one cell writes voided all 109 cells a cycle had
// measured (SQA-757). The file is made by the one that reads the notes; a note that cannot be added removes it, so the
// notes it held are not taken for all.
const ReadsEnvironment = envsetting.DataReads

// StartReadNotes binds a private log to the root whose inputs the caller
// will check. A child may change Env to a scratch root without changing it.
func StartReadNotes(path, base string) error {
	if !filepath.IsAbs(base) || strings.ContainsAny(base, "\r\n") {
		return fmt.Errorf("dataroot: cannot bind read notes to %q", base)
	}
	return os.WriteFile(path, []byte(filepath.Clean(base)+"\n"), 0o600)
}

// ReadNotes returns the input names a run recorded, refusing a missing,
// misbound or incomplete log. Only the header is absolute.
func ReadNotes(path, base string) ([]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	names, bound := strings.CutPrefix(string(data), filepath.Clean(base)+"\n")
	if !bound {
		return nil, errors.New("the data read log does not name the monitored root")
	}
	if names == "" {
		return nil, nil
	}
	names, complete := strings.CutSuffix(names, "\n")
	if !complete {
		return nil, errors.New("the last data read is incomplete")
	}
	return strings.Split(names, "\n"), nil
}

// readLog holds the monitored base and the names this process has
// already appended. Each command or test receives a fresh log path.
type readLog struct {
	base  string
	names sync.Map
}

var logs sync.Map

// File is where the data root keeps file, beside its store, for a reader of it, which it notes (ReadsEnvironment): the
// way every reader takes a file's path (DataFile), so a read is noted where its path is taken. A writer, which reads
// none, takes it from Destination.
func (r Roots) File(file DataFile) string {
	return ReadPath(r.Destination(file))
}

// Destination is where the data root keeps file, beside its store, for the one that writes it, whose writing is no read
// of it.
func (r Roots) Destination(file DataFile) string {
	return filepath.Join(filepath.Dir(r.Store), dataFileNames[file])
}

// ReadPath returns path and notes a file, dataset or reference of the
// monitored root, including a missing candidate and a managed source path.
func ReadPath(path string) string {
	notes := envsetting.Neutral(ReadsEnvironment, "names the file recording reads of the monitored data root")
	if notes == "" || path == "" {
		return path
	}
	// Resolve a relative input against the reader's working directory.
	// Preserve the original spelling for the open and its diagnostics.
	input := path
	if !filepath.IsAbs(input) {
		absolute, err := filepath.Abs(input)
		if err != nil {
			discardNotes(notes, err)
			return path
		}
		input = absolute
	}
	value, ok := logs.Load(notes)
	if !ok {
		data, err := os.ReadFile(notes)
		base, _, bound := strings.Cut(string(data), "\n")
		if err != nil || !bound || !filepath.IsAbs(base) {
			discardNotes(notes, errors.Join(err, errors.New("missing data root header")))
			return path
		}
		value, _ = logs.LoadOrStore(notes, &readLog{base: base})
	}
	log := value.(*readLog)
	if rel, ok := pathidentity.Relative(log.base, input); ok {
		name := filepath.ToSlash(rel)
		root, _, _ := strings.Cut(name, "/")
		if root == string(RoleDatasets) || root == string(RoleReferences) || slices.Contains(dataFileNames[:], name) {
			log.note(notes, name)
		}
	}
	return path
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

// Inputs are the data root's entries a test's pass depends on, by their slash-separated names under it: the directories
// every file under which it reads (inputTrees), and its files (DataFile).
func Inputs() (trees, files []string) {
	return slices.Clone(inputTrees), slices.Clone(dataFileNames[:])
}

// adminNames are what a checkout of a model, dataset or reference keeps its administration under, beside its data:
// git's (.git: its objects and LFS store, a second copy of the weights) and Hugging Face's downloads' (.cache: their
// metadata and locks). No reader reads them as data. Walked as data, 3,913 of their files, 29.5% of models/, had been
// hashed into every data digest, hard-linked into test scratch and published models and registered into dataset
// inventories, and 3,408 of the 18,903 data reads fc0a24612's test passes held were under them (SQA-752).
var adminNames = []string{".git", ".cache"}

// IsAdmin says an entry of the data root named name, a directory or a file, is a checkout's administration and no data
// (adminNames).
func IsAdmin(name string) bool {
	return slices.Contains(adminNames, name)
}

// WalkData walks the tree at root as filepath.WalkDir does, its administration left out (IsAdmin): fn is called for no
// entry so named and nothing under one. root itself is walked whatever its name.
func WalkData(root string, fn fs.WalkDirFunc) error {
	return filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		switch {
		case entry == nil || path == root || !IsAdmin(entry.Name()):
			return fn(path, entry, err)
		case entry.IsDir():
			return filepath.SkipDir
		}
		return nil
	})
}
