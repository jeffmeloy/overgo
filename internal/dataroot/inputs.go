package dataroot

import (
	"path/filepath"
	"slices"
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

// File is where the data root keeps file, beside its store.
func (r Roots) File(file DataFile) string {
	return filepath.Join(filepath.Dir(r.Store), dataFileNames[file])
}

// Inputs are the data root's entries a test's pass depends on, by their slash-separated names under it: the directories
// every file under which it reads (inputTrees), and its files (DataFile).
func Inputs() (trees, files []string) {
	return slices.Clone(inputTrees), slices.Clone(dataFileNames[:])
}
