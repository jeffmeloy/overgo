package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/nvvfx"
	"overgo/internal/dataroot"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/evaluation"
	"overgo/internal/gosource"
	"overgo/internal/jsonfile"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/trainingworkflow"
)

// cellCreditMode keeps a cycle's credit private to the checkout's owner.
const cellCreditMode = 0o600

// cellCredit is how each cell this cycle measured last ended, kept in a file so a killed run's work survives it: one
// ending a cell, by what the cell is (cellIdentity), under the inputs it ended under, what it consumes (cellKey) and the
// code its command runs (code), with what its run read of the data root (Reads). A cell is credited where it passed
// under the inputs it has now and the data root is as it was where it read it, whatever the commit, so a rerun after a
// fix runs only the cells the fix reached, those that failed and those never run, the failed first
// (cells-resume-by-inputs: credit kept by commit had gone with every fix, and a 3h15m cells phase that failed on one
// cell ran whole again). A cell's ending replaces its last, under whatever inputs: kept by their inputs, a cell's every
// ending had been kept, 292 for about 213 cells, and a cell that had failed twice ran first, failed, for ever after it
// passed (SQA-757). A credit for another store is none.
type cellCredit struct {
	path  string
	Store string             `json:"store"`
	Cells map[string]cellEnd `json:"cells"`
	code  func(ModelValidation, bool) (string, error)
	// noted is what the data root's files the last run of a cell noted it read (reading), kept for its ending (record);
	// none where no run noted any since an ending was last kept.
	noted *notes
	// trees holds the digest of each tree a cell is held by (heldTrees) until a cell has run, which may write under one.
	trees map[string]string
	// reached is the rule its code reads of what moves a cell's command (codeReach), made once a run; none where the
	// credit's code is not the checkout's.
	reached func() (*codeReach, error)
}

// cellEnd is how a cell's measurement ended, under the inputs it was kept by, and what its run read of the data root.
type cellEnd struct {
	// Attempts are this worker's serving observations (including required
	// repeats) or benchmark evaluation records. Other workers can measure
	// the same recipe and protocol.
	Attempts []artifact.ID `json:"attempts,omitempty"`
	Inputs   string        `json:"inputs"`
	// Reads are the data root's entries the run is held by, each by what it was when the run ended: every tree a cell is
	// held by (heldTrees) and each file the run noted it read (dataroot.ReadsEnvironment).
	Reads  map[string]string `json:"reads,omitempty"`
	Failed bool              `json:"failed,omitzero"`
	Ended  time.Time         `json:"ended"`
}

// notes are the data root's files a run noted it read, or why what it read is not known.
type notes struct {
	files []string
	err   error
}

// openCellCredit reads the credit at path for store, a cell's code named by code; an absent path keeps none, a file
// kept for another store holds none, as does one kept by commit before cells were kept by their inputs, or an ending
// kept by its inputs before cells were kept by what they are, which names none; and one that cannot be read is an
// error, which the credit's next cell would otherwise write over (SQA-685).
func openCellCredit(path, store string, code func(ModelValidation, bool) (string, error)) (*cellCredit, error) {
	credit := &cellCredit{path: path, Store: store, Cells: map[string]cellEnd{}, code: code}
	if path == "" {
		return credit, nil
	}
	var kept struct {
		Commit string          `json:"commit"`
		Store  string          `json:"store"`
		Cells  json.RawMessage `json:"cells"`
	}
	err := jsonfile.DecodeStrict(path, &kept)
	if errors.Is(err, fs.ErrNotExist) {
		return credit, nil
	}
	if err != nil {
		return nil, fmt.Errorf("the cycle's cell credit %s cannot be read: %w", path, err)
	}
	if kept.Commit != "" || kept.Store != store {
		return credit, nil
	}
	if err := json.Unmarshal(kept.Cells, &credit.Cells); err != nil {
		return nil, fmt.Errorf("the cycle's cell credit %s cannot be read: %w", path, err)
	}
	maps.DeleteFunc(credit.Cells, func(_ string, end cellEnd) bool { return end.Inputs == "" })
	return credit, nil
}

// cellIdentity names what a cell is, whatever it consumes and runs: its model, task, validation and protocol and the
// files its command is given by the catalog, so each of its endings replaces the last (cellCredit).
func cellIdentity(cell ModelValidation) string {
	sum := sha256.Sum256([]byte(strings.Join([]string{cell.Model.String(), string(cell.Kind), cell.Validation, cell.Protocol, cell.Location, cell.Directory}, "\x00")))
	return hex.EncodeToString(sum[:])
}

// cellKey names a cell by what a run of it consumes: its model, task, validation, protocol,
// recipe, weights, the committed inputs its projection run reads, the command its training
// proof re-runs and what the files its command is given were when it was bound, and not by
// what a run changes (the cost it measured, why it is scheduled), so a changed input is a different cell and a measured one is the same. Its
// model and recipe are read by their text, which their JSON spells, and none where a cell has none, as the upscale
// reading, of no model, has none: an identity that is none had failed the key, which kept the cell no credit. A cell
// whose inputs binding could not judge has no key (Withheld), so it is neither credited nor kept.
func cellKey(cell ModelValidation) string {
	if cell.Withheld != "" {
		return ""
	}
	consumed, err := json.Marshal([]any{
		cell.Model.String(), cell.Kind, cell.Validation, cell.Recipe.String(), cell.Protocol, cell.Location, cell.Directory,
		cell.Grounding, cell.Recorded, cell.Projector, cell.Consumed,
	})
	if err != nil {
		// Strings, and a command of strings, always encode: a field of another kind added to the key is a fault of this
		// code, and no key stands for it.
		panic(fmt.Sprintf("validate: a cell's key did not encode: %v", err))
	}
	sum := sha256.Sum256(consumed)
	return hex.EncodeToString(sum[:])
}

// errUnjudged is an input a cell consumes that binding cannot judge: a declared component with no live file, a path
// its command is given that is absent or is a link to no regular file, bytes that are not the ones its manifest
// declares, an effects runtime that cannot be named. Its error names the input, and withholds the cell's credit
// (Withheld): the cell runs again, as one whose inputs changed does.
var errUnjudged = errors.New("an input its command is given cannot be judged")

// consumedFiles names what the files cell's command is given are, the same at every binding while their bytes are,
// each judged by identify (modelartifact.Identifier), the store's digest memo where a binding runs (bindCells):
//   - Every declared component is held to the digest its manifest declares, and a model with no manifest, its own
//     bytes, is its location's file held to the model's digest (ownBytes)
//   - A view's component is an image no file holds: what it consumes is its directory's files, each read by its bytes
//   - A directory its command is given is every regular file under it (modelFiles): a declared component by the digest
//     its manifest declares, every other file, a README, a training command, a side weights file, by its bytes
//   - Relative command inputs are the checkout's, which the cell's code names (repositoryInputs); an empty location
//     names none
//   - The upscale reading's is the effects runtime it reads, which no manifest declares, by what it is (nvvfx.Identity)
//
// An input it cannot judge, a file that cannot be read among them, is an error naming it (errUnjudged); a store that
// cannot be read and a binding cancelled are errors of their own. Each had been answered by a fresh nonce, a file its
// manifest does not declare among them, which every real model directory holds, so the 23 directory capability models'
// cells and the cycle's obligations were keyed anew at each binding: no retried cycle resumed a phase or a cell of
// theirs, and their credit grew keys no run would find again (SQA-755).
//
// What the code a cell's command runs is, is no input it consumes: every key had hashed the execution identity of
// internal/mediacapability, which reaches 38 model packages, so an edit to one voided every cell's credit (SQA-688).
func consumedFiles(ctx context.Context, store *overgodb.Store, cell ModelValidation, identify modelartifact.Identifier) (string, error) {
	_, given, err := reacquireCommand(cell, "")
	if err != nil {
		// An unbound cell runs no command, which its run reports, and is given no file: what it consumes is that.
		return "no command: " + err.Error(), nil
	}
	if cell.Validation == upscaleReading {
		// The clips it reads are the data's, which its code holds (cellCode); its command refuses a runtime that cannot
		// be named.
		runtime, err := nvvfx.Identity(store.DataRoots())
		if err != nil {
			return "", fmt.Errorf("%w: the effects runtime: %w", errUnjudged, err)
		}
		return runtime, nil
	}
	manifest, found, err := store.Manifest(ctx, cell.Model)
	if err != nil {
		return "", err
	}
	inputs := map[string]artifact.ID{}
	if !found {
		if err := ownBytes(ctx, store, cell, inputs); err != nil {
			return "", err
		}
	}
	for _, component := range manifest.Components {
		path, err := artifact.AvailablePath(ctx, store, component.Artifact, artifact.LocationFile)
		if err == nil {
			inputs[path] = component.Artifact
			continue
		}
		directory, err := artifact.AvailablePath(ctx, store, component.Artifact, artifact.LocationDirectory)
		if err != nil {
			return "", fmt.Errorf("%w: the component %s: %w", errUnjudged, component.Name, err)
		}
		if err := modelFiles(directory, inputs); err != nil {
			return "", err
		}
	}
	for _, arg := range append(given, cell.Location) {
		_, path := trainingworkflow.FlagValue(arg)
		if path == "" || path != cell.Location && !filepath.IsAbs(path) {
			continue
		}
		if err := modelFiles(path, inputs); err != nil {
			return "", err
		}
	}
	named := sha256.New()
	for _, path := range slices.Sorted(maps.Keys(inputs)) {
		// A declared component is judged as the kind its manifest declares, which is the kind the catalog judged it as;
		// any other file as a file. A digest names the bytes alike under every kind.
		declared, kind := inputs[path], artifact.KindFile
		if declared.Valid() {
			kind = declared.Kind()
		}
		identity, _, err := identify(ctx, path, kind)
		switch {
		case ctx.Err() != nil:
			return "", ctx.Err()
		case err != nil:
			return "", fmt.Errorf("%w: %w", errUnjudged, err)
		case declared.Valid() && identity != declared:
			return "", fmt.Errorf("%w: %s holds %s, its model declares %s", errUnjudged, path, identity.DigestHex(), declared.DigestHex())
		}
		fmt.Fprintln(named, path, identity.DigestHex())
	}
	return hex.EncodeToString(named.Sum(nil)), nil
}

// ownBytes declares in inputs the model of cell that the store holds no manifest for: it is its own bytes, one weights
// file a training recipe names, as Qwen2.5-0.5B's model.safetensors, tabfm's classifier, Wan2.1-T2V-1.3B's
// diffusion_pytorch_model.safetensors and LiveEdit's bid-diffusion_009200.pt are, each model's digest its file's. The
// cell's location is that file, held to the model's digest as a declared component is. A model the store does not hold,
// and a location that is no regular file, cannot be judged (errUnjudged). Each had been unjudged as a model without a
// manifest: their four training-proof cells ran withheld, and the cells phase at 615967c66 measured every cell and kept
// no coverage, so no cycle could pass.
func ownBytes(ctx context.Context, store *overgodb.Store, cell ModelValidation, inputs map[string]artifact.ID) error {
	_, held, err := store.Artifact(ctx, cell.Model)
	switch {
	case err != nil:
		return err
	case !held:
		return fmt.Errorf("%w: the store holds no model %s", errUnjudged, cell.Model)
	}
	if !filepath.IsAbs(cell.Location) {
		return fmt.Errorf("%w: the model %s has no manifest, and its location %q is no path on this machine", errUnjudged, cell.Model, cell.Location)
	}
	info, err := os.Stat(cell.Location)
	if err != nil {
		return fmt.Errorf("%w: the model %s has no manifest: %w", errUnjudged, cell.Model, err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%w: the model %s has no manifest, and its location %s is no regular file", errUnjudged, cell.Model, cell.Location)
	}
	path, err := pathidentity.Canonical(cell.Location)
	if err != nil {
		return fmt.Errorf("%w: %s: %w", errUnjudged, cell.Location, err)
	}
	inputs[path] = cell.Model
	return nil
}

// modelFiles adds to inputs, by its canonical path, every regular file path is: the file itself, or every one under a
// directory, its checkout's administration left out (dataroot.WalkData), a file not already declared there expected to
// be nothing in particular (no identity), so its own bytes key the credit and a README changing costs it, which is the
// safe way round. A path absent, or a file under it that is no regular file, as a broken link or a link to a
// directory, is an input not judged, by its name (errUnjudged). Walked as the model's files, its git administration
// had named 127 paths and 15.65 GB in the run at efa59bd59, two of them a second copy of Gemma's weight shards
// (SQA-518).
func modelFiles(path string, inputs map[string]artifact.ID) error {
	// A path that is not absolute, as a remote model's URL or another machine's C:/models/..., names no file here: it is
	// judged by nothing, and resolving it against the working folder had read the checkout's own folders.
	if !filepath.IsAbs(path) {
		return fmt.Errorf("%w: %s is no path on this machine", errUnjudged, path)
	}
	root, err := pathidentity.Canonical(path)
	if err != nil {
		return fmt.Errorf("%w: %s: %w", errUnjudged, path, err)
	}
	return dataroot.WalkData(root, func(file string, entry fs.DirEntry, walkErr error) error {
		switch {
		case walkErr != nil:
			return fmt.Errorf("%w: %w", errUnjudged, walkErr)
		case entry.IsDir():
			return nil
		}
		target, err := os.Stat(file)
		if err != nil {
			return fmt.Errorf("%w: %w", errUnjudged, err)
		}
		if !target.Mode().IsRegular() {
			return fmt.Errorf("%w: %s is no regular file", errUnjudged, file)
		}
		canonical, err := pathidentity.Canonical(file)
		if err != nil {
			return fmt.Errorf("%w: %w", errUnjudged, err)
		}
		if _, declared := inputs[canonical]; !declared {
			inputs[canonical] = artifact.ID{}
		}
		return nil
	})
}

// inputs is the key cell's credit is kept under: what it consumes and the code its command runs.
func (credit *cellCredit) inputs(cell ModelValidation, held string) (string, error) {
	key := cellKey(cell)
	if key == "" || credit.code == nil {
		return key, nil
	}
	// Preserve the recorded identity. A later coverage run cannot
	// supersede a complete build hash or make checking it more costly.
	code, err := credit.code(cell, held == "" || strings.HasPrefix(held, key+" "+executedAt))
	return key + " " + code, err
}

// standing says whether cell passed under the inputs it has now, the data root as it was where its run read it, which
// credits it, and whether its last ending, under whatever inputs, failed, which runs it among the first.
func (credit *cellCredit) standing(cell ModelValidation) (passed, failed bool, err error) {
	passed, failed, _, err = credit.judged(cell)
	return passed, failed, err
}

// judged is standing with why, which a run says before the cell loads anything: when the measurement that credits it
// ended, or the first part of its last ending that no longer holds: none is kept, it failed, its inputs cannot be
// judged, what it consumes or the code its command runs is another, or an entry of the data root its run read is.
func (credit *cellCredit) judged(cell ModelValidation) (passed, failed bool, why string, err error) {
	end, kept := credit.Cells[cellIdentity(cell)]
	ended := "its measurement ended " + end.Ended.Local().Format("Jan 2 15:04 MST")
	switch {
	case !kept:
		return false, false, "no measurement of it is kept", nil
	case end.Failed:
		return false, true, ended + " failed", nil
	}
	key, err := credit.inputs(cell, end.Inputs)
	switch consumed := cellKey(cell); {
	case err != nil:
		return false, false, "", err
	case key == end.Inputs:
	case consumed == "":
		return false, false, "its inputs cannot be judged, so no measurement credits it", nil
	case strings.HasPrefix(end.Inputs, consumed+" "):
		return false, false, "the code its command runs has changed since " + ended, nil
	default:
		return false, false, "what it consumes has changed since " + ended, nil
	}
	moved, err := credit.moved(end.Reads, end.Ended)
	if err != nil || moved != "" {
		return false, false, "the data root's " + moved + " has changed since " + ended, err
	}
	return true, false, ended + " stands under the inputs it has now and the data root as its run read it", nil
}

// repeat keeps the handoffs and reads of every contributing trial. An
// interrupted series cannot transfer earlier attempts to new inputs.
func (credit *cellCredit) repeat(cell ModelValidation, attempts []artifact.ID) error {
	previous := credit.Cells[cellIdentity(cell)]
	if pass, _, why, err := credit.judged(cell); err != nil {
		return err
	} else if !pass {
		return fmt.Errorf("the earlier measurement no longer holds: %s", why)
	}
	if credit.noted != nil {
		credit.noted.files = slices.AppendSeq(credit.noted.files, maps.Keys(previous.Reads))
	}
	return credit.record(cell, false, slices.Concat(previous.Attempts, attempts)...)
}

// record keeps how cell's measurement ended under its inputs, and, for a pass, what its run read of the data root
// (reads), in place of the cell's last ending; with no file the credit is not kept. A pass whose run's reads are not
// known is kept by none, and the cell's last ending goes with it. The ending is kept among the cells the file holds as
// it is kept, read again: a cycle and a run of chosen cells by hand keep one file (scopedCredit), and each run writing
// the cells it read as it began put another's later failure back to the pass that run had read.
func (credit *cellCredit) record(cell ModelValidation, failed bool, attempts ...artifact.ID) error {
	noted := credit.noted
	credit.noted = nil
	key, err := credit.inputs(cell, "")
	if err != nil || key == "" || credit.path == "" {
		return err
	}
	end := cellEnd{Inputs: key, Failed: failed, Ended: time.Now(), Attempts: attempts}
	var unknown error
	if !failed {
		if end.Reads, err = credit.reads(noted); err != nil {
			unknown = fmt.Errorf("what its run read of the data root is not known, so its pass is kept by none: %w", err)
		}
	}
	latest, err := openCellCredit(credit.path, credit.Store, nil)
	if err != nil {
		return errors.Join(unknown, err)
	}
	credit.Cells = latest.Cells
	if unknown != nil {
		delete(credit.Cells, cellIdentity(cell))
	} else {
		credit.Cells[cellIdentity(cell)] = end
	}
	return errors.Join(unknown, jsonfile.Write(credit.path, credit, cellCreditMode))
}

// reading names the file a cell's run notes the data root's files it reads in (dataroot.ReadsEnvironment), as the
// environment entry its command runs under, bound to the store's root; and ended, which keeps what it noted for the
// cell's ending (record), removes the file and has the trees read again, as the run may have written under one. A
// credit that is not kept names none.
func (credit *cellCredit) reading() (environment []string, ended func(), err error) {
	credit.noted = nil
	if credit.path == "" {
		return nil, func() { credit.trees = nil }, nil
	}
	file, err := os.CreateTemp("", "overgo-cell-reads-*")
	if err != nil {
		return nil, nil, err
	}
	path := file.Name()
	if err := file.Close(); err != nil {
		return nil, nil, errors.Join(err, os.Remove(path))
	}
	base := filepath.Dir(credit.Store)
	if err := dataroot.StartReadNotes(path, base); err != nil {
		return nil, nil, errors.Join(err, os.Remove(path))
	}
	ended = func() {
		files, err := dataroot.ReadNotes(path, base)
		if removed := os.Remove(path); !errors.Is(removed, fs.ErrNotExist) {
			err = errors.Join(err, removed)
		}
		credit.noted, credit.trees = &notes{files: files, err: err}, nil
	}
	return []string{dataroot.ReadsEnvironment + "=" + path}, ended, nil
}

// reads are what a run read of the data root, each by what it is now: every tree a cell is held by, and each file the
// run noted (noted), by what a pass that read it holds it by (plan.DataReadDigest), its size and time, which a file
// written again with the bytes it holds keeps (jsonfile.Write). Where no notes were named, none was read; notes that
// cannot be read, or that name no file of the data root's, say nothing of what was.
func (credit *cellCredit) reads(noted *notes) (map[string]string, error) {
	trees, err := credit.heldTrees()
	if err != nil {
		return nil, err
	}
	read := maps.Clone(trees)
	if noted == nil {
		return read, nil
	}
	if noted.err != nil {
		return nil, noted.err
	}
	for _, name := range noted.files {
		if _, seen := read[name]; seen {
			continue
		}
		digest, err := credit.readDigest(name, "")
		if err != nil {
			return nil, err
		}
		read[name] = digest
	}
	return read, nil
}

// readDigest binds a file or absence by its stamp and an opened directory by its whole subtree.
// The latter also checks earlier credits that held all datasets and references (SQA-907).
// A program or runtime the run noted is bound as a test's is (plan.RuntimeDigest).
func (credit *cellCredit) readDigest(name, held string) (string, error) {
	base := filepath.Dir(credit.Store)
	path, err := plan.NotedPath(base, name)
	if err != nil {
		return "", err
	}
	if _, runtime := readnotes.NotedRuntime(name); runtime {
		return plan.RuntimeDigest(path)
	}
	return plan.InputTreeDigest(base, name, held)
}

// moved names the first entry of the data root, in the order of their names, the trees first, that is not as a run
// read it (reads): every tree a cell is held by now, each of which the run must have kept, and each file it read; none
// where every one is.
func (credit *cellCredit) moved(read map[string]string, before time.Time) (string, error) {
	matches := func(name, now string) (bool, error) {
		if read[name] == now {
			return true, nil
		}
		return plan.PreviousInputMatches(filepath.Dir(credit.Store), name, read[name], before)
	}
	trees, err := credit.heldTrees()
	if err != nil {
		return "", err
	}
	for _, tree := range slices.Sorted(maps.Keys(trees)) {
		if ok, err := matches(tree, trees[tree]); err != nil || !ok {
			return tree, err
		}
	}
	for _, name := range slices.Sorted(maps.Keys(read)) {
		if _, tree := trees[name]; tree {
			continue
		}
		current, err := credit.readDigest(name, read[name])
		if err != nil {
			return name, err
		}
		if ok, err := matches(name, current); err != nil || !ok {
			return name, err
		}
	}
	return "", nil
}

// heldTrees keeps libraries and runtimes whole because the dynamic loader bypasses the read log.
// A cell's binding covers weights by bytes. Its notes also bind indirect model and checkpoint reads.
func (credit *cellCredit) heldTrees() (map[string]string, error) {
	if credit.trees != nil {
		return credit.trees, nil
	}
	base, held := filepath.Dir(credit.Store), map[string]string{}
	// A data root that is not there, as one named for another machine's C:/stores, holds a cell by nothing: resolving
	// its links had read every folder above it, the checkout's own among them.
	if _, err := os.Stat(base); errors.Is(err, fs.ErrNotExist) {
		credit.trees = held
		return held, nil
	}
	if err := dataroot.Admit(base); err != nil {
		return nil, err
	}
	for _, tree := range dataroot.WholeInputTrees() {
		digest, err := plan.TreeDigest(base, tree)
		if err != nil {
			return nil, err
		}
		held[tree] = digest
	}
	credit.trees = held
	return held, nil
}

// failedFirst orders cells so those that failed last run first, the rest in the order given, so a rerun after a fix
// shows whether it holds in the time one cell takes, not at the phase's end (cells-resume-by-inputs). Each cell's
// standing is read once, and one that cannot be read is an error: the sort had read two a comparison and dropped
// their errors (SQA-690).
func failedFirst(cells []Selected, credit *cellCredit) ([]Selected, error) {
	var first, rest []Selected
	for _, cell := range cells {
		_, failed, err := credit.standing(cell.ModelValidation)
		if err != nil {
			return nil, fmt.Errorf("the credit of %s %s: %w", displayName(cell.ModelValidation), cell.Validation, err)
		}
		if failed {
			first = append(first, cell)
		} else {
			rest = append(rest, cell)
		}
	}
	return append(first, rest...), nil
}

// cellCode names what a cell's command runs and reads in the checkout at root: the code its go command runs, by the
// commit a covered run of the cell said all it executed at while nothing it executed has changed since (codeReach, the
// rule its choice reads too), or else by the build identity of the binary it builds, with its build tags and, for go
// test, its tests (gosource.BuildIdentity over commandBuild); every repository file it reads, by its bytes
// (repositoryInputs); and the machine, which a cell's measurement depends on as much as on its code. Each build and
// file is read once. Keyed by its build alone, every cell's credit went with any landing in a package its binary links:
// the re-baseline restarted whole after two one-test fixes (SQA-780). The test verb and the tags had been dropped and relative
// inputs skipped, so an edited test, a tagged file, a changed corpus or oracle left a cell's pass credited (SQA-687).
// What it reads of the data root is the credit's to hold (cellCredit.reads): the whole root's digest had been read
// here, once a run, which a cell's own write left stale (SQA-757). Each build's identity is read once into identities,
// which its caller reads too.
func cellCode(ctx context.Context, root, storeRoot string, reached func() (*codeReach, error), identities map[string]string) func(ModelValidation, bool) (string, error) {
	files := map[string]string{}
	// The machine is read once a run (SQA-690).
	machine := sync.OnceValue(plan.MachineIdentity)
	return func(cell ModelValidation, useReach bool) (string, error) {
		args, command, err := boundCommand(cell, storeRoot)
		if err != nil {
			return "", err
		}
		build := commandBuild(args)
		if build == nil {
			return "", fmt.Errorf("the command %q names no package whose code it runs", strings.Join(args, " "))
		}
		inputs, err := reachInputs(root, cell, args, command, files)
		if err != nil {
			return "", err
		}
		var identity string
		if useReach {
			code, err := reached()
			if err != nil {
				return "", err
			}
			if identity, err = code.executed(cell, build, inputs); err != nil {
				return "", err
			}
		}
		if identity == "" {
			if identity, err = buildIdentity(ctx, root, build, identities); err != nil {
				return "", err
			}
		}
		return strings.Join([]string{identity, inputs, machine()}, " "), nil
	}
}

// runReach is the rule a run reads of what moves cells' commands in the checkout at root (codeReach), made at its first
// ask and once a run, so its closures and its listings of changes are read once (SQA-690).
func runReach(ctx context.Context, root string) func() (*codeReach, error) {
	return sync.OnceValues(func() (*codeReach, error) { return newCodeReach(ctx, root) })
}

// executedReach names what cell's command, whose build is build, runs by the reach a covered run of it kept under the
// inputs it consumes now (reachInputs) where nothing it executed has changed since (codeReach.executed), the rule its
// credit (cellCode) and the output check (readHere) read; none where no such reach is kept, its inputs are not known or
// are others, or the credit reads no checkout's code, and its covered run is read again (captureCell).
func (credit *cellCredit) executedReach(cell ModelValidation, build []string, inputs string) (string, error) {
	if credit.reached == nil || inputs == "" {
		return "", nil
	}
	code, err := credit.reached()
	if err != nil {
		return "", err
	}
	return code.executed(cell, build, inputs)
}

// buildIdentity is the identity of the binary build makes in the checkout at root (gosource.BuildIdentity), read once a
// run into identities.
func buildIdentity(ctx context.Context, root string, build []string, identities map[string]string) (string, error) {
	named := strings.Join(build, " ")
	if identity, read := identities[named]; read {
		return identity, nil
	}
	// A measurement always builds with -trimpath. Its read-only verifiers
	// must name that same build even outside a landing's GOFLAGS.
	identity, err := gosource.BuildIdentity(ctx, root, append([]string{"-trimpath"}, build...)...)
	if err == nil {
		identities[named] = identity
	}
	return identity, err
}

// commandBuild is what go list is given to name the binary a go command's arguments build: its build tags, -test for go
// test, whose binary links the packages' tests, and its packages, go run's one, the first package path after its verb,
// and go test's, every one; none for a command that is no go run or go test.
func commandBuild(args []string) []string {
	if len(args) == 0 || args[0] != "run" && args[0] != "test" {
		return nil
	}
	var flags, packages []string
	if args[0] == "test" {
		flags = append(flags, "-test")
	}
	for index := 1; index < len(args) && (args[0] == "test" || len(packages) == 0); index++ {
		switch arg := args[index]; {
		case arg == "-tags" && index+1 < len(args):
			index++
			flags = append(flags, "-tags="+args[index])
		case strings.HasPrefix(arg, "-tags="):
			flags = append(flags, arg)
		case strings.HasPrefix(arg, "./") || strings.HasPrefix(arg, "overgo/"):
			packages = append(packages, arg)
		}
	}
	if len(packages) == 0 {
		return nil
	}
	return append(flags, packages...)
}

// fixtureTree is where the checkout's committed fixtures are, which a test reads by its own path (testcheck.FixturePath).
const fixtureTree = "fixtures"

// commandReads names the paths in the checkout at root a cell's command reads beside its binary, each relative to root
// and whether or not it stands there now: each argument that names one, its grounding, the committed files its producer
// reads by its own path or through a manifest (producerReads); for go test, the fixture tree and each tested package's
// testdata, which its tests read by their own paths. A cell's credit digests the ones that stand (repositoryInputs), and
// its reach reads a change at or under any of them (codeReach.readsChanged), so the two name a cell's inputs from one list.
func commandReads(root string, cell ModelValidation, args []string) ([]string, error) {
	built := map[string]bool{}
	for _, arg := range commandBuild(args) {
		built[arg] = true
	}
	read, err := producerReads(root, cell)
	if err != nil {
		return nil, err
	}
	var named []string
	for _, arg := range append(append(slices.Clone(args[1:]), cell.Grounding), read...) {
		if built[arg] {
			continue
		}
		_, arg = trainingworkflow.FlagValue(arg)
		if arg == "" || strings.HasPrefix(arg, "-") || filepath.IsAbs(arg) {
			continue
		}
		named = append(named, filepath.ToSlash(arg))
	}
	if args[0] == "test" {
		named = append(named, fixtureTree)
		for _, arg := range args[1:] {
			if strings.HasPrefix(arg, "./") {
				named = append(named, filepath.ToSlash(filepath.Join(arg, "testdata")))
			}
		}
	}
	return named, nil
}

// repositoryInputs names, by their bytes, the files in the checkout at root a cell's command reads (commandReads), a
// directory read whole, with what its links name. files keeps each file's digest for the run. A default directory, a
// manifest's media and the smoke oracles had been left out, then every sibling of a file taken in, which missed a
// suite's pictures in another directory and voided cells on an unrelated edit beside their grounding (SQA-687).
func repositoryInputs(root string, cell ModelValidation, args []string, files map[string]string) (string, error) {
	reads, err := commandReads(root, cell, args)
	if err != nil {
		return "", err
	}
	var trees, paths []string
	for _, arg := range reads {
		info, err := os.Stat(filepath.Join(root, filepath.FromSlash(arg)))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		switch {
		case info.IsDir():
			trees = append(trees, arg)
		case info.Mode().IsRegular():
			paths = append(paths, arg)
		}
	}
	for _, tree := range trees {
		// Links are followed (pathidentity.WalkFiles): a linked file is one of the tree's by the bytes of the file it
		// names, and a linked directory's files are the tree's under the link's name. Every link had been passed over as
		// no regular file, so what it named changed and the cell's credit carried (SQA-924). A link that names nothing
		// is no file to read, as an argument naming none is not.
		err := pathidentity.WalkFiles(filepath.Join(root, filepath.FromSlash(tree)), nil, func(path string, entry fs.DirEntry, err error) error {
			if err != nil && entry != nil && entry.Type()&fs.ModeSymlink != 0 && errors.Is(err, fs.ErrNotExist) {
				return nil
			}
			if err != nil || !entry.Type().IsRegular() {
				return err
			}
			relative, err := filepath.Rel(root, path)
			paths = append(paths, filepath.ToSlash(relative))
			return err
		})
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
	}
	slices.Sort(paths)
	named := sha256.New()
	for _, relative := range slices.Compact(paths) {
		digest, read := files[relative]
		if !read {
			content, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, filepath.FromSlash(relative)))
			if err != nil {
				return "", err
			}
			digest = content.DigestHex()
			files[relative] = digest
		}
		fmt.Fprintln(named, relative, digest)
	}
	return hex.EncodeToString(named.Sum(nil)), nil
}

// pictureManifest is the flag a training run is given the checkout's manifest of the pictures it trains on by, as the
// moss route's is (trainingworkflow.PictureManifest).
const pictureManifest = "pictures"

// producerReads are the committed files in the checkout at root a cell's producer reads by its own path or through a
// manifest, read by the producer's own reader: a DNA guard's smoke oracles and the references they declare, the pictures
// a training proof's picture manifest names, the files an exact projection suite's cases name, wherever they stand, and
// the media a protocol input's cases send.
func producerReads(root string, cell ModelValidation) ([]string, error) {
	switch {
	case dnaGuard(cell):
		var oracles []smokeOracle
		if err := jsonfile.DecodeStrict(filepath.Join(root, smokeOraclePath), &oracles); err != nil {
			return nil, err
		}
		reads := []string{smokeOraclePath}
		for _, oracle := range oracles {
			if oracle.ReferenceFile != "" {
				reads = append(reads, oracle.ReferenceFile)
			}
		}
		return reads, nil
	case cell.Validation == trainingProof && cell.Recorded != nil:
		manifest, given := cell.Recorded.Flag(pictureManifest)
		if !given || filepath.IsAbs(manifest) {
			return nil, nil
		}
		pictures, _, err := trainingworkflow.PictureManifest(filepath.Join(root, filepath.FromSlash(manifest)))
		if err != nil {
			return nil, err
		}
		reads := make([]string, 0, len(pictures))
		for _, picture := range pictures {
			relative, err := filepath.Rel(root, picture.Path)
			if err != nil {
				return nil, err
			}
			reads = append(reads, filepath.ToSlash(relative))
		}
		return reads, nil
	case slices.Contains(projectionSuites, cell.Grounding):
		var suite evaluation.ExactSuite
		if err := jsonfile.Decode(filepath.Join(root, filepath.FromSlash(cell.Grounding)), &suite); err != nil {
			return nil, err
		}
		return suite.ProjectionFiles()
	case cell.Grounding == protocolInput:
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(protocolInput)))
		if err != nil {
			return nil, err
		}
		input, err := evaluation.ParseProtocolInput(data)
		if err != nil {
			return nil, err
		}
		return input.MediaFiles(), nil
	}
	return nil, nil
}

// cycleCellCredit is the credit of the run under ctx: the file the cycle named (recordsOf) and the store the cells go
// to, each cell's code read in the checkout at root (cellCode) by the rule its covered runs are skipped by
// (executedReach); none where no file is named.
func cycleCellCredit(ctx context.Context, root, storeRoot string) (*cellCredit, error) {
	path := recordsOf(ctx).credit
	if path == "" {
		return openCellCredit("", "", nil)
	}
	store, err := filepath.Abs(storeRoot)
	if err != nil {
		return nil, err
	}
	reached, identities := runReach(ctx, root), map[string]string{}
	credit, err := openCellCredit(path, store, cellCode(ctx, root, storeRoot, reached, identities))
	if err != nil {
		return nil, err
	}
	credit.reached = reached
	return credit, nil
}
