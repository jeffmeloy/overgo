package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/cuda/nvvfx"
	"overgo/internal/evaluation"
	"overgo/internal/gosource"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/trainingworkflow"
)

// cellCreditMode keeps a cycle's credit private to the checkout's owner.
const cellCreditMode = 0o600

// cellCredit is how each cell this cycle measured last ended, kept in a file so a killed run's work survives it, by the
// cell's inputs: what it consumes (cellKey) and the code its command runs (code). A cell is credited where it passed
// under the inputs it has now, whatever the commit, so a rerun after a fix runs only the cells the fix reached, those
// that failed and those never run, the failed first (cells-resume-by-inputs: credit kept by commit had gone with every
// fix, and a 3h15m cells phase that failed on one cell ran whole again). A credit for another store is none.
type cellCredit struct {
	path  string
	Store string             `json:"store"`
	Cells map[string]cellEnd `json:"cells"`
	code  func(ModelValidation) (string, error)
}

// cellEnd is how a cell's measurement ended under the inputs it was kept by.
type cellEnd struct {
	Failed bool      `json:"failed,omitzero"`
	Ended  time.Time `json:"ended"`
}

// openCellCredit reads the credit at path for store, a cell's code named by code; an absent path keeps none, a file
// kept for another store holds none, as does one kept by commit before cells were kept by their inputs, which names no
// inputs; and one that cannot be read is an error, which the credit's next cell would otherwise write over (SQA-685).
func openCellCredit(path, store string, code func(ModelValidation) (string, error)) (*cellCredit, error) {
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
	return credit, nil
}

// cellKey names a cell by what a run of it consumes: its model, task, validation, protocol,
// recipe, weights, the committed inputs its training and projection runs read and what the
// files its command is given were when it was bound, and not by what a run changes (the cost
// it measured, why it is scheduled), so a changed input is a different cell and a measured one is the same. Its
// model and recipe are read by their text, which their JSON spells, and none where a cell has none, as the upscale
// reading, of no model, has none: an identity that is none had failed the key, which kept the cell no credit.
func cellKey(cell ModelValidation) string {
	consumed, err := json.Marshal([]any{
		cell.Model.String(), cell.Kind, cell.Validation, cell.Recipe.String(), cell.Protocol, cell.Location, cell.Directory,
		cell.Grounding, cell.Objective, cell.Conditioning, cell.Projector, cell.Consumed,
	})
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(consumed)
	return hex.EncodeToString(sum[:])
}

// consumedFiles qualifies resume credit by declared model components and explicit file inputs.
//   - Every component is read through artifact identity once per binding
//   - A view's component is an image no file holds: what it consumes is its directory's files, each read by its bytes
//   - A directory containing undeclared files or directory links authorizes no credit
//   - Missing content authorizes no credit
//   - Relative command inputs are the checkout's, which the cell's code names (repositoryInputs)
//   - The upscale reading's is the effects runtime it reads, which no manifest declares, by what it is (nvvfx.Identity)
//
// What the code a cell's command runs is, is no input it consumes: every key had hashed the execution identity of
// internal/mediacapability, which reaches 38 model packages, so an edit to one voided every cell's credit (SQA-688).
func consumedFiles(ctx context.Context, store *overgodb.Store, cell ModelValidation, listed map[string]string) string {
	_, given, err := reacquireCommand(cell, "")
	if err != nil {
		return ""
	}
	if store == nil {
		return rand.Text()
	}
	if cell.Validation == upscaleReading {
		// The clips it reads are the data's, which its code holds (cellCode); a runtime that cannot be named authorizes no
		// credit, as missing content does, and its command refuses it by name.
		if runtime, err := nvvfx.Identity(store.DataRoots()); err == nil {
			return runtime
		}
		return rand.Text()
	}
	manifest, found, err := store.Manifest(ctx, cell.Model)
	if err != nil || !found {
		return rand.Text()
	}
	inputs := map[string]string{}
	for _, component := range manifest.Components {
		path, err := artifact.AvailablePath(ctx, store, component.Artifact, artifact.LocationFile)
		if err == nil {
			inputs[path] = component.Artifact.DigestHex()
			continue
		}
		directory, err := artifact.AvailablePath(ctx, store, component.Artifact, artifact.LocationDirectory)
		if err != nil || viewFiles(directory, inputs) != nil {
			return rand.Text()
		}
	}
	for _, path := range append(given, cell.Location) {
		if path != cell.Location && !filepath.IsAbs(path) {
			continue
		}
		info, err := os.Stat(path)
		if err != nil {
			return rand.Text()
		}
		if info.IsDir() {
			err = eachModelFile(path, func(canonical string) error {
				if _, declared := inputs[canonical]; !declared {
					return errors.New("consumed directory has an undeclared input")
				}
				return nil
			})
			if err != nil {
				return rand.Text()
			}
		} else {
			if !info.Mode().IsRegular() {
				return rand.Text()
			}
			canonical, err := pathidentity.Canonical(path)
			if err != nil {
				return rand.Text()
			}
			if _, known := inputs[canonical]; !known {
				inputs[canonical] = ""
			}
		}
	}
	paths := make([]string, 0, len(inputs))
	for path := range inputs {
		paths = append(paths, path)
	}
	slices.Sort(paths)
	named := sha256.New()
	for _, path := range paths {
		if ctx.Err() != nil {
			return rand.Text()
		}
		identity, read := listed[path]
		if !read {
			content, err := artifact.IdentifyFile(artifact.KindFile, path)
			if err != nil {
				identity = rand.Text()
			} else {
				identity = content.DigestHex()
			}
			listed[path] = identity
		}
		if expected := inputs[path]; expected != "" && identity != expected {
			return rand.Text()
		}
		fmt.Fprintln(named, path, identity)
	}
	return hex.EncodeToString(named.Sum(nil))
}

// viewFiles declares every regular file under a view's directory as consumed, with no digest to expect: the view's
// image is no file's bytes, so each file's own identity keys the credit. A README changing costs a credit, which is
// the safe way round; a file that is no regular file has no authority.
func viewFiles(directory string, inputs map[string]string) error {
	return eachModelFile(directory, func(canonical string) error {
		inputs[canonical] = ""
		return nil
	})
}

// gitAdministration is where a model's checkout keeps its version control: no model reads it, and walked as the
// model's files it named 127 paths and 15.65 GB in the run at efa59bd59, two of them a second copy of Gemma's weight
// shards, so a changed git log changed a cell's key and the obligations a retry is credited under (SQA-518).
const gitAdministration = ".git"

// eachModelFile calls each with the canonical path of every regular file under directory, its git administration left
// out, and refuses a file that is no regular file.
func eachModelFile(directory string, each func(canonical string) error) error {
	return filepath.Walk(directory, func(file string, entry fs.FileInfo, walkErr error) error {
		switch {
		case walkErr != nil:
			return walkErr
		case entry.Name() == gitAdministration && entry.IsDir():
			return filepath.SkipDir
		case entry.Name() == gitAdministration, entry.IsDir():
			return nil
		}
		target, err := os.Stat(file)
		if err != nil || !target.Mode().IsRegular() {
			return errors.New("a model's directory holds a file with no regular authority")
		}
		canonical, err := pathidentity.Canonical(file)
		if err != nil {
			return err
		}
		return each(canonical)
	})
}

// inputs is the key cell's credit is kept under: what it consumes and the code its command runs.
func (credit *cellCredit) inputs(cell ModelValidation) (string, error) {
	key := cellKey(cell)
	if key == "" || credit.code == nil {
		return key, nil
	}
	code, err := credit.code(cell)
	return key + " " + code, err
}

// standing says whether cell passed under the inputs it has now, which credits it, and whether it failed last under any
// inputs, which runs it among the first.
func (credit *cellCredit) standing(cell ModelValidation) (passed, failed bool, err error) {
	key, err := credit.inputs(cell)
	if err != nil || key == "" {
		return false, false, err
	}
	end, kept := credit.Cells[key]
	consumed := cellKey(cell) + " "
	for held, other := range credit.Cells {
		failed = failed || other.Failed && (held == key || strings.HasPrefix(held, consumed))
	}
	return kept && !end.Failed, failed, nil
}

// record keeps how cell's measurement ended under its inputs; with no file the credit is not kept.
func (credit *cellCredit) record(cell ModelValidation, failed bool) error {
	key, err := credit.inputs(cell)
	if err != nil || key == "" || credit.path == "" {
		return err
	}
	credit.Cells[key] = cellEnd{Failed: failed, Ended: time.Now()}
	return jsonfile.Write(credit.path, credit, cellCreditMode)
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

// cellCode names what a cell's command runs and reads in the checkout at root: the build identity of the binary its go
// command builds, with its build tags and, for go test, its tests (gosource.BuildIdentity over commandBuild); every
// repository file it reads, by its bytes (repositoryInputs); and the machine and the data it reads, which a cell's
// measurement depends on as much as on its code. Each build and file is read once. The test verb and the tags had been
// dropped and relative inputs skipped, so an edited test, a tagged file, a changed corpus or oracle left a cell's pass
// credited (SQA-687).
func cellCode(ctx context.Context, root, storeRoot string) func(ModelValidation) (string, error) {
	identities, files := map[string]string{}, map[string]string{}
	// The machine and the data are read once a run: every cell's code had walked the data root again (SQA-690).
	data, machine := sync.OnceValues(plan.CurrentDataDigest), sync.OnceValue(plan.MachineIdentity)
	return func(cell ModelValidation) (string, error) {
		_, args, _, err := cellCommand(cell, storeRoot)
		if err != nil {
			return "", err
		}
		build := commandBuild(args)
		if build == nil {
			return "", fmt.Errorf("the command %q names no package whose code it runs", strings.Join(args, " "))
		}
		named := strings.Join(build, " ")
		identity, read := identities[named]
		if !read {
			if identity, err = gosource.BuildIdentity(ctx, root, build...); err != nil {
				return "", err
			}
			identities[named] = identity
		}
		inputs, err := repositoryInputs(root, cell, args, files)
		if err != nil {
			return "", err
		}
		digest, err := data()
		return strings.Join([]string{identity, inputs, machine(), digest}, " "), err
	}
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

// repositoryInputs names, by their bytes, the files in the checkout at root a cell's command reads: each argument that
// names one relative to root, a directory read whole, its grounding, and the committed files its producer reads by its
// own path or through a manifest (producerReads); for go test, the fixture tree and each tested package's testdata,
// which its tests read by their own paths. files keeps each file's digest for the run. A default directory, a
// manifest's media and the smoke oracles had been left out, then every sibling of a file taken in, which missed a
// suite's pictures in another directory and voided cells on an unrelated edit beside their grounding (SQA-687).
func repositoryInputs(root string, cell ModelValidation, args []string, files map[string]string) (string, error) {
	built := map[string]bool{}
	for _, arg := range commandBuild(args) {
		built[arg] = true
	}
	read, err := producerReads(root, cell)
	if err != nil {
		return "", err
	}
	var trees, paths []string
	for _, arg := range append(append(slices.Clone(args[1:]), cell.Grounding), read...) {
		if arg == "" || built[arg] || strings.HasPrefix(arg, "-") || filepath.IsAbs(arg) {
			continue
		}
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
			paths = append(paths, filepath.ToSlash(arg))
		}
	}
	if args[0] == "test" {
		trees = append(trees, fixtureTree)
		for _, arg := range args[1:] {
			if strings.HasPrefix(arg, "./") {
				trees = append(trees, filepath.ToSlash(filepath.Join(arg, "testdata")))
			}
		}
	}
	for _, tree := range trees {
		err := filepath.WalkDir(filepath.Join(root, filepath.FromSlash(tree)), func(path string, entry fs.DirEntry, err error) error {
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

// producerReads are the committed files in the checkout at root a cell's producer reads by its own path or through a
// manifest, read by the producer's own reader: a DNA guard's smoke oracles and the references they declare, the pictures
// the moss route's list names, and the files an exact projection suite's cases name, wherever they stand.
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
	case cell.Grounding == mossGrounding:
		pictures, _, err := trainingworkflow.PictureManifest(filepath.Join(root, filepath.FromSlash(mossGrounding)))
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
	}
	return nil, nil
}

// cycleCellCredit is the credit of this run: the file the cycle named and the store the cells go to, each cell's code
// read in the checkout at root (cellCode); none where no file is named.
func cycleCellCredit(ctx context.Context, root, storeRoot string) (*cellCredit, error) {
	path := os.Getenv(clioptions.CycleCreditEnvironment)
	if path == "" {
		return openCellCredit("", "", nil)
	}
	store, err := filepath.Abs(storeRoot)
	if err != nil {
		return nil, err
	}
	return openCellCredit(path, store, cellCode(ctx, root, storeRoot))
}
