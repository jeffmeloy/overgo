package main

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
)

// The inventory starts from the model directories on disk, where the
// validation plan starts from the registered models, so a directory nothing
// has registered is reported instead of being absent from every listing.

// Directory standings, from least to most complete.
const (
	standingNotAModel    = "not-a-model"
	standingUnregistered = "unregistered"
	standingRegistered   = "registered"
	standingActivated    = "activated"
)

// standingOrder ranks the standings a registered model can have.
var standingOrder = []string{standingRegistered, standingActivated}

// guardValidation is the validation whose record is the long-form guard's.
const guardValidation = "guard"

// servingValidation is the validation whose record is a measured serving
// attempt: recipe measure's run of the active recipe on the request its
// verification ran, which times the load beside the prefill and decode, as
// the scorecard's serving cells read it.
const servingValidation = "serving"

// How a registered model is tied to a directory.
const (
	linkLocation  = "location"
	linkConverted = "converted-from"
)

// weightExtensions mark a file that holds model weights.
var weightExtensions = []string{".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt"}

// modelConfigFile declares a checkpoint's architecture.
const modelConfigFile = "config.json"

// verifyCommand is the form recipe verify takes, as its own usage states it:
// a task and an input suite come before the model, and neither is guessed.
const verifyCommand = "go run ./cmd/recipe verify -task TASK -input SUITE.json "

// modelDirectory is what the inventory reads from one directory on disk.
type modelDirectory struct {
	Path          string
	Weights       bool
	ModelType     string
	ConfigDigests []string
	// Unread says what of the directory's config could not be read.
	Unread []string
}

// InventoryModel is one registered model tied to a directory and the
// validation cells its declared functions derive.
type InventoryModel struct {
	Model    artifact.ID       `json:"model"`
	Location string            `json:"location"`
	Link     string            `json:"link"`
	Standing string            `json:"standing"`
	Cells    []ModelValidation `json:"cells"`
}

// DirectoryInventory is one model directory's standing. ModelType is the
// architecture its config declares, verbatim: whether a recipe supports it is
// decided by recipe verify against the registered profile, because the
// declared name and the runtime's name for one architecture differ in form
// (qwen3_5 and qwen35) and matching them here reported a supported one as not.
type DirectoryInventory struct {
	Directory string `json:"directory"`
	Standing  string `json:"standing"`
	ModelType string `json:"model_type,omitzero"`
	// Proven is the file whose evidence gives the directory its standing:
	// a directory holds conversions and superseded files beside it, and its
	// label alone does not say which one the evidence is for.
	Proven   string           `json:"proven,omitzero"`
	Models   []InventoryModel `json:"models,omitempty"`
	Commands []string         `json:"commands,omitempty"`
	// Unread says what the inventory could not read of the directory: a config, or the command that would advance a
	// cell, which then falls back to the verification it asks.
	Unread []string `json:"unread,omitempty"`
}

// readModelDirectory reads the facts of one directory: whether it holds
// weights, its checkout's administration left out (dataroot.WalkData), the
// architecture its config declares, and the digests of the config
// files a conversion records -- the content by which a converted model is
// tied back to the directory it was converted from, wherever its file lives.
func readModelDirectory(path string) (modelDirectory, error) {
	directory := modelDirectory{Path: path}
	err := dataroot.WalkData(path, func(_ string, entry os.DirEntry, walkErr error) error {
		if walkErr == nil && !entry.IsDir() && slices.Contains(weightExtensions, strings.ToLower(filepath.Ext(entry.Name()))) {
			directory.Weights = true
			return filepath.SkipAll
		}
		return walkErr
	})
	if err != nil {
		return modelDirectory{}, err
	}
	// A directory whose config is absent or malformed still has a standing:
	// it declares no architecture and is tied to nothing by content, and a
	// malformed one says why (Unread).
	_, _, sources, err := modelartifact.ReadModelConfigComponents(path)
	if err != nil {
		directory.Unread = append(directory.Unread, err.Error())
	}
	for _, source := range sources {
		directory.ConfigDigests = append(directory.ConfigDigests, source.SHA256)
	}
	var declared struct {
		ModelType string `json:"model_type"`
	}
	switch kept, err := jsonfile.DecodeKept(filepath.Join(path, modelConfigFile), &declared); {
	case err != nil:
		directory.Unread = append(directory.Unread, err.Error())
	case kept:
		directory.ModelType = declared.ModelType
	}
	return directory, nil
}

// convertedSources maps each model that carries a model-config declaration to
// the digests of the config files it was extracted from.
func convertedSources(ctx context.Context, store overgodb.DocumentReader) (map[artifact.ID][]string, error) {
	recorded, err := modelartifact.ConfigSources(ctx, store)
	sources := map[artifact.ID][]string{}
	for model, files := range recorded {
		for _, source := range files {
			sources[model] = append(sources[model], source.SHA256)
		}
	}
	return sources, err
}

// buildInventory ties the registered cells to the directories and states each
// directory's standing. A model is tied by its location beneath the directory,
// or by a recorded config file whose content is the directory's own; never by
// a name. A trained model holds the config of the model it was trained from,
// so content ties it to nothing, either way: that model's conversions are no
// conversion of these weights. A model with a cell that lacks an activation, or a stale one, is
// registered; one whose cells are all activated is activated. Whether its
// evidence holds is the cycle's to say, which re-acquires every activated
// cell. A directory takes the standing of its best model, because a
// superseded artifact left beside an activated one -- a conversion from before
// a fix -- does not make the model any less activated. Every model that is
// only registered keeps its command, into the selected store.
func buildInventory(directories []modelDirectory, cells []ModelValidation, converted map[artifact.ID][]string, store string) []DirectoryInventory {
	inventory := make([]DirectoryInventory, 0, len(directories))
	for _, directory := range directories {
		entry := DirectoryInventory{
			Directory: filepath.ToSlash(directory.Path), ModelType: directory.ModelType,
		}
		prefix := strings.ToLower(artifact.NormalizeSlashes(directory.Path)) + "/"
		tied := map[artifact.ID]int{}
		located := func(cell ModelValidation) bool {
			return strings.HasPrefix(strings.ToLower(artifact.NormalizeSlashes(cell.Location))+"/", prefix)
		}
		trained := slices.ContainsFunc(cells, func(cell ModelValidation) bool { return cell.Trained && located(cell) })
		for _, cell := range cells {
			link := ""
			switch {
			// A model served from the directory's own files is located at the directory itself.
			case located(cell):
				link = linkLocation
			case !trained && !cell.Trained && slices.ContainsFunc(converted[cell.Model], func(digest string) bool { return slices.Contains(directory.ConfigDigests, digest) }):
				link = linkConverted
			default:
				continue
			}
			index, known := tied[cell.Model]
			if !known {
				index = len(entry.Models)
				tied[cell.Model] = index
				entry.Models = append(entry.Models, InventoryModel{Model: cell.Model, Location: cell.Location, Link: link})
			}
			entry.Models[index].Cells = append(entry.Models[index].Cells, cell)
		}
		var unread []string
		entry.Standing, entry.Commands, unread = directoryStanding(directory, entry.Models, store)
		entry.Unread = slices.Concat(directory.Unread, unread)
		if entry.Standing != standingRegistered {
			if proven := slices.IndexFunc(entry.Models, func(model InventoryModel) bool { return model.Standing == entry.Standing }); proven >= 0 {
				entry.Proven = entry.Models[proven].Location
			}
		}
		inventory = append(inventory, entry)
	}
	slices.SortFunc(inventory, func(left, right DirectoryInventory) int { return cmp.Compare(left.Directory, right.Directory) })
	return inventory
}

// directoryStanding states the standing and the commands that would advance
// it: onboarding an unregistered directory, activating a cell that lacks an
// activation or holds a stale one. It states each model's own standing in
// place, and what of a cell's command could not be read.
func directoryStanding(directory modelDirectory, models []InventoryModel, store string) (string, []string, []string) {
	if len(models) == 0 {
		if !directory.Weights {
			return standingNotAModel, nil, nil
		}
		return standingUnregistered, []string{onboardCommand + filepath.ToSlash(directory.Path)}, nil
	}
	var commands, unread []string
	advance := func(cell ModelValidation, model artifact.ID) {
		command := verifyCommand + model.String()
		if name, args, err := reacquireCommand(cell, store); err != nil {
			unread = append(unread, fmt.Sprintf("the command of %s %s, so its verification is asked: %v", model, cell.Validation, err))
		} else {
			command = name + " " + strings.Join(args, " ")
		}
		if !slices.Contains(commands, command) {
			commands = append(commands, command)
		}
	}
	best := slices.Index(standingOrder, standingRegistered)
	for index, tied := range models {
		standing := standingActivated
		for _, cell := range tied.Cells {
			if !cell.Recipe.Valid() || cell.Stale != "" {
				standing = standingRegistered
				advance(cell, tied.Model)
			}
		}
		models[index].Standing = standing
		best = max(best, slices.Index(standingOrder, standing))
	}
	return standingOrder[best], commands, unread
}

// modelDirectories reads every immediate subdirectory of the roots that is no
// checkout's administration (dataroot.IsAdmin). A root is
// made absolute first, because registrations record absolute locations and a
// relative root would tie no model to its directory.
func modelDirectories(roots []string) ([]modelDirectory, error) {
	var directories []modelDirectory
	for _, root := range roots {
		root, err := filepath.Abs(root)
		if err != nil {
			return nil, err
		}
		entries, err := os.ReadDir(root)
		if err != nil {
			return nil, err
		}
		for _, entry := range entries {
			if !entry.IsDir() || dataroot.IsAdmin(entry.Name()) {
				continue
			}
			directory, err := readModelDirectory(filepath.Join(root, entry.Name()))
			if err != nil {
				return nil, err
			}
			directories = append(directories, directory)
		}
	}
	return directories, nil
}
