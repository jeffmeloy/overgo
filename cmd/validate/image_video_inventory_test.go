package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testskip"
	"overgo/internal/testutil"
)

// Preserve the historical declaration without activating retired task kinds.
const imageVideoInventorySHA256 = "6e9a3eed18b36574393ef1264d64adbff9b94fae5b34c0f9117a17d37e88e205"

type imageVideoInventory struct {
	Version  uint16                    `json:"version"`
	Census   artifact.ID               `json:"census"`
	Tasks    []recipe.Task             `json:"tasks"`
	Cells    []imageVideoInventoryCell `json:"cells"`
	Inactive []imageVideoInactive      `json:"inactive"`
}

type imageVideoInventoryCell struct {
	Name        string                `json:"name"`
	Model       artifact.ID           `json:"model"`
	Task        recipe.Task           `json:"task"`
	Recipe      artifact.ID           `json:"recipe"`
	References  []imageVideoReference `json:"references"`
	Limitations []string              `json:"limitations"`
}

type imageVideoReference struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type imageVideoInactive struct {
	Recipe artifact.ID   `json:"recipe"`
	Status recipe.Status `json:"status"`
}

func loadFrozenMediaInventory(root string) (imageVideoInventory, error) {
	var value imageVideoInventory
	path := filepath.Join(root, "docs/image_video_inventory.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return value, err
	}
	if err := checkMediaProtocolIdentity(raw, imageVideoInventorySHA256); err != nil {
		return value, err
	}
	err = strictjson.DecodeBytes(raw, &value)
	return value, err
}

func checkImageVideoCoverage(value imageVideoInventory, census capabilityCensus, declaredTasks []recipe.Task) error {
	if value.Version != artifact.InitialDocumentVersion || value.Census != census.ID {
		return errors.New("media inventory: census binding differs")
	}
	wantTasks := slices.Clone(declaredTasks)
	tasks := slices.Clone(value.Tasks)
	slices.Sort(tasks)
	slices.Sort(wantTasks)
	if !slices.Equal(tasks, wantTasks) {
		return errors.New("media inventory: task scope differs")
	}
	type cellKey struct {
		model, definition artifact.ID
		task              recipe.Task
	}
	want := map[cellKey]bool{}
	for _, model := range census.Models {
		for _, capability := range model.Capabilities {
			if !slices.Contains(tasks, capability.Task) {
				continue
			}
			if !model.Present || capability.Stale != "" {
				return fmt.Errorf("media inventory: unavailable or stale required model %s", model.Model)
			}
			want[cellKey{model.Model, capability.Recipe, capability.Task}] = true
		}
	}
	if len(want) == 0 || len(value.Cells) != len(want) {
		return errors.New("media inventory: required cell coverage differs")
	}
	for _, cell := range value.Cells {
		key := cellKey{cell.Model, cell.Recipe, cell.Task}
		if !want[key] {
			return errors.New("media inventory: duplicate or substituted model/task/recipe")
		}
		delete(want, key)
		if cell.Name == "" || len(cell.References) == 0 || len(cell.Limitations) == 0 {
			return errors.New("media inventory: reference scope or limitations absent")
		}
	}
	return nil
}

func checkImageVideoReference(root string, reference imageVideoReference) error {
	want, err := hex.DecodeString(reference.SHA256)
	if err != nil || len(want) != sha256.Size || reference.Path == "" {
		return errors.New("media inventory: invalid reference identity")
	}
	var file *os.File
	for _, candidate := range artifact.LocalLocationCandidates(reference.Path) {
		target := candidate
		if !filepath.IsAbs(target) && !isExternalPath(target) {
			target = filepath.Join(root, target)
		}
		if opened, openErr := os.Open(target); openErr == nil {
			file, err = opened, nil
			break
		} else if err == nil {
			err = openErr
		}
	}
	if file == nil {
		return err
	}
	hash := sha256.New()
	_, readErr := io.Copy(hash, file)
	if err := errors.Join(readErr, file.Close()); err != nil {
		return err
	}
	if !slices.Equal(hash.Sum(nil), want) {
		return fmt.Errorf("media inventory: reference %s changed", reference.Path)
	}
	return nil
}

// checkImageVideoDefinitions holds the inventory's cells to their active
// records, and every inactive media recipe in the store to the inventory's
// inactive list or the pending additions.
func checkImageVideoDefinitions(ctx context.Context, store *overgodb.Store, value imageVideoInventory, pending mediaPending) error {
	for _, cell := range value.Cells {
		active, found, err := modelrecipe.ActiveRecord(ctx, store, cell.Model, cell.Task)
		if err != nil || !found || active.Definition.ID != cell.Recipe {
			return fmt.Errorf("media inventory: active recipe differs for %s: %v", cell.Name, err)
		}
		if _, err := runrecord.VerifyEvidence(ctx, store, cell.Recipe, active.Event.Evidence); err != nil {
			return err
		}
		if len(active.Definition.Inputs) == 0 || len(active.Definition.Outputs) == 0 {
			return fmt.Errorf("media inventory: input/output contract absent for %s", cell.Name)
		}
		manifest, found, err := store.Manifest(ctx, cell.Model)
		if err != nil || !found {
			return fmt.Errorf("media inventory: component manifest absent for %s: %v", cell.Name, err)
		}
		if err := manifest.Validate(); err != nil {
			return err
		}
		for _, component := range manifest.Components {
			if _, found, err := store.Artifact(ctx, component.Artifact); err != nil || !found {
				return fmt.Errorf("media inventory: component %s absent: %v", component.Artifact, err)
			}
		}
		for _, dependency := range active.Definition.Dependencies {
			if _, found, err := store.Artifact(ctx, dependency.Artifact); err != nil || !found {
				return fmt.Errorf("media inventory: recipe dependency %s absent: %v", dependency.Artifact, err)
			}
		}
	}
	want := map[artifact.ID]recipe.Status{}
	for _, inactive := range slices.Concat(value.Inactive, pending.inactive()) {
		if _, duplicate := want[inactive.Recipe]; duplicate || inactive.Status == recipe.StatusActive {
			return errors.New("media inventory: duplicate or active entry in inactive inventory")
		}
		want[inactive.Recipe] = inactive.Status
	}
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{recipe.DefinitionDocumentContract()}, Order: overgodb.DocumentOldestFirst,
	}, recipe.ParseDefinition, func(_ overgodb.DocumentView, definition recipe.Definition) error {
		if !slices.Contains(value.Tasks, definition.Task) {
			return nil
		}
		status, found, err := modelrecipe.Status(ctx, store, definition.ID)
		if err != nil || !found {
			return fmt.Errorf("media inventory: lifecycle absent for %s: %v", definition.ID, err)
		}
		if status != recipe.StatusActive {
			if want[definition.ID] != status {
				return fmt.Errorf("media inventory: inactive recipe disposition differs for %s", definition.ID)
			}
			delete(want, definition.ID)
		}
		return nil
	})
	if err != nil {
		return err
	}
	if len(want) != 0 {
		return errors.New("media inventory: inactive recipe absent from store")
	}
	return nil
}

// mediaScopeModels keeps the census entries that carry one of the inventory's
// tasks: the media denominator the frozen inventory answers for. A model
// joining the catalog with only text tasks moves the census without moving
// what this acceptance judges.
func mediaScopeModels(models []censusModel, tasks []recipe.Task) []censusModel {
	var scoped []censusModel
	for _, model := range models {
		if slices.ContainsFunc(model.Capabilities, func(capability censusCapability) bool { return slices.Contains(tasks, capability.Task) }) {
			scoped = append(scoped, model)
		}
	}
	return scoped
}

func TestImageVideoInventoryAcceptance(t *testing.T) {
	t.Parallel()
	testskip.Short(t, "exact media inventory acceptance checks the private snapshot")
	root := testutil.RepoRoot(t)
	value, err := loadFrozenMediaInventory(root)
	if err != nil {
		t.Fatal(err)
	}
	pending, err := loadMediaPending(root)
	if err != nil {
		t.Fatal(err)
	}
	roots, err := dataroot.Resolve(root)
	if err != nil {
		t.Fatal(err)
	}
	store, err := overgodb.OpenReadOnly(retainedReferenceStore(roots.Store))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	census, err := capabilityCensusCodec.Require(t.Context(), store, value.Census)
	if err != nil {
		t.Fatal(err)
	}
	var binding acceptedCensus
	if err := jsonfile.DecodeStrict(filepath.Join(root, "cmd/validate/testdata/media_census.json"), &binding); err != nil {
		t.Fatal(err)
	}
	// The binding names its own base so that one command can accept a new
	// census into it; that base is the frozen inventory's census and no other.
	if binding.Base != census.ID {
		t.Fatalf("the media binding's base is %s, want the frozen inventory's census %s", binding.Base, census.ID)
	}
	if err := checkCensusDisposition(t.Context(), store, binding); err != nil {
		t.Fatal(err)
	}
	current, err := capabilityCensusCodec.Require(t.Context(), store, binding.Current)
	if err != nil {
		t.Fatal(err)
	}
	// The disposition may carry the catalog forward -- text models registered
	// or activated since the inventory froze -- but not the media denominator
	// this inventory answers for: every entry carrying one of its tasks must be
	// the entry it was.
	if !reflect.DeepEqual(mediaScopeModels(census.Models, value.Tasks), mediaScopeModels(current.Models, value.Tasks)) {
		t.Fatal("media census reconciliation changed the media-scope model entries")
	}
	// The live catalog answers to the binding on the same media-scope entries:
	// a model registered after the binding moves the whole census, not the
	// media denominator, so it does not expire this acceptance.
	if err := capabilityCensusCodec.ValidateIdentity(current); err != nil {
		t.Fatal(err)
	}
	live, truncated, err := discovery.RegisteredCatalog(t.Context(), store, catalogLimit, discovery.LoadMemo(t.Context(), store))
	if err != nil || truncated {
		t.Fatalf("live registered catalog: truncated=%t: %v", truncated, err)
	}
	// A pending addition (media_pending.json) is set aside: the rest of the
	// live media scope answers to the binding as before.
	if !sameCensusModels(mediaScopeModels(current.Models, value.Tasks), mediaScopeModels(pending.censusModels(censusModels(live)), value.Tasks)) {
		t.Fatal("the live media-scope entries differ from the bound census; record a new disposition")
	}
	if _, err := readCensusVerifications(t.Context(), store, current); err != nil {
		t.Fatal(err)
	}
	for _, invalid := range []acceptedCensus{
		{Base: census.ID, Current: census.ID, Finding: binding.Finding, Disposition: binding.Disposition},
		{Base: census.ID, Current: binding.Current, Finding: binding.Finding, Disposition: binding.Finding},
		{Base: census.ID, Current: binding.Current, Finding: binding.Disposition, Disposition: binding.Disposition},
	} {
		if err := checkCensusDisposition(t.Context(), store, invalid); err == nil {
			t.Fatal("unbound census or substituted disposition accepted")
		}
	}
	if err := checkImageVideoCoverage(value, census, value.Tasks); err != nil {
		t.Fatal(err)
	}
	if err := checkImageVideoDefinitions(t.Context(), store, value, pending); err != nil {
		t.Fatal(err)
	}
	for _, cell := range value.Cells {
		for _, reference := range cell.References {
			if err := checkImageVideoReference(root, reference); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("%s %s model=%s recipe=%s references=%d; limitations=%v", cell.Name, cell.Task, cell.Model, cell.Recipe, len(cell.References), cell.Limitations)
	}
	for _, name := range []string{"omitted cell", "duplicate cell", "foreign task", "wrong recipe", "wrong census", "missing reference", "omitted declared task", "duplicate declared task"} {
		t.Run(name, func(t *testing.T) {
			changed := value
			changed.Cells = slices.Clone(value.Cells)
			changed.Tasks = slices.Clone(value.Tasks)
			switch name {
			case "omitted cell":
				changed.Cells = changed.Cells[1:]
			case "duplicate cell":
				changed.Cells[1] = changed.Cells[0]
			case "foreign task":
				changed.Cells[0].Task = recipe.TaskVQA
			case "wrong recipe":
				changed.Cells[0].Recipe = changed.Cells[1].Recipe
			case "wrong census":
				changed.Census = artifact.ID{}
			case "missing reference":
				changed.Cells[0].References = nil
			case "omitted declared task":
				changed.Tasks = changed.Tasks[:len(changed.Tasks)-1]
			case "duplicate declared task":
				changed.Tasks[1] = changed.Tasks[0]
			}
			if err := checkImageVideoCoverage(changed, census, value.Tasks); err == nil {
				t.Fatal("invalid media coverage accepted")
			}
		})
	}
	t.Run("changed reference", func(t *testing.T) {
		directory := t.TempDir()
		reference := imageVideoReference{Path: "sample", SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("original")))}
		if err := os.WriteFile(filepath.Join(directory, reference.Path), []byte("changed"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := checkImageVideoReference(directory, reference); err == nil {
			t.Fatal("changed reference accepted")
		}
	})
	t.Run("changed historical declaration", func(t *testing.T) {
		directory := t.TempDir()
		if err := os.Mkdir(filepath.Join(directory, "docs"), 0o700); err != nil {
			t.Fatal(err)
		}
		changed := value
		changed.Tasks = changed.Tasks[:len(changed.Tasks)-1]
		if err := jsonfile.Write(filepath.Join(directory, "docs/image_video_inventory.json"), changed, 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := loadFrozenMediaInventory(directory); err == nil {
			t.Fatal("edited historical inventory accepted")
		}
	})
	t.Logf("frozen census=%s producer=%s original store sequence=%d; current checkpoint census=%s disposition=%s; cells=%d inactive=%d; no model execution", value.Census, census.ProducerCommit, census.StoreSequence, current.ID, binding.Disposition, len(value.Cells), len(value.Inactive))
}
