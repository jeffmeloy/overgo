package scorecard

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTwoJudgesAgreementIsACell holds two judges' agreement on the same cases, rank by rank, to a cell of the second
// judge's row, read from both judges' kept answers (measurements-leave-tests/judge-agreement). Two judges answer one
// calibration, 3 outputs unchanged and blurred, 5 questions of each: the judge the calibration suites name
// (first-judge.gguf) answers 5, 4 and 3 of the unchanged outputs' questions right and 2, 1 and 0 of the blurred ones'.
// Each judge's prompts name it, as a judge's media references hold its identity, so the two answer the same cases by
// name and not the same prompts. The scorecard is built from the store each time the second judge answers again.
//
// Answering as the first does, the second judge's row holds, beside its version readings, one cell more: Kendall's
// tau-b of the two judges' scores of the 6 outputs, 1, naming the first judge; the first judge's row holds none of its
// own. Swapping two outputs' ranks (the third unchanged output answered 2 right and the first blurred one 3) reads
// 13/15, one pair of 15 ordered apart, and its decline from 1 is within the cell's own noise and dropped; nearly
// reversing the ranking (0, 1, 2 and 3, 5, 4) reads -13/15 and the decline stands; and agreeing again after the swap
// files nothing.
func TestTwoJudgesAgreementIsACell(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	const questions = 5
	outputs := []string{"unchanged/o0", "unchanged/o1", "unchanged/o2", "blurred/o0", "blurred/o1", "blurred/o2"}
	environment := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	// wrong is what a judge answers wrong to answer right as many of each output's questions as right says.
	wrong := func(right []int) map[string]bool {
		answered := map[string]bool{}
		for at, output := range outputs {
			for question := right[at]; question < questions; question++ {
				answered[fmt.Sprintf("%s question %d?", output, question)] = true
			}
		}
		return answered
	}
	first := []int{5, 4, 3, 2, 1, 0}
	// read builds the scorecard of a store both judges answered the calibration into, the second judge right as right
	// says, and returns the first judge's row, the second's and the store's root.
	read := func(right []int) (Row, Row, string) {
		t.Helper()
		roots := dataroot.ForBase(t.TempDir())
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(roots.Datasets, evaluation.JudgeCalibrations[0].Suite)), 0o700))
		testcheck.NoError(t, os.WriteFile(filepath.Join(roots.Datasets, evaluation.JudgeCalibrations[0].Suite),
			[]byte(`{"kind":"generated-answer","judge":"first-judge.gguf","cases":[]}`), 0o600))
		store := testcheck.Must(overgodb.Create(roots.Store))(t)
		testcheck.Must(store.Commit(ctx, testcheck.Must(environment.Batch("agreement/environment"))(t)))(t)
		var entries []discovery.CatalogEntry
		for _, judge := range []struct {
			file  string
			right []int
		}{{"first-judge.gguf", first}, {"second-judge.gguf", right}} {
			weights := []byte(judge.file + " weights")
			weightsID := testutil.ArtifactBytesID(t, artifact.KindTensorSet, weights)
			manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: weightsID}}))(t)
			modelDefinition := testutil.ArtifactID(t, artifact.KindModelDefinition, judge.file)
			testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "agreement/" + judge.file, Artifacts: []artifact.Descriptor{{ID: weightsID, Size: uint64(len(weights))}, {ID: modelDefinition}},
				Manifests: []artifact.Manifest{manifest}}))(t)
			definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskGeneration, manifest.ID))(t)
			if _, _, err := modelrecipe.PublishCandidate(ctx, store, "agreement/candidate/"+judge.file, definition); err != nil {
				t.Fatal(err)
			}
			suite := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: "fixture/agreement/v1", Source: "judge-calibration/agreement",
				Transforms: []string{evaluation.TransformTrimSpace}, Versions: &evaluation.OutputVersions{Reference: "unchanged", Compared: []string{"blurred"}}}
			for _, output := range outputs {
				for question := range questions {
					suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{
						Name: fmt.Sprintf("%s/%d", output, question), Group: output, MaxTokens: 1, Answers: []string{"A"},
						Prompt: fmt.Sprintf("asked of %s: %s question %d?", judge.file, output, question),
					})
				}
			}
			identity := modelrecipe.ProgramIdentity{Model: manifest.ID, Definition: modelDefinition, Recipe: definition.ID}
			campaign := testcheck.Must(evaluation.NewCampaign(store, looker{wrong(judge.right)}, identity, environment, strings.Repeat("a", 40)))(t)
			testcheck.Must(campaign.Evaluate(ctx, testcheck.Must(evaluation.CompileSuite(testcheck.Must(json.Marshal(suite))(t), campaign.Authorities()))(t)))(t)
			entries = append(entries, discovery.CatalogEntry{Model: manifest.ID, Location: filepath.Join(roots.Models, judge.file), Present: true,
				State:        modelrecipe.ModelState{Verification: modelrecipe.StateNotVerified},
				Capabilities: []discovery.Capability{{Task: recipe.TaskGeneration, Recipe: definition.ID}}})
		}
		rows := testcheck.Must(build(ctx, store, entries, false))(t).Rows
		testcheck.NoError(t, store.Close())
		if len(rows) != 2 || rows[0].Name != "first-judge" || rows[1].Name != "second-judge" {
			t.Fatalf("the scorecard holds %d rows, want the two judges'", len(rows))
		}
		return rows[0], rows[1], roots.Store
	}
	// agreement is a row's one held-out cell that reads no version: the two judges' agreement.
	agreement := func(row Row) (Cell, bool) {
		cells := slices.DeleteFunc(slices.Clone(row.Heldout), func(cell Cell) bool { return cell.Version != nil })
		if len(cells) != 1 {
			return Cell{}, false
		}
		return cells[0], true
	}

	namedRow, alike, _ := read(first)
	if cell, found := agreement(namedRow); found || len(namedRow.Heldout) == 0 {
		t.Errorf("the named judge's row holds %d readings and an agreement %q, want its version readings alone", len(namedRow.Heldout), cell.QualityText())
	}
	cell, found := agreement(alike)
	if !found {
		t.Fatalf("the second judge's row holds %d readings and no agreement with the named judge", len(alike.Heldout))
	}
	t.Logf("answering as the named judge, the agreement reads %q", cell.QualityText())
	if cell.Value != 1 || cell.Cases != uint64(len(outputs)) || !cell.Measured() || cell.Direction != runrecord.DirectionMaximize ||
		!strings.Contains(cell.Contract.Metric, "first-judge.gguf") || !strings.Contains(cell.QualityText(), "first-judge.gguf") {
		t.Fatalf("the agreement reads %q (value %v on %d cases, metric %q), want 1 on the %d outputs, naming first-judge.gguf",
			cell.QualityText(), cell.Value, cell.Cases, cell.Contract.Metric, len(outputs))
	}

	swappedNamed, swapped, swappedRoot := read([]int{5, 4, 2, 3, 1, 0})
	reversedNamed, reversed, reversedRoot := read([]int{0, 1, 2, 3, 5, 4})
	for _, later := range []struct {
		name       string
		then, now  Row
		named      Row
		root       string
		value      float64
		filed      bool
		stands     bool
		judgedText string
	}{
		{"two outputs swapped", alike, swapped, swappedNamed, swappedRoot, 13.0 / 15, true, false, "is judged against 2 times"},
		{"nearly reversed", alike, reversed, reversedNamed, reversedRoot, -13.0 / 15, true, true, "is judged against 2 times"},
		{"agreeing again after the swap", swapped, alike, namedRow, "", 1, false, false, ""},
	} {
		now, found := agreement(later.now)
		if !found || now.Value != later.value || now.Contract != cell.Contract {
			t.Fatalf("%s: the agreement reads %q on %+v, want %v on %+v", later.name, now.QualityText(), now.Contract, later.value, cell.Contract)
		}
		records := []Record{{Commit: "a", Rows: []Row{namedRow, later.then}}, {Commit: "b", Rows: []Row{later.named, later.now}}}
		key := regressionKey(later.now, metric.Quality, now)
		gaps := slices.DeleteFunc(records[1].Gaps(Reference(History{records: records})), func(gap Gap) bool { return gap.Key != key })
		if (len(gaps) == 1) != later.filed {
			t.Errorf("%s: read at %v after %v, the agreement filed %d declines, want a decline %t", later.name, now.Value, later.then.Heldout, len(gaps), later.filed)
			continue
		}
		if !later.filed {
			continue
		}
		kept, dropped := Supported(ctx, later.root, gaps)
		said := strings.Join(dropped, "\n")
		if len(kept) == 1 {
			said = kept[0].Detail
		}
		t.Logf("%s, read %q: %s", later.name, now.QualityText(), said)
		if (len(kept) == 1) != later.stands || len(kept)+len(dropped) != 1 || !strings.Contains(said, later.judgedText) {
			t.Errorf("%s: the decline to %v ±%v kept %d and dropped %q, want it standing %t, judged by its noise", later.name, now.Value, now.Noise, len(kept), dropped, later.stands)
		}
	}
}
