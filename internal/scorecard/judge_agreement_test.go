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
	first := []int{5, 4, 3, 2, 1, 0}
	// read builds the scorecard of a store both judges answered the calibration into, the second judge right as right
	// says, and returns the first judge's row, the second's and the store's root.
	read := func(right []int) (Row, Row, string) {
		t.Helper()
		return judgedCalibration(t, [2][]int{first, right}, [2][]string{})
	}
	outputs, agreement := agreementOutputs, agreementOf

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

// agreementOutputs are the outputs two judges read in their calibration, unchanged and blurred, each asked
// agreementQuestions questions.
var agreementOutputs = []string{"unchanged/o0", "unchanged/o1", "unchanged/o2", "blurred/o0", "blurred/o1", "blurred/o2"}

// agreementQuestions is how many questions a calibration asks of each of its outputs.
const agreementQuestions = 5

// judgedCalibration builds the scorecard of a store two judges answered one calibration into, the judge the
// calibration suites name (first-judge.gguf) and a second (second-judge.gguf): each answers right as many of each
// output's questions as its right says and is asked none of the cases its skipped names. Each judge's prompts name it,
// as a judge's media references hold its identity, so the two answer the same cases by name and not the same prompts.
// It returns the first judge's row, the second's and the store's root.
func judgedCalibration(t *testing.T, right [2][]int, skipped [2][]string) (Row, Row, string) {
	t.Helper()
	ctx := t.Context()
	environment := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(roots.Datasets, evaluation.JudgeCalibrations[0].Suite)), 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(roots.Datasets, evaluation.JudgeCalibrations[0].Suite),
		[]byte(`{"kind":"generated-answer","judge":"first-judge.gguf","cases":[]}`), 0o600))
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(environment.Batch("agreement/environment"))(t)))(t)
	var entries []discovery.CatalogEntry
	for at, file := range []string{"first-judge.gguf", "second-judge.gguf"} {
		weights := []byte(file + " weights")
		weightsID := testutil.ArtifactBytesID(t, artifact.KindTensorSet, weights)
		manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: weightsID}}))(t)
		modelDefinition := testutil.ArtifactID(t, artifact.KindModelDefinition, file)
		testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "agreement/" + file, Artifacts: []artifact.Descriptor{{ID: weightsID, Size: uint64(len(weights))}, {ID: modelDefinition}},
			Manifests: []artifact.Manifest{manifest}}))(t)
		definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskGeneration, manifest.ID))(t)
		if _, _, err := modelrecipe.PublishCandidate(ctx, store, "agreement/candidate/"+file, definition); err != nil {
			t.Fatal(err)
		}
		suite := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: "fixture/agreement/v1", Source: "judge-calibration/agreement",
			Transforms: []string{evaluation.TransformTrimSpace}, Versions: &evaluation.OutputVersions{Reference: "unchanged", Compared: []string{"blurred"}}}
		// wrong is what the judge answers wrong to answer right as many of each output's questions as its right says.
		wrong := map[string]bool{}
		for index, output := range agreementOutputs {
			for question := range agreementQuestions {
				name := fmt.Sprintf("%s/%d", output, question)
				if slices.Contains(skipped[at], name) {
					continue
				}
				prompted := fmt.Sprintf("%s question %d?", output, question)
				if question >= right[at][index] {
					wrong[prompted] = true
				}
				suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{
					Name: name, Group: output, MaxTokens: 1, Answers: []string{"A"}, Prompt: fmt.Sprintf("asked of %s: %s", file, prompted),
				})
			}
		}
		identity := modelrecipe.ProgramIdentity{Model: manifest.ID, Definition: modelDefinition, Recipe: definition.ID}
		campaign := testcheck.Must(evaluation.NewCampaign(store, looker{wrong}, identity, environment, strings.Repeat("a", 40)))(t)
		testcheck.Must(campaign.Evaluate(ctx, testcheck.Must(evaluation.CompileSuite(testcheck.Must(json.Marshal(suite))(t), campaign.Authorities()))(t)))(t)
		entries = append(entries, discovery.CatalogEntry{Model: manifest.ID, Location: filepath.Join(roots.Models, file), Present: true,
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

// agreementOf is a row's one held-out cell that reads no version: the two judges' agreement.
func agreementOf(row Row) (Cell, bool) {
	cells := slices.DeleteFunc(slices.Clone(row.Heldout), func(cell Cell) bool { return cell.Version != nil })
	if len(cells) != 1 {
		return Cell{}, false
	}
	return cells[0], true
}

// TestJudgeAgreementCannotLoseACaseAJudgeLeftOut holds two judges' agreement to every case their calibration's suite
// declares (judge-agreement-cases/do): agreementCell paired the two judges' scores only on the cases both answered, so
// a case either judge left unanswered dropped from the agreement unseen. Two judges answer alike, and their agreement
// reads 1 over the 6 outputs. Then one question goes unanswered by the second judge, or by the named one, whose suite
// declares the calibration's cases, each read from a reading of its suite asked without that question: the agreement
// read 1 again, over the cases both answered, as though nothing was missing. Now it is unjudged, its reason naming the
// case, and a record that read the two judges agreeing holds no verdict on it.
func TestJudgeAgreementCannotLoseACaseAJudgeLeftOut(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	alike := []int{5, 4, 3, 2, 1, 0}
	// agreed is the two judges' agreement read from their readings of the calibration, the one each judge's row holds
	// of its compared version, and the second judge's row.
	agreed := func(skipped [2][]string) (Cell, bool, Row) {
		t.Helper()
		named, second, root := judgedCalibration(t, [2][]int{alike, alike}, skipped)
		var versions [2]Cell
		for at, row := range []Row{named, second} {
			versions[at] = row.Heldout[slices.IndexFunc(row.Heldout, func(cell Cell) bool { return cell.Version != nil })]
		}
		store := testcheck.Must(overgodb.OpenReadOnly(root))(t)
		defer store.Close()
		cell, read := agreementCell(ctx, store, "first-judge.gguf", versions[0], versions[1])
		return cell, read, second
	}
	whole, read, agreeing := agreed([2][]string{})
	if !read || !whole.Measured() || whole.Value != 1 {
		t.Fatalf("two judges answering every case alike read the agreement %+v (read %t), want 1", whole, read)
	}
	agreeing.Heldout = append(slices.DeleteFunc(agreeing.Heldout, func(cell Cell) bool { return cell.Agreement != nil }), whole)
	for _, left := range []struct {
		judge   string
		skipped [2][]string
		out     string
	}{
		{"the second judge", [2][]string{nil, {"blurred/o2/4"}}, "blurred/o2/4"},
		{"the named judge", [2][]string{{"unchanged/o0/0"}, nil}, "unchanged/o0/0"},
	} {
		cell, read, row := agreed(left.skipped)
		if !read || cell.Measured() || !strings.Contains(cell.Reason, left.out) || cell.Contract.Metric != whole.Contract.Metric {
			t.Errorf("%s leaving %s unanswered: the agreement reads %q as %s (read %t, measured %t) because %q; want it unjudged as %s, naming the case",
				left.judge, left.out, cell.QualityText(), cell.Contract.Metric, read, cell.Measured(), cell.Reason, whole.Contract.Metric)
			continue
		}
		row.Heldout = append(slices.DeleteFunc(row.Heldout, func(cell Cell) bool { return cell.Agreement != nil }), cell)
		if comparisons := (Pair{Before: &agreeing, After: &row}).Compare(metric.Quality); !slices.ContainsFunc(comparisons, func(compared Comparison) bool {
			return compared.Then.Contract == whole.Contract && compared.Verdict == Unknown
		}) {
			t.Errorf("%s leaving %s unanswered: the record that read the judges agreeing compares %+v, want no verdict on their agreement", left.judge, left.out, comparisons)
		}
	}
}
