package server

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/tabularicl"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserATablesRowsAreClassed holds a table model's use from the page (page-data/table). Its request is
// the table's cells as one list of numbers, its answers as another and three counts, which nobody types, so the
// Generate tab stands a table before the model's controls: a person pastes it, its first row the columns' names,
// and chooses the column to class. The rows with an answer there teach the model and come first, the rows without
// one are the ones classed, a column of words is a column of categories, and the controls are filled from it. The
// request the model is given is one it accepts (tabularicl.ValidateRequest), and the result shows each classed row
// with its class by the name the table gave it, the greatest score among the classes the table has: the model's
// answer is wider than the table's classes here, and its extra score is not read as a class. The model is the
// fixture's, which answers with stored predictions.
func TestWebUIBrowserATablesRowsAreClassed(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the table leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := media.config.Repository
	// Five rows, three scores a row: the two rows asked about are the fourth, coldest by its second score, and the
	// fifth, whose third score, the greatest, is of no class the table has.
	answer := testcheck.Must(json.Marshal(tabularicl.Prediction{Rows: 5, OutDim: 3, Values: []float32{
		.9, .1, 0, .1, .9, 0, .9, .1, 0,
		.1, .8, .1,
		.7, .2, .9,
	}}))(t)
	answerID := testutil.ArtifactBytesID(t, artifact.KindOutput, answer)
	classing, classRun := testutil.ArtifactID(t, artifact.KindRecipe, "table-recipe"), testutil.ArtifactID(t, artifact.KindRun, "table-run")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "table/fixture",
		Artifacts: []artifact.Descriptor{{ID: classing}, {ID: classRun}},
		Contents:  []artifact.Content{{Descriptor: artifact.Descriptor{ID: answerID, Size: uint64(len(answer)), MediaType: "text/plain"}, Data: answer}},
	}))(t)
	numbers := func(name string, kind workflowControlType, required bool) workflowControl {
		return workflowControl{Name: name, Type: workflowControlList, Item: &workflowControl{Name: name, Type: kind}, Required: required}
	}
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskTabular, Recipe: classing, Name: "fixture-table-model", Outputs: []recipe.Output{{Name: "predictions", Data: recipe.DataTensor}},
		Stages: []recipe.Stage{{Node: recipe.Node{ID: "tabular", Module: "test.tabular"}}},
		// The controls in the order the catalog lists them: those a page types, then the lists.
		Controls: []workflowControl{
			{Name: "task", Type: workflowControlText, Required: true, Choices: tabularicl.Tasks()},
			{Name: "rows", Type: workflowControlInteger, Required: true}, {Name: "cols", Type: workflowControlInteger, Required: true},
			{Name: "train_rows", Type: workflowControlInteger, Required: true},
			numbers("x", workflowControlNumber, true), numbers("y", workflowControlNumber, true), numbers("categorical_columns", workflowControlInteger, false),
		},
	})
	workspace.completion[recipe.TaskTabular] = operation.Completion{Run: classRun, Outputs: []artifact.ID{answerID}}
	server := httptest.NewServer(media)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()
	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"]')`)
	check(`(() => {
  window.panel = () => document.querySelector('#panel-generation');
  window.tableBox = () => panel().querySelector('fieldset[data-control="table"] textarea');
  window.tableSays = () => panel().querySelector('fieldset[data-control="table"] [role=status]').textContent;
  window.runButton = () => [...panel().querySelectorAll('button')].find((button) => button.textContent === 'Run');
  window.classed = () => [...panel().querySelectorAll('.workflow-result table tr')].map((row) => [...row.children].map((cell) => cell.textContent));
  const picker = panel().querySelector('[aria-label="capability"]');
  picker.value = ` + "`" + classing.String() + "`" + `;
  picker.dispatchEvent(new Event('change', { bubbles: true }));
  return picker.selectedOptions[0].textContent.startsWith('tabular / fixture-table-model');
})()`)

	// A pasted table fills the request: three rows teach, two are classed, and the column of words is one of categories.
	settle(`!!tableBox() && panel().querySelector('[aria-label="Column to class"]').options.length === 0`)
	check("(() => { tableBox().value = `day,sky,degrees,kind\n1,clear,21.5,warm\n2,cloud,9,cold\n4,cloud,8.5,\n3,clear,19,warm\n5,clear,22,\n`; tableBox().dispatchEvent(new Event('input', { bubbles: true })); return true; })()")
	check(`(() => {
  const column = panel().querySelector('[aria-label="Column to class"]');
  if (JSON.stringify([...column.options].map((option) => option.textContent)) !== JSON.stringify(['day', 'sky', 'degrees', 'kind']) || column.selectedOptions[0].textContent !== 'kind') throw new Error('the column to class is ' + column.value);
  return tableSays() === '3 rows teach the model, and 2 rows are classed among warm, cold.';
})()`)

	// A run shows each classed row with its class by the table's own name for it.
	check(`(() => { runButton().click(); return true; })()`)
	settle(`classed().length === 3`)
	check(`(() => {
  const want = [['day', 'sky', 'degrees', 'kind'], ['4', 'cloud', '8.5', 'cold'], ['5', 'clear', '22', 'warm']];
  if (JSON.stringify(classed()) !== JSON.stringify(want)) throw new Error('the classed rows are ' + JSON.stringify(classed()));
  panel().querySelector('.workflow-result table').scrollIntoView();
  return panel().querySelector('.workflow-result').textContent.includes('2 rows classed') && window.overgo.errors.length === 0;
})()`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "table")
		if err != nil || len(findings) != 0 {
			t.Fatalf("%s: %v %v", viewport.Name, findings, err)
		}
	}
	workspace.mu.Lock()
	sent := workspace.inputs[len(workspace.inputs)-1]
	workspace.mu.Unlock()
	var given tabularicl.Request
	testcheck.NoError(t, json.Unmarshal(sent, &given))
	want := tabularicl.Request{Task: tabularicl.TaskClassification, Rows: 5, Cols: 3, TrainRows: 3, CatCols: []int{1},
		X: []float32{1, 0, 21.5, 2, 1, 9, 3, 0, 19, 4, 1, 8.5, 5, 0, 22}, Y: []float32{0, 1, 0, 0, 0}}
	if !reflect.DeepEqual(given, want) || tabularicl.ValidateRequest(given) != nil {
		t.Fatalf("the table model was given %s (validity: %v), want %+v", sent, tabularicl.ValidateRequest(given), want)
	}
	webuilane.Leg(t, "table", "a pasted table of five rows made a request the table model accepts, three rows teaching and two classed, and the two were shown with their classes by the table's own names")
}
