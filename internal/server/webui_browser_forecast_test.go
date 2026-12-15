package server

import (
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/seriesforecast"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserASeriesIsForecastAndDrawn holds forecasting from the page (page-data/forecast). A forecasting
// model's request is its series, a list of numbers and no object, which no form could send, so a page could not run
// one. Its capability now lists one control that is the whole request, and the Generate tab draws it as one box of
// numbers a person pastes, with spaces, commas or line ends between, or takes from a column of a registered table:
// the box says how many it holds and which entry is no number. A run sends the series among the form's controls as any form does, the server gives the model the
// list alone, the request it took before a page could make it, and the forecast is drawn after the series, dashed,
// each number a point. The model here is the fixture's, which answers with a stored list.
func TestWebUIBrowserASeriesIsForecastAndDrawn(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the forecast leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := media.config.Repository
	// The answer as the forecasting model's stage stores it: one flat list, each of its three steps the point value
	// and then the value at each of the model's two levels.
	answer := testcheck.Must(seriesforecast.Forecast{4.5, 4, 5, 5, 4.25, 5.75, 5.5, 4.5, 6.5}.Content())(t)
	answerID := answer.Descriptor.ID
	forecasting, forecastRun := testutil.ArtifactID(t, artifact.KindRecipe, "forecast-recipe"), testutil.ArtifactID(t, artifact.KindRun, "forecast-run")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "forecast/fixture",
		Artifacts: []artifact.Descriptor{{ID: forecasting}, {ID: forecastRun}},
		Contents:  []artifact.Content{answer},
	}))(t)
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskForecast, Recipe: forecasting, Name: "fixture-forecaster", Outputs: []recipe.Output{{Name: "forecast", Data: recipe.DataTensor}},
		Stages:   []recipe.Stage{{Node: recipe.Node{ID: "forecast", Module: "test.forecast"}}},
		Controls: []workflowControl{{Name: "series", Type: workflowControlList, Item: &workflowControl{Name: "series", Type: workflowControlNumber}, Required: true, Whole: true}},
		Levels:   []float64{0.1, 0.9},
	})
	workspace.completion[recipe.TaskForecast] = operation.Completion{Run: forecastRun, Outputs: []artifact.ID{answerID}}
	// A registered table, one of its cells a quoted one that holds a comma.
	readings := filepath.Join(store.DataRoots().Datasets, "readings")
	testcheck.NoError(t, os.MkdirAll(readings, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(readings, "readings.csv"), []byte("day,degrees,note\n1,10.5,\"mild, dry\"\n2,11,cold\n3,12.5,warm\n"), 0o644))
	testcheck.Must(dataset.RegisterDirectoryDatasetAs(t.Context(), store, "readings", readings, dataset.ModalityStructured))(t)
	server := httptest.NewServer(media)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()
	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"]')`)
	check(`(() => {
  window.panel = () => document.querySelector('#panel-generation');
  window.seriesBox = () => panel().querySelector('fieldset[data-control="series"] textarea');
  window.seriesSays = () => panel().querySelector('fieldset[data-control="series"] [role=status]').textContent;
  window.runButton = () => [...panel().querySelectorAll('button')].find((button) => button.textContent === 'Run');
  window.drawn = () => panel().querySelector('.workflow-result svg[role=img]');
  const picker = panel().querySelector('[aria-label="capability"]');
  picker.value = ` + "`" + forecasting.String() + "`" + `;
  picker.dispatchEvent(new Event('change', { bubbles: true }));
  return picker.selectedOptions[0].textContent.startsWith('forecast / fixture-forecaster');
})()`)

	// The series is one box: it says what is no number, and how many numbers it holds.
	settle(`!!seriesBox() && seriesBox().getAttribute('aria-label') === 'series'`)
	paste := func(text string) {
		t.Helper()
		check(`(() => { seriesBox().value = ` + "`" + text + "`" + `; seriesBox().dispatchEvent(new Event('input', { bubbles: true })); return true; })()`)
	}
	// The numbers are taken from a column of the registered table, and stand in the box as pasted ones do.
	check(`(() => {
  window.seriesFrom = () => panel().querySelector('[aria-label="Dataset to take the series from"]');
  window.seriesColumn = () => panel().querySelector('[aria-label="Column to take the series from"]');
  return true;
})()`)
	settle(`laneShown(seriesFrom()) && [...seriesFrom().options].map((option) => option.value).includes('readings')`)
	check(`(() => { seriesFrom().value = 'readings'; seriesFrom().dispatchEvent(new Event('change', { bubbles: true })); return true; })()`)
	settle(`laneShown(seriesColumn()) && JSON.stringify([...seriesColumn().options].map((option) => option.textContent)) === JSON.stringify(['Choose a column', 'day', 'degrees', 'note'])`)
	check(`(() => { seriesColumn().value = '1'; seriesColumn().dispatchEvent(new Event('change', { bubbles: true })); return seriesBox().value === '10.5\n11\n12.5' && seriesSays() === '3 numbers'; })()`)
	paste("1, 2 three")
	check(`seriesSays() === 'three is not a number'`)
	paste("1, 2\n3 4")
	check(`seriesSays() === '4 numbers'`)

	// A run draws the forecast after the series, and the model was given the list alone. The answer's nine numbers are
	// read as three steps by the model's two levels: a point for each step's first number and no more, with the range
	// between its other two shaded behind the forecast.
	check(`(() => { runButton().click(); return true; })()`)
	settle(`!!drawn() && drawn().querySelectorAll('circle').length === 7 && !!drawn().querySelector('path[data-series="forecast"][stroke-dasharray]') &&
  !!drawn().querySelector('path[data-series="range"]') &&
  panel().querySelector('.workflow-result').textContent.includes("The series, 4 numbers, and its forecast, 3 numbers, dashed, with the range between the model's 0.1 and 0.9 levels shaded.")`)
	check(`(() => {
  const titles = [...drawn().querySelectorAll('circle title')].map((title) => title.textContent);
  if (JSON.stringify(titles) !== JSON.stringify(['series [0] = 1', 'series [1] = 2', 'series [2] = 3', 'series [3] = 4',
    'forecast [0] = 4.5, between 4 and 5', 'forecast [1] = 5, between 4.25 and 5.75', 'forecast [2] = 5.5, between 4.5 and 6.5'])) throw new Error('the points are ' + JSON.stringify(titles));
  drawn().scrollIntoView();
  return window.overgo.errors.length === 0;
})()`)
	// The result belongs to the run even after an edit or a model change. A
	// keyboard and a touch on the chart can both read the full interval.
	check(`(() => {
  window.forecastStep = () => panel().querySelector('input[aria-label="Forecast step"]');
  window.forecastReadout = () => panel().querySelector('[aria-label="Selected prediction"]').textContent;
  if (!forecastStep() || !laneShown(forecastStep())) return false;
  forecastStep().focus();
  return forecastStep().value === '1' && forecastReadout().includes('4.5');
})()`)
	pressKey(t, ctx, browser, "ArrowRight", 39)
	check(`forecastStep().value === '2' && forecastReadout().includes('4.25') && forecastReadout().includes('5.75')`)
	check(`(() => {
  const bounds = drawn().getBoundingClientRect();
  drawn().dispatchEvent(new PointerEvent('pointerdown', {pointerType:'touch', clientX:bounds.right - 1, bubbles:true}));
  return forecastStep().value === '3' && forecastReadout().includes('5.5') && forecastReadout().includes('6.5');
})()`)
	paste("99, 98")
	check(`(() => {
  const picker = panel().querySelector('[aria-label="capability"]');
  picker.selectedIndex = 0; picker.dispatchEvent(new Event('change', {bubbles:true}));
  const result = panel().querySelector('.workflow-result');
  if (seriesBox() || !result.textContent.includes('fixture-forecaster')) return false;
  [...result.querySelectorAll('button')].find(button => button.textContent === 'Reuse series').click();
  return seriesBox().value === '1\n2\n3\n4' && seriesSays() === '4 numbers' && document.activeElement === seriesBox();
})()`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "forecast")
		if err != nil || len(findings) != 0 {
			t.Fatalf("%s: %v %v", viewport.Name, findings, err)
		}
	}
	workspace.mu.Lock()
	if len(workspace.inputs) != 1 {
		workspace.mu.Unlock()
		t.Fatal("restoring a forecast started another run")
	}
	given := string(workspace.inputs[len(workspace.inputs)-1])
	workspace.mu.Unlock()
	if given != "[1,2,3,4]" {
		t.Fatalf("the forecasting model was given %s, want the series alone, [1,2,3,4]", given)
	}
}
