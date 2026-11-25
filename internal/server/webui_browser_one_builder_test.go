package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserOneBuilderMakesEveryForm holds the page's forms to one builder (page-forms/builder). The Generate
// tab's form, drawn from the controls a capability declares, and the API tab's, drawn from a schema, had each built
// its own inputs and its own label around them, so a label, a help line and a width were decided in two places and a
// third stood wherever a form was typed by hand. Here every field of both forms is the field part, a label holding the
// control's name and then its input, and the input is the one the builder makes for the control's kind: an area for
// text, a number field stepped by one for a whole number, a choice among the declared values with the model's default
// first, and a line of text for a schema's field.
func TestWebUIBrowserOneBuilderMakesEveryForm(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the one-builder leg uses Chromium through cmd/webui-lane")
	store := overgodbtest.Open(t, t.TempDir())
	generator := &generationWorkspaceGenerator{
		fakeGenerator: &fakeGenerator{},
		run:           testutil.ArtifactID(t, artifact.KindRun, "one-builder-run"),
		repository:    store,
		capability: WorkflowCapability{
			Task: recipe.TaskImageGen, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "one-builder-recipe"), Location: "C:/models/painter", Name: "painter",
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.generate"}}},
			Controls: []workflowControl{
				{Name: "prompt", Type: workflowControlText, Required: true},
				{Name: "steps", Type: workflowControlInteger, Required: true, Bounds: &workflowControlBounds{Default: 8}},
				{Name: "sampler", Type: workflowControlText, Choices: []string{"euler", "unipc"}},
			},
		},
	}
	server := httptest.NewServer(newTestHandlerForRepository(t, store, generator, func(config *Config) { config.Workflows = generator }))
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()
	settle(`!!document.querySelector('#panel-generation.active select[aria-label="capability"] option') && !!document.querySelector('#panel-generation .control-grid input')`)
	check(`(() => {
  // fields: each label that stands a control under its name; shape: what the field part makes.
  window.formFields = (panel) => [...document.querySelectorAll(panel + ' label.control')];
  window.fieldShape = (label) => label.dataset.part === 'field' && label.firstElementChild.tagName === 'SPAN' && !!label.firstElementChild.textContent && !!label.children[1];
  window.fieldNamed = (panel, name) => formFields(panel).find((label) => label.firstElementChild.textContent === name).children[1];
  return true;
})()`)
	check(`(() => {
  const fields = formFields('#panel-generation .control-grid');
  if (fields.length < 3 || !fields.every(fieldShape)) throw new Error('the Generate form holds ' + fields.length + ' fields, of which ' + fields.filter(fieldShape).length + ' are the field part');
  const prompt = fieldNamed('#panel-generation', 'prompt'), steps = fieldNamed('#panel-generation', 'steps'), sampler = fieldNamed('#panel-generation', 'sampler');
  if (prompt.tagName !== 'TEXTAREA' || !prompt.required) throw new Error('the prompt is a ' + prompt.tagName);
  if (steps.tagName !== 'INPUT' || steps.type !== 'number' || steps.step !== '1' || steps.value !== '8') throw new Error('the steps are a ' + steps.tagName + ' ' + steps.type + ' stepped ' + steps.step + ' holding ' + steps.value);
  const offered = [...sampler.options].map((option) => option.value);
  if (sampler.tagName !== 'SELECT' || offered.join() !== ',euler,unipc') throw new Error('the sampler is a ' + sampler.tagName + ' offering ' + offered);
  return true;
})()`)
	check(`(() => { location.hash = 'api'; return true; })()`)
	settle(`!!document.querySelector('#panel-api.active .schema-form label.control')`)
	check(`(() => {
  const fields = formFields('#panel-api .schema-form');
  if (!fields.length || !fields.every(fieldShape)) throw new Error('the API form holds ' + fields.length + ' fields, of which ' + fields.filter(fieldShape).length + ' are the field part');
  const lines = fields.map((label) => label.children[1]).filter((input) => input.tagName === 'INPUT');
  if (!lines.length || !lines.every((input) => input.type === 'text' && input.classList.contains('text'))) throw new Error('the API form\'s lines of text are not the builder\'s');
  return window.overgo.errors.length === 0;
})()`)
	webuilane.Leg(t, "one-builder", "the Generate form's fields and the API form's are the field part, each input the builder's for its control's kind")
}
