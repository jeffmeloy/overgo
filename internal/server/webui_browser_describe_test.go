package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserAPictureIsDescribedIntoAPrompt holds Describe on a picture slot (page-pictures/describe). On a page
// whose store holds a model that answers a question about a picture, a form with a prompt and a picture slot offers
// Describe once a picture is chosen: a press runs that model on the chosen picture, under the page's one question,
// and writes its answer into the prompt as a draft the person edits, after what the prompt already holds and never
// over it. With no picture chosen there is nothing to describe and the button does not stand. The prompt beside a
// picture had been typed from nothing. The model here is the fixture's, which answers with a stored text.
func TestWebUIBrowserAPictureIsDescribedIntoAPrompt(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the describe leg uses Chromium through cmd/webui-lane")
	media, workspace, picture, _ := nativeMediaProtocolFixture(t)
	store := media.config.Repository
	// The picture form takes a picture beside its prompt, and a model reads pictures: its answer is a stored text.
	workspace.capabilities[0].Controls = append(workspace.capabilities[0].Controls, workflowControl{Name: "picture", Type: workflowControlArtifact, Label: "picture", Media: "image"})
	answer := []byte("a lighthouse at dusk, warm light on wet rock, painted in oils")
	answerID, pictureID := testutil.ArtifactBytesID(t, artifact.KindOutput, answer), testutil.ArtifactBytesID(t, artifact.KindOutput, picture)
	reading, readingRun := testutil.ArtifactID(t, artifact.KindRecipe, "describe-reading-recipe"), testutil.ArtifactID(t, artifact.KindRun, "describe-reading-run")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "describe/reading",
		Artifacts: []artifact.Descriptor{{ID: reading}, {ID: readingRun}},
		Contents:  []artifact.Content{{Descriptor: artifact.Descriptor{ID: answerID, Size: uint64(len(answer)), MediaType: "text/plain"}, Data: answer}},
	}))(t)
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskVQA, Recipe: reading, Outputs: []recipe.Output{{Name: "answer", Data: recipe.DataText}},
		Stages: []recipe.Stage{{Node: recipe.Node{ID: "answer", Module: "test.reading"}}},
		Controls: []workflowControl{
			{Name: "image", Type: workflowControlArtifact, Label: "image", Media: "image", Required: true},
			{Name: "question", Type: workflowControlText, Required: true},
			// The length of answer a request may ask for, as the catalog's model that reads pictures declares it.
			{Name: "max_tokens", Type: workflowControlInteger},
		},
	})
	workspace.completion[recipe.TaskVQA] = operation.Completion{Run: readingRun, Outputs: []artifact.ID{answerID}}
	server := httptest.NewServer(media)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()
	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation .picture-chooser')`)
	check(`(() => {
  window.readings = [];
  const real = window.fetch;
  window.fetch = function (url, options) {
    if (String(url).includes('/generation/run')) readings.push(JSON.parse(options.body));
    return real.call(this, url, options);
  };
  window.slot = () => document.querySelector('#panel-generation .picture-chooser');
  window.slotInput = () => [...slot().parentElement.children].find((node) => node.tagName === 'INPUT');
  window.describeButton = () => [...slot().querySelectorAll('button')].find((button) => button.textContent === 'Describe');
  window.prompt = () => document.querySelector('#panel-generation textarea');
  return !!describeButton() && describeButton().hidden && describeButton().dataset.actionKind === 'secondary';
})()`)

	// A picture is chosen: Describe stands, and a press writes the model's answer into the prompt.
	check(`(() => { slotInput().value = ` + "`" + pictureID.String() + "`" + `; slotInput().dispatchEvent(new Event('change', { bubbles: true })); return true; })()`)
	settle(`!describeButton().hidden`)
	check(`(() => { describeButton().click(); return true; })()`)
	settle(`prompt().value === 'a lighthouse at dusk, warm light on wet rock, painted in oils' && !describeButton().disabled`)
	check(`(() => {
  if (readings.length !== 1) throw new Error('the describing ran ' + readings.length + ' times');
  const asked = readings[0];
  if (asked.task !== 'vqa' || asked.input.image !== slotInput().value || !/Describe this picture in one paragraph/.test(asked.input.question) || asked.input.max_tokens !== 192) throw new Error('the reading asked for was ' + JSON.stringify(asked));
  return document.activeElement === prompt() && window.overgo.errors.length === 0;
})()`)

	// A prompt that holds words keeps them: the description goes after them.
	check(`(() => { prompt().value = 'Style: woodcut.'; describeButton().click(); return true; })()`)
	settle(`prompt().value === 'Style: woodcut.\na lighthouse at dusk, warm light on wet rock, painted in oils' && readings.length === 2`)

	// No picture, nothing to describe.
	check(`(() => { slotInput().value = ''; slotInput().dispatchEvent(new Event('change', { bubbles: true })); return true; })()`)
	settle(`describeButton().hidden`)
	webuilane.Leg(t, "describe", "a chosen picture's Describe ran the model that reads pictures on it and wrote its answer into the prompt, after the words the prompt held; with no picture it does not stand")
}
