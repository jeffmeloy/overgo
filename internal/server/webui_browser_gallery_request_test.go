package server

import (
	"encoding/json"
	"net/http/httptest"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/mediacapability"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWebUIBrowserGalleryUsesRecordedRequest follows a stored image to its
// settings and submits a replay. A second input has the same schema and sorts
// first. Neither restoring nor replaying may choose it, even when the actual
// request was too large to retain.
func TestWebUIBrowserGalleryUsesRecordedRequest(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the gallery reads the run in Chromium")
	for _, name := range []string{"retained", "digest", "shared"} {
		t.Run(name, func(t *testing.T) {
			handler, workspace, _, _ := nativeMediaProtocolFixture(t)
			store := handler.config.Repository
			picture := testcheck.Must(mediacapability.OutputContent(tinyPNG(t)))(t)
			request := func(prompt string) artifact.Content {
				return testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.image-input.v1"}, map[string]string{"prompt": prompt}))(t)
			}
			first, actual := request("forest"), request("harbour")
			if first.Descriptor.ID.String() > actual.Descriptor.ID.String() {
				first, actual = actual, first
			}
			if name == "digest" {
				actual = testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.image-input-digest.v1"}, map[string]any{
					"request_sha256": actual.Descriptor.ID, "request_bytes": 2000000, "abbreviated": "excerpt",
				}))(t)
			}
			testcheck.Must(store.Commit(t.Context(), artifact.Batch{
				Key: "gallery/contents", Contents: []artifact.Content{picture, first, actual},
			}))(t)
			run := testcheck.Must(runrecord.NewRunWithRequest(workspace.capabilities[0].Recipe, runrecord.OutcomeSucceeded,
				[]artifact.ID{first.Descriptor.ID, actual.Descriptor.ID}, actual.Descriptor.ID, []artifact.ID{picture.Descriptor.ID}, ""))(t)
			testcheck.Must(store.Commit(t.Context(), testcheck.Must(run.Batch("gallery/run"))(t)))(t)
			var other runrecord.Run
			if name == "shared" {
				// Two recipes produced identical bytes from different requests.
				second := workspace.capabilities[0]
				second.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "another-image-recipe")
				workspace.capabilities = append(workspace.capabilities, second)
				other = testcheck.Must(runrecord.NewRunWithRequest(second.Recipe, runrecord.OutcomeSucceeded,
					[]artifact.ID{first.Descriptor.ID}, first.Descriptor.ID, []artifact.ID{picture.Descriptor.ID}, ""))(t)
				batch := testcheck.Must(other.Batch("gallery/other"))(t)
				batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: second.Recipe})
				testcheck.Must(store.Commit(t.Context(), batch))(t)
			}
			server := httptest.NewServer(handler)
			defer server.Close()
			ctx, browser, check, settle := openBrowserLeg(t, server.URL)
			defer browser.Close()
			settle(`!!document.querySelector('.composer [aria-label="mode"] option[value="image-gen"]')`)
			check(`(() => {
  const mode = document.querySelector('.composer [aria-label="mode"]');
  mode.value = 'image-gen'; mode.dispatchEvent(new Event('change', {bubbles:true}));
  window.cardButton = text => [...document.querySelectorAll('.msg.media button')].find(b => b.textContent === text);
  return true;
})()`)
			if name == "shared" {
				settle(`!!document.querySelector('.gallery-sources summary')`)
				check(`(() => { document.querySelector('.gallery-sources summary').click(); return true; })()`)
				settle(`document.querySelectorAll('.gallery-sources button[data-run]').length === 2`)
				check(`(() => {
  const group = document.querySelector('.gallery-sources');
  const choices = [...group.querySelectorAll('button[data-run]')];
  const links = [...group.querySelectorAll('a.run-link')].map(link => new URLSearchParams(link.hash.split('?')[1]));
  if (document.querySelector('.msg.media') || links.length !== 2 || !choices.every(button =>
    links.some(link => link.get('run') === button.dataset.run && link.get('output') === ` + strconv.Quote(picture.Descriptor.ID.String()) + `))) return false;
  const only = document.querySelector('.composer [aria-label="this model only"]');
  only.click();
  const visible = choices.filter(button => button.checkVisibility());
  only.click();
  return visible.length === 1 && visible[0].dataset.run === ` + strconv.Quote(run.ID.String()) + ` && choices.every(button => button.checkVisibility());
})()`)
				// Select the second producer regardless of the order of the run IDs.
				var selected string
				testcheck.NoError(t, browser.Evaluate(ctx, `(() => {
  const button = document.querySelectorAll('.gallery-sources button[data-run]')[1];
  button.click(); return button.dataset.run;
})()`, &selected))
				if selected == other.ID.String() {
					run, actual = other, first
				} else if selected != run.ID.String() {
					t.Fatalf("unexpected producer %s", selected)
				}
			} else {
				settle(`!!document.querySelector('.gallery .intake-thumb')`)
				check(`(() => { document.querySelector('.gallery .intake-thumb').click(); return true; })()`)
			}
			settle(`!!document.querySelector('.msg.media .record')`)
			check(`document.querySelector('.msg.media .record a.run-link').title === ` + strconv.Quote(run.ID.String()))
			if name == "digest" {
				check(`!cardButton('Use these settings') && !cardButton('regenerate') && !cardButton('vary') &&
  document.querySelector('.msg.media .record').textContent.includes('not retained')`)
				return
			}
			var want map[string]string
			testcheck.NoError(t, json.Unmarshal(actual.Data, &want))
			check(`(() => { cardButton('Use these settings').click(); return true; })()`)
			check(`document.querySelector('.composer textarea').value === ` + string(testcheck.Must(json.Marshal(want["prompt"]))(t)))
			check(`(() => { document.querySelector('.composer textarea').value='changed'; cardButton('regenerate').click(); return true; })()`)
			settle(`document.querySelectorAll('.msg.media').length === 2`)
			workspace.mu.Lock()
			defer workspace.mu.Unlock()
			if len(workspace.inputs) != 1 || string(workspace.inputs[0]) != string(actual.Data) {
				t.Fatalf("replayed %s, want only %s", workspace.inputs, actual.Data)
			}
		})
	}
}
