package server

import (
	"encoding/json"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/mediacapability"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestWebUIBrowserGalleryUsesRecordedRequest follows a stored image to its
// settings and submits a replay. A second input has the same schema and sorts
// first. Neither restoring nor replaying may choose it, even when the actual
// request was too large to retain.
func TestWebUIBrowserGalleryUsesRecordedRequest(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the gallery reads the run in Chromium")
	for _, name := range []string{"retained", "digest"} {
		t.Run(name, func(t *testing.T) {
			handler, workspace, _, _ := nativeMediaProtocolFixture(t)
			store := handler.config.Repository
			picture := testcheck.Must(mediacapability.OutputContent(tinyPNG(t)))(t)
			request := func(prompt string) artifact.Content {
				return testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo.image-input.v1"), map[string]string{"prompt": prompt}))(t)
			}
			first, actual := request("forest"), request("harbour")
			if first.Descriptor.ID.String() > actual.Descriptor.ID.String() {
				first, actual = actual, first
			}
			if name == "digest" {
				actual = testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo.image-input-digest.v1"), map[string]any{
					"request_sha256": actual.Descriptor.ID, "request_bytes": 2000000, "abbreviated": "excerpt",
				}))(t)
			}
			testcheck.Must(store.Commit(t.Context(), artifact.Batch{
				Key: "gallery/contents", Contents: []artifact.Content{picture, first, actual},
			}))(t)
			run := testcheck.Must(runrecord.NewRunWithRequest(workspace.capabilities[0].Recipe, runrecord.OutcomeSucceeded,
				[]artifact.ID{first.Descriptor.ID, actual.Descriptor.ID}, actual.Descriptor.ID, []artifact.ID{picture.Descriptor.ID}, ""))(t)
			testcheck.Must(store.Commit(t.Context(), testcheck.Must(run.Batch("gallery/run"))(t)))(t)
			server := httptest.NewServer(handler)
			defer server.Close()
			_, browser, check, settle := openBrowserLeg(t, server.URL)
			defer browser.Close()
			settle(`!!document.querySelector('.composer [aria-label="mode"] option[value="image-gen"]')`)
			check(`(() => {
  const mode = document.querySelector('.composer [aria-label="mode"]');
  mode.value = 'image-gen'; mode.dispatchEvent(new Event('change', {bubbles:true}));
  window.cardButton = text => [...document.querySelectorAll('.msg.media button')].find(b => b.textContent === text);
  return true;
})()`)
			settle(`!!document.querySelector('.intake-thumb')`)
			check(`(() => { document.querySelector('.intake-thumb').click(); return true; })()`)
			settle(`!!document.querySelector('.msg.media .record')`)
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
