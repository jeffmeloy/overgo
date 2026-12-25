package server

import (
	"bytes"
	"image"
	"image/color/palette"
	"image/gif"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWebUIBrowserGeneratedMedia drives the front page's generation modes
// over declared image, speech and video workflows: a speech run lands as a
// media card stored as its artifact, whose operation's live events the
// activity dialog lists; an image run's picture makes the one card, and the
// document of its prompt beside it none; that output, used as input while a
// capability with an image slot is selected, fills that slot with the
// artifact; a video run's GIF lands as a picture the browser draws, since a
// video element does not play a GIF; and an embeddings and a rerank turn
// answer in the thread.
func TestWebUIBrowserGeneratedMedia(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the generated media leg uses Chromium through cmd/webui-lane")
	handler, workspace, _, _ := nativeMediaProtocolFixture(t)
	// The speech capability reads its text from the composer, as a synthesizer declares it.
	workspace.capabilities[1].Controls = []workflowControl{{Name: "text", Type: workflowControlText, Required: true}}
	// A video capability whose run answers with a GIF of two by two pixels.
	var clip bytes.Buffer
	testcheck.NoError(t, gif.EncodeAll(&clip, &gif.GIF{Image: []*image.Paletted{image.NewPaletted(image.Rect(0, 0, 2, 2), palette.Plan9)}, Delay: []int{6}}))
	clipID := testutil.ArtifactBytesID(t, artifact.KindOutput, clip.Bytes())
	clipRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "native-clip-recipe")
	clipRun := testutil.ArtifactID(t, artifact.KindRun, "native-clip-run")
	if _, err := handler.config.Repository.Commit(t.Context(), artifact.Batch{
		Key: "native/media/clip", Artifacts: []artifact.Descriptor{{ID: clipRecipe}, {ID: clipRun}},
		Contents: []artifact.Content{{Descriptor: artifact.Descriptor{ID: clipID, Size: uint64(clip.Len()), MediaType: "image/gif"}, Data: clip.Bytes()}},
	}); err != nil {
		t.Fatal(err)
	}
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskVideoGen, Recipe: clipRecipe, Name: "clip", Outputs: []recipe.Output{{Name: "video", Data: recipe.DataVideo}},
		Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.video"}}},
		Controls: []workflowControl{{Name: "prompt", Type: workflowControlText, Required: true}},
	})
	workspace.completion[recipe.TaskVideoGen] = operation.Completion{Run: clipRun, Outputs: []artifact.ID{clipID}}
	// The picture run publishes the document of the prompt it was drawn from after its picture.
	prompts := testcheck.Must(artifact.JSONContent(promptsUsedContract, promptsUsed{Prompt: "a picture"}))(t)
	testcheck.Must(handler.config.Repository.Commit(t.Context(), artifact.Batch{Key: "native/media/prompts", Contents: []artifact.Content{prompts}}))(t)
	picture := workspace.completion[recipe.TaskImageGen]
	picture.Outputs = append(picture.Outputs, prompts.Descriptor.ID)
	workspace.completion[recipe.TaskImageGen] = picture
	// An image capability with an image slot, which a reused output fills.
	editRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "native-image-edit-recipe")
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskImageGen, Recipe: editRecipe, Name: "image edit", Outputs: []recipe.Output{{Name: "image", Data: recipe.DataImage}},
		Stages: []recipe.Stage{{Node: recipe.Node{ID: "edit", Module: "test.edit"}}},
		Controls: []workflowControl{
			{Name: "prompt", Type: workflowControlText, Required: true},
			{Name: "image", Type: workflowControlArtifact, Label: "source image", Media: "image"},
		},
	})
	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('.composer textarea') && !!document.querySelector('.composer select[aria-label="mode"]')`)
	check(`(() => {
  window.mediaMode = (mode) => { const select = document.querySelector('.composer select[aria-label="mode"]'); select.value = mode; select.dispatchEvent(new Event('change', { bubbles: true })); };
  window.mediaSend = (text) => { const input = document.querySelector('.composer textarea'); input.value = text; input.dispatchEvent(new Event('input', { bubbles: true })); document.querySelector('.send-button').click(); };
  window.mediaCards = (kind) => [...document.querySelectorAll('.artifact.msg.media')].filter(card => card.querySelector(kind));
  window.mediaSlot = (label) => ([...document.querySelectorAll('.composer label.control')].find(control => control.firstChild.textContent === label) || { querySelector: () => null }).querySelector('input');
  return true;
})()`)

	// A speech run lands as a media card linking its stored artifact and lineage.
	check(`(() => { mediaMode('speech'); return true; })()`)
	settle(`!(document.querySelector('select[aria-label="generation model"]') || { disabled: true }).disabled && !document.querySelector('.send-button').disabled`)
	check(`(() => { mediaSend('say this'); return true; })()`)
	settle(`mediaCards('audio').length === 1 && (mediaCards('audio')[0].querySelector('.audio-details a.mono') || {}).textContent?.startsWith('output:') && ['use as input', 'lineage'].every(label => [...mediaCards('audio')[0].querySelectorAll('button')].some(button => button.textContent === label))`)

	// Its operation's live events list in the activity dialog.
	check(`(() => { document.querySelector('.activity-summary').click(); return true; })()`)
	settle(`[...document.querySelectorAll('.activity-dialog .operation-chip')].some(chip => chip.textContent.startsWith('speech'))`)
	check(`(() => { [...document.querySelectorAll('.activity-dialog .operation-chip')].find(chip => chip.textContent.startsWith('speech')).click(); return true; })()`)
	settle(`(() => { const title = [...document.querySelectorAll('.activity-dialog .section-title')].find(node => node.textContent === 'Live events');
  const table = title && title.nextElementSibling; return !!table && [...table.querySelectorAll('tr')].slice(1).some(row => row.textContent.includes('completed')); })()`)
	check(`(() => { document.querySelector('[aria-label="Close activity"]').click(); return true; })()`)

	// An image output, used as input with the edit capability selected, fills its image slot.
	check(`(() => { mediaMode('image-gen'); return true; })()`)
	settle(`!!document.querySelector('select[aria-label="generation model"]') && [...document.querySelector('select[aria-label="generation model"]').options].length === 2`)
	check(`(() => { mediaSend('a picture'); return true; })()`)
	settle(`mediaCards('img').length === 1`)
	check(`(() => {
  const picker = document.querySelector('select[aria-label="generation model"]');
  picker.value = ` + "`" + editRecipe.String() + "`" + `; picker.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
})()`)
	settle(`!!mediaSlot('source image')`)
	check(`(() => { [...mediaCards('img')[0].querySelectorAll('button')].find(button => button.textContent === 'use as input').click(); return true; })()`)
	settle(`(mediaSlot('source image').value || '').startsWith('output:')`)

	// A generated GIF lands as a picture the browser draws, and in no video element.
	check(`(() => { mediaMode('video-gen'); return true; })()`)
	settle(`!(document.querySelector('select[aria-label="generation model"]') || { disabled: true }).disabled && !document.querySelector('.send-button').disabled`)
	check(`(() => { mediaSend('a clip'); return true; })()`)
	settle(`mediaCards('img').some(card => card.textContent.includes('image/gif') && card.querySelector('img').naturalWidth === 2) && mediaCards('video').length === 0 && mediaCards('img').length === 2`)

	// Embeddings and rerank turns answer in the thread.
	check(`(() => { mediaMode('embeddings'); mediaSend('embed me'); return true; })()`)
	settle(`[...document.querySelectorAll('.msg')].some(message => /embedding · [0-9]+ dimensions · norm /.test(message.textContent))`)
	check(`(() => { mediaMode('rerank'); mediaSend('query\nfirst document\nsecond document'); return true; })()`)
	settle(`[...document.querySelectorAll('.msg table')].some(table => table.textContent.includes('first document') && table.textContent.includes('second document'))`)
}
