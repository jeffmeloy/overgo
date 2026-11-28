package server

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/png"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingworkflow"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserPicturesAreCaptionedIntoADataset drives the Datasets tab's captioning in a real browser
// (page-teach/caption-pictures). Pictures chosen there are stored through the intake and stand each beside a caption
// box. On a page whose store holds a model that answers a question about a picture, Write captions asks that model
// the page's one question of each picture that has no caption, and the person corrects what it wrote. Make captioned
// dataset then sends the pictures and the captions as they stand, and the dataset is one MOSS's adapter training
// reads: its manifest reader finds each picture's bytes and caption in the order chosen, the corrected caption and
// the model's. The model here is the fixture's, which answers every picture with one stored text.
func TestWebUIBrowserPicturesAreCaptionedIntoADataset(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the captions leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := media.config.Repository
	datasets := filepath.Join(t.TempDir(), "datasets")
	media.config.LibraryIntake.DatasetRoot = datasets
	answer := []byte("a square of one colour, flat light, plain")
	answerID := testutil.ArtifactBytesID(t, artifact.KindOutput, answer)
	reading, readingRun := testutil.ArtifactID(t, artifact.KindRecipe, "captions-reading-recipe"), testutil.ArtifactID(t, artifact.KindRun, "captions-reading-run")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "captions/reading",
		Artifacts: []artifact.Descriptor{{ID: reading}, {ID: readingRun}},
		Contents:  []artifact.Content{{Descriptor: artifact.Descriptor{ID: answerID, Size: uint64(len(answer)), MediaType: "text/plain"}, Data: answer}},
	}))(t)
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskVQA, Recipe: reading, Outputs: []recipe.Output{{Name: "answer", Data: recipe.DataText}},
		Stages: []recipe.Stage{{Node: recipe.Node{ID: "answer", Module: "test.reading"}}},
		Controls: []workflowControl{
			{Name: "image", Type: workflowControlArtifact, Label: "image", Media: "image", Required: true},
			{Name: "question", Type: workflowControlText, Required: true},
		},
	})
	workspace.completion[recipe.TaskVQA] = operation.Completion{Run: readingRun, Outputs: []artifact.ID{answerID}}
	square := func(shade color.RGBA) []byte {
		picture := image.NewRGBA(image.Rect(0, 0, 8, 8))
		for y := range 8 {
			for x := range 8 {
				picture.SetRGBA(x, y, shade)
			}
		}
		var encoded bytes.Buffer
		testcheck.NoError(t, png.Encode(&encoded, picture))
		return encoded.Bytes()
	}
	red, blue := square(color.RGBA{R: 200, A: 255}), square(color.RGBA{B: 200, A: 255})
	server := httptest.NewServer(media)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#datasets")
	defer browser.Close()
	settle(webuilane.TabBuilt("datasets") + ` && !!document.querySelector('#panel-datasets [aria-label="Pictures to caption"]')`)
	check(`(() => {
  window.readings = [];
  const real = window.fetch;
  window.fetch = function (url, options) {
    if (String(url).includes('/generation/run')) readings.push(JSON.parse(options.body));
    return real.call(this, url, options);
  };
  window.captionControl = (label) => document.querySelector('#panel-datasets [aria-label="' + label + '"]');
  window.captionButton = (text) => [...document.querySelectorAll('#panel-datasets button')].find((button) => button.textContent === text);
  window.captionRows = () => [...captionControl('pictures and their captions').querySelectorAll('[role=listitem]')];
  window.captionSaid = () => captionControl('captioning result').textContent;
  const chosen = new DataTransfer();
  for (const [name, data] of [['red.png', '` + base64.StdEncoding.EncodeToString(red) + `'], ['blue.png', '` + base64.StdEncoding.EncodeToString(blue) + `']]) {
    chosen.items.add(new File([Uint8Array.from(atob(data), (letter) => letter.charCodeAt(0))], name, { type: 'image/png' }));
  }
  const picker = captionControl('Pictures to caption');
  picker.files = chosen.files;
  picker.dispatchEvent(new Event('change', { bubbles: true }));
  return captionButton('Write captions').hidden && captionButton('Make captioned dataset').hidden;
})()`)

	// Each picture stands beside an empty caption, and a model reads pictures: its captions are written into the boxes.
	settle(`captionRows().length === 2 && captionRows().every((row) => laneShown(row.querySelector('img.picture-thumb')) && row.querySelector('textarea').value === '') &&
  laneShown(captionButton('Write captions')) && laneShown(captionButton('Make captioned dataset'))`)
	check(`(() => { captionButton('Write captions').click(); return true; })()`)
	settle(`captionRows().every((row) => row.querySelector('textarea').value === 'a square of one colour, flat light, plain') && captionSaid().includes('Wrote 2 captions') && !captionButton('Write captions').disabled`)
	check(`(() => {
  if (readings.length !== 2) throw new Error('the captioning ran the model ' + readings.length + ' times');
  const images = readings.map((asked) => asked.input.image);
  if (readings.some((asked) => asked.task !== 'vqa' || !/caption for this picture/.test(asked.input.question)) || images[0] === images[1]) throw new Error('the readings asked for were ' + JSON.stringify(readings));
  return true;
})()`)

	// The person corrects a caption and names the dataset; what is sent is the captions as they stand.
	check(`(() => {
  for (const [control, value] of [[captionControl('Caption of red.png'), 'A red square.'], [captionControl('Captioned dataset name'), 'squares']]) {
    control.value = value; control.dispatchEvent(new Event('input', { bubbles: true }));
  }
  captionButton('Choose pictures').scrollIntoView();
  return true;
})()`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "captions")
		if err != nil || len(findings) != 0 {
			t.Fatalf("%s: %v %v", viewport.Name, findings, err)
		}
	}
	check(`(() => { captionButton('Make captioned dataset').click(); return true; })()`)
	settle(`captionSaid().includes('Made squares of 2 captioned pictures') && readings.length === 2 && window.overgo.errors.length === 0`)
	pictures, _, err := trainingworkflow.PictureManifest(filepath.Join(datasets, "squares", captionManifest))
	if err != nil {
		t.Fatalf("MOSS's manifest reader refuses the dataset the page made: %v", err)
	}
	read := make([][2]string, len(pictures))
	for index, picture := range pictures {
		read[index] = [2]string{picture.Caption, string(picture.Data)}
	}
	if want := [][2]string{{"A red square.", string(red)}, {"a square of one colour, flat light, plain", string(blue)}}; !slices.Equal(read, want) {
		t.Fatalf("MOSS's manifest reader reads %d pictures with captions %q, want the red square corrected and the blue one as the model wrote it", len(read), []string{read[0][0], read[len(read)-1][0]})
	}
	webuilane.Leg(t, "captions", "two chosen pictures were stored and captioned by the model that reads pictures, one caption was corrected, and the dataset made of them is read by MOSS's manifest reader, each picture's bytes with its caption")
}
