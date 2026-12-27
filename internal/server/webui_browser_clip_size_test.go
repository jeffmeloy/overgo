package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testutil"
)

// Use the actual video controls with a known runtime and calibration for the browser fixture.
func clipFinishFields(t *testing.T, level string) []workflowControl {
	t.Helper()
	controls, refusal := mediacapability.Controls(modelrecipe.ModuleOscillatorVideoPrepare, "")
	if refusal != "" {
		t.Fatal(refusal)
	}
	var finish []workflowControl
	for _, c := range controls {
		switch c.Name {
		case "upscale":
			// Exercise the available state even on a host without the libraries.
			c = workflowControl{Name: c.Name, Type: c.Type, Label: c.Label, Choices: c.Choices}
		case "denoise", "deblur":
		case "upscale_level":
			c.Default = level
		default:
			continue
		}
		finish = append(finish, c)
	}
	return finish
}

// TestWebUIBrowserAClipIsAskedAtItsDeclaredSize holds a clip's page to asking the clip's size (clip-scale/do): an
// oscillator clip's frames and scale size it, so a fresh form fills both with their declared defaults and a request the
// person sets nothing else of carries them, where a sampling field's default stays a hint. The model-journey lane found
// an oscillator clip asked at scale 0 and refused on 2026-11-17, once a form's sampling defaults became hints
// (preset-form/do) and the scale was counted among them.
func TestWebUIBrowserAClipIsAskedAtItsDeclaredSize(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the clip size leg uses Chromium through cmd/webui-lane")
	store := overgodbtest.Open(t, t.TempDir())
	generator := &generationWorkspaceGenerator{
		fakeGenerator: &fakeGenerator{},
		run:           testutil.ArtifactID(t, artifact.KindRun, "clip-size-run"),
		repository:    store,
		capability: WorkflowCapability{
			Task: recipe.TaskVideoGen, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "clip-size-recipe"), Location: "C:/models/oscillator", Name: "oscillator",
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.generate"}}},
			Controls: []workflowControl{
				{Name: "class", Type: workflowControlInteger, Role: "class", Shape: &media.FrameShape{Width: 320, Height: 192}},
				{Name: "frames", Type: workflowControlInteger, Role: "frames", Bounds: &workflowControlBounds{Default: 12, Rate: 12}},
				{Name: "scale", Type: workflowControlInteger, Bounds: &workflowControlBounds{Default: 1}},
				{Name: "steps", Type: workflowControlInteger, Bounds: &workflowControlBounds{Default: 50}},
			},
		},
	}
	generator.capability.Controls = append(generator.capability.Controls, clipFinishFields(t, "clean-high")...)
	server := httptest.NewServer(newTestHandlerForRepository(t, store, generator, func(config *Config) { config.Workflows = generator }))
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()
	settle(`!!document.querySelector('#panel-generation.active select[aria-label="capability"] option') && !!document.querySelector('#panel-generation .control-grid input')`)
	check(`(() => {
  const panel = document.querySelector('#panel-generation');
  window.clipField = (name) => [...panel.querySelectorAll('label.control')].find(label => label.querySelector('span').textContent === name).querySelector('input');
  window.clipInput = () => { const cli = [...panel.querySelectorAll('.workflow-command')].find(row => row.querySelector('.tag').textContent === 'command line'); return cli ? cli.querySelector('pre').textContent : ''; };
  window.showClip = () => [...panel.querySelectorAll('button')].find(button => button.textContent === 'Show command').click();
  showClip();
  return clipField('frames').value === '12' && clipField('scale').value === '1' && clipField('steps').value === '' && clipField('steps').placeholder === '50';
})()`)
	settle(`clipInput() !== ''`)
	check(`clipInput().includes('"frames":12') && clipInput().includes('"scale":1') && !clipInput().includes('"steps"')`)
	check(`(() => {
  window.finishBox = document.querySelector('#panel-generation details[aria-label="Video enhancement"]');
  if (!finishBox || finishBox.open || clipInput().includes('"upscale')) return false;
  finishBox.open = true;
  window.finishPreset = text => [...finishBox.querySelectorAll('button')].find(b => b.textContent === text).click();
  window.finishValue = (name, value) => {
    const input = finishBox.querySelector('[data-setting="' + name + '"] select');
    input.value = value;
    input.dispatchEvent(new Event('change', {bubbles:true}));
  };
  finishPreset("Enhance 2×");
  showClip();
  return finishBox.querySelector('summary').textContent.includes('640 × 384');
})()`)
	// Show command echoes what the form sends. Intake resolves Auto at execution.
	settle(`clipInput().includes('"upscale":2') && !clipInput().includes('"upscale_level"') &&
  finishBox.querySelector('[data-setting="upscale_level"] select').selectedOptions[0].text === "Auto (clean-high)"`)
	check(`(finishValue('upscale_level','high'),finishValue('denoise','3'),finishValue('deblur','1'),showClip(),true)`)
	settle(`clipInput().includes('"upscale_level":"high"') && clipInput().includes('"denoise":3') && clipInput().includes('"deblur":1')`)
	check(`(finishValue('upscale',''),showClip(),true)`)
	settle(`!clipInput().includes('"upscale') && clipInput().includes('"denoise":3')`)
	check(`(finishPreset('Original'),showClip(),true)`)
	settle(`!!clipInput() && !clipInput().includes('"upscale') && !clipInput().includes('"denoise"') && !clipInput().includes('"deblur"')`)
}
