package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestSimpleGenerationJourney exercises the served form with stored fixture media in place of inference.
func TestSimpleGenerationJourney(t *testing.T) {
	t.Parallel()
	f := newMOSSGenerationFixture(t, func(ctx context.Context, _ artifact.Repository, _ modelrecipe.CapabilityEvidenceSelection, request latentimage.Request) error {
		if request.Prompt == "cancel" {
			processmeasure.Stepped(ctx, 3, 8)
		}
		return nil
	})
	testcheck.NoError(t, os.MkdirAll(filepath.Join(f.root, "adapters"), 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(f.root, "adapters", "wash.safetensors"), nil, 0o600))
	f.drawn = func(request latentimage.Request) (string, string) { return request.Prompt, request.NegativePrompt }
	registered := serveTestRequest(f.handler, http.MethodPost, "/library/register", `{"kind":"model","path":`+string(testcheck.Must(json.Marshal(f.root))(t))+`}`)
	if registered.Code != http.StatusOK {
		t.Fatal(registered.Body)
	}
	// Activate the combined clip recipe to exercise the actual preset/slot declarations.
	dir := filepath.Join(filepath.Dir(f.root), "clips")
	testcheck.NoError(t, os.Rename(makeOfficialWanStubDir(t), dir))
	file := filepath.Join(dir, "clip.weights")
	testcheck.NoError(t, os.WriteFile(file, []byte("clip"), 0o600))
	profile := testutil.ArtifactID(t, artifact.KindProfile, "clip profile")
	testcheck.Must(f.store.Commit(t.Context(), artifact.Batch{Key: "clip/profile", Artifacts: []artifact.Descriptor{{ID: profile}}}))(t)
	activateModelAt(t, f.store, file, func(model artifact.ID) (recipe.Definition, error) {
		return modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, model, profile)
	})
	clip := latentvideo.EncodedVideo{Data: syntheticAnimatedGIF(t, 32, 16, 3, 10), MediaType: media.GIFMediaType, Channels: media.RGBChannels, Width: 32, Height: 16, Frames: 3, FPS: 10}
	f.workspace.catalog.Execute[recipe.TaskVideoGen] = func(_ context.Context, _ artifact.Repository, _ string, _ modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
		var request latentvideo.WanRequest
		if err := json.Unmarshal([]byte(raw), &request); err != nil {
			return nil, err
		}
		if err := latentvideo.ValidateWanRequestForm(request); err != nil {
			return nil, err
		}
		input, err := capabilityruntime.RequestContent("video-gen", json.RawMessage(raw))
		return capabilityruntime.Measured{Output: clip, Input: input}, err
	}
	server := httptest.NewServer(f.handler)
	defer server.Close()
	defer f.handler.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#chat")
	defer browser.Close()
	testcheck.NoError(t, browser.SetViewport(ctx, 1360, 850))
	const ready = `!!document.querySelector('#panel-generation.active [aria-label="capability"] option')`
	const helpers = `(() => {
	  const panel = document.querySelector('#panel-generation');
	  window.findInPage = selector => panel.querySelector(selector);
	  window.button = text => [...panel.querySelectorAll('button')].find(b=>b.textContent===text);
	  window.field = name => findInPage('[data-setting="'+name+'"]')?.querySelector('input,textarea,select');
	  window.setField = (name,value) => { const node=field(name); node.value=value; node.dispatchEvent(new Event('change',{bubbles:true})); };
	  window.model = findInPage('[aria-label="capability"]');
	  window.pick = task => { model.value=[...model.options].find(o=>o.text.startsWith(task)).value; model.dispatchEvent(new Event('change')); };
	  window.drawer = () => findInPage('.advanced-controls');
	  window.historyItems = () => panel.querySelectorAll('.generation-history [data-run]');
	  window.pictureReady = () => !button('Run').disabled && !!findInPage('.workbench-output');
	  return true;
	})()`
	// Observe the first turn in which a user can pick a model. A dynamic
	// import between populating the selector and attaching controls used to
	// leave a visible but unresponsive form until the module arrived.
	check(`(() => {
	  const first = new MutationObserver(() => {
	    if (!(` + ready + `)) return;
	    first.disconnect();
	    window.formReadyAtChoice = !!document.querySelector('#panel-generation .advanced-controls');
	  });
	  first.observe(document.body, {childList:true, subtree:true});
	  location.hash = 'generation';
	  return true;
	})()`)
	settle(ready)
	check(`window.formReadyAtChoice === true`)
	check(helpers)
	check(`!drawer().open && field('prompt').checkVisibility() && !field('negative_prompt').checkVisibility()`)
	check(`(() => {
	  pick('image-gen');
	  const transfer=new DataTransfer();
	  transfer.items.add(new File(['text'],'notes.txt',{type:'text/plain'}));
	  field('prompt').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:transfer}));
	  if(findInPage('.generation-slots [data-preset]') || field('image').value) return false;
	  button('Dismiss').click();
	  return !drawer().open;
	})()`)
	check(`(() => {
	  setField('prompt','sea cliffs'); button('3:2').click();
	  if (field('width').value===field('height').value) return false;
	  drawer().querySelector('summary').click();
	  setField('adapter','wash'); setField('adapter_strength','0.75');
	  const [sampler, scheduler] = findInPage('[data-setting=schedule]').querySelectorAll('select');
	  sampler.selectedIndex=1; scheduler.selectedIndex=1;
	  scheduler.dispatchEvent(new Event('change',{bubbles:true}));
	  if (findInPage('[aria-label="Reset sampler"]').hidden || findInPage('[aria-label="Reset scheduler"]').hidden) return false;
	  setField('seed','41'); setField('steps','9'); setField('negative_prompt','fog'); setField('guidance_scale','0');
	  findInPage('[aria-label="Reset steps"]').click();
	  return field('steps').value==='' && field('seed').value==='41' && field('negative_prompt').checkVisibility();
	})()`)
	check(`(() => {
	  pick('video-gen'); if(field('seed').value==='41' || field('adapter')) return false;
	  pick('image-gen'); if(drawer().open) drawer().querySelector('summary').click();
	  button('Run').click(); return field('prompt').value==='sea cliffs' && !drawer().open;
	})()`)
	settle(`pictureReady() && historyItems().length===1`)

	inputs := f.requests()
	if len(inputs) != 1 || inputs[0].Width <= inputs[0].Height || inputs[0].Seed != 41 || inputs[0].GuidanceScale == nil || *inputs[0].GuidanceScale != 0 || inputs[0].Steps != 50 || inputs[0].NegativePrompt != "fog" {
		t.Fatalf("first request %+v", inputs)
	}
	if first := inputs[0]; first.Adapter != "wash" || first.AdapterStrength == nil || *first.AdapterStrength != 0.75 || first.Schedule == nil || first.Schedule.Sampler == "" || first.Schedule.Name == "" {
		t.Fatalf("advanced settings missing from %+v", first)
	}
	testcheck.NoError(t, browser.SetViewport(ctx, 390, 844))
	check(`findInPage('.workflow-columns').scrollWidth<=findInPage('.workflow-columns').clientWidth && button('Animate').checkVisibility()`)
	testcheck.NoError(t, browser.SetViewport(ctx, 1360, 850))
	check(`(() => { setField('prompt','unsent'); button('Make another').click(); return true; })()`)
	settle(`pictureReady() && historyItems().length===2`)
	inputs = f.requests()
	if len(inputs) != 2 || inputs[1].Seed == 41 || inputs[1].Prompt != "sea cliffs" || inputs[1].NegativePrompt != "fog" {
		t.Fatalf("variation %+v", inputs)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	settle(ready)
	check(helpers)
	settle(`historyItems().length===2`)
	check(`(() => { historyItems()[0].click(); return true; })()`)
	settle(`pictureReady() && field('seed').value===` + strconv.Quote(strconv.FormatInt(inputs[1].Seed, 10)))
	check(`(() => { historyItems()[0].focus(); return document.activeElement===historyItems()[0]; })()`)
	pressKey(t, ctx, browser, "ArrowRight", 39)
	settle(`pictureReady() && field('seed').value==='41' && field('guidance_scale').value==='0' && field('negative_prompt').value==='fog' &&
	  field('adapter').value==='wash' && field('adapter_strength').value==='0.75' && field('schedule').value!==''`)
	check(`(() => { button('Animate').click(); return field('preset').value===` + strconv.Quote(latentvideo.OfficialPresetInP) + ` &&
	  !!field('start_image').value && field('frames').value && !field('source_clip').closest('label').checkVisibility() && !!findInPage('.workbench-output'); })()`)
	check(`(() => {
	  drawer().open=true; setField('frames','45'); setField('format','gif');
	  window.startPicture=field('start_image').value;
	  drawer().open=false; button('Run').click();
	  return field('frames').value==='45' && field('start_image').value===startPicture;
	})()`)
	settle(`pictureReady() && historyItems().length===3 && !!findInPage('.clip-figures')`)
	check(`(async () => {
	  const run=await overgo.api.get('/runs?id='+historyItems()[0].dataset.run), request=await overgo.recordedRequest(run.request);
	  if (!run.inputs.includes(startPicture) || request.start_image!==startPicture || request.frames!==45 ||
	      request.prompt!=='sea cliffs' || request.source_clip || request.camera_move) return false;
	  historyItems()[2].click(); return true;
	})()`)
	settle(`field('image') && field('seed').value==='41' && !!button('Animate')`)
	check(`(() => { button('Edit').click(); const id=field('image').value; if(!id) return false;
	  window.edited=id; setField('prompt','dawn'); button('Run').click(); return true; })()`)
	settle(`pictureReady() && historyItems().length===4`)
	check(`(async () => { const run=await overgo.api.get('/runs?id='+historyItems()[0].dataset.run);
	  return run.inputs.includes(edited) && (await overgo.recordedRequest(run.request)).image===edited; })()`)
	check(`(async () => {
	  pick('video-gen'); const data=new DataTransfer();
	  data.items.add(new File([await overgo.api.blob(overgo.contentURL(edited))],'start.png',{type:'image/png'}));
	  field('prompt').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:data}));
	  const camera=findInPage('.generation-slots [data-preset="` + latentvideo.OfficialPresetCamera + `"]');
	  if (!camera) return false; camera.click(); return true;
	})()`)
	settle(`field('preset').value===` + strconv.Quote(latentvideo.OfficialPresetCamera) + ` && !!field('start_image').value`)
	check(`(() => { if(!drawer().open) drawer().querySelector('summary').click();
	  if(!field('camera_move').checkVisibility() || field('end_image').closest('label').checkVisibility()) return false;
	  setField('preset',` + strconv.Quote(latentvideo.OfficialPresetControl) + `);
	  return !!field('source_clip').closest('label').checkVisibility() && field('control_clip').closest('label').checkVisibility() && !field('camera_move').checkVisibility();
	})()`)
	check(`(() => { pick('image-gen'); drawer().open=true; button('Reset all').click(); setField('prompt','cancel'); button('Run').click();
	  return !field('seed').value && !field('negative_prompt').value && !field('adapter').value; })()`)
	settle(`findInPage('progress').value===3 && findInPage('progress').max===8 && button('Cancel').checkVisibility()`)
	check(`(() => { button('Cancel').click(); return true; })()`)
	settle(`!button('Run').disabled && findInPage('[aria-label="run status"]').textContent.includes('cancelled')`)
	if len(f.requests()) != 4 || len(f.previewed) != 0 {
		t.Fatalf("requests %d, previews %d", len(f.requests()), len(f.previewed))
	}
	check(`overgo.errors.length===0`)
}
