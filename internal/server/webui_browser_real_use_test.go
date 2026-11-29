package server

import (
	"encoding/base64"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"overgo/internal/dataroot"
	"overgo/internal/modelswap"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestModelJourneyThePageWithRealModels uses each function the page plan built once, from the page, with real
// models, and captures the page while each runs and after its output stands (page-close/real-use; the owner,
// 2026-11-25: at the end, take screenshots to verify that everything renders and looks as expected during operation
// and after generating output). Every step before it was checked on fixtures, with no model. The models are the
// data root's own, served from a private copy of the store's catalog (prepareBrowserJourney), so what the page
// writes stays out of the store: a conversation, the recorded sound, the pictures and the runs. The functions: a
// message typed and answered; the reply read aloud; a message dictated from a recording of speech through a
// speech-recognition model; Add to dataset opened on a reply; a series forecast and drawn; a table's rows classed; a
// picture described into a prompt and pictures captioned by the model that reads pictures; a picture and a clip
// generated. The two presses that write a dataset's folder are not made: the folder would be the data root's own.
// A function whose model the catalog does not hold fails the journey by name.
func TestModelJourneyThePageWithRealModels(t *testing.T) {
	t.Parallel()
	if os.Getenv(webuilane.ModelJourneyEnvironment) != "1" {
		testskip.NotApplicable(t, "the journey runs through cmd/webui-lane -journeys")
	}
	journey := testcheck.Must(prepareBrowserJourney(t))(t)
	// The data root declares its transcription policy beside its store, where a server the proxy launches finds it;
	// the private store is given the same declaration, the recipe it names being among the activations copied.
	roots := testcheck.Must(dataroot.Resolve(testutil.RepoRoot(t)))(t)
	policy := testcheck.Must(os.ReadFile(filepath.Join(filepath.Dir(roots.Store), "transcription_policy.json")))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(filepath.Dir(journey.store), "transcription_policy.json"), policy, 0o644))
	// A recording of speech, the native recognizer's own captured clip, is what the microphone hears.
	clip := speechrecognitiontest.PublishNative(t, overgodbtest.Open(t, t.TempDir()))
	spoken := base64.StdEncoding.EncodeToString(speechrecognitiontest.NativeWave(t, clip.Clips[0].PCM, clip.Profile.Frontend.SampleRate))
	supervisor := testcheck.Must(modelswap.New(modelswap.ServerLauncher{Binary: journey.binary, Store: journey.store, Dir: testutil.RepoRoot(t)}, 0))(t)
	defer supervisor.Close()
	resolver := &modelswap.CatalogResolver{Store: overgodbtest.OpenReadOnly(t, journey.store), Limit: laneCatalogLimit}
	proxy := &modelswap.Proxy{Supervisor: supervisor, Resolver: resolver, Keys: resolver, Default: modelswap.Servable{Name: journey.model, Location: journey.location}}
	front := httptest.NewServer(proxy)
	defer front.Close()
	ctx := t.Context()
	browser := testcheck.Must(webuilane.Open(ctx, testcheck.Must(webuilane.FindBrowser(os.Getenv("OVERGO_BROWSER")))(t), front.URL+"/"))(t)
	defer browser.Close()
	testcheck.NoError(t, browser.SetViewport(ctx, webuilane.ScreenViewports[0].Width, webuilane.ScreenViewports[0].Height))
	check := func(expression string) { t.Helper(); assertBrowserPredicate(t, ctx, browser, expression) }
	// settle waits on the page's own clock: a model loads for as long as the machine takes.
	settle := func(what, expression string) {
		t.Helper()
		if err := browser.Eventually(ctx, expression); err != nil {
			var page string
			_ = browser.Evaluate(t.Context(), `JSON.stringify({errors: window.overgo && window.overgo.errors, pill: (document.querySelector("#model-pill") || {}).textContent,
        notes: [...document.querySelectorAll(".note, .err-banner, [role=status], [role=alert]")].map((node) => node.textContent.slice(0, 200)).filter(Boolean).slice(-12)})`, &page)
			t.Fatalf("%s: %v; page: %s", what, err, page)
		}
	}
	var findings []webuilane.StateFinding
	defer func() {
		for _, finding := range findings {
			t.Error(finding)
		}
	}()
	captured := 0
	capture := func(name string) {
		t.Helper()
		for _, viewport := range webuilane.ScreenViewports {
			findings = append(findings, testcheck.Must(webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "real-"+name))(t)...)
			captured++
		}
		testcheck.NoError(t, browser.SetViewport(ctx, webuilane.ScreenViewports[0].Width, webuilane.ScreenViewports[0].Height))
	}
	var used []string
	// said is what each model answered, in words: logged, and written beside the captures, where the lane keeps a
	// failing run's last lines alone.
	var said []string
	say := func(format string, values ...any) {
		t.Helper()
		line := fmt.Sprintf(format, values...)
		t.Log(line)
		said = append(said, line)
	}
	defer func() {
		if screens := os.Getenv("OVERGO_WEBUI_LANE_SCREENS"); screens != "" {
			testcheck.NoError(t, os.WriteFile(filepath.Join(screens, "real-use.txt"), []byte(strings.Join(said, "\n")+"\n"), 0o644))
		}
	}()

	settle("the page opens on the served model", `!!document.querySelector('#panel-chat .composer textarea') && !document.querySelector('.send-button').disabled && overgo.api.inFlight() === 0`)
	check(`(() => {
  // The microphone hears a recording of speech, once from its start each time it is taken.
  navigator.mediaDevices.getUserMedia = async () => {
    const context = new AudioContext(); await context.resume();
    const sound = await context.decodeAudioData(Uint8Array.from(atob(` + strconv.Quote(spoken) + `), (letter) => letter.charCodeAt(0)).buffer);
    const source = context.createBufferSource(), destination = context.createMediaStreamDestination();
    source.buffer = sound; source.connect(destination); window.spokenEnded = false; source.onended = () => { window.spokenEnded = true; }; source.start();
    const track = destination.stream.getAudioTracks()[0], stop = track.stop.bind(track);
    track.stop = () => { stop(); context.close().catch(() => {}); };
    return destination.stream;
  };
  window.chat = () => document.querySelector('#panel-chat');
  window.draft = () => chat().querySelector('.composer textarea');
  window.replies = () => [...chat().querySelectorAll('.chat-log .msg.assistant')];
  window.lastReply = () => replies().at(-1);
  window.micButton = () => chat().querySelector('.composer .dictate-button');
  window.generate = () => document.querySelector('#panel-generation');
  window.generateButton = (text) => [...generate().querySelectorAll('button')].find((button) => button.textContent === text);
  window.result = () => generate().querySelector('.workflow-result');
  // serving picks the first capability of a task the catalog serves, a module where one is named, and shows its form.
  window.serving = async (task, module) => {
    const capabilities = await overgo.api.get('/generation/capabilities');
    const found = capabilities.find((capability) => capability.task === task && !capability.refusal && (!module || (capability.stages[0] && capability.stages[0].module.id === module)));
    if (!found) return '';
    const picker = generate().querySelector('[aria-label="capability"]');
    picker.value = found.recipe; picker.dispatchEvent(new Event('change', { bubbles: true }));
    return found.name || found.recipe;
  };
  // fill gives every required control that stands empty its words, or its first choice.
  window.fill = (words) => {
    for (const control of generate().querySelectorAll('.control-grid textarea[required], .control-grid input.text[required], .control-grid select[required]')) {
      if (control.value) continue;
      control.value = control.tagName === 'SELECT' ? ([...control.options].map((option) => option.value).find(Boolean) || '') : words;
      control.dispatchEvent(new Event(control.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }));
    }
    return true;
  };
  return true;
})()`)
	capture("open")
	var served string
	testcheck.NoError(t, browser.Evaluate(ctx, `(async () => (await overgo.api.get('/generation/capabilities')).map((capability) => capability.task + ' / ' + (capability.name || '') + (capability.refusal ? ' (refused: ' + capability.refusal.slice(0, 120) + ')' : '')).join('; '))()`, &served))
	say("the catalog serves: %s", served)

	// A message typed and answered.
	check(`(() => { draft().value = 'Answer in one short sentence: what colour is a clear daytime sky?'; draft().dispatchEvent(new Event('input', { bubbles: true })); chat().querySelector('.send-button').click(); return true; })()`)
	capture("chat-answering")
	settle("the served model answers", `replies().length === 1 && lastReply().querySelector('.body').textContent.trim().length > 0 && !chat().querySelector('.send-button').disabled && overgo.api.inFlight() === 0`)
	capture("chat-answered")
	used = append(used, "a message answered")

	// Add to dataset opens on the reply with the reply's words; the press that writes the dataset is not made.
	check(`(() => { [...lastReply().querySelectorAll('button')].find((button) => button.textContent === 'Add to dataset').click(); return true; })()`)
	settle("the reply's Add to dataset form opens", `!!lastReply().querySelector('[role=group][aria-label="Add to dataset"] [aria-label="Reply to keep"]') && lastReply().querySelector('[aria-label="Reply to keep"]').value.trim().length > 0`)
	capture("keep-form")
	check(`(() => { [...lastReply().querySelectorAll('button')].find((button) => button.textContent === 'Add to dataset').click(); return !lastReply().querySelector('[role=group][aria-label="Add to dataset"]'); })()`)
	used = append(used, "Add to dataset opened")

	// The reply is read aloud by the speech model, to its end.
	settle("the reply offers reading aloud", `!!lastReply().querySelector('.read-aloud') && !lastReply().querySelector('.read-aloud').hidden`)
	pressOn(t, ctx, browser, `lastReply().querySelector('.read-aloud')`)
	settle("the reading starts", `lastReply().querySelector('.read-aloud').getAttribute('aria-pressed') === 'true'`)
	capture("reading-aloud")
	settle("the reading ends", `lastReply().querySelector('.read-aloud').getAttribute('aria-pressed') === 'false' && !lastReply().querySelector('.read-aloud').title.includes('fail')`)
	used = append(used, "a reply read aloud")

	// The Generate tab: a series forecast and drawn.
	check(`(() => { location.hash = '#generation'; return true; })()`)
	settle("the Generate tab opens", webuilane.TabBuilt("generation")+` && !!generate().querySelector('[aria-label="capability"]')`)
	serve := func(task, module string) string {
		t.Helper()
		var name string
		testcheck.NoError(t, browser.Evaluate(ctx, `serving(`+strconv.Quote(task)+`, `+strconv.Quote(module)+`)`, &name))
		if name == "" {
			t.Fatalf("the catalog serves no %s model %s", task, module)
		}
		return name
	}
	run := func(what string) {
		t.Helper()
		check(`(() => { fill('a small red boat on a calm lake at dawn'); generateButton('Run').click(); return true; })()`)
		settle(what+" starts", `!!generateButton('Cancel') && (!generateButton('Cancel').hidden || /completed|failed|cancelled/.test(result().textContent))`)
		capture(what + "-running")
	}
	forecaster := serve("forecast", "")
	settle("the series box stands", `!!generate().querySelector('fieldset[data-control="series"] textarea')`)
	check(`(() => {
  const box = generate().querySelector('fieldset[data-control="series"] textarea');
  box.value = Array.from({ length: 64 }, (_, index) => (10 + 4 * Math.sin(index / 5) + index / 16).toFixed(3)).join('\n');
  box.dispatchEvent(new Event('input', { bubbles: true }));
  return generate().querySelector('fieldset[data-control="series"] [role=status]').textContent === '64 numbers';
})()`)
	run("forecast")
	// The model's flat answer is read in steps by its levels: a point for each step after the series' 64, and the
	// range between its lowest and highest level behind them.
	settle("the forecast is drawn", `(() => {
  const drawn = result().querySelector('svg[role=img]'), said = /its forecast, (\d+) numbers, dashed, with the range between/.exec(result().textContent);
  return !!drawn && !!said && !!drawn.querySelector('path[data-series="forecast"]') && !!drawn.querySelector('path[data-series="range"]') &&
    drawn.querySelectorAll('circle').length === 64 + Number(said[1]);
})()`)
	capture("forecast-drawn")
	var forecastSaid string
	testcheck.NoError(t, browser.Evaluate(ctx, `[...result().querySelectorAll('.note')].map((note) => note.textContent).find((text) => text.startsWith('The series'))`, &forecastSaid))
	say("the forecast: %s", forecastSaid)
	used = append(used, "a series forecast by "+forecaster)

	// A table's rows classed.
	tabler := serve("tabular", "")
	settle("the table box stands", `!!generate().querySelector('fieldset[data-control="table"] textarea')`)
	check("(() => { const box = generate().querySelector('fieldset[data-control=\"table\"] textarea'); box.value = `day,sky,degrees,kind\n1,clear,21.5,warm\n2,cloud,9,cold\n3,clear,19,warm\n4,cloud,7,cold\n5,clear,23,warm\n6,cloud,8.5,\n7,clear,22,\n`; box.dispatchEvent(new Event('input', { bubbles: true })); return /2 rows are classed among warm, cold/.test(generate().querySelector('fieldset[data-control=\"table\"] [role=status]').textContent); })()")
	run("table")
	settle("the rows are classed", `result().querySelectorAll('table tr').length === 3 && /2 rows classed/.test(result().textContent)`)
	capture("table-classed")
	var classes string
	testcheck.NoError(t, browser.Evaluate(ctx, `[...result().querySelectorAll('table tr')].slice(1).map((row) => row.lastElementChild.textContent).join(', ')`, &classes))
	var scores string
	testcheck.NoError(t, browser.Evaluate(ctx, `(async () => {
  const given = await (await fetch(result().querySelector('.artifact-links a').href)).json(), width = given.output_dim;
  return [5, 6].map((row) => 'row ' + (row + 1) + ': ' + given.predictions.slice(row * width, row * width + 2).map((score) => score.toFixed(3)).join(' against ')).join('; ') + ' (warm against cold, of ' + width + ' scores a row)';
})()`, &scores))
	say("the table model classed the cloudy row and the clear row as: %s; its scores were %s", classes, scores)
	used = append(used, "a table's rows classed by "+tabler)

	// A picture generated, then a clip, each by the catalog's cheapest model of its kind.
	painter := serve("image-gen", "model.oscillator-image-prepare")
	run("picture")
	// A picture is drawn at a size a person reads, a small model's small picture enlarged.
	legible := `((shown) => !!shown && shown.complete && shown.naturalWidth > 0 && shown.getBoundingClientRect().width >= 96)`
	settle("the picture stands", legible+`(result().querySelector('img.workbench-output'))`)
	capture("picture-drawn")
	used = append(used, "a picture generated by "+painter)
	filmer := serve("video-gen", "model.oscillator-video-prepare")
	run("clip")
	// A clip is shown playing, as a picture that moves or a video, and not as a link to it alone.
	settle("the clip stands", `/completed/.test(result().textContent) && (`+legible+`(result().querySelector('img.workbench-output')) ||
  ((shown) => !!shown && shown.videoWidth > 0 && shown.getBoundingClientRect().width >= 96)(result().querySelector('video')))`)
	capture("clip-made")
	var clipShown string
	testcheck.NoError(t, browser.Evaluate(ctx, `((shown) => shown.tagName.toLowerCase() + ', ' + (shown.naturalWidth || shown.videoWidth) + ' by ' + (shown.naturalHeight || shown.videoHeight) + ', drawn ' + Math.round(shown.getBoundingClientRect().width) + ' wide')(result().querySelector('img.workbench-output, video'))`, &clipShown))
	say("the clip is shown as: %s", clipShown)
	used = append(used, "a clip generated by "+filmer)

	// A picture described into a prompt by the model that reads pictures, in a form that takes a picture beside its prompt.
	var described string
	testcheck.NoError(t, browser.Evaluate(ctx, `(async () => {
  const capabilities = await overgo.api.get('/generation/capabilities');
  const found = capabilities.find((capability) => capability.task === 'image-gen' && !capability.refusal &&
    capability.controls.some((control) => control.type === 'artifact' && control.media === 'image') && capability.controls.some((control) => control.name === 'prompt'));
  if (!found || !capabilities.some((capability) => capability.task === 'vqa' && !capability.refusal)) return '';
  const picker = generate().querySelector('[aria-label="capability"]');
  picker.value = found.recipe; picker.dispatchEvent(new Event('change', { bubbles: true }));
  return found.name || found.recipe;
})()`, &described))
	if described == "" {
		t.Fatal("the catalog serves no picture model that takes a picture beside its prompt, or no model that reads pictures")
	}
	settle("the picture slot stands", `!!generate().querySelector('.picture-chooser input[type=file]')`)
	check(`(() => {
  const chosen = new DataTransfer();
  chosen.items.add(new File([Uint8Array.from(atob(` + strconv.Quote(tinyPNGBase64(t)) + `), (letter) => letter.charCodeAt(0))], 'red.png', { type: 'image/png' }));
  const file = generate().querySelector('.picture-chooser input[type=file]');
  file.files = chosen.files; file.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
})()`)
	settle("Describe stands beside the chosen picture", `(() => { const describe = [...generate().querySelectorAll('.picture-chooser button')].find((button) => button.textContent === 'Describe'); return !!describe && !describe.hidden; })()`)
	check(`(() => { [...generate().querySelectorAll('.picture-chooser button')].find((button) => button.textContent === 'Describe').click(); return true; })()`)
	capture("describing")
	settle("the description stands in the prompt", `(() => { const prompt = generate().querySelector('.control-grid textarea'); return !!prompt && prompt.value.trim().length > 0 && !/Describing/.test(generate().querySelector('.picture-chooser').textContent); })()`)
	capture("described")
	var description string
	testcheck.NoError(t, browser.Evaluate(ctx, `generate().querySelector('.control-grid textarea').value`, &description))
	say("the picture, a red square, was described as: %s", description)
	used = append(used, "a picture described into a prompt of "+described)

	// Pictures captioned by the same model, each beside its picture; the dataset is not made.
	check(`(() => { location.hash = '#datasets'; return true; })()`)
	settle("the Datasets tab opens", webuilane.TabBuilt("datasets")+` && !!document.querySelector('#panel-datasets [aria-label="Pictures to caption"]')`)
	check(`(() => {
  window.data = () => document.querySelector('#panel-datasets');
  window.captionRows = () => [...data().querySelectorAll('[aria-label="pictures and their captions"] [role=listitem]')];
  window.dataButton = (text) => [...data().querySelectorAll('button')].find((button) => button.textContent === text);
  const chosen = new DataTransfer();
  chosen.items.add(new File([Uint8Array.from(atob(` + strconv.Quote(tinyPNGBase64(t)) + `), (letter) => letter.charCodeAt(0))], 'red.png', { type: 'image/png' }));
  const picker = data().querySelector('[aria-label="Pictures to caption"]');
  picker.files = chosen.files; picker.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
})()`)
	settle("the picture stands beside an empty caption", `captionRows().length === 1 && laneShown(dataButton('Write captions'))`)
	check(`(() => { dataButton('Write captions').click(); dataButton('Choose pictures').scrollIntoView(); return true; })()`)
	capture("captioning")
	settle("the caption is written", `captionRows()[0].querySelector('textarea').value.trim().length > 0 && !dataButton('Write captions').disabled`)
	capture("captioned")
	var caption string
	testcheck.NoError(t, browser.Evaluate(ctx, `captionRows()[0].querySelector('textarea').value`, &caption))
	say("the picture, a red square, was captioned: %s", caption)
	used = append(used, "a picture captioned")

	// Back in the conversation, where the microphone is. A server built from source that is not committed offers no
	// transcription, since a run names the exact code it ran on (runrecord.ExecutableCodeCommit), so the dictation leg
	// runs where the tree the server is built from is committed: at a commit, as the journeys' lane runs it. In a tree
	// that holds a change, a commit's own candidate among them, the journey says the leg did not run and holds the
	// other nine.
	want := 10
	if _, changed := runrecord.VerifyingCommit(testutil.RepoRoot(t)); changed != nil {
		want = 9
		say("the dictation leg did not run: %v, and a server built from such a tree offers no transcription", changed)
	} else {
		check(`(() => { location.hash = '#chat'; return true; })()`)
		settle("the conversation opens again", `!!document.querySelector('#panel-chat.active .composer textarea')`)
		// A message is dictated from the recording through a speech-recognition model.
		settle("the microphone is offered", `!!micButton() && !micButton().hidden`)
		pressOn(t, ctx, browser, `micButton()`)
		settle("the microphone listens", `micButton().getAttribute('aria-pressed') === 'true' && /Listening/.test(chat().querySelector('.chat-controls').textContent)`)
		capture("dictating")
		settle("the recording is heard to its end", `window.spokenEnded === true`)
		pressOn(t, ctx, browser, `micButton()`)
		settle("the words stand in the draft", `micButton().getAttribute('aria-pressed') === 'false' && !micButton().disabled && draft().value.trim().length > 0`)
		capture("dictated")
		var heard string
		testcheck.NoError(t, browser.Evaluate(ctx, `(() => { const words = draft().value; draft().value = ''; draft().dispatchEvent(new Event('input', { bubbles: true })); return words; })()`, &heard))
		say("dictated through the page: %q (the recording's own transcript: %q)", heard, clip.Clips[0].Offline)
		// The words are the recording's, whatever their capitals and stops.
		plain := func(words string) string {
			return strings.Join(strings.FieldsFunc(strings.ToLower(words), func(letter rune) bool { return !unicode.IsLetter(letter) && !unicode.IsDigit(letter) }), " ")
		}
		if plain(heard) != plain(clip.Clips[0].Offline) {
			t.Fatalf("the page dictated %q, and the recording says %q", heard, clip.Clips[0].Offline)
		}
		used = append(used, "a message dictated")
	}

	if len(used) != want {
		t.Fatalf("the journey used %d functions, want %d of the 10 the plan built: %q", len(used), want, used)
	}
	if len(findings) == 0 {
		webuilane.Leg(t, "real-use", "with real models served from a private copy of the catalog, %d functions were used from the page and %d states captured with no layout finding: %q", len(used), captured, used)
	}
}
