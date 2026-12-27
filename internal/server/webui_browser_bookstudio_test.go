package server

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserBookStudioMakesAFilm drives the BookStudio workspace in Media Studio in a real browser. A film that another caller starts
// shows there by itself; the person has it made, looks at its shots, keeps a take, changes what happens in a shot, and
// plays the film. When somebody else changed the words that the person is writing over, the person's change is refused
// in words, and the other's stays. A take comes to show frames past the ones it showed by writing its two fields in
// their order.
func TestWebUIBrowserBookStudioMakesAFilm(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the BookStudio leg uses Chromium through cmd/webui-lane")
	handler, create := studioFixture(t)
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio"))
	check(`(() => {
  window.studio = document.querySelector('#panel-bookstudio');
  window.studioButton = (text) => [...studio.querySelectorAll('button')].find((button) => button.textContent.startsWith(text) && laneShown(button));
  // A number has its name from the label it stands in.
  window.studioField = (label) => studio.querySelector('[aria-label="' + label + '"]') ||
    [...studio.querySelectorAll('label.control')].find((each) => each.firstChild.textContent === label)?.querySelector('input');
  window.studioWrite = (label, text) => { const field = studioField(label); field.focus(); field.value = text; field.dispatchEvent(new Event('change', { bubbles: true })); };
  window.studioGoes = () => studioField('how the film goes').textContent;
  return true;
})()`)
	settle(`studio.textContent.includes('There are no films yet') && laneShown(studioField('Text of the book')) && studioField('Look').options.length > 1`)

	// The film's shots are drawn by what the page's form has for a new film while nobody chooses there. It was the first
	// recipe that draws videos, which refused them.
	var draws string
	testcheck.NoError(t, browser.Evaluate(ctx, `studioField('Draws shots').value`, &draws))
	create = strings.Replace(create, `"models":{`, `"models":{"film":"`+draws+`",`, 1)
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	settle(`studioField('Film').value === 'crossing' && studioGoes().startsWith('Still to be made: pictures 3')`)
	check(`(() => { studioButton('Make the film').click(); return true; })()`)
	settle(`!studioButton('Make the film')`)
	if left := studioRun(t, handler); left != "" {
		t.Fatal(left)
	}
	settle(`studioGoes() === 'Everything is made.' && !!studioButton('Play the film') && studio.querySelectorAll('img.picture-thumb').length === 3 && !!studioButton('a · has a take')`)

	check(`(() => { studioButton('b · has a take').click(); studioButton('Keep this take').click(); return true; })()`)
	settle(`!!studioButton('Take 1 · 39 frames · kept') && studioField('shot b').readyState > 0`)
	check(`(() => { [...studio.querySelectorAll('summary')].find((each) => each.textContent === 'What happens in the shot').click(); studioWrite('What happens', 'Tomas listens.'); return true; })()`)
	settle(`!studio.querySelector('.err-banner') && !!studioButton('Undo the last change') && studioField('The scene is in').value === 'jetty' && studioField('Current shot prompt').textContent.includes('Tomas listens')`)

	// The person still writes in the field when somebody else changes it.
	const theirs = `{"film":"crossing","at":["script","scenes","sc1","shots","b","action"],"was":"Tomas listens.","to":"Tomas laughs."}`
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/edit", theirs), http.StatusOK)
	settle(`studioField('Current shot prompt').textContent.includes('Tomas laughs') && studioField('What happens').value === 'Tomas listens.'`)
	check(`(() => { studioWrite('What happens', 'Tomas weeps.'); return true; })()`)
	settle(`laneShown(studioField("Media Studio status")) && studioField("Media Studio status").textContent.includes('someone changed it meanwhile') &&
  studioField("Media Studio status").getBoundingClientRect().bottom <= innerHeight`)
	check(`(() => { studioField('What happens').blur(); return true; })()`)
	settle(`studioField('What happens').value === 'Tomas laughs.'`)

	check(`(() => { studioButton('Play the film').click(); return true; })()`)
	settle(`studioField('Crossing').readyState > 0 && studioField('Crossing').duration > 5 && window.overgo.errors.length === 0`)
	// A second place comes from another caller. The person moves the scene there, and undoes it.
	const quay = `{"film":"crossing","at":["script","places"],"was":[{"id":"jetty","name":"the jetty","look":"a jetty in fog","outdoors":true}],
"to":[{"id":"jetty","name":"the jetty","look":"a jetty in fog","outdoors":true},{"id":"quay","name":"the quay","look":"a stone quay in fog","outdoors":true}]}`
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/edit", quay), http.StatusOK)
	settle(`studioField('The scene is in').options.length === 2`)
	check(`(() => { studioWrite('The scene is in', 'quay'); return true; })()`)
	settle(`!studio.querySelector('.err-banner') && studioField('The scene is in').value === 'quay' && studioGoes().startsWith('Still to be made')`)
	check(`(() => { studioField('The scene is in').blur(); studioButton('Undo the last change').click(); return true; })()`)
	settle(`studioField('The scene is in').value === 'jetty'`)
	// Somebody else has b's take, of 39 frames, shown to frame 20. The person wants it from 25 to 35, and writes the two
	// fields in their order: From 25 is refused in words while To is 20, and stays written; with To 35 both are sent, and
	// taken. Then from 36 to the clip's end: an emptied field is that end, and the next change is made from it.
	const shown = `{"film":"crossing","at":["takes","b","0","to"],"was":null,"to":20}`
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/edit", shown), http.StatusOK)
	settle(`studioField('To frame').value === '20'`)
	for _, written := range []struct {
		field, value, refused string
		from, to              int // what the film shows of the take after it
	}{
		{"From frame", "25", "from frame 25 to frame 20", 0, 20}, {"To frame", "35", "", 25, 35},
		{"From frame", "36", "from frame 36 to frame 35", 25, 35}, {"To frame", "", "", 36, 0}, {"From frame", "50", "from frame 50 to frame 39", 36, 0},
	} {
		check(`(() => { studioWrite('` + written.field + `', '` + written.value + `'); return true; })()`)
		if written.refused == "" {
			settle(`!laneShown(studioField("Media Studio status"))`)
		} else {
			settle(`studioField("Media Studio status").textContent.includes('cannot be shown ` + written.refused + `')`)
		}
		var held bookstudio.Take
		testcheck.NoError(t, json.Unmarshal(serveTestRequest(handler, http.MethodGet, "/bookstudio/film?film=crossing&at=takes&at=b&at=0", "").Body.Bytes(), &held))
		if held.From != written.from || held.To != written.to {
			t.Errorf("after %q was written in %s, the film shows the take from %d to %d, want %d to %d", written.value, written.field, held.From, held.To, written.from, written.to)
		}
	}
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "bookstudio")
		if err != nil || len(findings) != 0 {
			t.Errorf("%s: %v %v", viewport.Name, findings, err)
		}
	}
}

// A saved movie can lend its project to a reading and come back with the same storyboard and approved clip.
// Only the browser and stored files are involved, including when a recipe for ordinary video is available.
func TestWebUIBrowserBookStudioProductionModes(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "BookStudio project settings use Chromium through cmd/webui-lane")
	handler, create := studioFixture(t)
	handler.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	clip := syntheticPlayableMP4(t, 160, 120, 8, 16)
	stored := intakeRequest(handler, "video/mp4", string(clip))
	requireStatus(t, stored, http.StatusOK)
	var file attachmentIntake
	testcheck.NoError(t, json.Unmarshal(stored.Body.Bytes(), &file))
	id := testcheck.Must(artifact.ParseID(file.ID))(t)
	for _, production := range []string{
		`{"mode":"unknown"}`, `{"mode":"avatar-script","reading":" "}`, `{"mode":"avatar-audio"}`,
		`{"mode":"avatar-audio","recording":"` + file.ID + `"}`,
	} {
		requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/create",
			`{"title":"Invalid","production":`+production+`}`), http.StatusUnprocessableEntity)
	}
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	testcheck.Must(handler.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Script.Scenes[0].Shots[0].Action = "Ines listens."
		f.Takes["a"] = []bookstudio.Take{{Clip: id, Frames: 8, From: 1}}
		f.Keep["a"] = file.ID
		return nil
	}))(t)

	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Film"]')`)
	check(`(() => {
  const panel = document.querySelector('#panel-bookstudio');
  const fold = title => [...panel.querySelectorAll('details')].find(d => d.firstChild.textContent === title);
  window.settings = fold('Project Settings');
  window.starting = fold('New Project');
  if (!settings || !starting) return false;
  settings.open = starting.open = true;
` + projectControls + `
  return [settings, starting].every(form => laneShown(modeOf(form)) && modeOf(form).value === 'movie' &&
    [...modeOf(form).options].map(o => o.text).join('/') === 'Movie/Avatar Reads Script/Avatar Follows Audio') &&
    laneShown(inputOf(starting, 'Text of the book')) && inputOf(starting, 'Draws shots').options.length === 2;
})()`)

	// A visit to Lip sync offers a recording without replacing the BookStudio draft.
	check(`(() => {
  const nav = inputOf(document, 'Media Studio workspaces');
  for (const [mode, label] of [['movie', 'Text of the book'], ['avatar-script', 'Reading script']]) {
    choose(modeOf(starting), mode);
    inputOf(starting, label).value = 'The harbour was quiet.';
    pressStudio(nav, 'Lip sync');
    if (modeOf(starting).value !== 'avatar-audio' || modeOf(settings).value !== 'movie') return false;
    pressStudio(nav, 'BookStudio');
    const draft = inputOf(starting, label);
    if (modeOf(starting).value !== mode || !laneShown(draft) || draft.value !== 'The harbour was quiet.') return false;
  }
  return true;
})()`)

	check(`(() => {
  choose(modeOf(settings), 'avatar-script');
  const text = inputOf(settings, 'Reading script');
  const speech = inputOf(settings, 'Speech recipe'), video = inputOf(settings, 'Avatar video recipe');
  if (!laneShown(text) || !laneShown(speech) || !speech.value || video.disabled || !video.value || video.options.length !== 2 ||
      settings.textContent.includes('driving audio') || laneShown(inputOf(settings, 'Writes the script'))) return false;
  window.selectedAvatar = video.value;
  text.value = 'Read this exactly.\nAgain.';
  pressStudio(settings, 'Save settings');
  return true;
})()`)
	settle(`statusOfFilm().toLowerCase().includes('avatar') && [...document.querySelectorAll('#panel-bookstudio button')].some(b => b.textContent === 'Make the film' && b.disabled)`)
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/make", `{"film":"crossing"}`), http.StatusUnprocessableEntity)
	check(`(() => {
  choose(modeOf(settings), 'avatar-audio');
  if (laneShown(inputOf(settings, 'Speech recipe')) || laneShown(inputOf(settings, 'Reading script'))) return false;
  attachStudio(settings, 'Recording', 'audio/wav', '` + base64.StdEncoding.EncodeToString(tinyPCM16WAV()) + `');
  pressStudio(settings, 'Save settings');
  return true;
})()`)
	settle(`inputOf(document, 'Source recording')?.readyState > 0`)

	check(`(() => {
  choose(modeOf(starting), 'movie');
  choose(inputOf(starting, 'Start with'), 'footage');
  if (laneShown(inputOf(starting, 'Text of the book'))) return false;
  inputOf(starting, 'Title').value = 'Harbour';
  attachStudio(starting, 'Footage', 'video/mp4', '` + base64.StdEncoding.EncodeToString(clip) + `');
  pressStudio(starting, 'Create project');
  return true;
})()`)
	settle(`project().value === 'harbour' && inputOf(document, 'Source footage')?.readyState > 0 && statusOfFilm().toLowerCase().includes('add a book')`)
	check(`(attachStudio(settings, 'Book', 'text/plain', btoa('A boat approaches the harbour.')), true)`)
	settle(`statusOfFilm().includes('no model is chosen that writes') && inputOf(document, 'Source footage').readyState > 0`)
	check(`(() => {
  starting.open = true;
  choose(modeOf(starting), 'avatar-script');
  if (laneShown(inputOf(starting, 'Text of the book')) || laneShown(inputOf(starting, 'Draws shots'))) return false;
  inputOf(starting, 'Title').value = 'Reading';
  inputOf(starting, 'Reading script').value = 'An opening line.';
  pressStudio(starting, 'Create project');
  return true;
})()`)
	settle(`project().value === 'reading' && modeOf(settings).value === 'avatar-script' && inputOf(settings, 'Reading script').value === 'An opening line.'`)
	check(`(() => {
  starting.open = true;
  choose(modeOf(starting), 'avatar-audio');
  inputOf(starting, 'Title').value = 'Recording';
  attachStudio(starting, 'Recording', 'audio/wav', '` + base64.StdEncoding.EncodeToString(tinyPCM16WAV()) + `');
  pressStudio(starting, 'Create project');
  return true;
})()`)
	settle(`project().value === 'recording' && modeOf(settings).value === 'avatar-audio' && inputOf(document, 'Source recording')?.readyState > 0`)
	check(`(choose(project(), 'crossing'), true)`)
	settle(`project().value === 'crossing' && inputOf(settings, 'Title').value === 'Crossing' && modeOf(settings).value === 'avatar-audio' && inputOf(document, 'Source recording')?.readyState > 0`)
	check(`(() => {
  choose(modeOf(settings), 'avatar-script');
  if (inputOf(settings, 'Avatar video recipe').value !== selectedAvatar || inputOf(settings, 'Reading script').value !== 'Read this exactly.\nAgain.') return false;
  choose(modeOf(settings), 'movie');
  pressStudio(settings, 'Save settings');
  return true;
})()`)
	settle(`[...document.querySelectorAll('#panel-bookstudio button')].some(b => laneShown(b) && b.textContent.includes('Take 1 · 8 frames · kept')) &&
  inputOf(document, 'What happens').value === 'Ines listens.' && !window.overgo.errors.length`)
	film := testcheck.Must(handler.studio.Film(t.Context(), "crossing"))(t)
	if film.Keep["a"] != file.ID || film.Takes["a"][0].From != 1 || len(handler.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("switching modes changed the approved cut or ran a model")
	}
}

func studioPage(t *testing.T, check, settle func(string), ready, controls string) func() {
	t.Helper()
	return func() {
		t.Helper()
		settle(ready)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = name => inputOf(panel,name);
  window.press = name => pressStudio(panel,name);
` + controls + `
})()`)
	}
}

const projectControls = `  window.inputOf = (form, label) => form.querySelector('[aria-label="' + label + '"]');
  window.modeOf = form => inputOf(form, 'Production mode');
  window.choose = (input, value) => { input.value = value; input.dispatchEvent(new Event('change', {bubbles:true})); };
  window.pressStudio = (form, name) => [...form.querySelectorAll('button')].find(b => b.textContent === name).click();
  window.project = () => inputOf(panel, 'Film');
  window.statusOfFilm = () => inputOf(panel, 'how the film goes').textContent;
  window.attachStudio = (form, name, type, data) => {
    const files = new DataTransfer(), input = inputOf(form, name);
    files.items.add(new File([Uint8Array.from(atob(data), c => c.charCodeAt(0))], name, {type}));
    input.files = files.files;
    input.dispatchEvent(new Event('change', {bubbles:true}));
  };
`

// The form edits an existing cast without touching its movie. A new composition uses
// the audio heard in the browser, even after changing just the presenter's appearance.
func TestWebUIBrowserBookStudioPresenterPreview(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the presenter card uses Chromium through cmd/webui-lane")
	png, wav, clip := avatarClipFixture(t)
	h, create, output := avatarStudioFixture(t, png, wav, clip)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	for i, c := range ws.capabilities[1].Controls {
		if c.Name == "voice" {
			ws.capabilities[1].Controls[i].Choices = []string{"alba", "marius"}
		}
	}
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	portrait := shotAttachment(t, h, media.PNGMediaType, png)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/edit", `{"film":"crossing","at":["made"],"was":null,"to":{"picture/ines/coat":{"file":"`+portrait.String()+`"}}}`), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Production mode"]') && document.querySelector('#panel-bookstudio [aria-label="Film"]')?.value === 'crossing'`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
  window.settings = [...panel.querySelectorAll('details')].find(d => d.firstChild.textContent === 'Project Settings');
  settings.open = true;
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.set = (label,value) => choose(get(label),value);
  window.press = name => pressStudio(panel,name);
  return true;
})()`)
	}
	open()
	check(`(choose(modeOf(settings),'avatar-script'),inputOf(settings,'Reading script').value='Leave this alone.\nRead only this.',pressStudio(settings,'Save settings'),true)`)
	settle(`statusOfFilm().toLowerCase().includes("avatar")`)
	check(`!!get('Presenter ID') && laneShown(get('Presenter ID')) && !get('Preview take')`)
	check(`(() => {
  set('Presenter ID','reader');
  set('Portrait source','picture/ines/coat');
  set('Voice preset','alba');
  set('Preview line','2');
  set('Framing','bust');
  press('Save presenter');
  return true;
})()`)
	settle(`get('Presenter')?.value === 'reader' && panel.querySelector('img[alt="Presenter portrait"]')?.naturalWidth > 0`)
	check(`(press('Audition line'), true)`)
	settle(`get('Preview audio')?.readyState > 0`)
	if len(ws.inputs) != 1 || ws.executed[0] != recipe.TaskSpeech {
		t.Fatalf("audition executed %v", ws.executed)
	}
	var speech struct{ Text, Voice string }
	testcheck.NoError(t, json.Unmarshal(ws.inputs[0], &speech))
	if speech.Text != "Read only this." || speech.Voice != "alba" {
		t.Fatalf("audition %+v", speech)
	}
	check(`(press('Accept audio and preview'), true)`)
	settle(`get('Preview take')?.readyState > 0`)
	if len(ws.inputs) != 2 || ws.executed[1] != recipe.TaskVideoGen {
		t.Fatalf("preview executed %v", ws.executed)
	}
	var shot struct {
		Portrait artifact.ID `json:"reference_1"`
		Audio    artifact.ID `json:"driving_audio"`
		Prompt   string
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[1], &shot))
	if shot.Portrait != portrait || shot.Audio != shotAttachment(t, h, media.WAVMediaType, wav) || !strings.Contains(shot.Prompt, "bust") {
		t.Fatalf("preview %s", ws.inputs[1])
	}
	check(`(set('Layout','pip'), attachStudio(panel,'Background','video/mp4','` + base64.StdEncoding.EncodeToString(clip) + `'),press('Save presenter'), true)`)
	settle(`!get('Preview take') && get('Preview audio')?.readyState > 0`)
	check(`(press('Accept audio and preview'), true)`)
	settle(`get('Preview take')?.videoWidth > 480`)
	if len(ws.executed) != 2 {
		t.Fatalf("after the layout change the model requests were %v", ws.executed)
	}
	check(`(press('Undo the last change'),true)`)
	settle(`get('Layout')?.value==='full' && get('Preview take')?.videoWidth === 480`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`get('Preview take')?.readyState > 0`)
	var restored struct{ Clip, Audio artifact.ID }
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(h, http.MethodGet, "/bookstudio/film?film=crossing&at=preview", "").Body.Bytes(), &restored))
	if restored.Clip != output || restored.Audio != shot.Audio {
		t.Fatalf("undo restored %+v", restored)
	}
	check(`get('Presenter').value==='reader' && get('Voice preset').value==='alba'`)
	// Changing the portrait leaves the preset alone. Replacing that preset
	// requires consent for the actual sample chosen, before the upload.
	check(`(() => {
  set('Portrait source','generate');
  set('Portrait description','A woman in a green coat.');
  if (get('Voice preset').value !== 'alba') return false;
  set('Voice source','sample');
  attachStudio(panel,'Voice sample','audio/wav','` + base64.StdEncoding.EncodeToString(wav) + `');
  press('Save presenter');
  return panel.innerText.includes('confirm permission to use this voice');
})()`)
	check(`(get('Permission to use this voice').click(),press('Save presenter'),true)`)
	settle(`get('Saved voice sample')?.readyState > 0 && !get('Preview audio') && !get('Preview take')`)
	check(`(press('Generate portrait'),true)`)
	settle(`panel.querySelector('img[alt="Presenter portrait"]')?.naturalWidth > 0`)
	check(`(press('Audition line'),true)`)
	settle(`get('Preview audio')?.readyState > 0`)
	if len(ws.inputs) != 4 || ws.executed[2] != recipe.TaskImageGen || ws.executed[3] != recipe.TaskSpeech {
		t.Fatalf("portrait and audition executed %v", ws.executed)
	}
	var sample struct {
		Voice     string
		Reference artifact.ID `json:"reference_audio"`
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[3], &sample))
	if sample.Voice != "" || !sample.Reference.Valid() {
		t.Fatalf("voice sample sent as %s", ws.inputs[3])
	}
	check(`(choose(modeOf(settings),'avatar-audio'),attachStudio(settings,'Recording','audio/wav','` + base64.StdEncoding.EncodeToString(wav) + `'),pressStudio(settings,'Save settings'),true)`)
	settle(`get('Source recording')?.readyState > 0 && !get('Voice preset')`)
	check(`(() => {
  set('Presenter scene','sc1');
  set('Presenter','');
  set('Presenter ID','guest');
  set('Portrait source','upload');
  attachStudio(panel,'Portrait','image/png','` + base64.StdEncoding.EncodeToString(png) + `');
  get('Permission to use this portrait').click();
  attachStudio(panel,'Background','image/png','` + base64.StdEncoding.EncodeToString(png) + `');
  set('From seconds','0.251');
  set('To seconds','1.251');
  press('Save presenter');
  return true;
})()`)
	settle(`get('Presenter')?.value==='guest' && get('Presenter scene')?.value==='sc1'`)
	check(`(press('Audition range'),true)`)
	settle(`get('Preview audio')?.duration === 1`)
	check(`(press('Accept audio and preview'),true)`)
	settle(`get('Preview take')?.videoWidth > 480 && !window.overgo.errors.length`)
	testcheck.NoError(t, json.Unmarshal(ws.inputs[len(ws.inputs)-1], &shot))
	sound, _, err := media.DecodeAudio(ctx, wav, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	// 251 ms rounds to sample 11069. It is off the tone's period, so a
	// one-second slice mistakenly taken from the beginning differs.
	part := testcheck.Must(media.EncodeWAVPCM16(sound.Samples[11069:55169], 44100))(t)
	if shot.Audio != shotAttachment(t, h, media.WAVMediaType, part) || shot.Portrait != portrait || ws.executed[len(ws.executed)-1] != recipe.TaskVideoGen {
		t.Fatalf("range %s", ws.inputs[len(ws.inputs)-1])
	}
	if len(ws.executed) != 5 {
		t.Fatalf("recording ran %v", ws.executed)
	}
	check(`(set('Presenter scene',''), get('Presenter').value === 'reader' && get('Portrait source').value === 'generate' && !get('Voice source'))`)
}

func TestWebUIBrowserStudioCompareTakes(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio compares and branches saved takes in Chromium")
	h, create := studioFixture(t)
	post := func(path, body string) *httptest.ResponseRecorder {
		return serveTestRequest(h, http.MethodPost, "/bookstudio/"+path, body)
	}
	requireStatus(t, post("create", create), http.StatusOK)
	requireStatus(t, post("make", `{"film":"crossing","shot":"a","until":"shots"}`), http.StatusOK)
	if left := studioRun(t, h); left != "" {
		t.Fatal(left)
	}
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	answer := ws.answer
	last := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 39, 24))
	ws.answer = func(c WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		if strings.Contains(string(input), "Sunrise on the river") {
			// A second editor chooses A and changes the script while B's rewrite is in flight.
			testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
				f.Keep["a"] = f.Takes["a"][0].Clip.String()
				f.Script.Scenes[0].Shots[0].Prompt = "A different shot"
				return nil
			}))(t)
			return operation.Completion{Run: ws.completion[recipe.TaskImageGen].Run, Outputs: []artifact.ID{last}}, true
		}
		return answer(c, input)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := studioPage(t, check, settle, webuilane.TabBuilt("bookstudio")+` && !!document.querySelector('#panel-bookstudio [aria-label="shot a"]')`, `
  window.has = name => [...panel.querySelectorAll("button")].some(b => laneShown(b) && b.textContent===name);
  window.kept = n => [...panel.querySelectorAll("button")].some(b => b.textContent.startsWith("Take "+n+" · ") && b.textContent.includes(" · kept"));
  window.readFilm = () => overgo.api.get("/bookstudio/film?film=crossing");
  window.pair = () => [get("A clip"),get("B clip")];
  return has("Another seed") && get("Branch prompt").value.length>0;`)
	open()
	check(`(press("Another seed"),true)`)
	settle(`has("Compare takes")`)
	check(`(press("Compare takes"),true)`)
	settle(`pair().every(v=>v?.readyState>=2 && !v.seeking)`)
	check(`(async () => {
  const [a,b] = (await readFilm()).takes.a;
  if (a.clip===b.clip || b.parent!==a.clip || a.seed===b.seed || !a.inputs.model ||
      !a.inputs.reference_images.length || JSON.stringify({...a.inputs,seed:b.seed})!==JSON.stringify(b.inputs) ||
      pair()[0].dataset.output!==a.clip || pair()[1].dataset.output!==b.clip) return false;
  const scrub = get("Clip scrub");
  scrub.value = 500;
  scrub.dispatchEvent(new Event("input"));
  return true;
})()`)
	settle(`pair().every(v=>!v.seeking && Math.abs(v.currentTime-v.duration/2)<.01)`)
	check(`(press("Branch from B"),press("Preview changes"),true)`)
	settle(`get("Take changes")?.textContent.includes("a · selected take uses a saved clip")`)
	check(`(!kept(2) && (press("Keep this take"),true))`)
	settle(`kept(2)`)
	check(`(get("Branch prompt").value="Sunrise on the river",press("Rewrite prompt"),true)`)
	settle(`kept(1) && has("Take 3 · 39 frames")`)
	check(`(async () => {
  const f = await readFilm(), [a,b,c] = f.takes.a;
  return f.shown.a.clip===a.clip && c.parent===b.clip && c.prompt==="Sunrise on the river" &&
    JSON.stringify({...b.inputs,prompt:c.prompt})===JSON.stringify(c.inputs);
})()`)
	check(`(press("Undo the last change"),true)`)
	settle(`kept(2) && has("Redo the last change")`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(press("Redo the last change"),true)`)
	settle(`kept(1) && !has("Redo the last change")`)
	check(`(press("Take 3 · 39 frames"),press("Compare takes"),press("Branch from A"),
    get("Branch prompt").value==="Sunrise on the river" && !overgo.errors.length)`)
	requireStatus(t, post("undo", `{"film":"crossing","revision":1}`), http.StatusConflict)
	requireStatus(t, post("make", `{"film":"crossing","shot":"a","branch":{"revision":1,"take":1}}`), http.StatusConflict)
}

func TestWebUIBrowserBookStudioMixedTimeline(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "BookStudio mixed timeline uses the browser lane")
	h, create := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	png, _, clip := avatarClipFixture(t)
	source := shotAttachment(t, h, media.MP4MediaType, clip)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Takes["a"] = []bookstudio.Take{{Clip: source, Frames: 55}}
		f.Keep["a"] = source.String()
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Scrub timeline"]')`)
		check(`(() => {
            window.panel=document.querySelector('#panel-bookstudio');
            ` + projectControls + `
            window.get=label=>inputOf(panel,label);
            window.scrub = sample => { const bar=get("Scrub timeline"); bar.value=sample; bar.dispatchEvent(new Event("input")); return true; };
            return get("Timeline shot").value==="a" && panel.textContent.includes("Nobody is coming back.");
        })()`)
		settle(`get("Timeline sound").readyState > 0 && get("Original picture").readyState > 0 && get("Timeline waveform").getContext("2d").getImageData(0,0,720,54).data.some(v=>v)`)
	}
	open()
	check(`(() => {window.old=get('Timeline sound'); choose(get('Picture in'),0.25); choose(get('Picture out'),1);
        choose(get('Presenter width (%)'),30);
        attachStudio(panel,'Cutaway file','image/png','` + base64.StdEncoding.EncodeToString(png) + `');
        pressStudio(panel,'Place picture'); return true; })()`)
	settle(`old!==get("Timeline sound") && get("Timeline sound").readyState > 0`)
	placed := func() {
		check(`scrub(24000)`)
		settle(`panel.querySelector('img[alt="Cutaway"]').naturalWidth && get("Original picture").style.width==="30%" && Math.abs(get("Timeline sound").currentTime-0.5)<0.01`)
		check(`scrub(48000)`)
		settle(`panel.querySelector('img[alt="Cutaway"]').hidden && get("Original picture").style.width==="100%" && get("Original picture").currentTime===1`)
	}
	placed()
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	placed()
	check(`(window.old=get("Timeline sound"),pressStudio(panel,"Undo the last change"),true)`)
	settle(`old!==get("Timeline sound") && get("Timeline sound").readyState > 0`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`scrub(24000) && panel.querySelector('img[alt="Cutaway"]').hidden`)
	film := testcheck.Must(h.studio.Film(t.Context(), "crossing"))(t)
	if film.Keep["a"] != source.String() || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("picture edit changed the approved performance or ran a model")
	}
}

// A gallery visit previews an immutable asset. Only starting an edit creates a film.
func TestWebUIBrowserStudioOpenAsset(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio opens saved media in Chromium")
	png, wav, clip := avatarClipFixture(t)
	h, create, video := avatarStudioFixture(t, png, wav, clip)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	image := ws.completion[recipe.TaskImageGen].Outputs[0]
	audio := ws.completion[recipe.TaskSpeech].Outputs[0]
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#artifacts")
	defer browser.Close()
	settle(webuilane.TabBuilt("artifacts"))
	check(`(() => { window.overgo.openArtifact("` + image.String() + `"); return true; })()`)
	link := `document.querySelector('#panel-artifacts a[href^="#bookstudio?asset="]')`
	settle(link + `?.textContent === "Open in Media Studio"`)
	check(`(() => { ` + link + `.click(); return true; })()`)
	picture := `document.querySelector('#panel-bookstudio [aria-label="Studio source"] .studio-stage img')?.naturalWidth > 0`
	settle(picture)
	testcheck.NoError(t, browser.Reload(ctx))
	settle(picture)
	field := `document.querySelector('#panel-bookstudio [aria-label="Film"]')`
	check(field + `.options.length === 1 && !` + field + `.value &&
  !document.querySelector('[aria-label="Media Studio workspaces"] [aria-pressed="true"]')`)
	check(`(() => { document.querySelector('#panel-bookstudio [aria-label="Studio source"] button').click(); return true; })()`)
	saved := `location.hash.startsWith("#bookstudio?film=") && document.querySelector('#panel-bookstudio [aria-label="Selection source"]')?.value === "` + image.String() + `"`
	settle(saved)
	testcheck.NoError(t, browser.Reload(ctx))
	settle(saved)
	for _, source := range []struct {
		id  artifact.ID
		tag string
	}{{video, "video"}, {audio, "audio"}} {
		check(`(location.hash = "bookstudio?asset=` + source.id.String() + `", true)`)
		settle(`document.querySelector('#panel-bookstudio [aria-label="Studio source"] ` + source.tag + `')?.readyState > 0`)
	}
	check(`(location.hash = "bookstudio?asset=missing", true)`)
	settle(`document.querySelector('#panel-bookstudio [aria-label="Studio source"]')?.textContent.includes("missing") && !document.querySelector('#panel-bookstudio [aria-label="Studio source"] video, #panel-bookstudio [aria-label="Studio source"] audio')`)
	check(`(location.hash = "bookstudio?film=crossing", true)`)
	settle(field + `.value === "crossing" && ` + field + `.options.length === 2`)
}

func TestWebUIBrowserStudioActions(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio selects a compatible performance in Chromium")
	png, wav, clip := avatarClipFixture(t)
	h, _, video := avatarStudioFixture(t, png, wav, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	picture, audio := ws.completion[recipe.TaskImageGen].Outputs[0], ws.completion[recipe.TaskSpeech].Outputs[0]
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?asset="+picture.String())
	defer browser.Close()
	setup := `(() => {
  window.source = document.querySelector('[aria-label="Studio source"]');
  window.option = name => source?.querySelector('[aria-label="'+name+'"]');
  window.command = name => [...source.querySelectorAll('button')].find(b=>b.textContent===name);
  return !!option('Performance recipe');
})()`
	settle(setup)
	check(`(() => {
  if (!command('Perform').disabled || !command('Animate') || !option('Media library')) return false;
  const track = option("Recording");
  track.value = "` + audio.String() + `"; track.dispatchEvent(new Event('change'));
  if (!command('Perform').disabled) return false;
  option('Permission to use this portrait').click();
  if (command('Perform').disabled) return false;
  command('Perform').click();
  return true;
})()`)
	settle(`location.hash.startsWith('#bookstudio?film=') && !!document.querySelector('[aria-label="Recording waveform"]')`)
	var id string
	testcheck.NoError(t, browser.Evaluate(ctx, `new URLSearchParams(location.hash.split("?")[1]).get("film")`, &id))
	var p bookstudio.Production
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(h, http.MethodGet, "/bookstudio/film?film="+id+"&at=production", "").Body.Bytes(), &p))
	if p.Recording != audio || len(p.Presenters) != 1 || p.Presenters[0].Portrait != picture || p.Avatar != ws.capabilities[len(ws.capabilities)-1].Recipe.String() {
		t.Fatalf("performance changed its sources or recipe: %+v", p)
	}
	check(`(() => { window.press = label => [...document.querySelectorAll("#panel-bookstudio button")].find(b=>b.textContent===label).click(); press("Audition range"); return true; })()`)
	settle(`document.querySelector('[aria-label="Preview audio"]')?.readyState > 0`)
	check(`(press("Accept audio and preview"),true)`)
	settle(`document.querySelector('[aria-label="Preview take"]')?.readyState > 0`)
	var shot struct {
		Portrait artifact.ID `json:"reference_1"`
	}
	if len(ws.inputs) != 1 {
		t.Fatalf("expected one performance request, got %d", len(ws.inputs))
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[0], &shot))
	if shot.Portrait != picture {
		t.Fatalf("preview used %s instead of %s", shot.Portrait, picture)
	}
	check(`(location.hash="bookstudio?asset=` + video.String() + `",true)`)
	settle(`command("Continue")?.disabled && source.textContent.includes("motion state")`)

	// With the avatar recipe absent, a plain video recipe cannot drive a portrait.
	other, _, _ := avatarStudioFixture(t, png, wav, clip)
	available := other.config.Workflows.(*nativeMediaWorkspace)
	available.capabilities = available.capabilities[:len(available.capabilities)-1]
	limited := httptest.NewServer(other)
	defer limited.Close()
	_, second, _, ready := openBrowserLeg(t, limited.URL+"/#bookstudio?asset="+picture.String())
	defer second.Close()
	ready(`(() => {
        const panel = document.querySelector('[aria-label="Studio source"]');
        return panel?.textContent.includes("No active model") && [...panel.querySelectorAll("button")].some(b => b.disabled && b.textContent === "Perform");
    })()`)
}

func TestWebUIBrowserStudioJoinReview(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "review source joins in Chromium")
	h, create := studioFixture(t)
	portrait, _, clip := avatarClipFixture(t)
	source := shotAttachment(t, h, media.MP4MediaType, clip)
	previous := shotAttachment(t, h, media.PNGMediaType, portrait)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	// The file contains 55 frames. Trim two clean takes, then ask for one
	// frame beyond the end of the file and more sound than was recorded.
	bad := bookstudio.Take{Clip: source, Frames: 56, Checked: []string{"frames"}, Found: []bookstudio.Finding{{Code: "still", Detail: "The picture stands still."}}}
	testcheck.NoError(t, json.Unmarshal([]byte(`{"inputs":{"mode":"continue","continuation_latent_id":"`+previous.String()+`"}}`), &bad))
	saved := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		scene := &f.Script.Scenes[0]
		c := scene.Shots[1]
		c.ID = "c"
		scene.Shots = append(scene.Shots, c)
		f.Takes["a"] = []bookstudio.Take{{Clip: source, Frames: 55, From: 2, To: 48}}
		f.Takes["b"] = []bookstudio.Take{{Clip: source, Frames: 55, From: 3, To: 36, Tail: source}}
		f.Takes["c"] = []bookstudio.Take{bad}
		for _, shot := range scene.Shots {
			f.Keep[shot.ID] = source.String()
		}
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('[aria-label="Timeline shot"]')`)
	check(`(() => {
		window.panel = document.querySelector('#panel-bookstudio');
		` + projectControls + `
		window.get = name => inputOf(panel,name);
		window.hit = name => (pressStudio(panel,name),true);
		window.evidence = () => get("Join evidence").textContent;
		return get("Review join")?.value === "b" && hit("Compare frames");
	})()`)
	settle(`get("Join sample") && get("First frame").readyState > 1 && get("Last frame").readyState > 1`)
	check(`evidence().includes("No flags") && evidence().includes("Identity (look check) unmeasured") &&
		Math.abs(get('Last frame').currentTime*24-47.5)<0.01 && Math.abs(get('First frame').currentTime*24-3.5)<0.01 &&
		get("Join waveform").getContext("2d").getImageData(0,0,720,54).data.some(v=>v)`)
	check(`hit("Previous frame") && get("Join sample").value === "46000" && hit("Next frame") && get("Join sample").value === "48000" &&
		hit("Next frame") && get("Join sample").value === "50000" && hit("Loop join")`)
	settle(`get("Join sample").value !== "50000"`)
	check(`hit("Stop loop") && hit("Next flagged join") && get("Review join").value === "c"`)
	settle(`get("Join sample") && evidence().includes("Decoded sound")`)
	check(`["Stale predecessor", "missing 1 frame", "short audio tail", "picture stands still"].every(v=>evidence().includes(v)) &&
		hit("Go to c") && get("Timeline shot").value === "c"`)
	if film := testcheck.Must(h.studio.Film(t.Context(), "crossing"))(t); film.Revision != saved.Revision || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("review changed the film or ran a model")
	}
}
