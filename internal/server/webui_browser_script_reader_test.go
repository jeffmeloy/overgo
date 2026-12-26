package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserBookStudioScriptReader(t *testing.T) {
	// Serial: studioFixture sets the data root for FFmpeg.
	requireWebUILane(t, "Script Studio uses Chromium through cmd/webui-lane")
	png, wav, clip := avatarClipFixture(t)
	h, _, output := avatarStudioFixture(t, png, wav, clip)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	ws.capabilities[1].Controls, ws.capabilities[1].Refusal = catalog.Controls(modelrecipe.ModuleCodecSpeechSpeak, "")
	portrait := shotAttachment(t, h, media.PNGMediaType, png)
	sample := shotAttachment(t, h, media.WAVMediaType, tinyPCM16WAV())
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Production mode"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.set = (label,value) => choose(get(label),value);
  window.press = name => pressStudio(panel,name);
  window.line = n => set("Script line",get("Script line").options[n].value);
  window.statusLine = () => get("Line status")?.textContent;
  return true;
})()`)
	}
	open()
	const source = "Mira: First  light! Is that you?\n[The door opens.]\nNarrator: Nobody moved.\nChapter 2\nMira: Wait."
	check(`(() => {
  window.form = [...panel.querySelectorAll('details')].find(d => d.firstChild.textContent === 'New Project');
  choose(modeOf(form),'avatar-script');
  inputOf(form,'Title').value='Reading';
  attachStudio(form, 'Read the script from a file', 'text/plain','` + base64.StdEncoding.EncodeToString([]byte(source)) + `');
  return true;
})()`)
	settle(`inputOf(form,'Reading script').value.endsWith('Mira: Wait.')`)
	check(`(pressStudio(form,'Create project'),true)`)
	// The picker and editor load independently from /films and /film.
	settle(`project()?.value === 'reading' && !!get('Split by')`)
	check(`get('Script line').options.length === 6 && get('Line text').value === 'Mira: First  light!'`)
	post := func(path, body string, want int) {
		t.Helper()
		requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/"+path, body), want)
	}
	post("edit", fmt.Sprintf(`{"film":"reading","at":["production","presenters"],"was":null,"to":[
{"id":"host","portrait":%q,"likeness_consent":true,"framing":"bust","layout":"full"},
{"id":"guest","sample":%q,"voice_consent":true,"transcript":"A sample.","framing":"headshot","layout":"full"}]}`, portrait, sample), http.StatusOK)
	post("edit", `{"film":"reading","at":["production","presenter"],"was":null,"to":"host"}`, http.StatusOK)
	settle(`get('Presenter')?.value==='host'`)
	check(`(set('Split by','chapter'),true)`)
	settle(`get('Script line').options[5].text.includes('Chapter 2')`)
	check(`(set('Split by','speaker'),true)`)
	settle(`get('Line text').value === 'First  light!'`)
	check(`(() => {
  if (get('Expression').disabled || get('Pace').disabled) return false;
  set('Line presenter','host'); set('Line voice','guest'); set('Pace','slowly');
  set('Expression','whispering'); set('Pause after (ms)','250');
  press('Save and apply cast to Mira');
  return true;
})()`)
	settle(`!get('Script line').disabled && get('Expression').value === 'whispering'`)
	check(`(press('Audition this line'), true)`)
	settle(`get('Line audio')?.readyState > 0 && statusLine().startsWith('Audition')`)
	var spoken struct {
		Text string
		Said string      `json:"reference_text"`
		As   artifact.ID `json:"reference_audio"`
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[0], &spoken))
	if spoken.Text != "[slowly, whispering] First  light!" || spoken.Said != "A sample." || !spoken.As.Valid() {
		t.Fatalf("Drama 3 received %+v", spoken)
	}
	// Also exercise the server's approval boundary without the button.
	refused := func(n int, stage string) {
		t.Helper()
		var state struct {
			Revision int
			Lines    []struct{ ID string }
		}
		testcheck.NoError(t, json.Unmarshal(serveTestRequest(h, http.MethodGet, "/bookstudio/film?film=reading", "").Body.Bytes(), &state))
		post("make", fmt.Sprintf(`{"film":"reading","preview":%d,"shot":%q,"until":%q}`, state.Revision, state.Lines[n].ID, stage), http.StatusUnprocessableEntity)
	}
	refused(0, "shots")
	check(`(press('Accept line'),true)`)
	settle(`statusLine().startsWith('Accepted')`)
	check(`(press('Render this line'),true)`)
	settle(`get('Line take')?.readyState > 0`)
	var shot struct {
		Audio    artifact.ID `json:"driving_audio"`
		Portrait artifact.ID `json:"reference_1"`
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[1], &shot))
	if shot.Audio != shotAttachment(t, h, media.WAVMediaType, wav) || shot.Audio == spoken.As || shot.Portrait != portrait {
		t.Fatalf("wrong performance %+v", shot)
	}
	check(`(press('Approve take'),true)`)
	settle(`statusLine().startsWith('Approved')`)
	// Layout consumes the raw performance. A placed clip is a different
	// result and undo must restore the prior approval without synthesis.
	post("edit", `{"film":"reading","at":["production","presenters","host","layout"],"was":"full","to":"pip"}`, http.StatusOK)
	settle(`!get('Line take') && statusLine().startsWith('Accepted')`)
	check(`(press('Render this line'),true)`)
	settle(`get('Line take')?.videoWidth > 480`)
	var placed struct {
		Raw  artifact.ID `json:"raw_clip"`
		Clip artifact.ID
	}
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(h, http.MethodGet, "/bookstudio/film?film=reading&at=lines&at=0", "").Body.Bytes(), &placed))
	if placed.Raw != output || placed.Clip == output || !placed.Clip.Valid() || len(ws.inputs) != 2 {
		t.Fatalf("layout reused %+v, requests %v", placed, ws.executed)
	}
	check(`(press('Undo the last change'),true)`)
	settle(`get('Line take')?.videoWidth === 480 && statusLine().startsWith('Approved')`)
	check(`(line(1), get('Line voice').value==='guest' && statusLine().includes('2.500 s'))`)
	check(`(press('Audition this line'),true)`)
	settle(`get('Line audio')?.readyState > 0`)
	check(`(press('Accept line'),true)`)
	settle(`statusLine().startsWith('Accepted')`)
	check(`(set('Line text','Is that really you?'),press('Save line'),true)`)
	settle(`get('Script line').options[1].text.includes('really')`)
	check(`!get('Line audio') && statusLine().startsWith('Draft')`)
	check(`(press('Undo the last change'),true)`)
	settle(`get('Line text').value === 'Is that you?' && statusLine().startsWith('Accepted')`)
	check(`(set('Line text','Is that really you?'),press('Save line'),true)`)
	settle(`get('Script line').options[1].text.includes('really')`)
	check(`(line(2),set('Line type','stage'),press('Save line'),true)`)
	settle(`statusLine().startsWith('Stage')`)
	refused(2, "lines")
	check(`(line(3),get('Line type').value==='narration' && !laneShown(get('Line presenter')))`)
	check(`(press('Audition this line'),true)`)
	settle(`get('Line audio')?.readyState > 0`)
	check(`(press('Accept line'),true)`)
	settle(`statusLine().startsWith('Accepted')`)
	refused(3, "shots")
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`get('Line take')?.readyState > 0 && statusLine().startsWith('Approved')`)
	check(`get('Line voice').value==='guest' && get('Pause after (ms)').value==='250' && get('Expression').value==='whispering' &&
  (line(1),get('Line text').value==='Is that really you?' && get('Line voice').value==='guest' && !get('Line audio')) &&
  (line(3),!get('Line take') && statusLine().startsWith('Accepted')) && !window.overgo.errors.length`)
	var saved struct {
		Production struct{ Reading string }
		Lines      []struct {
			Clip, Audio artifact.ID
			Samples     int64
			Start       *int64
		}
	}
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(h, http.MethodGet, "/bookstudio/film?film=reading", "").Body.Bytes(), &saved))
	if saved.Production.Reading != source || saved.Lines[0].Clip != output || saved.Lines[0].Audio != shot.Audio ||
		saved.Lines[1].Start == nil || *saved.Lines[1].Start != 120001 || saved.Lines[3].Clip.Valid() ||
		!slices.Equal(ws.executed, []recipe.Task{recipe.TaskSpeech, recipe.TaskVideoGen, recipe.TaskSpeech, recipe.TaskSpeech}) {
		t.Fatalf("reopened %+v, requests %v", saved, ws.executed)
	}
}
