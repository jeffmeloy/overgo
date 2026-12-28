package server

import (
	"archive/zip"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func recordingArchive(t *testing.T, h *Handler, film string) func(string) []byte {
	t.Helper()
	download := serveTestRequest(h, http.MethodGet, "/bookstudio/file?film="+film+"&part=export", "")
	requireStatus(t, download, http.StatusOK)
	archive := testcheck.Must(zip.NewReader(bytes.NewReader(download.Body.Bytes()), int64(download.Body.Len())))(t)
	return func(name string) []byte {
		t.Helper()
		return testcheck.Must(fs.ReadFile(archive, name))(t)
	}
}

// The presenter follows a selection in the second file, after more silence
// than a voice reference can contain. Only the complete original mix is heard.
func TestWebUIBrowserBookStudioRecordedPerformance(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the recording editor uses Chromium through cmd/webui-lane")
	png, wav, clip := avatarClipFixture(t)
	h, _, output := avatarStudioFixture(t, png, wav, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	const rate = 44100
	const start = 28 * rate
	quiet := testcheck.Must(media.EncodeWAVPCM16(make([]float32, start), rate))(t)
	sound, _, err := media.DecodeAudio(t.Context(), wav, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	for i, v := range sound.Samples {
		sound.Samples[i] = -v
	}
	guide := testcheck.Must(media.EncodeWAVPCM16(sound.Samples, rate))(t)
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
  window.press = name => pressStudio(panel,name);
  window.btn = text => [...panel.querySelectorAll("button")].find(b => b.textContent === text);
  window.has = text => !!btn(text);
  window.selectRange = () => press('reader · 28.000 s – 30.250 s');
  return true;
})()`)
	}
	open()
	check(`(() => {
  const form = [...panel.querySelectorAll('details')].find(d => d.firstChild.textContent === 'New Project');
  press('Lip sync');
  if (!form.open || modeOf(form).value !== 'avatar-audio') return false;
  choose(modeOf(form), 'avatar-audio');
  inputOf(form, 'Title').value = 'Crossing';
  const bytes = data => Uint8Array.from(atob(data), c => c.charCodeAt(0));
  const quiet = new Uint8Array(` + fmt.Sprint(len(quiet)) + `);
  quiet.set(bytes('` + base64.StdEncoding.EncodeToString(quiet[:44]) + `'));
  function attach(name, second) {
    const files = new DataTransfer(), input = inputOf(form, name);
    files.items.add(new File([quiet], 'Opening.wav', {type:'audio/wav'}));
    files.items.add(new File([bytes(second)], 'River.wav', {type:'audio/wav'}));
    input.files = files.files;
    input.dispatchEvent(new Event('change', {bubbles:true}));
    return input.multiple;
  }
  if (!attach('Recording','` + base64.StdEncoding.EncodeToString(wav) + `') || !attach('Speech stem','` + base64.StdEncoding.EncodeToString(guide) + `')) return false;
  pressStudio(form, 'Create project');
  return true;
})()`)
	settle(`get('Source recording')?.duration === 28 && has('River.wav · 28.000 s')`)
	check(`(() => {
  const wave = get('Recording waveform'), c = wave.getContext('2d');
  if (!laneShown(wave) || c.getImageData(50,43,1,1).data.join() === c.getImageData(wave.width-15,43,1,1).data.join()) return false;
  choose(get('Presenter ID'),'reader');
  choose(get('Portrait source'),'upload');
  attachStudio(panel,'Portrait','image/png','` + base64.StdEncoding.EncodeToString(png) + `');
  get('Permission to use this portrait').click();
  press('Save presenter');
  return true;
})()`)
	settle(`get('Range speaker')?.value === 'reader'`)
	check(`(press('River.wav · 28.000 s'),get('Start sample').valueAsNumber===1234800 && get('End sample').valueAsNumber===1334026)`)
	settle(`get('Source recording').duration > 2 && get('Source recording').duration < 3`)
	check(`(() => {
  const handle = get('Start handle');
  handle.valueAsNumber++;
  handle.dispatchEvent(new Event('input'));
  get('Range transcript').value = 'A crossing.';
  press('Save range');
  return get('Start sample').valueAsNumber === 1234801;
})()`)
	settle(`has('reader · 28.000 s – 30.250 s')`)
	check(`(selectRange(), get('Start sample').valueAsNumber===1234801 && get('Range transcript').value==='A crossing.')`)
	check(`(get('Start sample').valueAsNumber++, press('Save range'), true)`)
	settle(`get('Start sample')?.valueAsNumber === 0`)
	check(`(press('Animate speakers'),true)`)
	settle(`statusOfFilm()==='Everything is made.'`)
	if len(ws.inputs) != 1 || ws.executed[0] != recipe.TaskVideoGen {
		t.Fatalf("wanted one video request, got %v", ws.executed)
	}
	var shot struct {
		Picture artifact.ID `json:"reference_1"`
		Audio   artifact.ID `json:"driving_audio"`
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[0], &shot))
	selection := testcheck.Must(media.EncodeWAVPCM16(sound.Samples[2:], rate))(t)
	if shot.Audio != shotAttachment(t, h, media.WAVMediaType, selection) || shot.Picture != shotAttachment(t, h, media.PNGMediaType, png) {
		t.Fatalf("wrong driving range or portrait: %s", ws.inputs[0])
	}
	// The page gives the native player opaque blob URLs. Compare the bytes
	// backing those URLs against the stored mix and the saved video.
	testcheck.NoError(t, browser.Call(ctx, "Page.addScriptToEvaluateOnNewDocument", map[string]any{"source": rememberPlayed}, nil))
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`has('reader · 28.000 s – 30.250 s') && get('Recorded performance')?.readyState > 0`)
	check(`get('Recorded performance').paused && get('Recorded performance').currentTime === 0`)
	check(`(() => {
  const stage=get("Lip sync preview"), clip=get("Recorded performance"), audio=get("Source recording");
  if(!stage?.textContent.includes("Voice guide") || !stage.textContent.includes("reader") || !stage.textContent.includes("Picture held")) return false;
  press("Compare portrait");
  if(!laneShown(get("Portrait reference")) || laneShown(clip)) return false;
  press("Show performance");
  return laneShown(clip) && clip===get("Recorded performance") && audio===get("Source recording") && clip.muted;
})()`)
	check(`(selectRange(),get('Start sample').valueAsNumber===1234802 && get('Range speaker').value==='reader' && get('Range transcript').value==='A crossing.')`)
	settle(`get('Source recording')?.readyState > 0 && get('Source recording').duration < 3`)
	testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{"expression": `press('Play range')`, "userGesture": true}, nil))
	settle(`get('Source recording').currentTime>0 && !get('Source recording').paused && !get('Recorded performance').paused`)
	check(`(async () => {
  const matches = async (label, id) => {
    const body = await played.get(get(label).src).arrayBuffer();
    const expected = await (await overgo.api.blob(overgo.contentURL(id))).arrayBuffer();
    const bytes = new Uint8Array(expected);
    return body.byteLength === expected.byteLength && new Uint8Array(body).every((v,i) => v === bytes[i]);
  };
  return get('Recorded performance').muted && !get('Source recording').muted &&
    await matches('Recorded performance','` + output.String() + `') &&
    await matches('Source recording','` + shotAttachment(t, h, media.WAVMediaType, wav).String() + `') &&
    get('Current transcript').textContent === 'A crossing.' && !window.overgo.errors.length;
})()`)
	var reopened struct {
		Recorded   []struct{ Raw, Clip artifact.ID }
		Soundtrack struct{ Rate, Samples int }
	}
	readState := func() {
		reply := serveTestRequest(h, http.MethodGet, "/bookstudio/film?film=crossing", "")
		requireStatus(t, reply, http.StatusOK)
		testcheck.NoError(t, json.Unmarshal(reply.Body.Bytes(), &reopened))
	}
	readState()
	if len(reopened.Recorded) != 1 || reopened.Recorded[0].Clip != output || reopened.Recorded[0].Raw != output || reopened.Soundtrack.Rate != rate || reopened.Soundtrack.Samples != start+len(sound.Samples) || len(ws.inputs) != 1 {
		t.Fatal("reopen changed the selected take, clock or model requests")
	}
	read := recordingArchive(t, h, "crossing")
	xml := string(read("timeline.xml"))
	_, audio, _ := strings.Cut(xml, "<audio>")
	if !bytes.Equal(read("recordings/mix-1.wav"), quiet) || !bytes.Equal(read("recordings/mix-2.wav"), wav) || strings.Contains(audio, ".mp4") || strings.Count(audio, "<clipitem") != 2 || !strings.Contains(string(read("subtitles.srt")), "00:00:28,000 --> 00:00:30,250\nA crossing.") {
		t.Fatal("editor export lost or doubled the mix or moved the transcript")
	}
	check(`(get('Source recording').pause(), choose(get('Layout'),'pip'), press('Save presenter'), true)`)
	settle(`statusOfFilm().includes('shots 1')`)
	check(`(press('Animate speakers'),true)`)
	settle(`statusOfFilm()==='Everything is made.'`)
	readState()
	if len(ws.inputs) != 1 || len(reopened.Recorded) != 1 || reopened.Recorded[0].Raw != output || !reopened.Recorded[0].Clip.Valid() || reopened.Recorded[0].Clip == output {
		t.Fatalf("layout change did not reuse the raw take: %+v", reopened.Recorded)
	}
	check(`(press("Approve recorded take"),true)`)
	settle(`get("Recorded take")?.selectedOptions[0].text.includes("Approved")`)
	check(`(selectRange(),press("Send range to output"),get("Output range").value==="selection" &&
  get("Output start sample").valueAsNumber===1234802 && get("Output end sample").valueAsNumber===1334026)`)
	check(`(press("Render preview"),true)`)
	// The preview file can load before the job releases the output controls.
	settle(`get("Rendered output")?.videoHeight===544 && panel.textContent.includes("Save captions") && btn("Render preview")?.disabled===false`)
	check(`(choose(get("Output range"),"chapter"),choose(get("Output chapter"),"2"),
  choose(get("Output quality"),"final"),choose(get("Resolution"),"768"),get("Captions").click(),!btn("Export MP4").disabled && (press("Export MP4"),true))`)
	settle(`get("Rendered output")?.videoHeight===768 && !panel.textContent.includes("Save captions") && btn("Export MP4")?.disabled===false`)
	if len(ws.inputs) != 1 {
		t.Fatal("export ran a model")
	}
}

const rememberPlayed = `(() => {
  const create = URL.createObjectURL;
  window.played = new Map();
  URL.createObjectURL = body => { const url = create(body); played.set(url,body); return url; };
})()`

func TestWebUIBrowserStudioPerformFromTrack(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio audition, guide timing and selected audio in Chromium")
	png, voice, clip := avatarClipFixture(t)
	h, _, _ := avatarStudioFixture(t, png, voice, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	picture := ws.completion[recipe.TaskImageGen].Outputs[0]
	audio, _, err := media.DecodeAudio(t.Context(), voice, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	// The mix has a quiet gap where both the guide and fixture video have sound.
	const rate = 44100
	mixed := append([]float32(nil), audio.Samples...)
	clear(mixed[rate/2 : 3*rate/2])
	mix := testcheck.Must(media.EncodeWAVPCM16(mixed, rate))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?asset="+picture.String())
	defer browser.Close()
	setup := `(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = name => inputOf(panel,name);
  window.press = name => pressStudio(panel,name);
  window.settings = () => [...panel.querySelectorAll("details")].find(d => d.firstChild.textContent === "Project Settings");
  return true;
})()`
	settle(`!!document.querySelector('[aria-label="Performance recipe"]')`)
	check(setup)
	check(`(() => {
  const data = new DataTransfer();
  data.items.add(new File([Uint8Array.from(atob('` + base64.StdEncoding.EncodeToString(mix) + `'), c=>c.charCodeAt(0))], 'Mix.wav', {type:'audio/wav'}));
  const accepted = !panel.querySelector('.studio-stage img').dispatchEvent(new DragEvent('drop',{dataTransfer:data,bubbles:true,cancelable:true}));
  get('Permission to use this portrait').click();
  press('Perform');
  return accepted;
})()`)
	settle(`get('Source recording')?.readyState > 0`)
	check(`(() => {
  settings().open = true;
  attachStudio(settings(),'Speech stem','audio/wav','` + base64.StdEncoding.EncodeToString(voice) + `');
  inputOf(settings(),'Guide offset in samples').value = 128;
  press('Save settings');
  return true;
})()`)
	settle(`panel.textContent.includes('Speech stem drives lips')`)
	check(`(() => {
  press("Full recording");
  if (+get("End sample").value !== ` + fmt.Sprint(len(audio.Samples)) + `) return false;
  choose(get("Start sample"),"4411");
  choose(get("End sample"),"92611");
  press("Zoom to range");
  if (+get("Start handle").min !== 4411 || +get("End handle").max !== 92611) return false;
  const wave = get("Recording waveform");
  wave.dispatchEvent(new MouseEvent('click',{clientX: wave.getBoundingClientRect().left + wave.clientWidth/2}));
  return true;
})()`)
	settle(`Math.abs(get('Source recording').currentTime*44100-48511)<200`)
	check(`(press("Use for preview"), true)`)
	settle(`Math.round(get('From seconds')?.value * 44100)===4411`)
	testcheck.NoError(t, browser.Call(ctx, "Page.addScriptToEvaluateOnNewDocument", map[string]any{"source": rememberPlayed}, nil))
	testcheck.NoError(t, browser.Reload(ctx))
	settle(`!!document.querySelector('[aria-label="Start sample"]')`)
	check(setup)
	check(`(+get("Start sample").value===4411 && +get("End sample").value===92611 && +inputOf(settings(),"Guide offset in samples").value===128)`)
	testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{"expression": `get("Loop range").click(); press("Play range")`, "userGesture": true}, nil))
	settle(`!get("Source recording").paused`)
	check(`(get("Source recording").currentTime=2.12,true)`)
	settle(`get("Source recording").currentTime < 1 && !get("Source recording").paused`)
	check(`(get("Source recording").pause(), press("Audition range"),true)`)
	settle(`get("Preview audio")?.readyState>0`)
	check(`(press("Accept audio and preview"),true)`)
	settle(`get("Preview take")?.readyState>0`)
	assertDrive := func(n, offset int) {
		t.Helper()
		if len(ws.inputs) != n {
			t.Fatalf("expected %d video requests, got %d", n, len(ws.inputs))
		}
		var shot struct {
			Audio artifact.ID `json:"driving_audio"`
		}
		testcheck.NoError(t, json.Unmarshal(ws.inputs[n-1], &shot))
		expected := testcheck.Must(media.EncodeWAVPCM16(audio.Samples[4411-offset:92611-offset], rate))(t)
		if shot.Audio != shotAttachment(t, h, media.WAVMediaType, expected) {
			t.Fatalf("incorrect guide for offset %d: %s", offset, ws.inputs[n-1])
		}
	}
	assertDrive(1, 128)
	check(`(async () => {
  const context = new AudioContext();
  try {
    for (const name of ["Preview audio","Preview take"]) {
      const sound = await context.decodeAudioData(await played.get(get(name).src).arrayBuffer());
      const pcm = sound.getChannelData(0);
      const peak = t => pcm.slice(Math.floor(t*sound.sampleRate),Math.floor((t+.1)*sound.sampleRate)).reduce((v,x)=>Math.max(v,Math.abs(x)),0);
      if (peak(.1)<.15 || peak(.9)>.01 || peak(1.7)<.15) return false;
    }
    return true;
  } finally { await context.close(); }
})()`)
	check(`(inputOf(settings(),"Guide offset in samples").value=-64,press("Save settings"),true)`)
	settle(`!get("Preview take") && get("Preview audio")?.readyState>0`)
	check(`(press("Accept audio and preview"),true)`)
	settle(`get("Preview take")?.readyState>0`)
	assertDrive(2, -64)
}

func TestWebUIBrowserStudioGuideAudition(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "compare a personal guide and a shifted shared guide in Chromium")
	png, wav, clip := avatarClipFixture(t)
	h, _, _ := avatarStudioFixture(t, png, wav, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	portrait := shotAttachment(t, h, media.PNGMediaType, png)
	mix := shotAttachment(t, h, media.WAVMediaType, wav)
	const rate = 44100
	original, _, err := media.DecodeAudio(t.Context(), wav, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	pulse := func(at int) artifact.ID {
		pcm := make([]float32, len(original.Samples))
		pcm[at] = .5
		return shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t))
	}
	personal, shared := pulse(rate/2), pulse(rate)
	create := fmt.Sprintf(`{"title":"Compare","production":{"mode":"avatar-audio","avatar":%q,
  "presenter":"Reader","presenters":[{"id":"Reader","framing":"bust","layout":"full","portrait":%q,"likeness_consent":true}],
  "recording":%q,"stem":[{"parts":[%q]}],"guide_offset":4410,"guides":[{"speaker":"Reader","sources":[{"parts":[%q]}]}]}}`,
		ws.capabilities[len(ws.capabilities)-1].Recipe, portrait, mix, shared, personal)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=compare")
	defer browser.Close()
	testcheck.NoError(t, browser.Call(ctx, "Page.addScriptToEvaluateOnNewDocument", map[string]any{"source": rememberPlayed}, nil))
	testcheck.NoError(t, browser.Reload(ctx))
	settle(`!!document.querySelector('[aria-label="Source recording"]')`)
	check(`(() => {
 window.panel = document.querySelector('#panel-bookstudio');
 ` + projectControls + `
 window.get = label => inputOf(panel,label);
 window.press = name => pressStudio(panel,name);
 window.btn = name => [...panel.querySelectorAll("button")].find(b=>b.textContent===name);
 window.playsFile = async (name,id) => {
  const player = get(name);
  const bytes = new Uint8Array(await played.get(player.src).arrayBuffer());
  const expected = new Uint8Array(await (await overgo.api.blob(overgo.contentURL(id))).arrayBuffer());
  return !player.hidden && bytes.length===expected.length && bytes.every((v,i) => v===expected[i]);
 };
 window.settings = () => [...panel.querySelectorAll("details")].find(d => d.firstChild.textContent === "Project Settings");
 const source = get("Waveform source"), wave = get("Recording waveform"), player = get("Source recording");
 if (!source || source.value !== "mix" || !laneShown(source)) return false;
 choose(get("Start sample"),"11025");
 choose(get("End sample"),"66150");
 press("Zoom to range");
 const ctx = wave.getContext("2d"), mix = wave.toDataURL();
 function peak(key, seconds) {
  choose(source,key);
  const row = new Uint32Array(ctx.getImageData(0,36,wave.width,1).data.buffer);
  const center = (seconds-.25)/1.25*wave.width;
  const x = row.findIndex((pixel,i)=>i>10 && pixel!==row[10]);
  return Math.abs(x-center)<12 && !row.some((pixel,i)=>i>10 && pixel!==row[10] && Math.abs(i-center)>12);
 }
 if (!peak("speaker:Reader",.5) || !peak("stem",1.1)) return false;
 choose(source,"mix");
 if (wave.toDataURL()!==mix || player!==get("Source recording") || +get("Start handle").min!==11025 || +get("End handle").max!==66150) return false;
 press("Full recording");
 press("Audition range");return true;
 })()`)
	settle(`get("Preview audio")?.readyState>0 && get("Preview audio").paused`)
	check(`(async()=>!!btn("Prepare guide") && await playsFile("Preview audio","` + mix.String() + `"))()`)
	compare := func() artifact.ID {
		t.Helper()
		settle(`!!btn("Prepare guide") && !btn("Prepare guide").disabled`)
		check(`(press("Prepare guide"),true)`)
		settle(`!!btn("Listen to guide") && !btn("Listen to guide").disabled`)
		check(`(get("Preview audio").currentTime=.5,true)`)
		settle(`!get("Preview audio").seeking && get("Preview audio").currentTime===.5`)
		check(`(press("Listen to guide"),true)`)
		settle(`get("Guide audio").readyState>0 && !get("Guide audio").seeking`)
		response := serveTestRequest(h, http.MethodGet, "/bookstudio/film?film=compare", "")
		requireStatus(t, response, http.StatusOK)
		var state struct {
			Preview struct{ Guide, Audio artifact.ID }
		}
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &state))
		guide := state.Preview.Guide
		if !guide.Valid() || state.Preview.Audio != mix {
			t.Fatalf("wrong preview: %+v", state.Preview)
		}
		check(`(async()=>get("Preview audio").hidden && get("Guide audio").currentTime===.5 && await playsFile("Guide audio","` + guide.String() + `") && await playsFile("Source recording","` + mix.String() + `"))()`)
		check(`(press("Return to mix"),true)`)
		settle(`get("Guide audio").hidden && !get("Preview audio").hidden && get("Preview audio").currentTime===.5`)
		return guide
	}
	if got := compare(); got != personal {
		t.Fatalf("presenter guide %s want %s", got, personal)
	}
	check(`(get("Guide presenter").closest("details").open=true,press("Remove guide"),true)`)
	var guide artifact.ID
	for _, offset := range []int{4410, -64} {
		if offset < 0 {
			check(`(settings().open=true,inputOf(settings(),"Guide offset in samples").value=-64,press("Save settings"),true)`)
		}
		guide = compare()
		stored := testcheck.Must(artifact.RequireTypedContent(ctx, h.repository.ReadAtHead(), guide))(t)
		got, _, err := media.DecodeAudio(ctx, stored.Data, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		if len(got.Samples) != len(original.Samples) {
			t.Fatal("guide length changed")
		}
		for i, v := range got.Samples {
			if i == rate+offset && v != .5 || i != rate+offset && v != 0 {
				t.Fatalf("offset %d at sample %d: %g", offset, i, v)
			}
		}
	}
	if len(ws.inputs) != 0 {
		t.Fatal("audition called a model")
	}
	check(`(press("Accept audio and preview"),true)`)
	settle(`get("Preview take")?.readyState>0`)
	state := testcheck.Must(h.studio.State(ctx, "compare"))(t)
	var request struct {
		Audio artifact.ID `json:"driving_audio"`
	}
	if len(ws.inputs) != 1 {
		t.Fatal("expected only one take")
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[0], &request))
	if request.Audio != guide || state.Preview.Audio != mix {
		t.Fatal("take changed the auditioned audio")
	}
	check(`(settings().open=true,inputOf(settings(),"Remove speech stem").click(),press("Save settings"),true)`)
	settle(`!get("Preview take") && get("Preview audio")?.readyState>0`)
	check(`(async()=>!get("Waveform source") && !btn("Prepare guide") && !btn("Listen to guide") && !overgo.errors.length && await playsFile("Preview audio","` + mix.String() + `"))()`)
}
