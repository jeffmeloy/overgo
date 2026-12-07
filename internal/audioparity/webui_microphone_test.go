//go:build modeltest

package audioparity

import (
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/server"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/webuilane"
)

// Controlled microphone streams exercise the real browser recorder and native
// transcription: a model journey the serving owners run through the lane's
// journey mode. Isolated fixture activations do not promote production models.
func TestModelJourneyNativeASRMicrophone(t *testing.T) {
	if os.Getenv(webuilane.ModelJourneyEnvironment) == "" {
		testskip.NotApplicable(t, "native microphone journey runs through cmd/webui-lane -journeys")
	}
	f := newLiveASRFixture(t)
	// Leave room for browser setup/stop silence, bounded to twice the longest
	// source clip. This isolated fixture retains all native signal admission.
	policyPath := filepath.Join(filepath.Dir(f.path), "transcription_policy.json")
	policyBytes := testcheck.Must(os.ReadFile(policyPath))(t)
	var policy server.TranscriptionPolicy
	testcheck.NoError(t, json.Unmarshal(policyBytes, &policy))
	policy.Inspection.MaximumSamples *= 2
	policy.Inspection.MaximumEncodedBytes = 44 + 2*policy.Inspection.MaximumSamples
	policyBytes = testcheck.Must(json.Marshal(policy))(t)
	testcheck.NoError(t, os.WriteFile(policyPath, policyBytes, 0600))
	_, front := f.proxy(t)
	browserURL := front.URL
	executable := testcheck.Must(webuilane.FindBrowser(os.Getenv("OVERGO_BROWSER")))(t)
	for index, name := range []string{"granite", "nemotron"} {
		t.Run(name, func(t *testing.T) {
			want := strings.TrimSpace(f.transcribe(t, front, index))
			ctx := t.Context()
			browser := testcheck.Must(webuilane.Open(ctx, executable, browserURL))(t)
			defer browser.Close()
			check := func(expression string) {
				t.Helper()
				var result bool
				if err := browser.Evaluate(ctx, expression, &result); err != nil || !result {
					t.Fatalf("browser check %s: %v", expression, err)
				}
			}
			settle := func(expression string) {
				t.Helper()
				if err := browser.Eventually(ctx, expression); err != nil {
					var state string
					_ = browser.Evaluate(ctx, `JSON.stringify({text:document.body.innerText,errors:overgo.errors})`, &state)
					t.Fatalf("unsettled %s: %v; %s", expression, err, state)
				}
			}
			settle(`!!document.querySelector('#api-key')`)
			check(`(()=>{document.querySelector('#settings-toggle').click();const key=document.querySelector('#api-key');key.value=` + strconv.Quote(audioHTTPFixtureKey) + `;key.dispatchEvent(new Event('change'));document.querySelector('#settings-dialog').close();return true;})()`)
			settle(`!!document.querySelector('.task-model-selector select') && !!document.querySelector('[aria-label="Transcription options"] input, .mode-controls input')`)
			check(`document.querySelector('.task-model-selector select').value===` + strconv.Quote(f.definitions[index].ID.String()))
			check(`(async()=>{
    const caps=await overgo.api.get('/generation/capabilities'),audio=caps.find(c=>c.recipe===document.querySelector('.task-model-selector select').value).controls.find(c=>c.name==='audio').audio;
    window.micTracks=[];window.micContexts=[];
    navigator.mediaDevices.getUserMedia=async()=>{const context=new AudioContext({sampleRate:audio.format.sample_rate});micContexts.push(context);await context.resume();const bytes=Uint8Array.from(atob(` + strconv.Quote(base64.StdEncoding.EncodeToString(f.inputs[index])) + `),c=>c.charCodeAt(0));const decoded=await context.decodeAudioData(bytes.buffer),source=context.createBufferSource(),destination=context.createMediaStreamDestination();source.buffer=decoded;source.connect(destination);window.micLength=decoded.duration;window.micEnded=new Promise(resolve=>{source.onended=resolve;});window.micStart=()=>source.start();const track=destination.stream.getAudioTracks()[0],stop=track.stop.bind(track);track.stop=()=>{stop();context.close();};micTracks.push(track);return destination.stream;};
    navigator.mediaDevices.enumerateDevices=async()=>[];document.querySelector('.composer .attach-button').click();return true;
   })()`)
			activate := func(label string) {
				t.Helper()
				check(`(()=>{const button=[...document.querySelectorAll('.capture-dialog button')].find(b=>!b.hidden&&b.textContent===` + strconv.Quote(label) + `);if(!button||button.disabled)return false;button.focus();return true;})()`)
				for _, kind := range []string{"keyDown", "keyUp"} {
					event := map[string]any{"type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13}
					if kind == "keyDown" {
						event["text"] = "\r"
					}
					testcheck.NoError(t, browser.Call(ctx, "Input.dispatchKeyEvent", event, nil))
				}
			}
			activate("Record audio")
			activate("Record")
			settle(`document.querySelector('.capture-dialog').dataset.state==='recording'`)
			check(`(()=>{micStart();return true;})()`)
			// The source plays to its end before recording stops: the check awaits its ended event, bounded by twice
			// its own length (microphone-wait, SQA-495). A settle on it had read the page idle while the source played,
			// since the idle rule counts neither a playing source nor the recorder's worklet, and failed the leg.
			check(`(async()=>{await Promise.race([window.micEnded,new Promise((_,reject)=>setTimeout(()=>reject(new Error('the source did not end within twice its '+window.micLength+' s')),2000*window.micLength))]);return true;})()`)
			activate("Stop recording")
			settle(`document.querySelector('.capture-dialog').dataset.state==='ready'`)
			check(`micTracks.every(t=>t.readyState==='ended')&&micContexts.every(c=>c.state==='closed')`)
			for _, viewport := range append(append([]webuilane.Viewport(nil), webuilane.ScreenViewports...), webuilane.Viewport{Name: "phone-keyboard", Width: 390, Height: 480}) {
				findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, name+"-microphone-preview")
				if err != nil || len(findings) != 0 {
					t.Fatalf("%s: %v %v", viewport.Name, findings, err)
				}
			}
			activate("Attach recording")
			settle(`document.querySelector('[aria-label="Transcription options"] input, .mode-controls input').value.startsWith('file:') && !document.querySelector('.composer .send-button').disabled`)
			settle(`!!document.querySelector('.attachment-preview audio') && document.querySelector('.attachment-preview audio').readyState>=2 && document.querySelector('.attachment-preview audio').duration>0`)
			testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{"expression": `(()=>{const audio=document.querySelector('.attachment-preview audio');audio.muted=true;return audio.play();})()`, "userGesture": true, "awaitPromise": true}, nil))
			settle(`document.querySelector('.attachment-preview audio').currentTime>0`)
			check(`(()=>{document.querySelector('.attachment-preview audio').pause();return true;})()`)
			for _, viewport := range append(append([]webuilane.Viewport(nil), webuilane.ScreenViewports...), webuilane.Viewport{Name: "phone-keyboard", Width: 390, Height: 480}) {
				findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, name+"-native-input")
				if err != nil || len(findings) != 0 {
					t.Fatalf("%s: %v %v", viewport.Name, findings, err)
				}
			}
			check(`(()=>{document.querySelector('.composer .send-button').focus();return true;})()`)
			for _, kind := range []string{"keyDown", "keyUp"} {
				event := map[string]any{"type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13}
				if kind == "keyDown" {
					event["text"] = "\r"
				}
				testcheck.NoError(t, browser.Call(ctx, "Input.dispatchKeyEvent", event, nil))
			}
			settle(`!!document.querySelector('.chat-log .msg.assistant .body') && document.querySelector('.chat-log .msg.assistant .body').textContent.trim()===` + strconv.Quote(want))
			check(`overgo.errors.length===0 && !document.body.textContent.includes('Cannot read properties')`)
			for _, viewport := range append(append([]webuilane.Viewport(nil), webuilane.ScreenViewports...), webuilane.Viewport{Name: "phone-keyboard", Width: 390, Height: 480}) {
				findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, name+"-native-transcription")
				check(`(()=>{const log=document.querySelector('#panel-chat.active > .chat-log');return log&&log.clientHeight>0&&Math.ceil(log.scrollTop+log.clientHeight)>=log.scrollHeight;})()`)
				if err != nil || len(findings) != 0 {
					t.Fatalf("%s: %v %v", viewport.Name, findings, err)
				}
			}
			check(`overgo.errors.length===0`)
			webuilane.Leg(t, "native ASR microphone leg", "real %s GUI: exact recipe %s, %d source-clip bytes recorded through synthetic microphone, keyboard submit, native transcript %q matches direct native HTTP; isolated model activations, not promotion or held-out quality", name, f.definitions[index].ID, len(f.inputs[index]), want)
		})
	}
}
