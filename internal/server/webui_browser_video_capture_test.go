package server

import (
	"net/http/httptest"
	"os"
	"strconv"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserVideoCapture: the capture dialog records bounded camera
// clips only in a container the browser's recorder produces and the served
// input accepts, explains the mismatch otherwise while file and photo
// capture stay, never renames the container, bounds the clip's bytes,
// supports stop, preview, retake and discard, releases every track, and
// the attachment intake decides the format the way the server decodes it.
func TestWebUIBrowserVideoCapture(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "video capture runs through cmd/webui-lane")
	_, store := overgodbtest.DataRoot(t)
	handler := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"Clip fixture"}}))
	handler.config.APIKey = testAPIKey
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, _, _ := openBrowserLeg(t, server.URL)
	defer browser.Close()
	check := func(expression string) { t.Helper(); assertBrowserPredicate(t, ctx, browser, expression) }
	settle := browserSettle(t, ctx, browser)
	activate := captureDialogActivate(t, ctx, browser)
	capture := func(state string) {
		t.Helper()
		for _, viewport := range []webuilane.Viewport{{Name: "desktop", Width: 1280, Height: 900}, {Name: "phone", Width: 390, Height: 844}, {Name: "phone-keyboard", Width: 390, Height: 380}, {Name: "small-phone", Width: 320, Height: 568}} {
			findings := testcheck.Must(webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "camera-"+state))(t)
			for _, finding := range findings {
				t.Errorf("camera %s: %+v", state, finding)
			}
			check(`(() => {const dialog=captureDialog(), bounds=dialog.getBoundingClientRect();return dialog.open && bounds.left>=0 && bounds.right<=innerWidth && bounds.top>=0 && bounds.bottom<=innerHeight && dialog.scrollWidth<=dialog.clientWidth && [...dialog.querySelectorAll('button,select')].filter(node=>!node.disabled && laneShown(node) && getComputedStyle(node).visibility!=='hidden').every(node=>{const r=node.getBoundingClientRect();return r.top>=0 && r.bottom<=innerHeight && r.left>=0 && r.right<=innerWidth;});})()`)
		}
	}
	settle(`!!document.querySelector('.composer textarea')`)
	check(`(() => {window.captureOld=document.querySelector('.composer');document.querySelector('#settings-toggle').click();const key=document.querySelector('#api-key');key.value=` + strconv.Quote(testAPIKey) + `;key.dispatchEvent(new Event('change'));document.querySelector('[aria-label="Close settings"]').click();return !document.querySelector('#settings-dialog').open;})()`)
	settle(`!!document.querySelector('.composer .attach-button') && document.querySelector('.composer')!==captureOld`)
	// A synthetic camera (a painted canvas with moving multi-color stripes so H.264 encoders flush real frames quickly)
	// and microphone (an oscillator) drive the real recorder; prior intervals and audio contexts close on every switch.
	check(`(() => {
  window.captureTracks=[];window.captureRequests=[];window.captureCleanup=[];
  const microphones=new WeakMap();
  // Observe the native recorder's requested cadence without imposing a
  // wall deadline on a browser sharing the test machine.
  window.MediaRecorder=class extends MediaRecorder {
    constructor(stream, options) { super(stream, options); this.interval=options.videoKeyFrameIntervalDuration; }
    start(slice) {
      window.captureCadence=this.interval>0 && this.interval<=slice;
      super.start(slice);
      // Resume the fixture microphone when its recorder actually consumes
      // it. A live audio track can still have a suspended clock after a
      // camera switch, leaving the muxer waiting for its first sample.
      const audio=microphones.get(this.stream);
      window.captureAudio=audio.resume().then(()=>audio.state==='running');
    }
  };
  window.captureReleaseAll=()=>{for(const fn of window.captureCleanup.splice(0)){try{fn();}catch{}}};
  navigator.mediaDevices.getUserMedia=async constraints=>{
    captureRequests.push(structuredClone(constraints));
    window.captureReleaseAll();
    const canvas=document.createElement('canvas');canvas.width=160;canvas.height=120;const stream=canvas.captureStream(10);
    const context=canvas.getContext('2d');let tick=0;
    const draw=()=>{
      tick++;
      for(let y=0;y<canvas.height;y+=12){
        for(let x=0;x<canvas.width;x+=16){
          const v=(x*7+y*13+tick*37)&255;
          context.fillStyle='rgb('+v+','+((v*3+91)&255)+','+((255-v+tick*17)&255)+')';
          context.fillRect(x,y,16,12);
        }
      }
    };
    draw();
    const timer=setInterval(draw,50);
    window.captureCleanup.push(()=>clearInterval(timer));
    if(constraints.audio){
      const audio=new AudioContext({sinkId:{type:'none'}});
      await audio.suspend();
      microphones.set(stream,audio);
      const oscillator=audio.createOscillator(),destination=audio.createMediaStreamDestination();
      oscillator.connect(destination);oscillator.start();
      window.captureCleanup.push(()=>{try{oscillator.stop();}catch{} audio.close().catch(()=>{});});
      for(const track of destination.stream.getAudioTracks())stream.addTrack(track);
    }
    captureTracks.push(...stream.getTracks());
    return stream;
  };
  navigator.mediaDevices.enumerateDevices=async()=>[{kind:'videoinput',deviceId:'fixture-camera',label:'Fixture camera'}];
  window.recorderTypes=['video/mp4','video/webm'].filter(type=>window.MediaRecorder&&MediaRecorder.isTypeSupported(type));
  window.captureDialog=()=>document.querySelector('.capture-dialog');
  window.captureOpen=()=>document.querySelector('.composer .attach-button').click();
  window.clipButton=()=>[...captureDialog().querySelectorAll('button')].find(button=>button.textContent==='Record a clip');
  return recorderTypes.length>0;
})()`)

	// 1. The served input accepts no container this browser records: the choice explains both sides and stays disabled.
	check(`(() => {captureOpen();return true;})()`)
	settle(`!!clipButton()`)
	check(`(() => {const button=clipButton();const accepted=overgo.capabilities().media.accept.filter(type=>type.startsWith('video/'));const intersects=accepted.some(type=>recorderTypes.includes(type));return button.disabled===!intersects && (intersects || (button.title.includes(recorderTypes.join(', ')) && button.title.includes(accepted.length?accepted.join(', '):'no video')));})()`)
	check(`(() => {const files=[...captureDialog().querySelectorAll('button')].find(button=>button.textContent==='Choose files');const photo=[...captureDialog().querySelectorAll('button')].find(button=>button.textContent==='Take a photo');return !files.disabled && photo.disabled===!overgo.capabilities().media.accept.includes('image/png');})()`)
	activate("Close")

	// 2. With a recordable container declared, a bounded clip records, previews, retakes and attaches in that container.
	check(`(() => {
  const caps=structuredClone(overgo.capabilities());caps.media.accept=[...new Set([...caps.media.accept,recorderTypes[0]])];caps.media.max_media_bytes=Math.max(caps.media.max_media_bytes,1<<20);
  const get=overgo.api.get;overgo.api.get=async function(path,options){const result=await get.call(this,path,options);if(path==='/workspace/manifest')result.model=structuredClone(caps);return result;};
  window.captureOld=document.querySelector('.composer');overgo.openConversation(null);return true;
})()`)
	settle(`!!document.querySelector('.composer .attach-button') && document.querySelector('.composer')!==captureOld`)
	check(`(() => {captureOpen();return true;})()`)
	settle(`!!clipButton() && !clipButton().disabled`)
	activate("Record a clip")
	settle(`captureDialog().dataset.state==='preview' && !!captureDialog().querySelector('video')`)
	check(`captureRequests.at(-1).video.facingMode.ideal==='user'`)
	for _, choice := range []string{"environment", "user", "device:fixture-camera"} {
		check(`(() => {window.priorCameraRequests=captureRequests.length;window.priorCameraTracks=captureTracks.filter(track=>track.readyState==='live');const device=captureDialog().querySelector('select');device.value=` + strconv.Quote(choice) + `;device.dispatchEvent(new Event('change'));return priorCameraTracks.length>0 && priorCameraTracks.every(track=>track.readyState==='ended');})()`)
		settle(`captureRequests.length===priorCameraRequests+1 && captureDialog().dataset.state==='preview'`)
		if choice == "device:fixture-camera" {
			check(`captureRequests.at(-1).video.deviceId.exact==='fixture-camera' && !captureRequests.at(-1).video.facingMode`)
		} else {
			check(`captureRequests.at(-1).video.facingMode.ideal===` + strconv.Quote(choice) + ` && !captureRequests.at(-1).video.deviceId`)
		}
		check(`captureDialog().querySelector('video').srcObject.getTracks().every(track=>track.readyState==='live')`)
	}
	capture("preview")
	activate("Record clip")
	check(`window.captureCadence === true && window.captureAudio`)
	settle(`captureDialog().dataset.state==='recording' && captureDialog().querySelector('p').textContent.includes(' · ')`)
	capture("recording")
	activate("Stop recording")
	settle(`captureDialog().dataset.state==='ready' && !!captureDialog().querySelector('video[controls]')`)
	check(`captureTracks.every(track=>track.readyState==='ended')`)
	settle(`captureDialog().querySelector('video').readyState>=HTMLMediaElement.HAVE_CURRENT_DATA`)
	testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{"expression": `(async()=>{const video=captureDialog().querySelector('video');video.muted=true;await video.play();return true;})()`, "userGesture": true, "awaitPromise": true}, nil))
	settle(`captureDialog().querySelector('video').currentTime>0 && (!captureDialog().querySelector('video').paused || captureDialog().querySelector('video').ended)`)
	check(`(() => {const video=captureDialog().querySelector('video');video.pause();return video.videoWidth>0 && video.videoHeight>0;})()`)
	capture("ready")
	activate("Retake")
	settle(`captureDialog().dataset.state==='preview'`)
	activate("Record clip")
	check(`window.captureAudio`)
	settle(`captureDialog().dataset.state==='recording' && captureDialog().querySelector('p').textContent.includes(' · ')`)
	activate("Stop recording")
	settle(`captureDialog().dataset.state==='ready'`)
	activate("Attach clip")
	settle(`document.querySelector('.attachment-row')?.dataset.state==='ready'`)
	check(`(() => {const row=document.querySelector('.attachment-row');const type=recorderTypes[0];return row.textContent.includes('clip.'+(type==='video/mp4'?'mp4':'webm')) && Number(row.dataset.size)<=overgo.capabilities().media.max_media_bytes && !!row.querySelector('video') && captureTracks.every(track=>track.readyState==='ended');})()`)

	// 3. The byte bound stops a clip that exceeds it, with a retake on offer.
	check(`(() => {overgo.capabilities().media.max_media_bytes=2048;captureOpen();return true;})()`)
	activate("Record a clip")
	settle(`captureDialog().dataset.state==='preview'`)
	activate("Record clip")
	check(`window.captureAudio`)
	settle(`captureDialog().dataset.state==='error' && captureDialog().textContent.includes('exceeded the recording limit')`)
	check(`captureTracks.every(track=>track.readyState==='ended')`)
	activate("Close")

	// 4. The intake decides the format the way the server decodes it: the recorded container is refused by name unless the server decodes it; a GIF is taken.
	check(`(async () => {
  const stored=overgo.capabilities().media.intake_accept||[];const type=recorderTypes[0];
  const clip=new File([new Uint8Array(64)],'clip.'+(type==='video/mp4'?'mp4':'webm'),{type});
  let outcome='';
  try{await overgo.api.upload('/artifacts/intake',clip);outcome='stored';}catch(err){outcome=String(err.message);}
  window.intakeOutcome=outcome;window.intakeDecodes=stored.includes(type);
  const gif=new File([Uint8Array.from(atob('R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7'),c=>c.charCodeAt(0))],'frame.gif',{type:'image/gif'});
  const taken=await overgo.api.upload('/artifacts/intake',gif);window.intakeGIF=!!(taken&&taken.id);
  return true;
})()`)
	check(`intakeGIF && (intakeDecodes ? intakeOutcome==='stored' : intakeOutcome.includes('does not decode '+recorderTypes[0]))`)
	check(`(() => {window.captureReleaseAll();return true;})()`)
}
