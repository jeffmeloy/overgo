package server

import (
	"fmt"
	"image/color"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioSongArrangement(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "arrange a supplied recording and direct its pictures in Chromium")
	h, _ := studioFixture(t)
	const rate = 16000
	mix := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(make([]float32, 180*rate), rate))(t))
	angle := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 64, 48, 180, 1))
	still := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 64, 48, color.RGBA{G: 120, A: 255}))
	create := fmt.Sprintf(`{"title":"Lanterns","production":{"mode":"avatar-audio","recording":%q,"footage":%q,"still":%q,
 "presenter":"Ember","presenters":[{"id":"Ember","framing":"bust","layout":"full"},{"id":"Slate","framing":"headshot","layout":"full"}]}}`, mix, angle, still)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	state := func() *bookstudio.State { return testcheck.Must(h.studio.State(ctx, "lanterns"))(t) }
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Source recording"]')`)
		check(`(() => {
 window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
 window.get = label => inputOf(panel,label);
 window.set = (label,value) => choose(get(label),value);
 window.btn = name => [...panel.querySelectorAll("button")].find(b => b.textContent === name && laneShown(b));
 window.press = name => {const b=btn(name); if (!b || b.disabled) throw Error(name); b.focus(); b.click()};
 window.section = (name,a,b,beats="") => {
   set("Recording section",""); set("Section name",name); set("Beat offsets",beats);
   for (const [label,value] of [["Start",a],["End",b]]) {
     const n=get(label+" sample"); n.value=value*16000; n.dispatchEvent(new Event("input"));
   }
   press("Save section");
 };
 return !!get("Recording section");
 })()`)
	}
	open()
	check(`(get("Recording section").closest("details").open=true,section("Solo",0,30),true)`)
	settle(`get("Recording section")?.options.length===2`)
	check(`(section("Chorus",30,60,"0, 10, 20"),true)`)
	settle(`get("Recording section")?.options.length===3`)
	check(`(set("Timed lyrics","0 | 30 | Ember signal\n30 | 60 | Shared beacon"),press("Add timed lines"),true)`)
	settle(`!!btn("Ember · 30.000 s – 60.000 s")`)
	check(`(press("Ember · 30.000 s – 60.000 s"),set("Overlap speaker","Slate"),press("Save range"),true)`)
	settle(`!!btn("Ember + Slate · 30.000 s – 60.000 s")`)
	check(`(set("Recording section","1"),get("Start sample").valueAsNumber===480000 &&
 (set("Repeat at","120"),press("Repeat section and lines"),true))`)
	settle(`!!btn("Ember + Slate · 120.000 s – 150.000 s")`)
	check(`(section("Instrumental",60,120),true)`)
	settle(`get("Recording section")?.options.length===5`)
	check(`(section("Exit",150,180),true)`)
	settle(`get("Recording section")?.options.length===6`)
	check(`(set("Recording section","4"),set("Section name","Outro"),press("Save section"),true)`)
	settle(`get("Recording section")?.textContent.includes("Outro")`)
	check(`(set("Recording section","4"),set("Range speaker","Slate"),set("Range transcript","Slate signoff"),press("Save range"),true)`)
	settle(`!!btn("Slate · 150.000 s – 180.000 s")`)
	check(`(press("Lock sound"),true)`)
	settle(`!!btn("Unlock sound") && btn("Add timed lines")?.disabled`)
	locked := state()
	check(`(set("Direct section","3"),press("Suggest shots"),get("Section shots").textContent.includes("130.000 s · Angle B") && btn("Save range").disabled)`)
	if len(state().Production.Cuts) != 0 {
		t.Fatal("suggestion changed a picture before it was applied")
	}
	check(`(set("Cutaway source","` + angle.String() + `"),press("Apply section shots"),true)`)
	settle(`get("Sequence tracks")?.textContent.includes("Insert")`)
	check(`(set("Direct section","2"),press("Suggest shots"),get("Section camera").value==="Cutaway" &&
 (set("Cutaway source","` + still.String() + `"),press("Apply section shots"),true))`)
	settle(`get("Sequence tracks")?.textContent.split("Insert").length===3`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(() => {
  const nav=get("Media Studio workspaces"), stage=get("Lip sync preview");
  const entries=[...document.querySelectorAll("#sections .tab")].map(t=>t.textContent.trim());
  if (entries.filter(label=>label==="Media Studio").length!==1 || entries.includes("BookStudio") ||
      document.getElementById("tab-title").textContent!=="Media Studio") return false;
  if (!nav || !stage || !laneShown(stage)) return false;
  const tabs=[...nav.querySelectorAll("button")];
  if (tabs.map(t=>t.textContent).join("/")!=="Image/Video/Music/Lip sync/BookStudio" ||
      tabs[3].getAttribute("aria-pressed")!=="true" || !stage.textContent.includes("Full mix · locked")) return false;
  window.tabs=tabs;
  tabs[0].click();
  return !laneShown(stage) && laneShown(get("Image variations"));
})()`)
	settle(`!!get("Image variations")?.querySelector(".workflow-columns")`)
	check(`(tabs[1].click(), !laneShown(get("Image variations")) && laneShown(get("Video generation")))`)
	settle(`!!get("Video generation")?.querySelector(".workflow-columns")`)
	check(`(() => {
  const stage=get("Lip sync preview"), audio=get("Source recording");
  tabs[4].click();
  if (laneShown(get("Video generation"))) return false;
  if (laneShown(stage)) return false;
  tabs[3].click();
  if (!laneShown(stage) || get("Source recording")!==audio) return false;
  window.cards=[...get("Recording sections").querySelectorAll("button")];
  if(cards.length!==5 || !cards[3].textContent.includes("02:00")) return false;
  cards[3].focus();
  return true;
})()`)
	pressKey(t, ctx, browser, "Enter", 13)
	settle(`get("Recording section").value==="3" && get("Start sample").valueAsNumber===120*16000 &&
  get("End sample").valueAsNumber===150*16000 && get("Direct section").value==="3" &&
  cards[3].getAttribute("aria-pressed")==="true" && get("Source recording").currentTime===120 &&
  get("Lip sync preview").textContent.includes("Ember + Slate")`)
	for _, viewport := range webuilane.ScreenViewports {
		testcheck.NoError(t, webuilane.SettleViewport(ctx, browser, viewport))
		check(`[get("Media Studio workspaces"),get("Lip sync preview")].every(n=>n.scrollWidth<=n.clientWidth) &&
  cards.every(b=>b.getBoundingClientRect().height>=44) && laneShown(get("Recording waveform"))`)
	}
	check(`(set("Recording section","3"),get("Beat offsets").value==="0, 10, 20" && !!btn("Unlock sound") &&
  [...get("Recording section").options].map(o => o.text.split(" · ")[0]).join("/") === "New section/Solo/Chorus/Instrumental/Chorus/Outro")`)
	settle(`get("Current transcript")?.textContent==="Shared beacon" && get("Source recording")?.duration===180`)
	// The main monitor follows the saved picture cuts without changing the mix.
	check(`(window.originalMix=get("Source recording"),cards[2].click(),true)`)
	settle(`get("Lip sync preview").querySelector('img[alt="Section picture"]')?.naturalWidth===64 &&
  originalMix.currentTime===60 && get("Lip sync preview").textContent.includes("Cutaway")`)
	check(`(originalMix.currentTime=131,true)`)
	settle(`laneShown(get("Section movie")) && get("Section movie").readyState>0 && get("Section movie").muted &&
  Math.abs(get("Section movie").currentTime-131)<.05`)
	check(`(originalMix.currentTime=140,true)`)
	settle(`get("Section movie").hidden && get("Section movie").paused && get("Source recording")===originalMix &&
  !originalMix.muted && get("Lip sync preview").textContent.includes("Guides needed")`)
	check(`(set("Timeline shot","recording/960000"),true)`)
	settle(`panel.querySelector('img[alt="Cutaway"]')?.naturalWidth===64`)
	check(`(set("Timeline shot","recording/1920000"),true)`)
	settle(`get("Timeline sound")?.readyState>0 && get("Timeline sound").currentTime===120`)
	check(`(get("Scrub timeline").value=176000,get("Scrub timeline").dispatchEvent(new Event("input")))`)
	settle(`get("Cutaway movie")?.readyState>0 && get("Cutaway movie").muted && Math.abs(get("Cutaway movie").currentTime-131)<.05 && !overgo.errors.length`)
	s := state()
	p := s.Production
	if !reflect.DeepEqual(p.Ranges, locked.Production.Ranges) || len(p.Ranges) != 4 || p.Ranges[2].Text != "Shared beacon" ||
		!reflect.DeepEqual(s.Soundtrack, locked.Soundtrack) || p.Recording != mix || len(s.Screens) != 5 || len(p.Cuts) != 2 ||
		len(h.config.Workflows.(*nativeMediaWorkspace).inputs) != 0 {
		t.Fatalf("changed mix or assignments: %+v, %+v", p, s.Screens)
	}
	bounds := []int{0, 30, 60, 120, 150, 180}
	for i, screen := range s.Screens {
		if screen.Sound != mix || screen.SoundOffset != screen.At || screen.At != bounds[i]*rate || screen.At+screen.Samples != bounds[i+1]*rate {
			t.Fatalf("wrong recording bounds: %+v", screen)
		}
	}
	gap, repeat := s.Screens[2], s.Screens[3]
	if gap.Speaker != "" || len(gap.Pictures) != 1 || gap.Pictures[0].Picture != still || gap.Pictures[0].To != 60*rate ||
		repeat.Speaker != "Ember + Slate" || len(repeat.Pictures) != 1 || repeat.Pictures[0].Picture != angle ||
		repeat.Pictures[0].Offset != 130*rate || repeat.Pictures[0].From != 10*rate || repeat.Pictures[0].To != 20*rate {
		t.Fatalf("lost break or repeated chorus: %+v, %+v", gap, repeat)
	}
}
