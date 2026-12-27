package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserSpeculativeDecoding drives speculative decoding from
// Settings: a served model declaring a draft head offers the toggle with its
// draft span, a turn with it on asks the server to speculate at temperature
// 0, and the turn's inspector shows the drafts accepted; a model without a
// draft head offers no toggle.
func TestWebUIBrowserSpeculativeDecoding(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the speculative decoding leg uses Chromium through cmd/webui-lane")
	drafting := httptest.NewServer(newTestHandlerWithRepository(t, &draftGenerator{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{})}))
	defer drafting.Close()
	plain := httptest.NewServer(newTestHandlerWithRepository(t, responseRecipeGenerator(t, &fakeGenerator{})))
	defer plain.Close()
	ctx, browser, check, settle := openBrowserLeg(t, drafting.URL)
	defer browser.Close()
	const toggle = `document.querySelector('#conversation-settings input[aria-label="speculative decoding"]')`
	settle(`!!document.querySelector('.composer textarea') && !!document.querySelector('#conversation-settings input[aria-label="temperature"]')`)

	// The toggle names the declared draft span; on, a turn speculates at temperature 0.
	check(`!!` + toggle + ` && ` + toggle + `.parentElement.textContent.includes('draft 3 tokens a step')`)
	check(`(() => {
  const box = ` + toggle + `; box.checked = true; box.dispatchEvent(new Event('change', { bubbles: true }));
  window.speculativeStream = overgo.api.stream; window.speculativeRequests = [];
  overgo.api.stream = async function (path, body, options) { if (path === '/v1/responses') speculativeRequests.push(body); return speculativeStream.call(this, path, body, options); };
  const input = document.querySelector('.composer textarea');
  input.value = 'draft a reply'; input.dispatchEvent(new Event('input', { bubbles: true }));
  document.querySelector('.send-button').click();
  return true;
})()`)
	settle(`[...document.querySelectorAll('.chat-log .msg.assistant')].some(message => message.textContent.includes('drafted reply') && [...message.querySelectorAll('button')].some(button => button.textContent === 'inspect'))`)
	check(`speculativeRequests.length === 1 && speculativeRequests[0].speculative === true && speculativeRequests[0].temperature === 0`)

	// The turn's inspector shows the drafts accepted.
	check(`(() => { [...document.querySelectorAll('.chat-log .msg.assistant button')].find(button => button.textContent === 'inspect').click(); return true; })()`)
	settle(`[...document.querySelectorAll('#inspector .stat')].some(card => card.textContent.includes('Drafts accepted') && card.textContent.includes('5 / 6') && card.textContent.includes('83% speculative'))`)

	// A model without a draft head offers no toggle.
	testcheck.NoError(t, browser.Evaluate(ctx, `location.href = `+"`"+plain.URL+"`", nil))
	settle(`location.origin === ` + "`" + plain.URL + "`" + ` && !!document.querySelector('#conversation-settings input[aria-label="temperature"]')`)
	check(`!` + toggle)
}

// The same stored map is available in both places. Enabling it belongs to one editor.
func TestWebUIBrowserStudioControlVector(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "opt in to a stored control vector in Chat and Media Studio")
	h, _ := controlServer(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(webuilane.TabBuilt("chat"))
	check(`(() => {
  window.panel = document.getElementById("conversation-settings");
` + projectControls + `
  window.get = name => inputOf(panel,name);
  window.hit = name => pressStudio(panel,name);
  window.openControls = () => {
    const control=get("Enable control vector");
    if (!control || control.checked) return false;
    control.closest("details").open=true;
    return true;
  };
  document.getElementById("settings-toggle").click();
  return openControls();
})()`)
	settle(`get("Vector status").textContent.includes("No saved")`)
	check(`(() => {
  get("Vector name").closest("details").open=true;
  get("Vector name").value="Harbour";
  get("Positive example").value="wide";
  get("Negative example").value="a";
  hit("Create vector");
  return true;
})()`)
	settle(`get("Control map").selectedOptions[0]?.text.includes("Harbour")`)
	check(`(() => {
  if (get("Enable control vector").checked) return false;
  choose(get("Vector mode"),"project-pos");
  choose(get("Vector strength"),"0.25");
  get("Enable control vector").click();
  window.mapID=get("Control map").value;
  document.getElementById("settings-dialog").close();
  const stream=overgo.api.stream;
  window.sent=[];
  overgo.api.stream=function(path,body,options) {
    if(path==="/v1/responses") sent.push(body);
    return stream.call(this,path,body,options);
  };
  window.send = () => {
    const input = document.querySelector(".composer textarea");
    input.value="Describe the harbour"; input.dispatchEvent(new Event("input", {bubbles:true}));
    document.querySelector(".send-button").click();
  };
  send();
  return true;
})()`)
	settle(`document.querySelector('.chat-log')?.textContent.includes('A quiet harbour.') && !document.querySelector('.send-button').disabled`)
	check(`sent.length===1 && sent[0].control_vector.id===mapID && sent[0].control_vector.mode==="project-pos" && sent[0].control_vector.strength===0.25`)
	check(`(hit("Reset vector"),send(),true)`)
	settle(`sent.length===2 && !document.querySelector('.send-button').disabled && document.querySelectorAll('.chat-log .msg.assistant').length===2`)
	check(`!("control_vector" in sent[1]) && (location.hash="bookstudio",true)`)
	settle(webuilane.TabBuilt("bookstudio"))
	check(`(panel=document.getElementById("panel-bookstudio"),openControls())`)
	settle(`get("Control map").value===mapID`)
	check(`(() => {
  const post=overgo.api.post;
  overgo.api.post=function(path,body,options) {
    if(path==="/v1/chat/completions") sent.push(body);
    return post.call(this,path,body,options);
  };
  choose(get("Start with"),"idea");
  get("Story idea").value="Original";
  get("Enable control vector").click();
  choose(get("Draft text"),"The ferry.");
  hit("Preview draft");
  return true;
})()`)
	settle(`get("Draft preview").textContent.includes("A quiet harbour.")`)
	check(`sent[2].control_vector.id===mapID && sent[2].control_vector.mode==="add" &&
    (hit("Use as story idea"),get("Story idea").value==="A quiet harbour." &&
    (hit("Undo draft"),get("Story idea").value==="Original") && (hit("Preview draft"),true))`)
	settle(`get("Draft preview").textContent.includes("A quiet harbour.")`)
	check(`get("Draft text").value==="The ferry." && (hit("Use draft"),get("Draft text").value==="A quiet harbour.") &&
    (hit("Undo draft"),get("Draft text").value==="The ferry.") && !get("Text of the book").value`)
	testcheck.NoError(t, browser.Reload(ctx))
	settle(webuilane.TabBuilt("bookstudio"))
	check(`!document.querySelector('#panel-bookstudio [aria-label="Enable control vector"]').checked`)
}
