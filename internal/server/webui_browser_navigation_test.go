package server

import (
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserConversationNavigation(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "conversation navigation runs through cmd/webui-lane")
	h, _, _ := conversationHistoryFixture(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, _, _ := openBrowserLeg(t, server.URL)
	defer browser.Close()
	check := func(expression string) { t.Helper(); assertBrowserPredicate(t, ctx, browser, expression) }
	settle := browserSettle(t, ctx, browser)
	testcheck.NoError(t, browser.SetViewport(ctx, 390, 844))
	settle(`!!document.querySelector('.composer textarea') && document.querySelectorAll('#history-rows .conversation').length===2`)
	check(`(() => {
  window.historyButton=text=>[...document.querySelectorAll('#conversation-list button')].find(node=>node.textContent===text);
  window.historySearch=text=>{const field=document.querySelector('.history-search input');field.value=text;field.form.requestSubmit();};
  window.historyRows=()=>[...document.querySelectorAll('#history-rows .conversation')];
  window.historyGet=overgo.api.get;window.historyPost=overgo.api.post;
  document.querySelector('#navigation-toggle').click();historyButton('Load older conversations').click();return true;
})()`)
	settle(`historyRows().length===4 && !historyButton('Load older conversations').disabled`)
	check(`(() => {historyButton('Load older conversations').click();return true;})()`)
	settle(`historyRows().length===5 && historyButton('Load older conversations').hidden`)
	check(`new Set(historyRows().map(row=>row.dataset.latest)).size===5 && historyRows().filter(row=>row.querySelector('.conversation-title').textContent==='Duplicate').length===2`)
	check(`(() => {historySearch('duplicate');return true;})()`)
	settle(`historyRows().length===2 && historyRows().every(row=>row.textContent.includes('Duplicate'))`)
	check(`(() => {historySearch('absent');return true;})()`)
	settle(`historyRows().length===0 && document.querySelector('#conversation-list').textContent.includes('No matching titles')`)
	check(`(() => {historySearch('Older title');return true;})()`)
	settle(`historyRows().length===1`)
	check(`(() => {historyRows()[0].querySelector('.conversation-open').focus();return true;})()`)
	pressKey(t, ctx, browser, "Enter", 13)
	settle(`document.querySelectorAll('.chat-log .msg').length===10 && !document.querySelector('.send-button').disabled && document.querySelector('#navigation-toggle').getAttribute('aria-expanded')==='false'`)
	check(`(() => {
  const input=document.querySelector('.composer textarea');input.value='Keep this unsent draft';input.dispatchEvent(new Event('input',{bubbles:true}));
  window.historySelected=overgo.conversation();window.historyTranscript=document.querySelector('.chat-log');
  document.querySelector('#navigation-toggle').click();historyRows()[0].querySelector('.history-options').click();historyRows()[0].querySelector('[aria-label="rename conversation"]').click();
  let fail=true;overgo.api.post=async function(path,body,options){if(path==='/interactions/label'&&fail){fail=false;throw new Error('Rename temporarily unavailable');}return historyPost.call(this,path,body,options);};
  document.querySelector('.history-editor input').value='Renamed history';return true;
})()`)
	pressKey(t, ctx, browser, "Enter", 13)
	settle(`!!document.querySelector('.history-editor input:not(:disabled)') && historyRows()[0].textContent.includes('Rename temporarily unavailable')`)
	check(`document.querySelector('.history-editor input').value==='Renamed history' && document.activeElement===document.querySelector('.history-editor input')`)
	// The current search no longer matches after rename; the selected transcript survives.
	pressKey(t, ctx, browser, "Enter", 13)
	settle(`historyRows().length===0 && overgo.conversation().title==='Renamed history'`)
	check(`document.querySelector('.chat-log')===historyTranscript && document.querySelector('.composer textarea').value==='Keep this unsent draft' && document.activeElement===historyButton('Archived')`)
	check(`(() => {overgo.api.post=historyPost;historySearch('Renamed history');return true;})()`)
	settle(`historyRows().length===1`)
	check(`(() => {historyRows()[0].querySelector('.history-options').click();historyRows()[0].querySelector('[aria-label="archive conversation"]').click();return true;})()`)
	settle(`historyRows().length===0 && overgo.conversation().archived`)
	check(`(() => {historyButton('Archived').click();return true;})()`)
	settle(`historyRows().length===1`)
	check(`(() => {historyRows()[0].querySelector('.history-options').click();historyRows()[0].querySelector('[aria-label="restore conversation"]').click();return true;})()`)
	settle(`historyRows().length===0 && !overgo.conversation().archived`)
	check(`document.querySelector('.chat-log')===historyTranscript && document.querySelector('.composer textarea').value==='Keep this unsent draft'`)
	check(`(() => {document.querySelector('.history-search input').value='';historyButton('Archived').click();return true;})()`)
	settle(`historyRows().length===2 && !historyButton('Load older conversations').hidden`)
	// A real store commit between pages changes nothing the list reads: the next page continues at the first page's head.
	check(`(async () => {await historyPost.call(overgo.api,'/interactions/label',{root:historySelected.root,title:'Renamed again',archived:false});historyButton('Load older conversations').click();return true;})()`)
	settle(`historyRows().length===4 && !historyButton('Load older conversations').disabled`)
	check(`document.querySelector('#conversation-list [role=alert]').hidden && historyButton('Reload history').hidden && new Set(historyRows().map(row=>row.dataset.latest)).size===4 && document.querySelector('.composer textarea').value==='Keep this unsent draft'`)
	// A continuation whose head the store no longer serves (here a cursor minted before cursors named their head's
	// sequence) is 410 view_expired, and the list restarts from the newest conversations by itself.
	check(`(() => {
  window.historyAnswers=[];
  overgo.api.get=async function(path,options){
    const url=new URL(path,location.origin),cursor=url.searchParams.get('cursor');
    if(url.pathname==='/interactions'&&cursor){
      const decode=(text)=>JSON.parse(atob(text.replaceAll('-','+').replaceAll('_','/'))),encode=(value)=>btoa(JSON.stringify(value)).replaceAll('+','-').replaceAll('/','_').replaceAll('=','');
      const old=decode(cursor),page=decode(old.page);delete page.sequence;old.page=encode(page);
      url.searchParams.set('cursor',encode(old));path=url.pathname+url.search;
    }
    try{const listing=await historyGet.call(this,path,options);historyAnswers.push(200);return listing;}catch(err){historyAnswers.push(err.status);throw err;}
  };
  historyButton('Load older conversations').click();return true;
})()`)
	settle(`historyAnswers.join()==='410,200' && historyRows().length===2 && !historyButton('Load older conversations').disabled`)
	check(`document.querySelector('#conversation-list [role=alert]').hidden && historyButton('Reload history').hidden && document.querySelector('.composer textarea').value==='Keep this unsent draft'`)
	// An automatic refresh of a paged list with a title being edited is postponed behind Reload history; the reload
	// restarts the list and keeps the edit, its focus and the composer's draft.
	check(`(() => {overgo.api.get=historyGet;historyButton('Load older conversations').click();return true;})()`)
	settle(`historyRows().length===4 && !historyButton('Load older conversations').disabled`)
	check(`(() => {
  historyRows()[0].querySelector('.history-options').click();historyRows()[0].querySelector('[aria-label="rename conversation"]').click();
  document.querySelector('.history-editor input').value='Half-typed title';overgo.refreshConversations();return true;
})()`)
	settle(`document.querySelector('#conversation-list [role=status]').textContent==='History may have changed.' && !historyButton('Reload history').hidden && historyRows().length===4`)
	check(`(() => {historyButton('Reload history').click();return true;})()`)
	settle(`historyButton('Reload history').hidden && historyRows().length===2`)
	check(`document.querySelector('.history-editor input').value==='Half-typed title' && document.activeElement===document.querySelector('.history-editor input') && document.querySelector('.composer textarea').value==='Keep this unsent draft'`)
	check(`(() => {[...document.querySelectorAll('.history-editor button')].find(node=>node.textContent==='Cancel').click();return !document.querySelector('.history-editor');})()`)
	// A failed read keeps the rows it has and offers Reload history.
	check(`(() => {
  overgo.api.get=async function(path,options){if(path.startsWith('/interactions?'))throw new Error('History temporarily unavailable');return historyGet.call(this,path,options);};
  historySearch('Duplicate');return true;
})()`)
	settle(`document.querySelector('#conversation-list [role=alert]').textContent.includes('History temporarily unavailable')`)
	check(`historyRows().length===2 && !historyButton('Reload history').hidden`)
	check(`(() => {overgo.api.get=historyGet;historyButton('Reload history').click();return true;})()`)
	settle(`historyButton('Reload history').hidden && historyRows().every(row=>row.querySelector('.conversation-title').textContent==='Duplicate')`)
	// An obsolete request can finish even if a transport ignores abort; latest search wins.
	check(`(() => {
  overgo.api.get=async function(path,options){if(path.startsWith('/interactions?')&&new URL(path,location.origin).searchParams.get('q')==='older')return new Promise(resolve=>window.releaseHistory=resolve);return historyGet.call(this,path,options);};
  historySearch('older');return true;
})()`)
	settle(`typeof releaseHistory==='function'`)
	check(`(() => {historySearch('Other model');return true;})()`)
	settle(`historyRows().length===1 && historyRows()[0].dataset.latest==='resp_other'`)
	check(`(async () => {releaseHistory({conversations:[]});await Promise.resolve();await Promise.resolve();overgo.api.get=historyGet;return historyRows().length===1;})()`)
	check(`(() => {historyRows()[0].querySelector('.conversation-open').click();return true;})()`)
	settle(`document.querySelector('.chat-log').textContent.includes('An answer from another model') && document.querySelector('.send-button').disabled && document.querySelector('#panel-chat').textContent.includes('Choose model')`)
	// Failed reads remain read-only, retain the draft and offer a real remount retry.
	check(`(() => {
  let fail=true;overgo.api.get=async function(path,options){if(path.startsWith('/interactions/messages')&&fail){fail=false;throw new Error('Transcript temporarily unavailable');}return historyGet.call(this,path,options);};
  overgo.openConversation(historySelected);return true;
})()`)
	settle(`document.querySelector('.chat-log').textContent.includes('Transcript temporarily unavailable') && !![...document.querySelectorAll('#panel-chat button')].find(node=>node.textContent==='Retry loading')`)
	check(`document.querySelector('.send-button').disabled && document.querySelector('.composer textarea').readOnly && document.querySelector('.composer textarea').value==='Keep this unsent draft'`)
	check(`(() => {[...document.querySelectorAll('#panel-chat button')].find(node=>node.textContent==='Retry loading').click();return true;})()`)
	settle(`document.querySelectorAll('.chat-log .msg').length===10 && !document.querySelector('.send-button').disabled`)
	check(`document.querySelector('.composer textarea').value==='Keep this unsent draft' && !document.querySelector('.composer textarea').readOnly && overgo.errors.length===0`)
	check(`(() => {overgo.api.get=historyGet;historySearch('');return true;})()`)
	settle(`historyRows().length===2`)
	for _, viewport := range []webuilane.Viewport{{Name: "phone", Width: 390, Height: 844}, {Name: "desktop", Width: 1280, Height: 800}} {
		testcheck.NoError(t, browser.SetViewport(ctx, viewport.Width, viewport.Height))
		if viewport.Name == "phone" {
			check(`(() => {document.querySelector('#navigation-toggle').click();return true;})()`)
		}
		for _, scheme := range webuilane.ColourSchemes {
			testcheck.NoError(t, browser.SetColorScheme(ctx, scheme))
			check(`(async () => {await new Promise(resolve=>requestAnimationFrame(resolve));await Promise.allSettled(document.getAnimations().map(animation=>animation.finished));return true;})()`)
			if findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "conversation-history-"+scheme); err != nil || len(findings) != 0 {
				t.Fatalf("history %s %s layout: %v, %v", viewport.Name, scheme, findings, err)
			}
		}
	}
}
