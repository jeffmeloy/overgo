package server

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioCastLibrary(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "reuse a saved presenter between two projects in Chromium")
	h, _ := studioFixture(t)
	for _, body := range []string{
		`{"title":"First","production":{"mode":"avatar-script","reading":"Welcome.","presenter":"Mara","presenters":[{"id":"Mara","description":"Blue glasses","preset":"warm","framing":"bust","layout":"pip"}]}}`,
		`{"title":"Second","production":{"mode":"avatar-script","reading":"Goodbye."}}`,
	} {
		requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", body), http.StatusOK)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=first")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="New pack ID"]')`)
	check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.library = inputOf(panel,'New pack ID').closest('details');
  library.open = true;
  window.control = label => inputOf(library,label);
  window.packs = () => control('Library pack');
  const name = control('New pack ID'), save = [...library.querySelectorAll('button')].find(b => b.textContent === 'Save pack');
  name.value = 'host';
  name.dispatchEvent(new Event('input'));
  if (!save.disabled || control('Consent scope').value !== 'project' || !control('Project cast').textContent.includes('Mara')) return false;
  choose(control('Consent scope'),'local');
  library.querySelector('[type=checkbox]').click();
  if (save.disabled) return false;
  save.click();
  return true;
})()`)
	settle(`packs().textContent.includes('host · v1 · Local projects only')`)
	check(`(choose(project(),'second'),true)`)
	settle(`project().value==='second' && !control('Project cast')`)
	check(`(choose(packs(),'host'),pressStudio(library,'Copy into project'),true)`)
	settle(`control('Project cast')?.textContent.includes('Mara') && inputOf(panel,'Presenter ID')?.value==='Mara'`)
	check(`inputOf(panel,'Portrait description').value==='Blue glasses' && inputOf(panel,'Voice preset').value==='warm' && inputOf(panel,'Layout').value==='pip'`)
	check(`inputOf(panel,'Output duration').textContent.includes('no permission for transfer') && !panel.querySelector('a[download][href*="/bookstudio/file"]')`)
	f := testcheck.Must(h.studio.Film(ctx, "second"))(t)
	if f.Revision != 2 || f.Production.Presenter != "Mara" || f.Production.Reading != "Goodbye." {
		t.Fatalf("unexpected project copy: %+v", f.Production)
	}
}
