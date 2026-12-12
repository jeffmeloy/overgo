package server

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestShapeRunProjectsRecord(t *testing.T) {
	t.Parallel()
	run := runrecord.Run{
		Outcome:    runrecord.OutcomeSucceeded,
		Failure:    "",
		CodeCommit: "abc123",
		MeasuredNS: 2_500_000_000, // 2500 ms
		Inputs:     make([]artifact.ID, 0),
		Outputs:    make([]artifact.ID, 2),
		Phases: []runrecord.PhaseMetric{
			{Phase: runrecord.PhaseDecode, DurationNS: 1_000_000}, // 1 ms
		},
	}
	entry := shapeRun(run)
	if entry.Outcome != "succeeded" || entry.CodeCommit != "abc123" {
		t.Fatalf("entry = %+v", entry)
	}
	if entry.MeasuredMS != 2500 {
		t.Fatalf("measured_ms = %v, want 2500", entry.MeasuredMS)
	}
	if entry.Outputs != 2 || entry.Inputs != 0 {
		t.Fatalf("inputs/outputs = %d/%d", entry.Inputs, entry.Outputs)
	}
	if len(entry.Phases) != 1 || entry.Phases[0].Phase != "decode" || entry.Phases[0].MS != 1 {
		t.Fatalf("phases = %+v", entry.Phases)
	}
}

func TestBrowseRunsUnconfigured(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, &fakeGenerator{}) // no OvergoDBPath
	response := serveTestRequest(handler, http.MethodGet, "/runs", "")
	if response.Code != http.StatusNotImplemented {
		t.Fatalf("status=%d, want 501", response.Code)
	}
}

func TestBrowseRunsReadsOvergoDBRecords(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	store := testcheck.Must(overgodb.Open(root))(t)
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "browse-recipe")
	inputID := testutil.ArtifactID(t, artifact.KindDataset, "browse-input")
	outputID := testutil.ArtifactID(t, artifact.KindOutput, "browse-output")
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "fixture/facts", Artifacts: []artifact.Descriptor{
		{ID: recipeID}, {ID: inputID}, {ID: outputID},
	}}); err != nil {
		t.Fatal(err)
	}
	run := testcheck.Must(runrecord.NewRun(recipeID, runrecord.OutcomeSucceeded, []artifact.ID{inputID}, []artifact.ID{outputID}, ""))(t)
	batch := testcheck.Must(run.Batch("fixture/run"))(t)
	if _, err := store.Commit(t.Context(), batch); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, store.Close())
	handler := testcheck.Must(New(Config{ModelID: testModelID, MaxTokens: testMaxTokens, OvergoDBPath: root}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = handler.Close() })
	response := serveTestRequest(handler, http.MethodGet, "/runs?limit=1", "")
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	var result browseRunsResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	if result.Count != 1 || len(result.Runs) != 1 || result.Runs[0].ID != run.ID.String() {
		t.Fatalf("runs=%+v", result)
	}
	response = serveTestRequest(handler, http.MethodGet, "/runs?id="+run.ID.String(), "")
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	var detail browseRunDetail
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &detail))
	if detail.ID != run.ID || detail.Recipe != recipeID || len(detail.Inputs) != 1 || len(detail.Outputs) != 1 ||
		len(detail.Parents) != 2 || len(detail.Children) != 1 {
		t.Fatalf("detail = %+v", detail)
	}
}

// browsePage is one page of /runs or /artifacts as the Runs and Artifacts
// tabs read it: the identities it lists, the total it reports and the
// cursor of the page after it.
type browsePage struct {
	Count     int               `json:"count"`
	Truncated bool              `json:"truncated"`
	Next      string            `json:"next"`
	Runs      []browseRunEntry  `json:"runs"`
	Artifacts []artifactSummary `json:"artifacts"`
}

func (p browsePage) ids() []string {
	ids := []string{}
	for _, run := range p.Runs {
		ids = append(ids, run.ID)
	}
	for _, item := range p.Artifacts {
		ids = append(ids, item.Descriptor.ID.String())
	}
	return ids
}

// TestBrowsePagesSurviveUnrelatedCommits walks /runs and /artifacts at
// limit one, page by page as their tabs do, and commits beside the walk: an
// unrelated model and a new run with its output between page one and page
// two, and the same after a page takes its view and before it selects.
// Every page answers 200 and the walk lists exactly what its first page's
// view held, each once, in its order, with that view's total; asking for a
// page again answers it again; a walk begun after the commits lists them. A
// malformed cursor and a cursor of the other query are refused (400); a
// cursor whose view the store no longer serves is 410 view_expired.
func TestBrowsePagesSurviveUnrelatedCommits(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Create(t, t.TempDir())
	h := newTestHandlerForRepository(t, store, &fakeGenerator{})
	recipe := testutil.ArtifactID(t, artifact.KindRecipe, "browse-recipe")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "fixture/browse/recipe", Artifacts: []artifact.Descriptor{{ID: recipe}}}))(t)
	// commit records a run and the output it produced, beside an unrelated
	// model.
	commit := func(name string) {
		t.Helper()
		data := []byte("browse output " + name)
		output := artifact.Content{Descriptor: artifact.Descriptor{ID: testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, data))(t), Size: uint64(len(data))}, Data: data}
		model := testutil.ArtifactID(t, artifact.KindModel, "unrelated model "+name)
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "fixture/browse/output/" + name, Artifacts: []artifact.Descriptor{{ID: model}}, Contents: []artifact.Content{output}}))(t)
		run := testcheck.Must(runrecord.NewRun(recipe, runrecord.OutcomeSucceeded, nil, []artifact.ID{output.Descriptor.ID}, ""))(t)
		testcheck.Must(store.Commit(t.Context(), testcheck.Must(run.Batch("fixture/browse/run/"+name))(t)))(t)
	}
	for _, name := range []string{"first", "second", "third"} {
		commit(name)
	}
	served := func(request *http.Request) (int, string, browsePage) {
		t.Helper()
		response := httptest.NewRecorder()
		h.ServeHTTP(response, request)
		var page browsePage
		if response.Code == http.StatusOK {
			testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &page))
		}
		return response.Code, response.Body.String(), page
	}
	queries := []string{"/runs?limit=1", "/artifacts?kind=output&limit=1"}
	for index, query := range queries {
		page := func(cursor string) browsePage {
			t.Helper()
			code, body, page := served(httptest.NewRequest(http.MethodGet, query+"&cursor="+url.QueryEscape(cursor), nil))
			if code != http.StatusOK {
				t.Fatalf("%s page = %d %s", query, code, body)
			}
			return page
		}
		// walk lists every page, running between after the first, and
		// returns the pages and the cursors that asked for them.
		walk := func(between func()) ([]browsePage, []string) {
			t.Helper()
			pages, cursors := []browsePage{page("")}, []string{""}
			between()
			for pages[len(pages)-1].Next != "" {
				cursors = append(cursors, pages[len(pages)-1].Next)
				pages = append(pages, page(cursors[len(cursors)-1]))
			}
			return pages, cursors
		}
		listed := func(pages []browsePage) []string {
			var ids []string
			for _, page := range pages {
				ids = append(ids, page.ids()...)
			}
			return ids
		}
		before, _ := walk(func() {})
		if len(before) < 3 || len(listed(before)) != len(before) || before[0].Count != len(before) {
			t.Fatalf("%s lists %d pages %+v, want the fixture one per page", query, len(before), before)
		}
		during, cursors := walk(func() { commit(query) })
		for at, page := range during {
			if page.Count != before[0].Count || page.Truncated != (at < len(during)-1) {
				t.Fatalf("%s page %d with a commit between pages = %+v, want the total %d of its first view", query, at, page, before[0].Count)
			}
		}
		if !slices.Equal(listed(during), listed(before)) {
			t.Fatalf("%s with a commit between its pages lists %v, want the view of its first page %v", query, listed(during), listed(before))
		}
		// Back and forward again: each continuation answers its page again,
		// while a first page is read fresh.
		for at, cursor := range slices.Backward(cursors) {
			if at == 0 {
				continue
			}
			if again := page(cursor); !slices.Equal(again.ids(), during[at].ids()) || again.Next != during[at].Next || again.Count != during[at].Count {
				t.Fatalf("%s page %d asked again = %+v, want %+v", query, at, again, during[at])
			}
		}
		// A commit after the page takes its view and before it selects
		// changes nothing the page lists or counts.
		head := page("")
		committed := false
		ctx := &commitBeforeTheWalk{Context: t.Context(), commit: func() { commit(query + " within"); committed = true }}
		code, body, within := served(httptest.NewRequestWithContext(ctx, http.MethodGet, query, nil))
		if code != http.StatusOK || !committed || !slices.Equal(within.ids(), head.ids()) || within.Count != head.Count || within.Next == "" {
			t.Fatalf("%s with a commit within it = %d %s (committed %v), want the page at its view %+v", query, code, body, committed, head)
		}
		fresh, _ := walk(func() {})
		if len(listed(fresh)) != len(before)+2 || fresh[0].Count != len(before)+2 {
			t.Fatalf("%s begun after the commits lists %v, want both commits' records beside %v", query, listed(fresh), listed(before))
		}
		// A cursor the store no longer serves at its sequence is 410; one of
		// the other query or no cursor at all is refused.
		var stale map[string]any
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(base64.RawURLEncoding.DecodeString(head.Next))(t), &stale))
		delete(stale, "sequence")
		expired := query + "&cursor=" + base64.RawURLEncoding.EncodeToString(testcheck.Must(json.Marshal(stale))(t))
		if code, body, _ := served(httptest.NewRequest(http.MethodGet, expired, nil)); code != http.StatusGone || !strings.Contains(body, `"type":"view_expired"`) {
			t.Fatalf("%s with an expired cursor = %d %s, want 410 view_expired", query, code, body)
		}
		refusals := []string{
			queries[1-index] + "&cursor=" + url.QueryEscape(head.Next),
			query + "&cursor=bad",
			query + "&cursor=" + base64.RawURLEncoding.EncodeToString([]byte(`{"head":"bad"}`)),
		}
		if other := strings.Replace(query, "kind=output", "kind=run", 1); other != query {
			refusals = append(refusals, other+"&cursor="+url.QueryEscape(head.Next))
		}
		for _, refused := range refusals {
			if code, body, _ := served(httptest.NewRequest(http.MethodGet, refused, nil)); code != http.StatusBadRequest {
				t.Fatalf("%s = %d %s, want 400", refused, code, body)
			}
		}
	}
}
