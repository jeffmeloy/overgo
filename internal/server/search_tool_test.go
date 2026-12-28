package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestSearchToolReturnsAuthorizedLocators(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root := t.TempDir()
	store := overgodbtest.Open(t, root)
	f := newAgentWorkspaceFixture(t, store)
	mcp := testcheck.Must(New(Config{Repository: store, APIKey: testAPIKey}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = mcp.Close() })
	if tools := listedMCPTools(t, mcp); len(tools) != 0 {
		t.Fatalf("ungranted tools: %v", tools)
	}
	// An operator changes the grant through another handle while both servers run.
	writer := overgodbtest.Open(t, root)
	index := func(text string) curation.SearchReport {
		return testcheck.Must(curation.SearchDocuments(ctx, writer, curation.SearchRequest{
			Documents: []dataset.SearchDocument{{Name: "minutes", Title: "Review", Passages: []dataset.Passage{
				{Label: "notes", Page: 1, Text: "Introduction"}, {Label: "notes", Page: 4, Text: text},
			}}}, Queries: []string{"revenue"},
		}))(t)
	}
	report := index("Revenue rose")
	private := index("Revenue confidential")
	p := agenttool.ResearchProtocol{Corpus: report.Corpus, Index: report.Index, Context: 2048, Prompt: 512, Answer: 512, Calls: 1}
	publish := func() artifact.ID {
		t.Helper()
		_, manuals, err := agenttool.NewResearchTools(ctx, writer, p, 0, nil)
		testcheck.NoError(t, err)
		testcheck.Must(agenttool.PublishManualCatalog(ctx, writer, manuals))(t)
		return testcheck.Must(agenttool.ResolveRegisteredManual(ctx, writer, "search"))(t).ID
	}
	f.manual = publish()
	list := func() string {
		t.Helper()
		tools := listedMCPTools(t, mcp)
		if len(tools) != 1 || !strings.HasPrefix(tools[0].Name, "search_") || tools[0].InputSchema.Properties["query"].Type != "string" || len(tools[0].InputSchema.Properties) != 1 {
			t.Fatalf("expected one query-only search: %+v", tools)
		}
		return tools[0].Name
	}
	name := list()
	const args = `{"query":"REVENUE"}`
	call := func(name, arguments string, allowed bool) string {
		t.Helper()
		body := fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":%q,"arguments":%s}}`, name, arguments)
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/mcp", strings.NewReader(body))
		req.Header.Set("Authorization", testBearerToken)
		rec := httptest.NewRecorder()
		mcp.ServeHTTP(rec, req)
		requireStatus(t, rec, http.StatusOK)
		var answer struct {
			Error  json.RawMessage
			Result struct {
				Content []struct{ Text string }
				IsError bool
			}
		}
		testcheck.NoError(t, json.Unmarshal(rec.Body.Bytes(), &answer))
		if (answer.Error == nil && !answer.Result.IsError) != allowed || strings.Contains(rec.Body.String(), "confidential") {
			t.Fatalf("search %s: %s", name, rec.Body)
		}
		if !allowed {
			return ""
		}
		if len(answer.Result.Content) != 1 {
			t.Fatal(rec.Body.String())
		}
		return answer.Result.Content[0].Text
	}
	call(name, fmt.Sprintf(`{"query":"revenue","corpus":%q,"index":%q}`, private.Corpus, private.Index), false)
	got := call(name, args, true)
	if again := call(name, args, true); again != got {
		t.Fatal("another MCP request lost its grant")
	}
	var hits []struct {
		Corpus  artifact.ID
		Source  dataset.PassageLocator
		Snippet string
	}
	testcheck.NoError(t, json.Unmarshal([]byte(got), &hits))
	if len(hits) != 1 || hits[0].Corpus != report.Corpus || hits[0].Source != report.Sources["minutes"][1] || hits[0].Snippet != "Revenue rose" {
		t.Fatalf("wrong passage: %s", got)
	}
	passage := testcheck.Must(dataset.ResolvePassage(ctx, store, hits[0].Corpus, hits[0].Source))(t)
	if passage.Text != hits[0].Snippet {
		t.Fatal(passage)
	}
	created := serveTestRequest(f.handler, http.MethodPost, "/agents/create",
		`{"name":"research-agent","instructions":"Look up the minutes","tools":["search"]}`)
	requireStatus(t, created, http.StatusOK)
	chat := func(status int) {
		t.Helper()
		steps := scriptAgentCall(t, f, modelapi.ChatToolCall{ID: "lookup", Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "search", Arguments: args}})
		response := serveTestRequest(f.handler, http.MethodPost, "/agents/chat", `{"agent":"research-agent","session":"read","messages":[{"role":"user","content":"Check revenue"}]}`)
		requireStatus(t, response, status)
		if status != http.StatusOK && steps() != 0 {
			t.Fatalf("offered a stale tool to Chat: %s", response.Body)
		}
	}
	chat(http.StatusOK)
	messages := f.generator.chatMessages
	if len(messages) != 4 || messages[3].Role != modelapi.ChatRoleTool || messages[3].Content != got {
		t.Fatalf("Chat did not receive MCP citations: %+v", messages)
	}

	activateAgentFromAPI(t, f.handler, publishAgentFromAPI(t, f, private.Corpus))
	chat(http.StatusUnprocessableEntity)
	activateAgentFromAPI(t, f.handler, publishAgentFromAPI(t, f, report.Corpus))
	pending := testcheck.Must(mcp.lookupCapabilityTool(ctx, name))(t)
	p.View = true
	f.manual = publish()
	chat(http.StatusUnprocessableEntity)
	if _, err := pending(json.RawMessage(args)); err == nil {
		t.Fatal("lookup granted access after the manual changed")
	}
	call(name, args, false)
	updated := list()
	if updated == name || call(updated, args, true) != got {
		t.Fatal("grant identity or citation changed incorrectly")
	}
	activateAgentFromAPI(t, f.handler, publishAgentFromAPI(t, f, report.Corpus))
	chat(http.StatusOK)
	testcheck.Must(artifact.CommitBatch(ctx, writer, artifact.Batch{Key: "remove-corpus", Releases: []artifact.ID{p.Corpus}}))(t)
	chat(http.StatusUnprocessableEntity)
	call(updated, args, false)
	if tools := listedMCPTools(t, mcp); len(tools) != 0 {
		t.Fatalf("removed corpus still offered: %v", tools)
	}

	// A catalog can drop search while its alias, corpus and index all
	// still exist. Neither the cached index nor a former listing admits it.
	replacement := index("Revenue fell")
	p.Corpus, p.Index = replacement.Corpus, replacement.Index
	f.manual = publish()
	relisted := list()
	if !strings.Contains(call(relisted, args, true), "Revenue fell") {
		t.Fatal("replacement reused the old index")
	}
	activateAgentFromAPI(t, f.handler, publishAgentFromAPI(t, f, p.Corpus))
	source := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "test/catalog/v1"}, "standard"))(t)
	standard := testcheck.Must(agenttool.StandardManuals())(t)
	staged := testcheck.Must(agenttool.StageManualCandidates(ctx, writer, source, standard))(t)
	verification, _, err := agenttool.PublishCandidateVerification(ctx, writer, staged.CandidateID, agenttool.NewExecutor())
	testcheck.NoError(t, err)
	testcheck.Must(agenttool.ActivateCandidateCatalog(ctx, writer, staged.CandidateID, verification.ID))(t)
	call(relisted, args, false)
	chat(http.StatusUnprocessableEntity)
	if tools := listedMCPTools(t, mcp); len(tools) != 0 {
		t.Fatalf("inactive catalog entry still offered: %v", tools)
	}
}
