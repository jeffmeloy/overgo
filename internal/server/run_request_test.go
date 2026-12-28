package server

import (
	"encoding/json"
	"net/http"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestRunRequestExplicitOnGenerationAndBrowse verifies SQA-572: /runs?id=...
// returns the explicit Request artifact resolved through the shared
// runrecord.ResolveRunRequest reader for both explicit runs and legacy runs
// carrying a JSON prompt-enhancement source.
func TestRunRequestExplicitOnGenerationAndBrowse(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	recipeContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindRecipe, MediaType: artifact.JSONMediaType, Schema: "overgo.test-recipe.v1"}, map[string]string{"name": "browse-req"}))(t)
	outputContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.test-out.v1"}, map[string]string{"ok": "1"}))(t)
	enhancementContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: runrecord.PromptEnhancementSchema}, map[string]string{"prompt": "enhanced"}))(t)
	requestContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.test-req.v1"}, map[string]string{"prompt": "real"}))(t)
	seed := testcheck.Must(artifact.NewDocumentBatch("browse-request-seed", []artifact.Content{recipeContent, outputContent, enhancementContent, requestContent}, nil, nil))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, seed))(t)

	explicitRun := testcheck.Must(runrecord.NewRunWithRequest(
		recipeContent.Descriptor.ID, runrecord.OutcomeSucceeded,
		[]artifact.ID{enhancementContent.Descriptor.ID, requestContent.Descriptor.ID},
		requestContent.Descriptor.ID,
		[]artifact.ID{outputContent.Descriptor.ID}, "",
	))(t)
	explicitBatch := testcheck.Must(explicitRun.Batch("browse-explicit-run"))(t)
	testcheck.Must(artifact.Publish(ctx, store, explicitBatch))(t)

	legacyRun := testcheck.Must(runrecord.NewRun(
		recipeContent.Descriptor.ID, runrecord.OutcomeSucceeded,
		[]artifact.ID{enhancementContent.Descriptor.ID, requestContent.Descriptor.ID},
		[]artifact.ID{outputContent.Descriptor.ID}, "",
	))(t)
	legacyBatch := testcheck.Must(legacyRun.Batch("browse-legacy-run"))(t)
	testcheck.Must(artifact.Publish(ctx, store, legacyBatch))(t)

	handler := testcheck.Must(New(Config{Repository: store}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = handler.Close() })

	for _, tc := range []struct {
		name string
		run  artifact.ID
	}{
		{name: "explicit", run: explicitRun.ID},
		{name: "legacy", run: legacyRun.ID},
	} {
		resp := serveTestRequest(handler, http.MethodGet, "/runs?id="+tc.run.String(), "")
		if resp.Code != http.StatusOK {
			t.Fatalf("%s /runs status = %d body = %s", tc.name, resp.Code, resp.Body.String())
		}
		var detail browseRunDetail
		testcheck.NoError(t, json.Unmarshal(resp.Body.Bytes(), &detail))
		if detail.Request == nil || *detail.Request != requestContent.Descriptor.ID {
			t.Fatalf("%s detail.Request = %v; want %s", tc.name, detail.Request, requestContent.Descriptor.ID)
		}
	}
}
