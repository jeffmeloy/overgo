// Package runrecord_test verifies run records through the helpers that open stores (overgodbtest), which an internal
// test would turn into an import cycle.
package runrecord_test

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestRunRequestExplicitAndLegacyFallback verifies SQA-572: runs carrying an
// explicit Request reference resolve directly to that artifact even when a JSON
// prompt-enhancement record sorts before it, legacy runs without Run.Request
// fall back to the first non-prompt-enhancement JSON input, and a Run.Request
// absent from Inputs is rejected.
func TestRunRequestExplicitAndLegacyFallback(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "explicit-request-recipe")
	outputContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.test-out.v1"}, map[string]string{"ok": "1"}))(t)
	enhancementContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: runrecord.PromptEnhancementSchema}, map[string]string{"prompt": "enhanced"}))(t)
	requestContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.test-req.v1"}, map[string]string{"prompt": "actual request"}))(t)
	otherJSON := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.test-source.v1"}, map[string]string{"note": "extra source"}))(t)

	batch, err := artifact.NewDocumentBatch("run-request-fixtures", []artifact.Content{outputContent, enhancementContent, requestContent, otherJSON}, nil, nil)
	testcheck.NoError(t, err)
	testcheck.Must(artifact.CommitBatch(ctx, store, batch))(t)

	// 1. Explicit Request overrides input ordering and extra JSON sources.
	inputs := []artifact.ID{enhancementContent.Descriptor.ID, otherJSON.Descriptor.ID, requestContent.Descriptor.ID}
	explicitRun := testcheck.Must(runrecord.NewRunWithRequest(recipeID, runrecord.OutcomeSucceeded, inputs, requestContent.Descriptor.ID, []artifact.ID{outputContent.Descriptor.ID}, ""))(t)
	parsed := testcheck.Must(runrecord.ParseRun(testcheck.Must(explicitRun.Content())(t).Data))(t)
	if parsed.Request != requestContent.Descriptor.ID {
		t.Fatalf("parsed.Request = %s; want %s", parsed.Request, requestContent.Descriptor.ID)
	}
	got, found, err := runrecord.ResolveRunRequest(ctx, store, parsed)
	testcheck.NoError(t, err)
	if !found || got.Descriptor.ID != requestContent.Descriptor.ID {
		t.Fatalf("ResolveRunRequest(explicit) = (%s, %t); want %s", got.Descriptor.ID, found, requestContent.Descriptor.ID)
	}

	// 2. Legacy run (no Request field) skips PromptEnhancementSchema and picks the request.
	legacyRun := testcheck.Must(runrecord.NewRun(recipeID, runrecord.OutcomeSucceeded, []artifact.ID{enhancementContent.Descriptor.ID, requestContent.Descriptor.ID}, []artifact.ID{outputContent.Descriptor.ID}, ""))(t)
	gotLegacy, foundLegacy, err := runrecord.ResolveRunRequest(ctx, store, legacyRun)
	testcheck.NoError(t, err)
	if !foundLegacy || gotLegacy.Descriptor.ID != requestContent.Descriptor.ID {
		t.Fatalf("ResolveRunRequest(legacy) = (%s, %t); want %s", gotLegacy.Descriptor.ID, foundLegacy, requestContent.Descriptor.ID)
	}

	// 3. Request not in Inputs is rejected.
	if _, err := runrecord.NewRunWithRequest(recipeID, runrecord.OutcomeSucceeded, []artifact.ID{enhancementContent.Descriptor.ID}, requestContent.Descriptor.ID, []artifact.ID{outputContent.Descriptor.ID}, ""); err == nil {
		t.Fatal("NewRunWithRequest accepted Request absent from Inputs; want error")
	}
}
