package main

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestRunRequestSkipsPromptEnhancementInSamples verifies SQA-572: cmd/validate's
// sample exporter uses runrecord.ResolveRunRequest so a run whose sources hold a
// JSON prompt-enhancement record returns the actual request (both when named
// explicitly on Run.Request and on legacy runs) rather than the enhancement.
func TestRunRequestSkipsPromptEnhancementInSamples(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "sample-request-recipe")
	outputContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.test-out.v1"}, map[string]string{"ok": "1"}))(t)
	enhancementContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: runrecord.PromptEnhancementSchema}, map[string]string{"enhanced_only": "ignore me"}))(t)
	requestContent := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.test-req.v1"}, map[string]string{"prompt": "draw a lantern"}))(t)
	batch := testcheck.Must(artifact.NewDocumentBatch("sample-request-seed", []artifact.Content{outputContent, enhancementContent, requestContent}, nil, nil))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, batch))(t)

	explicit := testcheck.Must(runrecord.NewRunWithRequest(
		recipeID, runrecord.OutcomeSucceeded,
		[]artifact.ID{enhancementContent.Descriptor.ID, requestContent.Descriptor.ID},
		requestContent.Descriptor.ID,
		[]artifact.ID{outputContent.Descriptor.ID}, "",
	))(t)
	if got := testcheck.Must(runRequest(ctx, store, explicit))(t); !strings.Contains(got, "draw a lantern") || strings.Contains(got, "ignore me") {
		t.Fatalf("runRequest(explicit) = %q; want actual request, not prompt enhancement", got)
	}

	legacy := testcheck.Must(runrecord.NewRun(
		recipeID, runrecord.OutcomeSucceeded,
		[]artifact.ID{enhancementContent.Descriptor.ID, requestContent.Descriptor.ID},
		[]artifact.ID{outputContent.Descriptor.ID}, "",
	))(t)
	if got := testcheck.Must(runRequest(ctx, store, legacy))(t); !strings.Contains(got, "draw a lantern") || strings.Contains(got, "ignore me") {
		t.Fatalf("runRequest(legacy) = %q; want actual request, not prompt enhancement", got)
	}
}
