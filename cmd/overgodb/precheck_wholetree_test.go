//go:build wholetree

// The census-binding proof runs this checkout's own overgodb and validate commands with go run, which keys a test on the
// whole tree (processcontrol): built apart, it runs in the landing's invariants stage (SQA-721).

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

func TestRebuiltStoreRefusesMissingAcceptedCensus(t *testing.T) {
	ctx := t.Context()
	sourcePath := filepath.Join(t.TempDir(), "source")
	source := testcheck.Must(overgodb.Create(sourcePath))(t)
	if _, err := source.Commit(ctx, artifact.Batch{Key: "census/fixture", Contents: []artifact.Content{textContent(t, "retained content")}}); err != nil {
		t.Fatal(err)
	}
	head, sequence := source.Head()
	candidate := filepath.Join(t.TempDir(), "candidate")
	if _, err := overgodb.Rebuild(ctx, source, candidate, nil, runrecord.RetiredGateAliasesAtRest, false); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, source.Close())
	checkout := testcheck.RepoRoot(t)
	bindings := map[string][]byte{}
	for _, name := range []string{"accepted_census.json", "media_census.json"} {
		path := filepath.Join(checkout, "cmd", "validate", "testdata", name)
		data := testcheck.Must(os.ReadFile(path))(t)
		bindings[path] = data
	}
	result := receipt{OperationProof: overgodb.OperationProof{HeadBefore: head.String(), SequenceBefore: sequence}, Candidate: candidate}
	testcheck.NoError(t, proveRebuilt(ctx, &result, checkout))
	rejected := false
	for _, check := range result.Checks {
		if check.Name == "accepted-censuses" {
			rejected = !check.Passed && check.Detail != ""
		} else if !check.Passed {
			t.Fatalf("unrelated consumer failed: %+v", check)
		}
	}
	if !rejected {
		t.Fatalf("missing accepted census did not refuse proof: %+v", result.Checks)
	}
	if err := conclude(&result, true, func() (string, error) { t.Fatal("refused candidate reached swap"); return "", nil }); err == nil {
		t.Fatal("refused proof admitted swap")
	}
	source = overgodbtest.OpenReadOnly(t, sourcePath)
	if after, _ := source.Head(); after != head {
		t.Fatalf("source head moved: %s != %s", after, head)
	}
	for path, want := range bindings {
		got, err := os.ReadFile(path)
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("binding changed: %s: %v", path, err)
		}
	}
}
