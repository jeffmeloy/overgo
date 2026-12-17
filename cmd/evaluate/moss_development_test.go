package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMOSSDevelopmentRejectsUnboundInputsBeforeRendering checks that partial requests and stale questions never draw.
func TestMOSSDevelopmentRejectsUnboundInputsBeforeRendering(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	source := filepath.Join(roots.Datasets, "questions.json")
	output := filepath.Join(roots.Datasets, "suite.json")
	testcheck.WriteTextFile(t, roots.Datasets, "questions.json", "[]")
	for _, check := range []struct {
		extra []string
		want  string
	}{
		{nil, "TIFA content"},
		{[]string{"-cases", "1"}, "usage:"},
		{[]string{"-model-path", roots.Models}, "usage:"},
		{[]string{"-model-path", roots.Models, "-media-out", roots.Models, "-judge", "judge"}, "TIFA content"},
	} {
		err := runEvaluationCommand(append([]string{"-moss-development", source, "-suite-out", output}, check.extra...)...)
		if err == nil || !strings.Contains(err.Error(), check.want) {
			t.Fatalf("options %q: %v, want %q", check.extra, err, check.want)
		}
		if _, err := os.Stat(output); !os.IsNotExist(err) {
			t.Fatalf("unexpected output %v", err)
		}
	}
	var prompt renderPrompt
	testcheck.NoError(t, json.Unmarshal([]byte(`{"Prompt":"opposite","Seed":4294967295}`), &prompt))
	for i := range 2 {
		request, _, err := renderRequest(map[string]any{"seed": float64(1)}, nil, prompt, i)
		testcheck.NoError(t, err)
		var got struct{ Seed uint64 }
		testcheck.NoError(t, json.Unmarshal(request, &got))
		if got.Seed != 4294967295 {
			t.Fatalf("paired request %d changed seed: %s", i, request)
		}
	}
	directory := t.TempDir()
	manifest := renderManifest{Model: testutil.ArtifactID(t, artifact.KindModel, "native"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "verified"), CodeCommit: "original", Draws: map[string]renderedMedia{}}
	noPanel := manifest
	binding := testcheck.Must(json.Marshal(map[string]artifact.ID{"development": testutil.ArtifactID(t, artifact.KindProfile, "panel")}))(t)
	testcheck.NoError(t, json.Unmarshal(binding, &manifest))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, renderManifestFile), manifest, renderFileMode))
	if _, err := alreadyDrawn(directory, manifest); err != nil {
		t.Fatal(err)
	}
	otherBuild := manifest
	otherBuild.CodeCommit = "different"
	for _, changed := range []renderManifest{noPanel, otherBuild} {
		if _, err := alreadyDrawn(directory, changed); err == nil {
			t.Fatal("reused a draw with changed panel or build")
		}
	}
}
