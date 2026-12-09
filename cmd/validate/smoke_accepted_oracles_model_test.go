//go:build modeltest

package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Declarations and counterexamples need no device. The lane checks live catalog
// identity and executes every case before the plan can close.
func TestAcceptedSmokeOracles(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	var declarations []smokeOracle
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, smokeOraclePath), &declarations))
	entries := make([]discovery.Entry, len(declarations))
	text, dna, chat, referenceCases := 0, 0, 0, 0
	for i, d := range declarations {
		if _, err := artifact.JSONID(artifact.KindProfile, d); err != nil {
			t.Fatal(err)
		}
		entries[i] = discovery.Entry{Model: d.Model, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "smoke-"+d.Model.String()), Present: true}
		switch d.Domain {
		case "text":
			text++
		case "dna":
			dna++
		default:
			t.Fatal("undeclared domain")
		}
		if d.Chat {
			chat++
		}
		if d.ReferenceFile != "" {
			d.ReferenceFile = filepath.Join(root, d.ReferenceFile)
			cases := testcheck.Must(readSmokeReference(d))(t)
			referenceCases += len(cases)
		}
	}
	if text != 11 || dna != 1 || chat != 9 || referenceCases != 4 {
		t.Fatalf("denominator text=%d DNA=%d chat=%d native=%d", text, dna, chat, referenceCases)
	}
	referenceStore := os.Getenv("OVERGO_SMOKE_REFERENCE_STORE")
	selectedReference := referenceStore != ""
	if referenceStore != "" || os.Getenv(dataroot.Env) != "" {
		if referenceStore == "" {
			roots := testcheck.Must(dataroot.Resolve())(t)
			referenceStore = roots.Store
		}
		store := overgodbtest.OpenReadOnly(t, referenceStore)
		catalog, err := store.Query(t.Context(), overgodb.Query{Kind: artifact.KindModel, MaxResults: 10_000, Projection: overgodb.ProjectManifests})
		if err != nil || catalog.Truncated {
			t.Fatalf("live catalog: %v; truncated=%t", err, catalog.Truncated)
		}
		entries = nil
		extra := 0
		for _, manifest := range catalog.Manifests {
			active := testcheck.Must(modelrecipe.HasActiveRecipe(t.Context(), store, manifest.ID, recipe.TaskInference))(t)
			trained := testcheck.Must(modelrecipe.IsTrained(t.Context(), store, manifest.ID, recipe.TaskInference))(t)
			if !active || trained {
				continue
			}
			// An explicit external fixture store can acquire unrelated models
			// after this revision. Verify every declared identity without
			// claiming coverage of those additional activations. The normal
			// data-root path and production lane still require the full catalog.
			if selectedReference && !slices.ContainsFunc(declarations, func(d smokeOracle) bool { return d.Model == manifest.ID }) {
				extra++
				continue
			}
			record, found, err := modelrecipe.ActiveRecord(t.Context(), store, manifest.ID, recipe.TaskInference)
			if err != nil || !found {
				t.Fatalf("live activation %s: %v", manifest.ID, err)
			}
			entries = append(entries, discovery.Entry{Model: manifest.ID, Recipe: record.Definition.ID, Present: true})
		}
		t.Logf("%d declared model/recipe identities checked read-only; %d additional reference activations receive no evidence credit; lane verifies artifact bytes", len(entries), extra)
	}
	if _, err := bindSmokeOracles(declarations, entries); err != nil {
		t.Fatal(err)
	}
	t.Run("false_green", TestSmokeOracleRejectsFalseGreen)
	t.Run("denominator", TestSmokeDeclarationDenominator)
	t.Run("native", TestSmokeNativeReferenceRejectsWrongScoring)
	t.Log("12 inference activations: 10 exact-answer cases and 4 native scoring cases; other task/modality evidence remains in modality-verification rows")
}
