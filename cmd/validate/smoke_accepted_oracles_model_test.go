//go:build modeltest

package main

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAcceptedSmokeOracles binds the committed smoke declarations, each to an entry of its own, and holds their
// denominator. Which identities a store activates is the smoke lane's to check and execute (store-pins/mixed): a
// test had bound them to the live store's catalog.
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
	if _, err := bindSmokeOracles(declarations, entries); err != nil {
		t.Fatal(err)
	}
	t.Log("12 inference activations: 10 exact-answer cases and 4 native scoring cases; other task/modality evidence remains in modality-verification rows")
}
