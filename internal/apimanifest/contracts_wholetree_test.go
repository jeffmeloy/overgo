//go:build wholetree

// The authorities check discovers and selects the repository's own packages, so go test would key this package's suite
// on the whole tree: built apart, it runs in the landing's invariants stage (SQA-721).

package apimanifest

import (
	"path/filepath"
	"testing"

	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

func TestRepositoryDocumentDeclarationsResolveKnownAuthorities(t *testing.T) {
	root := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	snapshot := testcheck.Must(gosyntax.DiscoverGo(root, "internal", "cmd"))(t)
	selection := testcheck.Must(gosource.TargetBuildSelection(root, "", "", "./internal/...", "./cmd/..."))(t)
	declarations := testcheck.Must(DocumentDeclarations(snapshot, []gosource.BuildSelection{selection}))(t)
	want := map[string]bool{
		"overgo/api-manifest/v1": false,
	}
	seen := map[string]string{}
	for _, declaration := range declarations {
		key := declaration.Kind.String() + "\x00" + declaration.MediaType + "\x00" + declaration.Schema
		if owner := seen[key]; owner != "" {
			t.Errorf("document contract %q duplicated by %s and %s", declaration.Schema, owner, declaration.Owner)
		}
		seen[key] = declaration.Owner
		if _, known := want[declaration.Schema]; known {
			want[declaration.Schema] = true
		}
	}
	for schema, found := range want {
		if !found {
			t.Errorf("document contract %q absent", schema)
		}
	}
}
