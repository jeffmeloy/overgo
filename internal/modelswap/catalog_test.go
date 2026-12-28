package modelswap

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestCatalogRefreshPreservesMemo(t *testing.T) {
	root := t.TempDir()
	writer := overgodbtest.Create(t, root)
	reader := overgodbtest.Create(t, root)
	resolver := CatalogResolver{Store: reader, Limit: 100}
	if _, _, err := resolver.Catalog(t.Context()); err != nil {
		t.Fatal(err)
	}
	memo := resolver.memo
	path := filepath.Join(t.TempDir(), "weights.bin")
	testcheck.NoError(t, os.WriteFile(path, []byte("initial weights"), 0600))
	before, err := discovery.WeightsIdentity(path, memo)
	testcheck.NoError(t, err)
	content := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/catalog-refresh-test/v1"}, struct{ Value string }{"new declaration"}))(t)
	if _, err := writer.Commit(t.Context(), artifact.Batch{Key: "catalog/refresh", Contents: []artifact.Content{content}}); err != nil {
		t.Fatal(err)
	}
	_, _, err = resolver.Catalog(t.Context())
	if err != nil || resolver.Store != reader || resolver.memo != memo {
		t.Fatalf("refresh replaced resident state: reader=%t memo=%t error=%v", resolver.Store == reader, resolver.memo == memo, err)
	}
	if _, found, err := reader.Artifact(t.Context(), content.Descriptor.ID); err != nil || !found {
		t.Fatalf("new committed declaration missing: found=%t error=%v", found, err)
	}
	if same, err := discovery.WeightsIdentity(path, resolver.memo); err != nil || same != before {
		t.Fatalf("unchanged identity=%s want=%s error=%v", same, before, err)
	}
	testcheck.NoError(t, os.WriteFile(path, []byte("changed and longer weights"), 0600))
	if after, err := discovery.WeightsIdentity(path, resolver.memo); err != nil || after == before {
		t.Fatalf("changed bytes reused stale identity: %s error=%v", after, err)
	}
	ctx, cancel := context.WithCancelCause(t.Context())
	cancel(nil)
	if _, _, err := resolver.Catalog(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled refresh: %v", err)
	}
	var unbound CatalogResolver
	if err := unbound.refresh(t.Context()); err == nil {
		t.Fatal("missing borrowed store accepted")
	}
}

// TestMatchServableRoutesRemoteLocations: proxy remote route. Remote entry
// matches by the location's last segment (case-insensitive) or the model
// id; served reference = the remote location (server resolves via relay).
func TestMatchServableRoutesRemoteLocations(t *testing.T) {
	modelID := testutil.ArtifactID(t, artifact.KindModel, "remote-swap")
	entries := []discovery.CatalogEntry{
		{Model: modelID, Location: "remote://fake/vendor/relay-model", Present: true},
		{Model: testutil.ArtifactID(t, artifact.KindModel, "absent"), Location: "remote://fake/vendor/absent", Present: false},
	}
	for _, name := range []string{"relay-model", "RELAY-MODEL", modelID.String()} {
		servable, found, err := matchServable(entries, false, name)
		if err != nil || !found || servable.Location != "remote://fake/vendor/relay-model" || servable.Name != "relay-model" || servable.Model != modelID.String() {
			t.Fatalf("match %q = %+v found=%v", name, servable, found)
		}
	}
	if _, found, err := matchServable(entries, false, "absent"); err != nil || found {
		t.Fatal("an absent remote entry matched")
	}
}
