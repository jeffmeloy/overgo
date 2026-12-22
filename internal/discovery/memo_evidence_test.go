package discovery

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestIdentityMemoPersistence pins the persisted digest memo: identities
// hashed once publish to the store, a fresh memo loaded from the store
// answers from stat checks without re-hashing, a changed file misses so
// the claim stays exact, and an unchanged memo does not republish.
func TestIdentityMemoPersistence(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())

	path := filepath.Join(t.TempDir(), "model.bin")
	payload := []byte("model bytes that would normally cost a full hash pass")
	testcheck.NoError(t, os.WriteFile(path, payload, 0o644))
	file := testcheck.Must(os.Open(path))(t)
	digest, size, err := artifact.Identify(artifact.KindModel, file)
	file.Close()
	testcheck.NoError(t, err)
	info := testcheck.Must(os.Stat(path))(t)

	hashed := NewMemo()
	key := path + "\x00" + artifact.KindModel.String()
	hashed.record(key, info, fileIdentity{id: digest, size: size, present: true})
	testcheck.NoError(t, PublishMemo(ctx, store, hashed))

	// A fresh memo loaded from the store serves the identity from the
	// stat match alone -- the re-hash never happens.
	loaded := LoadMemo(ctx, store)
	identity, hit := loaded.lookup(key, info)
	if !hit || identity.id != digest || identity.size != size || !identity.present {
		t.Fatalf("loaded lookup = (%+v, %t), want the persisted identity", identity, hit)
	}

	// Loading alone leaves nothing to publish; the alias must not move.
	before, bound, err := artifact.ResolveAlias(ctx, store, IdentityEvidenceAlias)
	if err != nil || !bound {
		t.Fatalf("alias after publish = (%v, %t, %v)", before, bound, err)
	}
	testcheck.NoError(t, PublishMemo(ctx, store, loaded))
	after, _, err := artifact.ResolveAlias(ctx, store, IdentityEvidenceAlias)
	if err != nil || after != before {
		t.Fatalf("clean memo republished: %v -> %v (%v)", before, after, err)
	}

	// A file whose bytes changed misses: the persisted claim is bound to
	// the stat under which it was hashed.
	payload[0] ^= 1
	testcheck.NoError(t, os.WriteFile(path, payload, 0o644))
	testcheck.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
	loaded = LoadMemo(ctx, store)
	changed := testcheck.Must(os.Stat(path))(t)
	if _, hit := loaded.lookup(key, changed); hit {
		t.Fatal("changed file served a stale identity")
	}

	// New identities recorded on a loaded memo publish under a moved alias.
	testcheck.NoError(t, os.Chtimes(path, time.Now(), time.Now()))
	file = testcheck.Must(os.Open(path))(t)
	regrown, regrownSize, err := artifact.Identify(artifact.KindModel, file)
	file.Close()
	testcheck.NoError(t, err)
	refreshed := testcheck.Must(os.Stat(path))(t)
	loaded.record(key, refreshed, fileIdentity{id: regrown, size: regrownSize, present: true})
	testcheck.NoError(t, PublishMemo(ctx, store, loaded))
	final, _, err := artifact.ResolveAlias(ctx, store, IdentityEvidenceAlias)
	if err != nil || final == before {
		t.Fatalf("dirty memo did not republish: %v (%v)", final, err)
	}
	reloaded := LoadMemo(ctx, store)
	if identity, hit := reloaded.lookup(key, refreshed); !hit || identity.id != regrown {
		t.Fatalf("reloaded lookup = (%+v, %t), want the refreshed identity", identity, hit)
	}
}
