package discovery

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestAPassGivenNoMemoKeepsTheStores holds a catalog or servable listing given no memo to the store's own, kept
// (SQA-722): its identities are published, so the memo a later pass loads answers the weights from their stat. A nil
// memo had hashed every file fresh and kept nothing, validate's smoke cells and query among its callers.
func TestAPassGivenNoMemoKeepsTheStores(t *testing.T) {
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	_, _, location := activatedForecaster(t, store)
	_, _, err := CapabilityCatalog(ctx, store, 100, nil)
	testcheck.NoError(t, err)
	info := testcheck.Must(os.Stat(location))(t)
	if _, hit := LoadMemo(ctx, store).lookup(location+"\x00"+artifact.KindTensorSet.String(), info); !hit {
		t.Fatal("a listing given no memo kept nothing: the next listing reads the weights again")
	}
}

// TestAKeptMemoTakesWhatAnotherPassPublished holds keeping a memo to what both passes hashed where another pass
// published since it was loaded: the alias's compare-and-set refuses the stale publication, and the newer evidence is
// loaded again with this pass's identities taken into it, neither pass's identities lost and no error said.
func TestAKeptMemoTakesWhatAnotherPassPublished(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	first, second := LoadMemo(ctx, store), LoadMemo(ctx, store)
	remember := func(memo *Memo, name, content string) string {
		t.Helper()
		path := filepath.Join(roots.Models, name)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
		testcheck.NoError(t, os.WriteFile(path, []byte(content), 0o600))
		info := testcheck.Must(os.Stat(path))(t)
		id := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte(content)))(t)
		memo.record(path+"\x00"+artifact.KindTensorSet.String(), info, fileIdentity{id: id, size: uint64(len(content)), present: true})
		return path
	}
	one, two := remember(first, "one.bin", "one"), remember(second, "two.bin", "two")
	testcheck.NoError(t, keepMemo(ctx, store, first))
	testcheck.NoError(t, keepMemo(ctx, store, second))
	kept := LoadMemo(ctx, store)
	for _, path := range []string{one, two} {
		info := testcheck.Must(os.Stat(path))(t)
		if _, hit := kept.lookup(path+"\x00"+artifact.KindTensorSet.String(), info); !hit {
			t.Errorf("the kept memo lost %s, which one of two passes published", filepath.Base(path))
		}
	}
}
