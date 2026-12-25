package main

import (
	"os"
	"testing"

	"overgo/internal/discovery"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestACompositeIsPublishedUnderTheModelIdentityItsBytesHold holds a composite to its text model's bytes (SQA-331),
// and the store's memo with it: an inventory read before the file changed, published after, as an open racing a write
// publishes it, does not name the changed file.
func TestACompositeIsPublishedUnderTheModelIdentityItsBytesHold(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	text := testutil.HermeticLlamaGGUF(t, 64)
	before, _, _, err := textModel(ctx, store, text)
	testcheck.NoError(t, err)
	old := testcheck.Must(modelartifact.FromGGUFPath(t.Context(), text, nil))(t)

	info := testcheck.Must(os.Stat(text))(t)
	data := testcheck.Must(os.ReadFile(text))(t)
	data[len(data)-1] ^= 0xff
	testcheck.NoError(t, os.WriteFile(text, data, info.Mode()))
	testcheck.NoError(t, os.Chtimes(text, info.ModTime(), info.ModTime()))
	testcheck.NoError(t, discovery.RememberInventory(ctx, store, old))
	if id, _, remembered := discovery.LoadMemo(ctx, store).Claim(text); remembered {
		t.Fatalf("the changed file is remembered as the %s it held", id)
	}
	after, _, _, err := textModel(ctx, store, text)
	testcheck.NoError(t, err)
	if after.Model == before.Model {
		t.Fatalf("a model whose payload changed, size and time kept, is published under its old identity %s", before.Model)
	}
}
