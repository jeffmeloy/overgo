package finding

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestDispositionSupersedesAnOpenFinding(t *testing.T) {
	store := overgodbtest.Open(t, t.TempDir())
	ctx := t.Context()
	original, batch, err := NewTextBatch("routing sizes are manifest sizes", SeverityHigh,
		[]string{"internal/evaluation"}, []string{"cheapest chose the 12B"}, "price by component bytes", "grep size")
	testcheck.NoError(t, err)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}
	if _, disposed, err := Disposition(ctx, store, original.ID); err != nil || disposed {
		t.Fatalf("fresh finding disposed = %v, %v", disposed, err)
	}
	closed, closeBatch, err := NewDispositionBatch(ctx, store, original, StatusClosed, "fixed in dc8a485c")
	testcheck.NoError(t, err)
	if _, err := store.Commit(ctx, closeBatch); err != nil {
		t.Fatal(err)
	}
	if closed.Status != StatusClosed || closed.Title != original.Title || closed.Severity != original.Severity ||
		len(closed.Evidence) != 2 || !slices.Contains(closed.Evidence, original.ID) {
		t.Fatalf("disposition = %+v", closed)
	}
	if disposition, disposed, err := Disposition(ctx, store, original.ID); err != nil || !disposed || disposition.ID != closed.ID {
		t.Fatalf("disposed finding reads live: %v, %v", disposed, err)
	}
	target, found, err := artifact.ResolveAlias(ctx, store, DispositionAliasPrefix+original.ID.String())
	if err != nil || !found || target != closed.ID {
		t.Fatalf("disposition alias = %s, %v, %v", target, found, err)
	}
	if _, _, err := NewDispositionBatch(ctx, store, closed, StatusClosed, "again"); err == nil ||
		!strings.Contains(err.Error(), "only an open finding") {
		t.Fatalf("closed finding took a disposition: %v", err)
	}
	if _, _, err := NewDispositionBatch(ctx, store, original, StatusOpen, "reopen"); err == nil {
		t.Fatal("open is not a disposition")
	}
	if _, _, err := NewDispositionBatch(ctx, store, original, StatusRefuted, "  "); err == nil {
		t.Fatal("blank resolution accepted")
	}
}

func TestDeferredDispositionIsAcknowledgedDebt(t *testing.T) {
	store := overgodbtest.Open(t, t.TempDir())
	ctx := t.Context()
	original, batch, err := NewTextBatch("vision tower absent", SeverityMedium,
		[]string{"internal/modelrecipe"}, []string{"no mmproj bytes"}, "owner downloads the projector", "recipe status vqa")
	testcheck.NoError(t, err)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}
	deferred, deferBatch, err := NewDispositionBatch(ctx, store, original, StatusDeferred, "owner decision: projector download is out of the validation freeze")
	testcheck.NoError(t, err)
	if _, err := store.Commit(ctx, deferBatch); err != nil {
		t.Fatal(err)
	}
	disposition, found, err := Disposition(ctx, store, original.ID)
	if err != nil || !found || disposition.ID != deferred.ID || disposition.Status != StatusDeferred {
		t.Fatalf("disposition = %+v, %v, %v", disposition, found, err)
	}
	if _, found, err := Disposition(ctx, store, deferred.ID); err != nil || found {
		t.Fatalf("the disposition itself has a disposition: %v, %v", found, err)
	}
}

// TestNewLeftOutBatchDeduplicatesAndRefilesAfterClose verifies SQA-533:
// left-out findings use a cross-OS cmd/finding -clean check (no shell pipe or
// grep), deduplicate per path while open via the active alias, and re-file
// cleanly once the earlier finding is disposed.
func TestNewLeftOutBatchDeduplicatesAndRefilesAfterClose(t *testing.T) {
	store := overgodbtest.Open(t, t.TempDir())
	ctx := t.Context()

	first, batch, alreadyOpen, err := NewLeftOutBatch(ctx, store, "step-a/do", `internal\q\q.go`, "1111111111111111")
	testcheck.NoError(t, err)
	if alreadyOpen {
		t.Fatal("first filing reported alreadyOpen=true")
	}
	if first.FailableCheck != "go run ./cmd/finding -clean internal/q/q.go" || strings.Contains(first.FailableCheck, "|") || strings.Contains(first.FailableCheck, "grep") {
		t.Fatalf("failable check = %q; want cross-OS cmd/finding -clean check without pipes or grep", first.FailableCheck)
	}
	testcheck.Must(store.Commit(ctx, batch))(t)

	dup, _, alreadyOpen, err := NewLeftOutBatch(ctx, store, "step-b/do", "internal/q/q.go", "2222222222222222")
	testcheck.NoError(t, err)
	if !alreadyOpen || dup.ID != first.ID {
		t.Fatalf("second filing while open = (id=%s, alreadyOpen=%v); want (%s, true)", dup.ID, alreadyOpen, first.ID)
	}

	_, closeBatch, err := NewDispositionBatch(ctx, store, first, StatusClosed, "landed in step-c")
	testcheck.NoError(t, err)
	testcheck.Must(store.Commit(ctx, closeBatch))(t)

	reopened, reopenBatch, alreadyOpen, err := NewLeftOutBatch(ctx, store, "step-d/do", "internal/q/q.go", "3333333333333333")
	testcheck.NoError(t, err)
	if alreadyOpen || reopened.ID == first.ID {
		t.Fatalf("re-filing after close = (id=%s, alreadyOpen=%v); want new open finding", reopened.ID, alreadyOpen)
	}
	testcheck.Must(store.Commit(ctx, reopenBatch))(t)
}
