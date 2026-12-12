package overgodb

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestBackupPinsContentAcrossReleaseAndRepack holds a backup to the blobs its
// captured head requires while Release and a repack run between the capture
// and the copy. The fixture holds, among blobs above and below the pack limit,
// some packed before the capture and some loose: the interleave releases a
// loose large blob, a loose small one and a packed one, packs the retained
// small loose blob and replaces the pack without the released member. The
// backup pauses at its first blob copy by its own cancellation check, never by
// a timer. Resumed, it publishes exactly the captured head and every digest
// that head retained; cancelled instead, it publishes nothing, and a retry
// publishes the head it captures then with every digest that head retains.
func TestBackupPinsContentAcrossReleaseAndRepack(t *testing.T) {
	t.Parallel()
	for _, cancelCopy := range []bool{false, true} {
		name := "resume"
		if cancelCopy {
			name = "cancel-and-retry"
		}
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			root := filepath.Join(t.TempDir(), "store")
			store := testcheck.Must(Create(root))(t)
			defer store.Close()
			large := func(body string) artifact.Content {
				return retentionContent(t, artifact.KindEvidence, body+strings.Repeat("+", 2*inlineContentLimit))
			}
			limit := int64(2 * inlineContentLimit)
			keepPacked, dropPacked := retentionContent(t, artifact.KindEvidence, "keep packed"), retentionContent(t, artifact.KindEvidence, "drop packed")
			keepSmall, dropSmall := retentionContent(t, artifact.KindEvidence, "keep small"), retentionContent(t, artifact.KindEvidence, "drop small")
			keepLarge, dropLarge := large("keep large"), large("drop large")
			if _, err := store.Commit(t.Context(), artifact.Batch{Key: "pins/packed", Contents: []artifact.Content{keepPacked, dropPacked}}); err != nil {
				t.Fatal(err)
			}
			if report, err := packBlobsUnder(t.Context(), store, limit); err != nil || report.LooseRemoved != 2 {
				t.Fatalf("pack before the capture = %+v, %v", report, err)
			}
			if _, err := store.Commit(t.Context(), artifact.Batch{Key: "pins/loose", Contents: []artifact.Content{keepSmall, dropSmall, keepLarge, dropLarge}}); err != nil {
				t.Fatal(err)
			}
			captured := []artifact.Content{keepPacked, dropPacked, keepSmall, dropSmall, keepLarge, dropLarge}
			head, sequence := store.Head()
			writer := testcheck.Must(Create(root))(t)
			defer writer.Close()

			destination := filepath.Join(t.TempDir(), "backup")
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			boundary := &backupBlobBoundary{Context: ctx, directory: filepath.Join(destination+".partial", blobDirectory), sourceLock: writerLockPath(root), cancel: cancel, entered: make(chan struct{}), resume: make(chan struct{})}
			boundary.pause = sync.OnceFunc(func() {
				close(boundary.entered)
				<-boundary.resume
			})
			resume := sync.OnceFunc(func() { close(boundary.resume) })
			defer resume()
			type result struct {
				report *BackupReport
				err    error
			}
			done := make(chan result, 1)
			go func() {
				report, err := store.Backup(boundary, destination)
				done <- result{report, err}
			}()
			select {
			case <-boundary.entered:
			case result := <-done:
				t.Fatalf("backup ended before its first blob copy: %v; metadata protection: %v", result.err, boundary.metadataErr)
			}

			dropped := map[artifact.ID]bool{dropPacked.Descriptor.ID: true, dropSmall.Descriptor.ID: true, dropLarge.Descriptor.ID: true}
			released, err := Release(t.Context(), writer, func(string, artifact.ID) error { return nil }, RetentionPolicy{},
				func(descriptor artifact.Descriptor) bool { return dropped[descriptor.ID] })
			if err != nil || released.Released != len(dropped) || released.BlobsRemoved != 2 {
				t.Fatalf("release beside the backup = %+v, %v", released, err)
			}
			if repacked, err := packBlobsUnder(t.Context(), writer, limit); err != nil || repacked.Packed != 2 || repacked.LooseRemoved != 1 {
				t.Fatalf("repack beside the backup = %+v, %v", repacked, err)
			}
			if cancelCopy {
				cancel(nil)
			}
			resume()
			copied := <-done

			retained := captured
			if cancelCopy {
				if !errors.Is(copied.err, context.Canceled) {
					t.Fatalf("cancelled copy = %v", copied.err)
				}
				if _, err := os.Stat(destination); !os.IsNotExist(err) {
					t.Fatalf("a cancelled copy was published: %v", err)
				}
				testcheck.NoError(t, store.Refresh(t.Context()))
				head, sequence = store.Head()
				retained = []artifact.Content{keepPacked, keepSmall, keepLarge}
				copied.report, copied.err = store.Backup(t.Context(), destination)
			}
			if copied.err != nil || copied.report.Head != head || copied.report.Sequence != sequence {
				t.Fatalf("backup = %+v, %v; want head %s@%d", copied.report, copied.err, head, sequence)
			}
			replica := testcheck.Must(OpenReadOnly(destination))(t)
			defer replica.Close()
			if replicaHead, replicaSequence := replica.Head(); replicaHead != head || replicaSequence != sequence {
				t.Fatalf("restored head %s@%d, want %s@%d", replicaHead, replicaSequence, head, sequence)
			}
			if _, err := replica.VerifyBlobs(t.Context()); err != nil {
				t.Fatalf("restored blobs: %v", err)
			}
			for _, want := range retained {
				_, stream, found, err := replica.OpenContent(t.Context(), want.Descriptor.ID)
				if err != nil || !found {
					t.Fatalf("restored %s = %v, %v", want.Descriptor.ID, found, err)
				}
				if got, err := io.ReadAll(stream); err != nil || !bytes.Equal(got, want.Data) {
					t.Fatalf("restored %s differs: %v", want.Descriptor.ID, err)
				}
			}
		})
	}
}
