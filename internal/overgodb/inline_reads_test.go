package overgodb

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// inlineReuse is a store whose first commit holds two inline documents and
// the commit that reuses their journal offsets after a seal: the same frame
// layout, other bytes. A handle that reads the first commit's locators after
// the seal finds the second commit's bytes there, or nothing.
type inlineReuse struct {
	root     string
	contract artifact.DocumentContract
	first    []artifact.Content
	second   []artifact.Content
}

func newInlineReuse(t *testing.T) inlineReuse {
	t.Helper()
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/json", Schema: "test/inline-read/v1"}
	documents := func(fill string, nonce int) []artifact.Content {
		var contents []artifact.Content
		for index := range 2 {
			data := fmt.Appendf(nil, `{"document":%d,"nonce":%d,"fill":%q}`, index, nonce, strings.Repeat(fill, 64))
			id := testcheck.Must(artifact.IdentifyBytes(contract.Kind, data))(t)
			contents = append(contents, artifact.Content{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: contract.MediaType, Schema: contract.Schema}, Data: data})
		}
		return contents
	}
	// layout is where a commit's inline bytes sit in its frame. The frame's
	// metadata prints the request digest, whose length varies with its value,
	// so the second commit is the first nonce whose layout matches.
	layout := func(key string, contents []artifact.Content) []contentLocator {
		normalized, request, err := encodeBatch(artifact.Batch{Key: key, Contents: contents})
		testcheck.NoError(t, err)
		_, locators, err := encodeTransaction(request, normalized)
		testcheck.NoError(t, err)
		placed := slices.Collect(maps.Values(locators))
		slices.SortFunc(placed, func(left, right contentLocator) int { return cmp.Compare(left.offset, right.offset) })
		return placed
	}
	first := documents("a", 0)
	want := layout("inline/0", first)
	nonce := 1
	for !slices.Equal(layout("inline/1", documents("b", nonce)), want) {
		nonce++
	}
	return inlineReuse{root: filepath.Join(t.TempDir(), "store"), contract: contract, first: first, second: documents("b", nonce)}
}

func (f inlineReuse) commit(t *testing.T, store *Store, key string, contents []artifact.Content) {
	t.Helper()
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: key, Contents: contents}); err != nil {
		t.Fatal(err)
	}
}

// sealAndReuse seals writer's journal and commits the second documents,
// which land on the first documents' offsets in the fresh active journal.
func (f inlineReuse) sealAndReuse(t *testing.T, writer *Store) {
	t.Helper()
	if _, err := writer.Snapshot(t.Context()); err != nil {
		t.Fatal(err)
	}
	f.commit(t, writer, "inline/1", f.second)
	writer.mu.RLock()
	defer writer.mu.RUnlock()
	reused := map[int64]contentLocator{}
	for _, content := range f.second {
		locator, _ := writer.state.contents.locator(content.Descriptor.ID)
		reused[locator.offset] = locator
	}
	for _, content := range f.first {
		moved, _ := writer.state.contents.locator(content.Descriptor.ID)
		over, found := reused[moved.offset]
		if !found || over.blob || over.segment != activeSegment || moved.segment == activeSegment || over.size != moved.size {
			t.Fatalf("fixture does not reuse %s's offset: first %+v, second %+v", content.Descriptor.ID, moved, over)
		}
	}
}

// readAll reads one content through OpenContent's own reader.
func readAll(t *testing.T, reader io.Reader) []byte {
	t.Helper()
	data, err := io.ReadAll(reader)
	if err != nil {
		t.Fatalf("read content: %v", err)
	}
	return data
}

// requireStale holds a read through a handle whose view a seal by another
// handle outran: an explicit error naming the stale view, never other bytes.
func requireStale(t *testing.T, reader *Store, want artifact.Content, when string) {
	t.Helper()
	_, stream, found, err := reader.OpenContent(t.Context(), want.Descriptor.ID)
	if err == nil {
		got := readAll(t, stream)
		t.Fatalf("%s: a stale handle returned %d bytes (equal=%v) without an error", when, len(got), bytes.Equal(got, want.Data))
	}
	if found || !strings.Contains(err.Error(), "refresh the handle") {
		t.Fatalf("%s: stale read = found %v, %v; want an explicit stale error", when, found, err)
	}
}

// TestInlineReadsSurviveSealRefreshAndClose holds every content read --
// OpenContent, VisitContents, VisitDocuments and Rebuild -- to the bytes its
// identity names while the journal seals under it. Each transition is placed
// exactly, by sequence or by a callback handshake, never by timing: a reader
// opened before a seal and an offset reuse, a second handle whose view the
// seal outran (cut short, then rewritten at the same offset and size), a
// reader that outlives Refresh and Close, and visitors and a rebuild across a
// seal another goroutine or their own callback performs. Callbacks run with
// the store unlocked.
func TestInlineReadsSurviveSealRefreshAndClose(t *testing.T) {
	t.Parallel()
	t.Run("reader-across-seal-and-reuse", func(t *testing.T) {
		t.Parallel()
		fixture := newInlineReuse(t)
		store := testcheck.Must(Create(fixture.root))(t)
		defer store.Close()
		fixture.commit(t, store, "inline/0", fixture.first)
		_, stream, found, err := store.OpenContent(t.Context(), fixture.first[1].Descriptor.ID)
		if err != nil || !found {
			t.Fatalf("open content = %v, %v", found, err)
		}
		fixture.sealAndReuse(t, store)
		if got := readAll(t, stream); !bytes.Equal(got, fixture.first[1].Data) {
			t.Fatalf("a reader opened before the seal yields %q, want %q", got, fixture.first[1].Data)
		}
	})
	t.Run("second-handle-short-then-reused", func(t *testing.T) {
		t.Parallel()
		fixture := newInlineReuse(t)
		writer := testcheck.Must(Create(fixture.root))(t)
		defer writer.Close()
		fixture.commit(t, writer, "inline/0", fixture.first)
		reader := testcheck.Must(OpenReadOnly(fixture.root))(t)
		defer reader.Close()
		if _, err := writer.Snapshot(t.Context()); err != nil {
			t.Fatal(err)
		}
		requireStale(t, reader, fixture.first[0], "after a seal cut the journal")
		fixture.commit(t, writer, "inline/1", fixture.second)
		requireStale(t, reader, fixture.first[0], "after a commit reused the offset")
		testcheck.NoError(t, reader.Refresh(t.Context()))
		for _, want := range append(append([]artifact.Content(nil), fixture.first...), fixture.second...) {
			_, stream, found, err := reader.OpenContent(t.Context(), want.Descriptor.ID)
			if err != nil || !found {
				t.Fatalf("after refresh: open %s = %v, %v", want.Descriptor.ID, found, err)
			}
			if got := readAll(t, stream); !bytes.Equal(got, want.Data) {
				t.Fatalf("after refresh: %s yields %q, want %q", want.Descriptor.ID, got, want.Data)
			}
		}
	})
	t.Run("readers-outlive-refresh-and-close", func(t *testing.T) {
		t.Parallel()
		fixture := newInlineReuse(t)
		writer := testcheck.Must(Create(fixture.root))(t)
		fixture.commit(t, writer, "inline/0", fixture.first)
		reader := testcheck.Must(OpenReadOnly(fixture.root))(t)
		defer reader.Close()
		_, refreshed, found, err := reader.OpenContent(t.Context(), fixture.first[0].Descriptor.ID)
		if err != nil || !found {
			t.Fatalf("open through the reader = %v, %v", found, err)
		}
		_, closed, found, err := writer.OpenContent(t.Context(), fixture.first[1].Descriptor.ID)
		if err != nil || !found {
			t.Fatalf("open through the writer = %v, %v", found, err)
		}
		fixture.sealAndReuse(t, writer)
		testcheck.NoError(t, reader.Refresh(t.Context()))
		testcheck.NoError(t, writer.Close())
		if got := readAll(t, refreshed); !bytes.Equal(got, fixture.first[0].Data) {
			t.Fatalf("a reader across Refresh yields %q", got)
		}
		if got := readAll(t, closed); !bytes.Equal(got, fixture.first[1].Data) {
			t.Fatalf("a reader across Close yields %q", got)
		}
	})
	// Each visitor pauses in its first callback while another goroutine seals
	// the store and reuses the offsets of the documents still to come.
	visitors := map[string]func(context.Context, *Store, inlineReuse, func(artifact.Content) error) error{
		"visit-documents": func(ctx context.Context, store *Store, fixture inlineReuse, visit func(artifact.Content) error) error {
			_, err := store.VisitDocuments(ctx, DocumentQuery{Contracts: []artifact.DocumentContract{fixture.contract}, Order: DocumentOldestFirst},
				func(view DocumentView) error { return visit(view.Content) })
			return err
		},
		"visit-contents": func(ctx context.Context, store *Store, fixture inlineReuse, visit func(artifact.Content) error) error {
			ids := []artifact.ID{fixture.first[0].Descriptor.ID, fixture.first[1].Descriptor.ID}
			return store.VisitContents(ctx, ids, func(descriptor artifact.Descriptor, stream io.Reader) error {
				data, err := io.ReadAll(stream)
				if err != nil {
					return err
				}
				return visit(artifact.Content{Descriptor: descriptor, Data: data})
			})
		},
	}
	for name, run := range visitors {
		t.Run(name+"-across-seal", func(t *testing.T) {
			t.Parallel()
			fixture := newInlineReuse(t)
			store := testcheck.Must(Create(fixture.root))(t)
			defer store.Close()
			fixture.commit(t, store, "inline/0", fixture.first)
			entered, resume := make(chan struct{}), make(chan struct{})
			// A failed assertion still releases the paused visitor.
			release := sync.OnceFunc(func() { close(resume) })
			defer release()
			visited := map[artifact.ID][]byte{}
			done := make(chan error, 1)
			go func() {
				done <- run(t.Context(), store, fixture, func(content artifact.Content) error {
					visited[content.Descriptor.ID] = content.Data
					if len(visited) != 1 {
						return nil
					}
					if !store.mu.TryLock() {
						return errors.New("the visitor runs under the store's lock")
					}
					store.mu.Unlock()
					close(entered)
					<-resume
					return nil
				})
			}()
			select {
			case <-entered:
			case err := <-done:
				t.Fatalf("the visit ended before its first callback paused: %v", err)
			}
			fixture.sealAndReuse(t, store)
			release()
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			for _, want := range fixture.first {
				if got := visited[want.Descriptor.ID]; !bytes.Equal(got, want.Data) {
					t.Fatalf("visited %s as %q, want %q", want.Descriptor.ID, got, want.Data)
				}
			}
		})
	}
	t.Run("rebuild-across-seal", func(t *testing.T) {
		t.Parallel()
		fixture := newInlineReuse(t)
		source := testcheck.Must(Create(fixture.root))(t)
		defer source.Close()
		fixture.commit(t, source, "inline/0", fixture.first)
		sealed := false
		// strip runs between the rebuild's catalog read and its content read.
		strip := func(artifact.Descriptor) bool {
			if !sealed {
				sealed = true
				fixture.sealAndReuse(t, source)
			}
			return false
		}
		destination := filepath.Join(t.TempDir(), "rebuilt")
		report, err := Rebuild(t.Context(), source, destination, strip, func(string, artifact.ID) error { return nil }, false)
		if err != nil || !sealed || report.ContentsKept != len(fixture.first) {
			t.Fatalf("rebuild across a seal = %+v, sealed %v: %v", report, sealed, err)
		}
		rebuilt := testcheck.Must(OpenReadOnly(destination))(t)
		defer rebuilt.Close()
		for _, want := range fixture.first {
			_, stream, found, err := rebuilt.OpenContent(t.Context(), want.Descriptor.ID)
			if err != nil || !found {
				t.Fatalf("rebuilt %s = %v, %v", want.Descriptor.ID, found, err)
			}
			if got := readAll(t, stream); !bytes.Equal(got, want.Data) {
				t.Fatalf("rebuilt %s holds %q, want %q", want.Descriptor.ID, got, want.Data)
			}
		}
	})
}

// TestWriterResolvesAStageAfterAnotherHandleSeals reproduces a long draw
// whose running receipt moved between admission and terminal publication.
func TestWriterResolvesAStageAfterAnotherHandleSeals(t *testing.T) {
	t.Parallel()
	for _, path := range []string{"open", "batch", "documents", "head-content", "head-documents", "delta", "metadata", "short-frame", "rebuild"} {
		t.Run(path, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			f := newInlineReuse(t)
			first := testcheck.Must(Create(f.root))(t)
			defer first.Close()
			f.commit(t, first, "inline/0", f.first)
			head := first.ReadAtHead()
			before, seq := head.Head()
			second := testcheck.Must(Open(f.root))(t)
			defer second.Close()
			if path == "short-frame" {
				_, err := second.Snapshot(ctx)
				testcheck.NoError(t, err)
			} else {
				f.sealAndReuse(t, second)
			}
			seen := map[artifact.ID]bool{}
			accept := func(content artifact.Content) error {
				id := content.Descriptor.ID
				if seen[id] || !slices.ContainsFunc(f.first, func(want artifact.Content) bool {
					return want.Descriptor == content.Descriptor && bytes.Equal(want.Data, content.Data)
				}) {
					return fmt.Errorf("repeated or changed content %s", id)
				}
				seen[id] = true
				return nil
			}
			switch path {
			case "batch":
				ids := []artifact.ID{f.first[0].Descriptor.ID, f.first[1].Descriptor.ID}
				testcheck.NoError(t, first.VisitContents(ctx, ids, func(d artifact.Descriptor, stream io.Reader) error {
					return accept(artifact.Content{Descriptor: d, Data: readAll(t, stream)})
				}))
			case "documents", "head-documents":
				var reader DocumentReader = first
				if path == "head-documents" {
					reader = head
				}
				page, err := reader.VisitDocuments(ctx, DocumentQuery{Contracts: []artifact.DocumentContract{f.contract}, Order: DocumentOldestFirst}, func(view DocumentView) error { return accept(view.Content) })
				testcheck.NoError(t, err)
				if page.Head != before || page.Sequence != seq {
					t.Fatal("advanced the selected page", page)
				}
			case "delta", "metadata", "short-frame":
				materialize := path != "metadata"
				got, found, err := first.commitDeltaAt(ctx, seq, materialize)
				if err != nil || !found || got.Commit.ID != before || len(got.Delta.Contents) != len(f.first) {
					t.Fatal("lost commit", found, err)
				}
				for _, c := range got.Delta.Contents {
					if !materialize {
						if len(c.Data) != 0 {
							t.Fatal("read a payload for metadata")
						}
						continue
					}
					testcheck.NoError(t, accept(c))
				}
			default:
				var reader artifact.Reader = first
				switch path {
				case "head-content":
					reader = head
				case "rebuild":
					_, err := second.Commit(ctx, artifact.Batch{Key: "inline/later", Aliases: []artifact.AliasBinding{{Name: "inline/later", Target: f.second[0].Descriptor.ID}}})
					testcheck.NoError(t, err)
					destination := filepath.Join(t.TempDir(), "rebuilt")
					report, err := Rebuild(ctx, first, destination, nil, func(string, artifact.ID) error { return nil }, false)
					if err != nil || report.ContentsKept != len(f.first) || report.Aliases != 0 {
						t.Fatal("rebuild changed original selection", report, err)
					}
					rebuilt := testcheck.Must(OpenReadOnly(destination))(t)
					defer rebuilt.Close()
					reader = rebuilt
				}
				for _, want := range f.first {
					got, found, err := artifact.ReadContent(ctx, reader, want.Descriptor.ID)
					if err != nil || !found {
						t.Fatalf("writer lost the original receipt after seal and offset reuse: found %v, error %v", found, err)
					}
					testcheck.NoError(t, accept(got))
				}
			}
			if path != "metadata" && len(seen) != len(f.first) {
				t.Fatal("missed original documents", seen)
			}
			if _, _, found, err := head.OpenContent(ctx, f.second[0].Descriptor.ID); err != nil || found {
				t.Fatal("pinned read leaked a later commit", found, err)
			}
		})
	}
}
