package objectstore

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

var errStreamFixture = errors.New("stream fixture failed")

type observedRepository struct {
	artifact.Repository
	beforeCommit func(artifact.Batch) error
}

func (repository observedRepository) Commit(ctx context.Context, batch artifact.Batch) (artifact.CommitID, error) {
	if repository.beforeCommit != nil {
		if err := repository.beforeCommit(batch); err != nil {
			return artifact.CommitID{}, err
		}
	}
	return repository.Repository.Commit(ctx, batch)
}

type zeroReader struct{}

func (zeroReader) Read(buffer []byte) (int, error) { return len(buffer), nil }

type failingReader struct{ remaining int }

func (reader *failingReader) Read(buffer []byte) (int, error) {
	if reader.remaining == 0 {
		return 0, errStreamFixture
	}
	if len(buffer) > reader.remaining {
		buffer = buffer[:reader.remaining]
	}
	reader.remaining -= len(buffer)
	return len(buffer), nil
}

func TestStreamPublicationContract(t *testing.T) {
	t.Run("large stream is installed before catalog publication", func(t *testing.T) {
		ctx := t.Context()
		root := t.TempDir()
		repository := overgodbtest.Create(t, filepath.Join(root, "repodb"))
		objectRoot := filepath.Join(root, "repodb", Directory)
		observed := observedRepository{Repository: repository, beforeCommit: func(batch artifact.Batch) error {
			resolved, err := artifact.ResolveLocationsFor(repository.DataRoots(), func() []artifact.Location {
				out := make([]artifact.Location, len(batch.Locations))
				for i, ev := range batch.Locations {
					out[i] = ev.Location
				}
				return out
			}())
			if err != nil {
				return err
			}
			for _, location := range resolved {
				info, err := os.Stat(location.Value)
				if err != nil {
					return err
				}
				if !info.Mode().IsRegular() {
					return errors.New("published object is not a regular file")
				}
			}
			return nil
		}}
		store := testcheck.Must(New(objectRoot, observed))(t)
		streamSize := int64(artifact.MaxContentBytes) + 1
		publication := testcheck.Must(store.Publish(ctx, PublishRequest{
			Kind: artifact.KindModel, MediaType: "application/octet-stream",
			Reader: io.LimitReader(zeroReader{}, streamSize),
		}))(t)
		if publication.Descriptor.Size != uint64(streamSize) || !publication.Commit.Valid() {
			t.Fatalf("publication = %+v", publication)
		}
		descriptor, reader, err := store.Open(ctx, publication.Descriptor.ID)
		testcheck.NoError(t, err)
		read, copyErr := io.Copy(io.Discard, reader)
		closeErr := reader.Close()
		if copyErr != nil || closeErr != nil || read != streamSize || descriptor != publication.Descriptor {
			t.Fatalf("stream read = (%d, %v, %v), descriptor=%+v", read, copyErr, closeErr, descriptor)
		}
		assertStagingEmpty(t, objectRoot)
	})

	t.Run("small streams preserve idempotence and refuse failed publication", func(t *testing.T) {
		ctx := t.Context()
		root := t.TempDir()
		repository := overgodbtest.Create(t, filepath.Join(root, "repodb"))
		objectRoot := filepath.Join(root, "objects")
		store := testcheck.Must(New(objectRoot, repository))(t)
		payload := []byte("idempotent object")
		request := PublishRequest{Kind: artifact.KindDataset, Reader: bytes.NewReader(payload)}
		first := testcheck.Must(store.Publish(ctx, request))(t)
		request.Reader = bytes.NewReader(payload)
		second, err := store.Publish(ctx, request)
		if err != nil || first != second {
			t.Fatalf("idempotent publications differ: first=%+v second=%+v err=%v", first, second, err)
		}

		if _, err := store.Publish(ctx, PublishRequest{
			Kind: artifact.KindCheckpoint, Reader: &failingReader{remaining: len("partial")},
		}); !errors.Is(err, errStreamFixture) {
			t.Fatalf("failed stream error = %v", err)
		}
		expected := testcheck.Must(artifact.IdentifyBytes(artifact.KindCheckpoint, []byte("expected")))(t)
		if _, err := store.Publish(ctx, PublishRequest{
			Kind: artifact.KindCheckpoint, Expected: &expected, Reader: bytes.NewBufferString("different"),
		}); err == nil {
			t.Fatal("mismatched stream was accepted")
		}
		if _, found, err := repository.Artifact(ctx, expected); err != nil || found {
			t.Fatalf("mismatched identity published = (%v, %v)", found, err)
		}
		assertStagingEmpty(t, objectRoot)
	})
}

func assertStagingEmpty(t *testing.T, root string) {
	t.Helper()
	entries := testcheck.Must(os.ReadDir(filepath.Join(root, stagingDirectory)))(t)
	if len(entries) != 0 {
		t.Fatalf("staging entries remain: %v", entries)
	}
}
