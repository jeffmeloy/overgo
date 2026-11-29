package latentvideo

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/discovery"
	"overgo/internal/heldfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func installSyntheticTextPipeline(t *testing.T, directory string, seed int) TextConditioningSpec {
	t.Helper()
	spec := WanTextConditioningSpec(directory, 6)
	testcheck.NoError(t, os.MkdirAll(spec.TokenizerDir, 0o755))
	writeSyntheticTokenizer(t, spec.TokenizerDir)
	testcheck.NoError(t, os.WriteFile(spec.EncoderCheckpoint, syntheticEncoder(t, seed), 0o600))
	square := arithmeticFloat32Sequence(-0.5, 0.0625, 16)
	row := arithmeticFloat32Sequence(0.25, -0.125, 4)
	testcheck.NoError(t, safetensors.Save(filepath.Join(directory, "diffusion_pytorch_model.safetensors"),
		map[string][]float32{
			projectionTensorNames[0]: square, projectionTensorNames[1]: row,
			projectionTensorNames[2]: square, projectionTensorNames[3]: row,
		},
		map[string][]int{
			projectionTensorNames[0]: {4, 4}, projectionTensorNames[1]: {4},
			projectionTensorNames[2]: {4, 4}, projectionTensorNames[3]: {4},
		}, nil))
	return spec
}

// TestVideoFilesAreHashedOnceASession holds video text pipelines to the same
// held-file holder pictures use (heldfile.Session): while a session owns its
// model directory, the encoder checkpoint and both tokenizer files are opened
// and hashed once across the first and every later request; once released,
// bytes replaced under the same size and modification time are hashed anew.
func TestVideoFilesAreHashedOnceASession(t *testing.T) {
	forgetPromptEncoders(t)
	t.Cleanup(func() { forgetPromptEncoders(t) })

	directory := t.TempDir()
	spec := installSyntheticTextPipeline(t, directory, 1)

	var opens int64
	var hashed uint64
	previousOpen := heldfile.Session.Open
	heldfile.Session.Open = func(path string) (*os.File, error) {
		file, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		info, statErr := file.Stat()
		if statErr != nil {
			return nil, errors.Join(statErr, file.Close())
		}
		opens++
		hashed += uint64(info.Size())
		return file, nil
	}
	t.Cleanup(func() { heldfile.Session.Open = previousOpen })

	expectedBytes := uint64(0)
	for _, path := range spec.files() {
		expectedBytes += uint64(testcheck.Must(os.Stat(path))(t).Size())
	}

	release := testcheck.Must(ownModelDirectories(nil, directory))(t)
	defer func() { testcheck.NoError(t, release()) }()

	var session wanConditioning
	firstCond, _, err := session.contexts(t.Context(), spec, WanRequest{Prompt: "hello world", NegativePrompt: "world"})
	testcheck.NoError(t, err)
	if opens != 3 || hashed != expectedBytes {
		t.Fatalf("first request opened %d files and hashed %d bytes; want 3 files (checkpoint + 2 tokenizer files) and %d bytes", opens, hashed, expectedBytes)
	}

	// Second request (same prompt and a new prompt) hashes nothing while the session holds the directory.
	_, _, err = session.contexts(t.Context(), spec, WanRequest{Prompt: "hello world", NegativePrompt: "world"})
	testcheck.NoError(t, err)
	_, _, err = session.contexts(t.Context(), spec, WanRequest{Prompt: "world hello", NegativePrompt: "world"})
	testcheck.NoError(t, err)
	if opens != 3 || hashed != expectedBytes {
		t.Fatalf("later requests of the session opened %d files and hashed %d bytes total; want still 3 and %d", opens, hashed, expectedBytes)
	}

	// Releasing ownership closes the held files; replacing the checkpoint under the same size and time hashes anew.
	testcheck.NoError(t, release())
	before := testcheck.Must(os.Stat(spec.EncoderCheckpoint))(t)
	testcheck.NoError(t, os.WriteFile(spec.EncoderCheckpoint, syntheticEncoder(t, 2), 0o600))
	testcheck.NoError(t, os.Chtimes(spec.EncoderCheckpoint, before.ModTime(), before.ModTime()))
	after := testcheck.Must(os.Stat(spec.EncoderCheckpoint))(t)
	if after.Size() != before.Size() || !after.ModTime().Equal(before.ModTime()) {
		t.Fatalf("checkpoint stat moved unexpectedly: %v -> %v", before, after)
	}

	secondCond, _, err := session.contexts(t.Context(), spec, WanRequest{Prompt: "hello world", NegativePrompt: "world"})
	testcheck.NoError(t, err)
	if opens <= 3 {
		t.Fatalf("after release and replacement opens = %d; want files hashed again", opens)
	}
	if slices.Equal(firstCond, secondCond) {
		t.Fatal("replaced encoder checkpoint produced identical conditioning")
	}
}

// TestNoModelBytesAreNamedByTheirSizeAndTime verifies that even when a store
// holds a persisted discovery memo matching a checkpoint's path, size, and
// modification time, the video text pipeline hashes the live file bytes and
// distinguishes replaced content that preserves size and modification time.
func TestNoModelBytesAreNamedByTheirSizeAndTime(t *testing.T) {
	forgetPromptEncoders(t)
	t.Cleanup(func() { forgetPromptEncoders(t) })

	directory := t.TempDir()
	spec := installSyntheticTextPipeline(t, directory, 1)
	store := overgodbtest.Open(t, t.TempDir())

	// Seed a persisted discovery memo for the checkpoint at its current size and mtime.
	memo := discovery.NewMemo()
	testcheck.Must(discovery.WeightsIdentity(spec.EncoderCheckpoint, memo))(t)
	testcheck.NoError(t, discovery.PublishMemo(t.Context(), store, memo))

	first, _, err := spec.content(nil, false)
	testcheck.NoError(t, err)

	// Replace checkpoint bytes while keeping identical size and modification time.
	before := testcheck.Must(os.Stat(spec.EncoderCheckpoint))(t)
	stamp := before.ModTime().Truncate(time.Second)
	testcheck.NoError(t, os.WriteFile(spec.EncoderCheckpoint, syntheticEncoder(t, 2), 0o600))
	testcheck.NoError(t, os.Chtimes(spec.EncoderCheckpoint, stamp, stamp))
	testcheck.NoError(t, os.Chtimes(spec.EncoderCheckpoint, before.ModTime(), before.ModTime()))

	second, _, err := spec.content(nil, false)
	testcheck.NoError(t, err)
	if second == first {
		t.Fatal("video text pipeline reused a stale digest for replaced checkpoint bytes with matching size and modification time")
	}
}
