//go:build windows || linux

package mediacapability

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/heldfile"
	"overgo/internal/latentvideo"
	"overgo/internal/modelrecipe"
	"overgo/internal/testcheck"
)

// TestVideoFilesAreHashedOnceASession holds served video requests (Wan
// prompt-form and LiveEdit clip-form) to heldfile.Session: the encoder
// checkpoint and both tokenizer files are opened and hashed once at the first
// request of a session, a second request opens and hashes nothing, tensor-form
// requests open none, and releasing the session lets replacement bytes under
// the same size and modification time be hashed anew.
func TestVideoFilesAreHashedOnceASession(t *testing.T) {
	root := t.TempDir()
	wanDir := filepath.Join(root, "Wan2.1-T2V-1.3B")
	editDir := filepath.Join(root, "LiveEdit")
	spec := latentvideo.WanTextConditioningSpec(wanDir, 512)
	table := filepath.Join(spec.TokenizerDir, "tokenizer.json")
	roles := filepath.Join(spec.TokenizerDir, "special_tokens_map.json")
	installed := time.Now().Add(-time.Hour).Truncate(time.Second)
	install := func(file, body string) {
		t.Helper()
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(file), 0o755))
		testcheck.NoError(t, os.WriteFile(file, []byte(body), 0o600))
		testcheck.NoError(t, os.Chtimes(file, installed, installed))
	}
	install(spec.EncoderCheckpoint, "synthetic umt5 encoder weights v1")
	install(table, `{"model":"unigram-table-v1"}`)
	install(roles, `{"eos_token":"</s>"}`)
	install(filepath.Join(editDir, "ar-forcing_002000.pt"), "synthetic liveedit weights")

	var opens int64
	var hashed uint64
	held := &heldfile.Set{Open: func(path string) (*os.File, error) {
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
	}}

	totalSize := uint64(len("synthetic umt5 encoder weights v1") + len(`{"model":"unigram-table-v1"}`) + len(`{"eos_token":"</s>"}`))
	wanFiles := testcheck.Must(latentvideo.TextPipelineFiles(wanDir))(t)
	if len(wanFiles) != 3 {
		t.Fatalf("TextPipelineFiles(wan) = %d files, want 3", len(wanFiles))
	}

	// Wan session owns wanDir from its first request until close.
	owned := func() error { return nil }
	defer func() { testcheck.NoError(t, owned()) }()
	runs := 0
	wanServe := wanVideoExecutor(func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error) {
		if runs == 0 {
			release, err := held.Own(wanDir)
			if err != nil {
				return nil, err
			}
			owned = release
		}
		runs++
		for _, file := range wanFiles {
			if _, err := held.Identity(file); err != nil {
				return nil, err
			}
		}
		return "clip", nil
	}, held)

	promptReq := func(seed int) string {
		return `{"prompt":"a fox running","seed":` + string(rune('0'+seed)) + `}`
	}
	testcheck.Must(wanServe(t.Context(), nil, wanDir, modelrecipe.CapabilityEvidenceSelection{}, promptReq(1)))(t)
	if runs != 1 || opens != 3 || hashed != totalSize {
		t.Fatalf("first Wan request: runs=%d opens=%d hashed=%d; want 1, 3, %d", runs, opens, hashed, totalSize)
	}

	// Second request of the same session hashes nothing.
	testcheck.Must(wanServe(t.Context(), nil, wanDir, modelrecipe.CapabilityEvidenceSelection{}, promptReq(2)))(t)
	if runs != 2 || opens != 3 || hashed != totalSize {
		t.Fatalf("second Wan request: runs=%d opens=%d hashed=%d; want 2, 3, %d", runs, opens, hashed, totalSize)
	}

	// LiveEdit clip-form request sharing the same held base directory also hashes nothing while owned.
	clipID := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("source clip")))(t)
	clipReq := `{"prompt":"make it snow","source_artifact":"` + clipID.String() + `","seed":1}`
	editServe := editVideoExecutor(func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error) {
		return "edited", nil
	}, held)
	testcheck.Must(editServe(t.Context(), nil, editDir, modelrecipe.CapabilityEvidenceSelection{}, clipReq))(t)
	if opens != 3 || hashed != totalSize {
		t.Fatalf("LiveEdit clip request while base held: opens=%d hashed=%d; want still 3, %d", opens, hashed, totalSize)
	}

	// Release ownership and verify tensor-form requests open nothing, while replacing
	// a tokenizer file with equal size and timestamp produces a distinct naming.
	naming := capabilityruntime.Contents(held, wanVideoFiles)
	nameOf := func(raw string) string {
		t.Helper()
		named, release, err := naming(t.Context(), nil, wanDir, modelrecipe.CapabilityEvidenceSelection{}, raw)
		testcheck.NoError(t, err)
		testcheck.NoError(t, release())
		return named
	}
	beforeReplace := nameOf(promptReq(1))
	testcheck.NoError(t, owned())
	owned = func() error { return nil }

	tensorReq := `{"frames":1,"width":32,"height":16,"steps":1,"shift":5,"guide_scale":6,"cond_context":[1],"uncond_context":[1]}`
	if named := nameOf(tensorReq); named != "" {
		t.Fatalf("tensor-form request named beside files %q; want empty", named)
	}
	if opens != 3 {
		t.Fatalf("tensor-form request opened files: opens=%d, want 3", opens)
	}

	install(table, `{"model":"unigram-table-v2"}`)
	afterReplace := nameOf(promptReq(1))
	if afterReplace == "" || afterReplace == beforeReplace {
		t.Fatalf("replaced tokenizer file at same size and mtime kept old name %q", beforeReplace)
	}
	if opens != 6 {
		t.Fatalf("after release and replacement opens=%d; want 6 (3 files re-hashed once)", opens)
	}
}
