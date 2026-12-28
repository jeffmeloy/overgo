package trainingworkflow

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/binaryschema"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingdata"
)

func TestHeldFiles(t *testing.T) {
	t.Parallel()
	roots := dataroot.ForBase(t.TempDir())
	items := map[string]TrainingItem{}
	collect := func(item TrainingItem) error {
		items[item.Digest] = item
		return nil
	}
	testcheck.NoError(t, visitHeldFiles(t.Context(), roots, collect))
	testcheck.WriteTextFile(t, roots.Datasets, "training/other.txt", "not a reference")
	testcheck.WriteTextFile(t, roots.Datasets, "held-out/.cache/ignored.bin", "checkout metadata")
	const passage = "  Where  is the lighthouse?\n"
	testcheck.WriteTextFile(t, roots.Datasets, "held-out/nested/text.txt", passage)
	testcheck.WriteTextFile(t, roots.Datasets, "heldout/qa.json", `{"question":"Who built it?"}`)
	testcheck.WriteTextFile(t, roots.Datasets, "heldout/chat.jsonl", `{"question":"What color is it?"}

{"messages":[{"role":"user","content":"What year?"},{"role":"assistant","content":"1830"}]}`)
	wav := testutil.MonoPCM16WAV(16000, []int16{16384, -16384})
	testcheck.NoError(t, os.WriteFile(roots.Dataset("heldout", "sound.wav"), wav, 0600))
	frame := image.NewRGBA(image.Rect(0, 0, 1, 1))
	frame.SetRGBA(0, 0, color.RGBA{R: 255, A: 255})
	var pngData bytes.Buffer
	testcheck.NoError(t, png.Encode(&pngData, frame))
	testcheck.NoError(t, os.WriteFile(roots.Dataset("held-out", "nested", "image.PNG"), pngData.Bytes(), 0600))
	testcheck.NoError(t, visitHeldFiles(t.Context(), roots, collect))

	for _, data := range [][]byte{[]byte(passage), wav, pngData.Bytes()} {
		if item := items[BytesItem("", data).Digest]; item.Name == "" {
			t.Errorf("missing byte identity for %d bytes", len(data))
		}
	}
	if item := items[BytesItem("", []byte("not a reference")).Digest]; item.Name != "" {
		t.Errorf("included unrelated file %q", item.Name)
	}
	check := func(want curation.OverlapItem) {
		t.Helper()
		if got := items[want.Digest()]; got.Name == "" || got.Content.Digest() != want.Digest() {
			t.Errorf("missing decoded content %s", want.Digest())
		}
	}
	for _, question := range []string{"Where is the lighthouse?", "Who built it?", "What color is it?"} {
		check(testcheck.Must(curation.QuestionItem(question))(t))
	}
	check(testcheck.Must(curation.ConversationItem(dataset.Conversation{Messages: []dataset.ChatMessage{
		{Role: "user", Content: "What year?"}, {Role: "assistant", Content: "1830"},
	}}))(t))
	check(testcheck.Must(curation.DecodedItem(trainingdata.Value{
		Modality: recipecontract.ModalityAudio, Encoding: trainingdata.EncodingFloat32LE, Shape: []int{2}, SampleRate: 16000,
		Data: binaryschema.LittleEndian.Float32s([]float32{0.5, -0.5}),
	}))(t))
	check(testcheck.Must(curation.DecodedItem(trainingdata.Value{
		Modality: recipecontract.ModalityImage, Encoding: trainingdata.EncodingFloat32LE, Shape: []int{3, 1, 1},
		Data: binaryschema.LittleEndian.Float32s([]float32{1, -1, -1}),
	}))(t))
}

func TestHeldFilesRefuseIncompleteReads(t *testing.T) {
	t.Parallel()
	ignore := func(TrainingItem) error { return nil }
	for file, data := range map[string]string{
		"unknown.xyz": "unknown", "bad.png": "bad", "bad.wav": "bad", "bad.txt": "\xff",
		"empty.txt": "", "bad.json": "{", "bad.jsonl": "{\"question\":\"ok\"}\n{",
	} {
		t.Run(file, func(t *testing.T) {
			roots := dataroot.ForBase(t.TempDir())
			testcheck.WriteTextFile(t, roots.Datasets, "heldout/"+file, data)
			if err := visitHeldFiles(t.Context(), roots, ignore); err == nil || !strings.Contains(err.Error(), file) {
				t.Fatalf("expected a refusal naming %s, got %v", file, err)
			}
		})
	}
	for _, link := range []string{"datasets", "datasets/held-out", "datasets/held-out/nested", "datasets/heldout/file.txt"} {
		t.Run(link, func(t *testing.T) {
			base, outside := t.TempDir(), t.TempDir()
			testcheck.WriteTextFile(t, outside, "file.txt", "outside")
			if strings.HasSuffix(link, ".txt") {
				outside = filepath.Join(outside, "file.txt")
			}
			name := filepath.Join(base, link)
			testcheck.NoError(t, os.MkdirAll(filepath.Dir(name), 0700))
			testcheck.NoError(t, os.Symlink(outside, name))
			if err := visitHeldFiles(t.Context(), dataroot.ForBase(base), func(TrainingItem) error {
				t.Fatal("followed a symlink")
				return nil
			}); err == nil {
				t.Fatal("accepted symlink")
			}
		})
	}
	roots := dataroot.ForBase(t.TempDir())
	testcheck.WriteTextFile(t, roots.Datasets, "heldout/question.txt", "Where are we?")
	if err := visitHeldFiles(t.Context(), roots, func(TrainingItem) error { return os.ErrNotExist }); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("lost visitor error: %v", err)
	}
	// Disappear after enumeration, before reading. Unlike an absent root,
	// a missing file in a discovered tree must stop the check.
	testcheck.WriteTextFile(t, roots.Datasets, "heldout/second.txt", "What time is it?")
	removed := false
	err := visitHeldFiles(t.Context(), roots, func(TrainingItem) error {
		if !removed {
			testcheck.NoError(t, os.Remove(roots.Dataset("heldout", "second.txt")))
			removed = true
		}
		return nil
	})
	if !errors.Is(err, os.ErrNotExist) || !strings.Contains(err.Error(), "second.txt") {
		t.Fatalf("lost file read error: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := visitHeldFiles(ctx, roots, ignore); !errors.Is(err, context.Canceled) {
		t.Fatalf("lost cancellation: %v", err)
	}
}
