package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/hfrepo"
	"overgo/internal/testcheck"
)

func TestMixedHubReceipt(t *testing.T) {
	const revision = "797fa8e678b4f0a766271bf5103e6cd7a2faa999"
	// git hash-object of the two bytes {}. An LFS blob ID identifies
	// the pointer in Git, never the downloaded tensor bytes.
	const blob = "9e26dfeeb6e641a33dae4961196235bdb965b21b"
	weights := []byte("weights")
	var transfers atomic.Int32
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/"):
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "studio/sr", "sha": revision, "siblings": []any{
				map[string]any{"rfilename": "config.json", "size": 2, "blobId": blob},
				map[string]any{"rfilename": "sr.gguf", "blobId": blob, "lfs": map[string]any{"size": len(weights), "sha256": fmt.Sprintf("%x", sha256.Sum256(weights))}},
			}})
		case strings.HasSuffix(r.URL.Path, "config.json"):
			if transfers.Add(1) > 2 {
				_, _ = w.Write([]byte("[]"))
				return
			}
			_, _ = w.Write([]byte("{}"))
		default:
			_, _ = w.Write(weights)
		}
	}))
	defer hub.Close()
	root := t.TempDir()
	dest, out := filepath.Join(root, "model"), filepath.Join(root, "source.json")
	args := []string{"download", "-endpoint", hub.URL, "-revision", revision, "-dest", dest, "-receipt", out, "studio/sr"}
	testcheck.NoError(t, runArguments(t.Context(), args))
	var receipt hfrepo.SourceReceipt
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(out))(t), &receipt))
	if len(receipt.Files) != 2 || !receipt.Covers(hfrepo.SourceFile{Path: "config.json", Bytes: 2, SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("{}")))}) {
		t.Fatalf("missing verified config: %+v", receipt)
	}
	testcheck.NoError(t, runArguments(t.Context(), args))
	if transfers.Load() != 1 {
		t.Fatal("downloaded matching config again")
	}
	config := filepath.Join(dest, "config.json")
	testcheck.NoError(t, os.WriteFile(config, []byte("[]"), 0o600))
	testcheck.NoError(t, runArguments(t.Context(), args))
	if _, err := receipt.Verify(t.Context(), dest); err != nil || transfers.Load() != 2 {
		t.Fatalf("same-length local edit was not repaired: %v", err)
	}
	testcheck.NoError(t, os.Remove(config))
	testcheck.NoError(t, os.Remove(out))
	if err := runArguments(t.Context(), args); err == nil {
		t.Fatal("wrong Git blob was accepted")
	}
	for _, path := range []string{config, out} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("published %s after invalid download: %v", path, err)
		}
	}
}

func TestDownloadReceipt(t *testing.T) {
	payload := []byte("pinned source payload")
	const revision = "797fa8e678b4f0a766271bf5103e6cd7a2faa999"
	transfers := 0
	hub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("Revision") != revision {
			t.Errorf("request lost immutable revision: %s", r.URL)
		}
		if strings.HasSuffix(r.URL.Path, "/repo/files") {
			_ = json.NewEncoder(w).Encode(map[string]any{"Code": 200, "Success": true, "Data": map[string]any{"Files": []any{map[string]any{"Type": "blob", "Path": "weights.bin", "Size": len(payload), "Sha256": fmt.Sprintf("%x", sha256.Sum256(payload))}}}})
			return
		}
		transfers++
		_, _ = w.Write(payload)
	}))
	defer hub.Close()
	root := t.TempDir()
	destination := filepath.Join(root, "model")
	output := filepath.Join(root, "source.json")
	args := []string{"download", "-provider", "modelscope", "-endpoint", hub.URL, "-revision", revision, "-dest", destination, "-receipt", output, "openmoss/tiny"}
	testcheck.NoError(t, runArguments(t.Context(), args))
	data := testcheck.Must(os.ReadFile(output))(t)
	var receipt hfrepo.SourceReceipt
	testcheck.NoError(t, json.Unmarshal(data, &receipt))
	if receipt.Source != hub.URL+"/openmoss/tiny.git" || receipt.Revision != revision || len(receipt.Files) != 1 {
		t.Fatalf("wrong source receipt: %+v", receipt)
	}
	if _, err := receipt.Verify(t.Context(), destination); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, runArguments(t.Context(), args))
	repeat := testcheck.Must(os.ReadFile(output))(t)
	if !bytes.Equal(data, repeat) || transfers != 1 {
		t.Fatalf("repeat changed receipt or redownloaded verified bytes: transfers=%d", transfers)
	}
	args[len(args)-2] = filepath.Join(destination, "weights.bin")
	if err := runArguments(t.Context(), args); err == nil {
		t.Fatal("receipt could overwrite source payload")
	}
	unchanged, err := os.ReadFile(filepath.Join(destination, "weights.bin"))
	if err != nil || !bytes.Equal(unchanged, payload) {
		t.Fatal("source payload changed")
	}
	args[0] = "resolve"
	if err := runArguments(t.Context(), args); err == nil || !strings.Contains(err.Error(), "-receipt requires download") {
		t.Fatalf("receipt option silently ignored: %v", err)
	}
}
