//go:build modeltest

package modelrecipe

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheWanImportNamesItsFiles holds the four official Wan 2.1 1.3B ComfyUI workflow templates and their seven model
// files to wan_official_import.json (wan-files/fetch): every workflow parses and names only declared model files, and
// every declared file is present under the data root's models directory with its recorded size and SHA-256 digest.
func TestTheWanImportNamesItsFiles(t *testing.T) {
	declared := testcheck.Must(modelartifact.ReadLocalImport("wan_official_import.json"))(t)
	if len(declared.Files) != 7 {
		t.Fatalf("the Wan import declaration names %d files; want 7", len(declared.Files))
	}
	byBase := make(map[string]modelartifact.LocalImportFile, len(declared.Files))
	for _, file := range declared.Files {
		byBase[filepath.Base(file.Path)] = file
	}

	workflows := []string{
		"fixtures/comfy/wan-official/text_to_video_wan.json",
		"fixtures/comfy/wan-official/wan2.1_fun_inp.json",
		"fixtures/comfy/wan-official/wan2.1_fun_control.json",
		"fixtures/comfy/wan-official/video_wan2.1_fun_camera_v1.1_1.3B.json",
	}
	for _, name := range workflows {
		raw := testcheck.Must(os.ReadFile(testutil.FixturePath(t, name)))(t)
		var doc struct {
			Nodes []struct {
				Type          string `json:"type"`
				WidgetsValues []any  `json:"widgets_values"`
			} `json:"nodes"`
		}
		testcheck.NoError(t, json.Unmarshal(raw, &doc))
		if len(doc.Nodes) == 0 {
			t.Fatalf("workflow %s holds no nodes", name)
		}
		for _, node := range doc.Nodes {
			for _, value := range node.WidgetsValues {
				text, ok := value.(string)
				if !ok || !strings.HasSuffix(text, ".safetensors") {
					continue
				}
				if _, known := byBase[filepath.Base(text)]; !known {
					t.Errorf("workflow %s node %s references undeclared model %q", name, node.Type, text)
				}
			}
		}
	}

	roots := testcheck.Must(dataroot.Resolve(testutil.RepoRoot(t)))(t)
	for _, file := range declared.Files {
		fullPath := filepath.Join(roots.StoreModels, declared.Name, filepath.FromSlash(file.Path))
		info := testcheck.Must(os.Stat(fullPath))(t)
		if info.Size() != file.Bytes {
			t.Fatalf("%s has %d bytes; want %d", fullPath, info.Size(), file.Bytes)
		}
		handle := testcheck.Must(os.Open(fullPath))(t)
		hasher := sha256.New()
		testcheck.Must(io.Copy(hasher, handle))(t)
		testcheck.NoError(t, handle.Close())
		if got := hex.EncodeToString(hasher.Sum(nil)); got != strings.ToLower(file.SHA256) {
			t.Errorf("%s has SHA-256 %s; want %s", fullPath, got, file.SHA256)
		}
	}
}
