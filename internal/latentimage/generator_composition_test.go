package latentimage

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func compactGeneratorFixture(t *testing.T) (string, *safetensors.Source) {
	t.Helper()
	root := testutil.ExtractTarGzip(t, filepath.Join("..", "..", "fixtures", "moss", "generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	id, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, "reference.safetensors"))
	if err != nil || id.DigestHex() != "084332711dc6be4bae81d54cec4fd5319beb5d209d61855706c16874e9d50d86" {
		t.Fatal("reference identity", err)
	}
	s := testcheck.Must(safetensors.OpenFile(filepath.Join(root, "reference.safetensors")))(t)
	t.Cleanup(func() { s.Close() })
	for _, metadata := range s.Metadata {
		var files map[string]string
		if err = json.Unmarshal([]byte(metadata["files"]), &files); err != nil {
			t.Fatal(err)
		}
		for name, want := range files {
			if !filepath.IsLocal(name) {
				t.Fatal(name)
			}
			id, e := artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, name))
			if e != nil || id.DigestHex() != want {
				t.Fatal("component identity", name, e)
			}
		}
	}
	return root, s
}

func TestMOSSProfileBindsSourcePolicy(t *testing.T) {
	root, _ := compactGeneratorFixture(t)
	profile, err := ResolveProfile(root)
	testcheck.NoError(t, err)
	if profile.Prompt.MaxTokens != 4096 || !profile.Prompt.EnableThinking || profile.Rotary == nil || profile.Rotary.Guidance != 3 || profile.Rotary.SpatialScale != 16 || profile.Sampling.DefaultSteps != 50 {
		t.Fatal("source policy differs")
	}
	path := filepath.Join(root, "tokenizer", "chat_template.jinja")
	if err = os.WriteFile(path, []byte("b{{ messages[0]['content'] }}"), 0600); err != nil {
		t.Fatal(err)
	}
	changed := testcheck.Must(ResolveProfile(root))(t)
	if profile.ID == changed.ID {
		t.Fatal("template change absent from profile identity")
	}
	path = filepath.Join(root, "scheduler", "scheduler_config.json")
	data := testcheck.Must(os.ReadFile(path))(t)
	var config map[string]any
	if err = json.Unmarshal(data, &config); err != nil {
		t.Fatal(err)
	}
	config["invert_sigmas"] = true
	data = testcheck.Must(json.Marshal(config))(t)
	if err = os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err = ResolveProfile(root); err == nil {
		t.Fatal("unsupported scheduler policy accepted")
	}
}
