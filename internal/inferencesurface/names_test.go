package inferencesurface

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"overgo/internal/testcheck"
)

// TestServingNamesReadServingSourceOnly holds the scan to what selects
// serving code: a string literal in a serving package's source is named with
// its file, once however often it appears there; a test file's literals, and
// the tokenizer's and the projector's, whose names are the formats a model
// file declares beside its architecture, are not.
func TestServingNamesReadServingSourceOnly(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for name, content := range map[string]string{
		"serving/load.go":      "package serving\n\nfunc special(name string) bool { return name == \"llama\" || name == `llama` }\n",
		"serving/load_test.go": "package serving\n\nconst fixture = \"gemma4\"\n",
		"tokenizer/vocab.go":   "package tokenizer\n\nconst sentencePiece = \"gemma4\"\n",
		"projector/tower.go":   "package projector\n\nconst tower = \"cogvlm\"\n",
	} {
		file := filepath.Join(root, filepath.FromSlash(name))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(file), 0o755))
		testcheck.NoError(t, os.WriteFile(file, []byte(content), 0o600))
	}
	var packages []Package
	for _, name := range []string{"serving", "tokenizer", "projector"} {
		packages = append(packages, Package{Dir: filepath.Join(root, name), ImportPath: "overgo/internal/" + name})
	}
	named := testcheck.Must(ServingNames(packages))(t)
	if want := map[string][]string{"llama": {"overgo/internal/serving/load.go"}}; !reflect.DeepEqual(named, want) {
		t.Fatalf("serving names = %v, want %v", named, want)
	}
}
