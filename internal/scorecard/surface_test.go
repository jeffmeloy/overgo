package scorecard

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestCycleSurfaceNamesTheFilesItsCommandsEmbed holds the closure go list reports to name, beside each
// package, the files its non-test sources embed by name, a production input under testdata among
// them, a source the build's constraints leave out, and nothing a test embeds: the fixture is a module
// of its own whose command depends on one package that embeds, so the answer is the Go tool's and not
// a map a test wrote.
func TestCycleSurfaceNamesTheFilesItsCommandsEmbed(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const command = "./cmd/recipe"
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, command+"/main.go", "package main\n\nimport _ \"overgo/internal/model\"\n\nfunc main() {}\n")
	testcheck.WriteTextFile(t, root, "internal/model/wide.go", "//go:build never\n\npackage model\n")
	// Both sources import embed: the Go tool reads a directive only in a file that does, so a
	// test file without it would keep its embed out for the wrong reason.
	testcheck.WriteTextFile(t, root, "internal/model/catalog.go", "package model\n\nimport \"embed\"\n\n//go:embed architecture_profiles.json\nvar catalog []byte\n\n//go:embed webui\nvar webui embed.FS\n\n//go:embed assets/*.json\nvar assets embed.FS\n\n//go:embed all:private\nvar private embed.FS\n\n//go:embed testdata/profile.json\nvar profile []byte\n")
	testcheck.WriteTextFile(t, root, "internal/model/catalog_test.go", "package model\n\nimport _ \"embed\"\n\n//go:embed testdata/oracle.json\nvar oracle []byte\n")
	for _, name := range []string{"architecture_profiles.json", "testdata/profile.json", "testdata/oracle.json", "webui/composer.js", "webui/keep.js", "webui/space name.js", "webui/_ignored.js", "assets/old.json", "assets/keep.json", "assets/notes.md", "private/_kept.js", "notes.md"} {
		testcheck.WriteTextFile(t, root, "internal/model/"+name, "{}\n")
	}
	closure, err := CommandClosure(t.Context(), root, command)
	testcheck.NoError(t, err)
	for file, want := range map[string]bool{
		"internal/model/webui/composer.js":          true,
		"internal/model/catalog.go":                 true,
		"internal/model/wide.go":                    true,
		"kernels/cuda/ops.cu":                       true,
		"internal/model/architecture_profiles.json": true,
		"internal/model/testdata/profile.json":      true,
		"internal/model/testdata/oracle.json":       false,
		"internal/model/catalog_test.go":            false,
		"internal/model/gone_test.go":               false,
		"internal/model/notes.md":                   false,
		"docs/notes.md":                             false,
	} {
		if got := TouchesSurface(root, file, closure); got != want {
			t.Errorf("%s moves what a cycle measures = %t, want %t (closure %v)", file, got, want, closure)
		}
	}
	for _, change := range []struct{ name, old, next string }{
		{"delete", "webui/composer.js", ""},
		{"rename", "webui/keep.js", "webui/renamed.js"},
		{"glob deletion", "assets/old.json", ""},
	} {
		old := filepath.Join(root, "internal/model", change.old)
		if change.next == "" {
			err = os.Remove(old)
		} else {
			err = os.Rename(old, filepath.Join(root, "internal/model", change.next))
		}
		testcheck.NoError(t, err)
		closure = testcheck.Must(CommandClosure(t.Context(), root, command))(t)
		if !TouchesSurface(root, "internal/model/"+change.old, closure) {
			t.Errorf("%s of an embedded directory child was excluded", change.name)
		}
	}
}
