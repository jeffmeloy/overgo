package repoanalysis

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestEveryLauncherBuildsWithTheModulesToolchain verifies that go.mod pins one
// explicit Go toolchain, every launcher and Colab bootstrap script reads that
// toolchain from go.mod instead of hardcoding a separate Go version, and the
// tokenizer keeps only one Unicode delta for the pinned toolchain.
func TestEveryLauncherBuildsWithTheModulesToolchain(t *testing.T) {
	t.Parallel()
	goMod := string(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, "go.mod")))(t))
	toolchain := ""
	for line := range strings.Lines(goMod) {
		fields := strings.Fields(line)
		if len(fields) == 2 && fields[0] == "toolchain" {
			toolchain = fields[1]
			break
		}
	}
	if !strings.HasPrefix(toolchain, "go1.") {
		t.Fatalf("go.mod declares toolchain %q, want an explicit pinned go1.X.Y toolchain", toolchain)
	}

	for _, rel := range []string{"colab/bootstrap.sh", "overgo_gui.sh", "overgo_gui.bat"} {
		body := string(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, filepath.FromSlash(rel))))(t))
		if !strings.Contains(body, "go.mod") || !strings.Contains(body, "toolchain") || !strings.Contains(body, "GOTOOLCHAIN") {
			t.Errorf("%s must read toolchain from go.mod and set GOTOOLCHAIN", rel)
		}
		if strings.Contains(body, "1.26.2") {
			t.Errorf("%s still hardcodes Go version 1.26.2 instead of reading go.mod", rel)
		}
	}

	delta := string(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, "internal", "tokenizer", "hf_unicode_delta.go")))(t))
	if strings.Contains(delta, "hfUnicodeDelta") {
		t.Errorf("internal/tokenizer/hf_unicode_delta.go still carries a second Go 1.26 Unicode delta alongside hfUnicodeExclude")
	}
	if !strings.Contains(delta, "hfUnicodeExcludeL") {
		t.Errorf("internal/tokenizer/hf_unicode_delta.go missing Unicode exclusion delta")
	}
}
