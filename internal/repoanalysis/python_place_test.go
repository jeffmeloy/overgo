package repoanalysis

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

const (
	// pythonSuffix ends the name of a Python file.
	pythonSuffix = ".py"
	// pythonPlace holds untracked scripts that capture golden references.
	pythonPlace = "scripts/python_golden_references/"
	// recordedEulerSource is the exact upstream capture that the Euler fixture
	// identifies by SHA-256 and reads as provenance data.
	recordedEulerSource = "internal/routedlm/testdata/sensenova_euler_step_oracle.py"
)

// pythonPathspecs select every Python file, wherever it is.
var pythonPathspecs = []string{"*" + pythonSuffix}

// recorderSources pins recovered source bytes independently of the captures.
// Only the MOSS recording already carried its recorder's digest.
var recorderSources = map[string]string{
	"internal/composition/testdata/record_moss_donor_requests.py": "2f7a4feaeb9a241d914e3d9311f5a6325c3e541dd0fe65ccd7169493d683cb3d",
	"internal/inference/testdata/record_qwen4_ngram.py":           "ae41b66049f0a8e3692c6162fc95cd91e44ab26e2c46b17a5214a48f3554f318",
	"internal/curation/testdata/record_m2.py":                     "fe83093cd56266f00468a3ff857d414b63e814d6e44156c42f51c313a2b8681f",
	"internal/curation/testdata/record_split_families.py":         "091bafc4d5e30942667c15635eaf67413fc2bba55ef9500ece5d59f71815bcaa",
	"internal/curation/testdata/pack.py":                          "6657a2bde7c35fc41af99ff5a4688400f5ab7cdc01177c37d8f209854dba7eb0",
}

// TestRecorderSourcesMatchTheirDigests checks the exact bytes cited by the fixture origins.
func TestRecorderSourcesMatchTheirDigests(t *testing.T) {
	t.Parallel()
	origins := string(testcheck.Must(os.ReadFile("../../docs/verification/test-data-origins.json"))(t))
	for path, digest := range recorderSources {
		data := testcheck.Must(os.ReadFile(filepath.Join("../..", path)))(t)
		if fmt.Sprintf("%x", sha256.Sum256(data)) != digest || !strings.Contains(origins, path+" (sha256 "+digest+")") {
			t.Errorf("%s must match the source cited in test-data-origins.json at %s", path, digest)
		}
	}
}

// validatePythonPlace keeps only non-executable, pinned fixture sources in the tracked tree.
func validatePythonPlace(ctx context.Context, root string) error {
	scripts, err := checkoutFiles(ctx, root, pythonPathspecs)
	if err != nil {
		return err
	}
	var findings []error
	for _, script := range scripts {
		if script == recordedEulerSource || recorderSources[script] != "" {
			info, err := os.Lstat(filepath.Join(root, script))
			if err != nil {
				return err
			}
			if !info.Mode().IsRegular() || info.Mode()&0o111 != 0 {
				findings = append(findings, fmt.Errorf("python file %s must be a non-executable regular fixture", script))
			}
			continue
		}
		findings = append(findings, fmt.Errorf("python file %s is tracked, or would be if added: the one place for Python is %s, which git ignores; move it there, or write the tool in Go", script, pythonPlace))
	}
	return errors.Join(findings...)
}

// TestPythonLivesOnlyInItsIgnoredPlace refuses tracked or trackable Python
// outside the digest-checked fixture sources.
func TestPythonLivesOnlyInItsIgnoredPlace(t *testing.T) {
	t.Parallel()
	testcheck.NoError(t, validatePythonPlace(t.Context(), "../.."))
	root := t.TempDir()
	git := func(arguments ...string) {
		t.Helper()
		command := exec.CommandContext(t.Context(), "git", append([]string{"-C", root}, arguments...)...)
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %s: %v: %s", strings.Join(arguments, " "), err, output)
		}
	}
	write := func(name, content string) {
		testcheck.WriteTextFile(t, root, name, content, 0o600)
	}
	git("init", "--quiet")
	write(".gitignore", "/"+pythonPlace+"\n")
	write(pythonPlace+"golden.py", "print('a golden reference')\n")
	write("internal/model/model.go", "package model\n")
	if err := validatePythonPlace(t.Context(), root); err != nil {
		t.Fatalf("a script in the ignored place was refused: %v", err)
	}
	write("internal/model/testdata/golden.py", "print('tracked')\n")
	write(recordedEulerSource, "# The verified fixture source.\n")
	git("add", "internal/model/testdata/golden.py", recordedEulerSource)
	write("tools/stray.py", "print('not yet added')\n")
	err := validatePythonPlace(t.Context(), root)
	if err == nil {
		t.Fatal("a tracked script and an untracked one outside the ignored place both passed")
	}
	for _, refused := range []string{"internal/model/testdata/golden.py", "tools/stray.py"} {
		if !strings.Contains(err.Error(), "python file "+refused+" ") {
			t.Errorf("%s was not refused: %v", refused, err)
		}
	}
	for _, admitted := range []string{pythonPlace + "golden.py", recordedEulerSource} {
		if strings.Contains(err.Error(), admitted) {
			t.Errorf("the allowed source %s was refused: %v", admitted, err)
		}
	}
	testcheck.NoError(t, os.Chmod(filepath.Join(root, recordedEulerSource), 0o700))
	if err := validatePythonPlace(t.Context(), root); err == nil || !strings.Contains(err.Error(), recordedEulerSource) {
		t.Fatal("an executable fixture was admitted")
	}
}
