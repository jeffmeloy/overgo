package repoanalysis

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestWorkflowsMatchLinuxCGOBuild holds the GitHub workflows to the build the tree has, Linux with cgo (SQA-726): no
// job turns cgo off, which leaves internal/cuda/dynlib out of every build, or runs on Windows, which the tree no longer
// builds for, nor names a Windows archive or PowerShell; the release publishes the archive cmd/release names
// (releaseArchiveName, overgo-v<version>-linux-amd64.zip). Every workflow had failed at internal/cuda/dynlib. The test
// and release workflows run validate -tests over the whole tree, which runs the whole-tree tests beside the host suite:
// CI had vetted those alone (SQA-729).
func TestWorkflowsMatchLinuxCGOBuild(t *testing.T) {
	t.Parallel()
	workflows := testcheck.Must(filepath.Glob(filepath.Join(checkoutRoot, ".github", "workflows", "*.yml")))(t)
	if len(workflows) == 0 {
		t.Fatal("no workflow is found")
	}
	for _, workflow := range workflows {
		text := string(testcheck.Must(os.ReadFile(workflow))(t))
		for _, refused := range []string{`CGO_ENABLED: "0"`, "CGO_ENABLED=0", "windows-latest", "windows-amd64", "shell: pwsh"} {
			if strings.Contains(text, refused) {
				t.Errorf("%s holds %q: the tree builds for Linux with cgo", filepath.Base(workflow), refused)
			}
		}
	}
	for _, name := range []string{"test.yml", "release.yml"} {
		text := string(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, ".github", "workflows", name)))(t))
		if !strings.Contains(text, "run: go run ./cmd/validate -tests ./...\n") {
			t.Errorf("%s does not run validate -tests over the whole tree, which runs the whole-tree tests", name)
		}
	}
	release := string(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, ".github", "workflows", "release.yml")))(t))
	archive := string(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, "cmd", "release", "main.go")))(t))
	if !strings.Contains(archive, `"-linux-amd64.zip"`) || !strings.Contains(release, "-linux-amd64.zip") {
		t.Error("the release workflow does not publish the linux-amd64 archive cmd/release names")
	}
}
