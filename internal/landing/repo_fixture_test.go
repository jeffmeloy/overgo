package landing

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// repoFixture is a committed module a landing's stages run in.
type repoFixture struct {
	t    *testing.T
	repo string
}

// newRepoFixture commits a module holding stub and a document.
func newRepoFixture(t *testing.T, stub map[string]string) *repoFixture {
	t.Helper()
	fixture := &repoFixture{t: t, repo: t.TempDir()}
	fixture.write("go.mod", "module fixture\n\ngo 1.26\n")
	fixture.write("docs/readme.md", "fixture\n")
	for name, content := range stub {
		fixture.write(name, content)
	}
	fixture.git("init", "-q")
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "fixture")
	return fixture
}

// approves is the owner's approval of exactly what the fixture's plan file changes of the scope its HEAD's holds, so a
// test of anything else about a landing is not stopped for it (TestALandingRejectsUnauthorizedScopeChanges).
func (f *repoFixture) approves() plan.Approvals {
	f.t.Helper()
	held := testcheck.Must(plan.Parse([]byte(f.git("show", "HEAD:"+plan.Path))))(f.t)
	changes := plan.ScopeChanges(held, testcheck.Must(plan.Load(f.planPath()))(f.t))
	name := filepath.Join(f.t.TempDir(), "approvals")
	testcheck.NoError(f.t, os.WriteFile(name, []byte(plan.ScopeDigest(changes)+"\n"), 0o600))
	return plan.Approvals{Path: name, Owner: uint32(os.Getuid())}
}

func (f *repoFixture) write(name, content string) {
	f.t.Helper()
	writeModule(f.t, f.repo, map[string]string{name: content})
}

func (f *repoFixture) git(arguments ...string) string {
	f.t.Helper()
	command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
	command.Dir = f.repo
	output, err := command.CombinedOutput()
	if err != nil {
		f.t.Fatalf("git %v: %v: %s", arguments, err, output)
	}
	return strings.TrimSpace(string(output))
}
