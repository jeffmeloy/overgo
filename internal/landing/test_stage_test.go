package landing

import (
	"os"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheTestStageRunsEveryPackage changes one package of a module whose other package has a failing test, and holds
// the test stage to refusing it: the stage runs every package and native go test chooses what to run again from its
// own cache, so no selection narrower than the module lets a broken package the change never touched pass.
func TestTheTestStageRunsEveryPackage(t *testing.T) {
	t.Parallel()
	fixture := newSliceFixture(t, map[string]string{
		"p/p.go":      "// Package p is a fixture.\npackage p\n",
		"q/q.go":      "// Package q is a fixture.\npackage q\n",
		"q/q_test.go": "package q\n\nimport \"testing\"\n\nfunc TestUntouched(t *testing.T) { t.Fatal(\"broken where the change never went\") }\n",
	})
	fixture.write("p/p.go", "// Package p is a fixture, changed.\npackage p\n")
	l := &landing{Options: Options{Repo: fixture.repo}, details: map[string]string{}}
	if err := l.test(t.Context()); err == nil || !strings.Contains(err.Error(), "fixture/q") {
		t.Fatalf("the test stage over a change to p ended as %v, want q's failing test to refuse it", err)
	}
}

// TestGoTestsKeepDefaultTimeout verifies SQA-591: goTests does not pass
// -timeout=0 so hung CPU tests time out under Go's default per-package timeout
// with goroutine stack traces instead of holding turns indefinitely.
func TestGoTestsKeepDefaultTimeout(t *testing.T) {
	t.Parallel()
	fixture := newSliceFixture(t, map[string]string{
		"p/p.go": "// Package p is a fixture.\npackage p\n",
		"p/p_test.go": `package p

import (
	"flag"
	"testing"
)

func TestTimeoutIsNotDisabled(t *testing.T) {
	if got := flag.Lookup("test.timeout").Value.String(); got == "0s" {
		t.Fatalf("test.timeout = %q; want Go default per-package timeout, not 0s", got)
	}
}
`,
	})
	l := &landing{Options: Options{Repo: fixture.repo}, details: map[string]string{}}
	if _, err := l.goTests(t.Context(), "test", []string{"./p"}); err != nil {
		t.Fatalf("goTests disabled per-package timeout: %v", err)
	}
}

// TestGoTestsReplayFromCacheAcrossSessionPATHAndTMPDIR verifies SQA-613:
// changing the invoking session's PATH, TMPDIR, GOTMPDIR, TEMP, and TMP does
// not bust Go's test cache for packages that read PATH or create t.TempDir().
func TestGoTestsReplayFromCacheAcrossSessionPATHAndTMPDIR(t *testing.T) {
	// Serial: mutates process PATH and temp-dir environment variables.
	fixture := newSliceFixture(t, map[string]string{
		"p/p.go": "// Package p is a fixture.\npackage p\n",
		"p/p_test.go": `package p

import (
	"os"
	"testing"
)

func TestReadsPathAndTempDir(t *testing.T) {
	if os.Getenv("PATH") == "" {
		t.Fatal("missing PATH")
	}
	_ = t.TempDir()
}
`,
	})
	origPath := os.Getenv("PATH")
	sep := string(os.PathListSeparator)
	setSessionEnv := func(extraPath, tmp string) {
		t.Setenv("PATH", extraPath+sep+origPath)
		t.Setenv("TMPDIR", tmp)
		t.Setenv("GOTMPDIR", tmp)
		t.Setenv("TEMP", tmp)
		t.Setenv("TMP", tmp)
	}
	l := &landing{Options: Options{Repo: fixture.repo}, details: map[string]string{}}
	setSessionEnv(t.TempDir(), t.TempDir())
	_ = testcheck.Must(l.goTests(t.Context(), "test", []string{"./p"}))(t)

	setSessionEnv(t.TempDir(), t.TempDir())
	second := testcheck.Must(l.goTests(t.Context(), "test", []string{"./p"}))(t)
	if ran := ranPackages(second); !strings.HasPrefix(ran, "ran 0 packages:") {
		t.Fatalf("second goTests run missed Go test cache across session PATH/TMPDIR change (ran=%q):\n%s", ran, second)
	}
}
