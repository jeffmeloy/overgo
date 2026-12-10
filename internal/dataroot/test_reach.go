package dataroot

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/envsetting"
)

// liveRoot is the data root this process was started with: in a test binary, the live one, which the tests' own
// fixture roots, set by t.Setenv, never are.
var liveRoot = envsetting.Neutral(Env, "says which data root is the live one, which an untagged test may not open; it changes no result")

// testReach refuses the live data root to a test that is no real-data test, as the card refuses a test without its
// lane's switch (driver.hostTestReach): a test binary built without the cycle's tags (RealDataTests) opens only a data
// root of its own fixture's, never the one it was started with where that is no fixture under the temporary directory,
// as the root a test hands a child process it starts is (the training command's stand-in, cmd/train). A test that read the real data untagged ran in every
// commit's test stage, loading models of gigabytes there, and the gate kept its pass by a record of the readers that
// four helpers alone wrote (SQA-707). A program that is no test is not refused.
func testReach(base string) error {
	if !testing.Testing() || RealDataTests || liveRoot == "" || !sameDirectory(base, liveRoot) || within(liveRoot, os.TempDir()) {
		return nil
	}
	return fmt.Errorf("dataroot: a test built without the real-data tags opened the live data root %s; tag a test that reads the real data //go:build modeltest, which the cycle's lanes run after the commit, or give it a fixture's root (overgodbtest.DataRoot)", base)
}

// Admit refuses base to a test built without the real-data tags where it is the live data root (testReach), for a
// reader that takes the root from the environment and not through OpenBase: the data digest, the gate's temporary
// folder and a lane test's data reads had read the live root from untagged tests (SQA-725).
func Admit(base string) error { return testReach(base) }

// sameDirectory says a and b name one directory, each by its real path where it has one.
func sameDirectory(a, b string) bool { return realPath(a) == realPath(b) }

// within says path is dir or under it, each by its real path where it has one.
func within(path, dir string) bool {
	relative, err := filepath.Rel(realPath(dir), realPath(path))
	return err == nil && relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator))
}

// realPath is name with its links resolved, where it has a real path, and cleaned.
func realPath(name string) string {
	if resolved, err := filepath.EvalSymlinks(name); err == nil {
		return resolved
	}
	return filepath.Clean(name)
}
