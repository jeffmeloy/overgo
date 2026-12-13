package dataroot

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/envsetting"
)

// liveRoot is the data root this process was started with: in a test binary, the live one, which the tests' own
// fixture roots, set by t.Setenv, never are.
var liveRoot = envsetting.Neutral(Env, "says which data root is the live one, which an untagged test may not open; it changes no result")

// withheldStore is the store a test binary built with the real-data tags holds for the live data root (reach), beside
// the live root's folders, which it reads by name: a path no system call opens or creates, its first byte NUL, and its
// text the reason, so a test that opens it, or makes a store under it, fails saying why, and no test reads or writes the
// live store (store-pins/no-live-path).
const withheldStore = "\x00the live store is withheld from test binaries: read a model by name (modeltest) and keep a store of the test's own (overgodbtest, activated)"

// ErrLiveRootRefused is reach's refusal of the live data root to a test binary built without the real-data tags, which
// such a binary holds as no data root where it may run without one (Held).
var ErrLiveRootRefused = errors.New("dataroot: a test built without the real-data tags opened the live data root")

// reach is roots as this process may hold them. A program that is no test holds the root it opens whole, as does a
// test binary any root but the one it was started with (live), and that one too where it is a fixture under the
// temporary directory, as the root a test hands a child process it starts is (the training command's stand-in,
// cmd/train). The live root itself a test binary built with the real-data tags (realData) holds with its store withheld
// (withheldStore), its models, checkpoints, datasets and references where they lie, and one built without them not at
// all, as the card refuses a test without its lane's switch (driver.hostTestReach): a test that read the real data
// untagged ran in every commit's test stage, loading models of gigabytes there (SQA-707), and tests that read the live
// store did so through holes a syntax rule over their files could not see (store-pins/no-live-path).
func reach(roots Roots, testBinary, realData bool, live string) (Roots, error) {
	base := filepath.Dir(roots.Store)
	if !testBinary || live == "" {
		return roots, nil
	}
	same, err := sameDirectory(base, live)
	if err != nil || !same {
		return roots, err
	}
	if fixture, err := within(live, os.TempDir()); fixture || err != nil {
		return roots, err
	}
	if !realData {
		return Roots{}, fmt.Errorf("%w %s; tag a test that reads the real data //go:build modeltest, which the cycle's lanes run after the commit, or give it a fixture's root (overgodbtest.DataRoot)", ErrLiveRootRefused, base)
	}
	roots.Store = filepath.Join(base, withheldStore)
	return roots, nil
}

// testReach refuses the live data root to a test that is no real-data test (reach).
func testReach(base string) error {
	_, err := reach(ForBase(base), testing.Testing(), RealDataTests, liveRoot)
	return err
}

// Admit refuses base to a test built without the real-data tags where it is the live data root (testReach), for a
// reader that takes the root from the environment and not through OpenBase: the data digest, the gate's temporary
// folder and a lane test's data reads had read the live root from untagged tests (SQA-725).
func Admit(base string) error { return testReach(base) }

// sameDirectory says a and b name one directory, each by its real path where it has one.
func sameDirectory(a, b string) (bool, error) {
	realA, errA := realPath(a)
	realB, errB := realPath(b)
	return realA == realB, errors.Join(errA, errB)
}

// within says path is dir or under it, each by its real path where it has one.
func within(path, dir string) (bool, error) {
	realDir, errDir := realPath(dir)
	realName, errName := realPath(path)
	if err := errors.Join(errDir, errName); err != nil {
		return false, err
	}
	relative, err := filepath.Rel(realDir, realName)
	if err != nil {
		return false, err
	}
	return relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator)), nil
}

// realPath is name with its links resolved, where it has a real path, and cleaned; one that cannot be resolved
// otherwise is an error.
func realPath(name string) (string, error) {
	resolved, err := filepath.EvalSymlinks(name)
	if errors.Is(err, fs.ErrNotExist) {
		return filepath.Clean(name), nil // a path nothing holds yet is its own spelling
	}
	return resolved, err
}
