package landing

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// TestARealDataPassFollowsTheFilesItRead holds a pass that kept what it read of the data root to those paths alone
// (reads-key-real-data): it stands while another model is added beside the one it read, which changes the digest of
// the whole data root, and is owed once the file it read changes; a pass that kept no reads stands on the whole root's
// digest as before, owed by the added model. One new checkpoint had owed every kept pass, 6,136 of 6,392 on one digest.
func TestARealDataPassFollowsTheFilesItRead(t *testing.T) {
	// Serial: the data root is the test's own.
	data := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(data, "overgodb-store"), 0o700))
	read := filepath.Join(data, "models", "read", "model.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(read), 0o700))
	testcheck.NoError(t, os.WriteFile(read, []byte("weights"), 0o600))
	t.Setenv("OVERGO_DATA_ROOT", data)
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod":      "module fixture\n\ngo 1.26\n",
		"p/p.go":      "package p\n\n// Do does.\nfunc Do() int { return 1 }\n",
		"p/p_test.go": "//go:build modeltest\n\npackage p\n\nimport \"testing\"\n\nfunc TestReads(t *testing.T) { _ = Do() }\n\nfunc TestKept(t *testing.T) { _ = Do() }\n",
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	head := git("rev-parse", "HEAD")
	keyed, kept := plan.PassedTest("fixture/p", "TestReads"), plan.PassedTest("fixture/p", "TestKept")
	digest := testcheck.Must(plan.CurrentDataDigest())(t)
	testcheck.NoError(t, plan.RecordEachTestResult(root, map[string]plan.TestResult{
		keyed: {Commit: head, Lane: "models", DataDigest: digest, Ended: time.Now(), Reads: map[string]string{read: plan.DataReadDigest(read, testevidence.ContentDigest)}},
		kept:  {Commit: head, Lane: "models", DataDigest: digest, Ended: time.Now()},
	}))
	reach := plan.ExecutedReach{Commit: head, Machine: plan.MachineIdentity(), Functions: []string{"p/p.go Do"}}
	testcheck.NoError(t, plan.RecordTestReaches(root, map[string]plan.ExecutedReach{keyed: reach, kept: reach}))
	holds := func(key string) bool {
		t.Helper()
		standing := testcheck.Must(StandingResults(t.Context(), root, root, testcheck.Must(plan.ReadTestResults(root))(t)))(t)
		held, _ := standing("models", "./p", key)
		return held
	}
	if !holds(keyed) || !holds(kept) {
		t.Fatalf("with nothing changed the passes stand %t and %t; want both", holds(keyed), holds(kept))
	}
	added := filepath.Join(data, "checkpoints", "new", "model.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(added), 0o700))
	testcheck.NoError(t, os.WriteFile(added, []byte("another"), 0o600))
	if !holds(keyed) || holds(kept) {
		t.Fatalf("after a checkpoint was added beside it, the pass that kept its reads stands: %t, the one that kept none: %t; want true and false", holds(keyed), holds(kept))
	}
	testcheck.NoError(t, os.WriteFile(read, []byte("retrained weights"), 0o600))
	if holds(keyed) {
		t.Fatal("the pass stands though the model it read changed")
	}
}
