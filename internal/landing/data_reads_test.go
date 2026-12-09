package landing

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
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
		keyed: {Commit: head, Lane: "models", DataDigest: digest, Ended: time.Now(), Reads: map[string]string{read: plan.DataReadDigest(read)}},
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

// TestAPassHoldsADataReadByItsSizeAndTime holds what a lane test read of the data root to each path's size and time
// (SQA-718): its content is read by neither the recording nor a check, a model of gigabytes as a file none may read
// alike, where each run had hashed hundreds of gigabytes of models, and each new process hashed them again; a path
// outside the data root's data, the test's scratch among it, is not kept; a path looked at and not there is kept
// absent; and the digest moves with the file's time.
func TestAPassHoldsADataReadByItsSizeAndTime(t *testing.T) {
	t.Parallel()
	data := t.TempDir()
	model := filepath.Join(data, "models", "m", "model.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(model), 0o700))
	testcheck.NoError(t, os.WriteFile(model, []byte("weights"), 0o000))
	scratch := filepath.Join(data, "scratch", "link.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(scratch), 0o700))
	testcheck.NoError(t, os.WriteFile(scratch, []byte("scratch"), 0o600))
	absent := filepath.Join(data, "models", "absent", "config.json")
	testLog := filepath.Join(t.TempDir(), "test.log")
	testcheck.NoError(t, os.WriteFile(testLog, []byte("open "+model+"\nopen "+scratch+"\nstat "+absent+"\n"), 0o600))
	reads := testcheck.Must(dataReads(data, t.TempDir(), testLog))(t)
	if len(reads) != 2 || reads[absent] != "absent" || reads[model] == "" || strings.HasPrefix(reads[model], "unreadable") {
		t.Fatalf("the test kept %v; want the model by its size and time, though none may read it, and the absent path, and not the scratch", reads)
	}
	later := time.Now().Add(time.Hour)
	testcheck.NoError(t, os.Chtimes(model, later, later))
	if again := testcheck.Must(dataReads(data, t.TempDir(), testLog))(t); again[model] == reads[model] {
		t.Fatalf("the model's digest stayed %s once its time moved", reads[model])
	}
}
