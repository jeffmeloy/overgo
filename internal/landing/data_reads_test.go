package landing

import (
	"io"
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
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{
		keyed: {Commit: head, Lane: "models", DataDigest: digest, Ended: time.Now(), Reads: map[string]string{read: plan.DataReadDigest(read)}},
		kept:  {Commit: head, Lane: "models", DataDigest: digest, Ended: time.Now()},
	}))
	reach := plan.ExecutedReach{Commit: head, Machine: plan.MachineIdentity(), Functions: []string{"p/p.go Do"}}
	testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{keyed: reach, kept: reach}))
	holds := func(key string) bool {
		t.Helper()
		standing := testcheck.Must(StandingResults(t.Context(), root, trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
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

// TestAPassBarredFromDataReadsNone holds the result of every test that cannot open the live data root, one built
// without the cycle's tags (plan.BarredFromData), to reading none of it (SQA-744): the gate's host and web UI passes, a
// run like a landing's built untagged, and a cuda lane test that starts a process keep empty reads, kept as such, and no
// digest of the whole root, and a file written under the data root leaves each current. They had kept the whole root's
// digest, and a reference image written there ran all 172 browser tests again, 2 min 20 s of a 3 min 36 s gate.
func TestAPassBarredFromDataReadsNone(t *testing.T) {
	// Serial: the data root is the test's own.
	data := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(data, "overgodb-store"), 0o700))
	t.Setenv("OVERGO_DATA_ROOT", data)
	ctx := withLanes(t.Context(), []lane{{name: "webui", packages: []string{"./internal/p"}, command: []string{"test", "-json"},
		environment: []string{"OVERGO_WEBUI_LANE=1"}, testPrefix: "TestWebUIBrowser", gateOnly: true}})
	starts := "if err := exec.Command(\"git\", \"--version\").Run(); err != nil {\n\t\tt.Fatal(err)\n\t}\n"
	source := func(answer string) string { return "package p\n\nfunc a() string { return \"" + answer + "\" }\n" }
	fixture := newCheckedFixture(t, map[string]string{
		"internal/p/p.go":         source("base"),
		"internal/p/p_test.go":    "package p\n\nimport \"testing\"\n\nfunc TestHost(t *testing.T) { _ = a() }\n",
		"internal/p/page_test.go": "package p\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n)\n\nfunc TestWebUIBrowserPage(t *testing.T) {\n\tif os.Getenv(\"OVERGO_WEBUI_LANE\") != \"1\" {\n\t\tt.Skip(\"a browser test runs in its lane\")\n\t}\n\t" + starts + "}\n",
		"internal/p/card_test.go": "//go:build cudatest\n\npackage p\n\nimport (\n\t\"os/exec\"\n\t\"testing\"\n)\n\nfunc TestCardSpawns(t *testing.T) {\n\t" + starts + "}\n",
	}, shippedCheck)
	fixture.write("internal/p/p.go", source("shipped"))
	var said strings.Builder
	if _, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do", Log: &said,
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")}); err != nil {
		t.Fatalf("the landing was refused: %v\n%s", err, said.String())
	}
	host, browser := plan.PassedTest("fixture/internal/p", "TestHost"), plan.PassedTest("fixture/internal/p", "TestWebUIBrowserPage")
	readsNone := func(stage, key string) {
		t.Helper()
		result, kept := testcheck.Must(plan.ReadTestResults(trunkAt(t, fixture.repo)))(t)[key]
		if !kept || result.Reads == nil || len(result.Reads) != 0 || result.DataDigest != "" {
			t.Errorf("%s kept %s as %+v; want empty reads and no digest of the data root", stage, key, result)
		}
	}
	readsNone("the gate", host)
	readsNone("the gate's web UI lane", browser)
	testcheck.WriteTextFile(t, filepath.Join(data, "references", "wan"), "frame.png", "a new reference")
	standing := testcheck.Must(StandingResults(ctx, fixture.repo, trunkAt(t, fixture.repo), testcheck.Must(plan.ReadTestResults(trunkAt(t, fixture.repo)))(t)))(t)
	for lane, key := range map[string]string{"": host, "webui": browser} {
		if held, _ := standing(lane, "./internal/p", key); !held {
			t.Errorf("%s is owed a rerun once a file was written under the data root it cannot read", key)
		}
	}
	_, err := RunLikeLanding(ctx, RunLikeOptions{Repo: fixture.repo, Packages: []string{"./internal/p"}, Log: io.Discard})
	testcheck.NoError(t, err)
	readsNone("a run like a landing's", host)
	cuda := CycleLane{Name: "cuda", Command: []string{"test", "-count=1"}, Tags: "cudatest"}
	tested, err := RunLaneTest(ctx, LaneTest{Root: fixture.repo, Module: "fixture", Scratch: t.TempDir(), Lane: cuda,
		Package: "./internal/p", Test: "TestCardSpawns", Spawns: true, Reads: true})
	testcheck.NoError(t, err)
	if tested.Reads == nil || len(tested.Reads) != 0 {
		t.Errorf("the cuda lane's test that starts a process kept the reads %v; want none, an empty map", tested.Reads)
	}
}

// TestAStatOnlyDirectoryHoldsByExistence holds a folder of the data root that a test only looked at (stat, lstat), as
// the folders on the way to a model's file are, to being a folder, and one it opened to its listing, as go test's cache
// keys a test on what it read (SQA-745): a model added beside the one a pass read leaves the pass current, though it
// looked at the models folder; a file added to a folder it listed owes it a rerun, and the listing back as it was holds
// again; and a folder it looked at that is a file now owes it one. The models folder had been held by its listing, and
// any model added beside theirs owed 318 of 462 real-model tests a rerun.
func TestAStatOnlyDirectoryHoldsByExistence(t *testing.T) {
	// Serial: the data root is the test's own.
	data := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(data, "overgodb-store"), 0o700))
	models, listed, looked := filepath.Join(data, "models"), filepath.Join(data, "datasets", "listed"), filepath.Join(data, "references", "looked")
	model := filepath.Join(models, "read", "model.bin")
	testcheck.WriteTextFile(t, filepath.Dir(model), filepath.Base(model), "weights")
	testcheck.WriteTextFile(t, listed, "rows.jsonl", "{}\n")
	testcheck.NoError(t, os.MkdirAll(looked, 0o700))
	testLog := filepath.Join(t.TempDir(), "test.log")
	testcheck.WriteTextFile(t, filepath.Dir(testLog), filepath.Base(testLog), "stat "+models+"\nstat "+filepath.Dir(model)+"\nopen "+model+"\nopen "+listed+"\nstat "+looked+"\n")
	t.Setenv("OVERGO_DATA_ROOT", data)
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod":      "module fixture\n\ngo 1.26\n",
		"p/p.go":      "package p\n\n// Do does.\nfunc Do() int { return 1 }\n",
		"p/p_test.go": "//go:build modeltest\n\npackage p\n\nimport \"testing\"\n\nfunc TestReads(t *testing.T) { _ = Do() }\n",
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	head, key := git("rev-parse", "HEAD"), plan.PassedTest("fixture/p", "TestReads")
	reads := testcheck.Must(dataReads(data, t.TempDir(), testLog))(t)
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key: {Commit: head, Lane: "models", Ended: time.Now(), Reads: reads}}))
	testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{key: {Commit: head, Machine: plan.MachineIdentity(), Functions: []string{"p/p.go Do"}}}))
	holds := func() bool {
		t.Helper()
		standing := testcheck.Must(StandingResults(t.Context(), root, trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
		held, _ := standing("models", "./p", key)
		return held
	}
	if !holds() {
		t.Fatalf("with nothing changed the pass, which kept %v, is owed a rerun", reads)
	}
	testcheck.WriteTextFile(t, filepath.Join(models, "other"), "model.bin", "another model")
	if !holds() {
		t.Errorf("a model added beside the one the pass read owes it a rerun; it kept %v", reads)
	}
	added := filepath.Join(listed, "more.jsonl")
	testcheck.WriteTextFile(t, listed, filepath.Base(added), "{}\n")
	if holds() {
		t.Errorf("a file added to a folder the pass listed leaves it current; it kept %v", reads)
	}
	testcheck.NoError(t, os.Remove(added))
	if !holds() {
		t.Errorf("the listed folder as it was owes the pass a rerun; it kept %v", reads)
	}
	testcheck.NoError(t, os.Remove(looked))
	testcheck.WriteTextFile(t, filepath.Dir(looked), filepath.Base(looked), "no folder now")
	if holds() {
		t.Errorf("a folder the pass looked at is a file now, and the pass is current; it kept %v", reads)
	}
}
