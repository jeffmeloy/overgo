package landing

import (
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/fsatomic"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestARealDataPassFollowsTheFilesItRead holds a pass that kept what it read of the data root to those paths alone
// (reads-key-real-data): it stands while another model is added beside the one it read, which changes the digest of
// the whole data root, and is owed once the file it read changes; a pass that kept no reads stands on the whole root's
// digest as before, owed by the added model. One new checkpoint had owed every kept pass, 6,136 of 6,392 on one digest.
// A program its test chose on the machine and noted (readnotes.Runtime) holds that pass the same way, and no other
// (SQA-938): FFmpeg was upgraded in place and every pass made with the old one stood.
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
		return standing("models", "./p", key).Holds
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
	program, notes := filepath.Join(t.TempDir(), "ffmpeg"), filepath.Join(t.TempDir(), "data-reads")
	testcheck.NoError(t, os.WriteFile(program, []byte("#!/bin/sh\n"), 0o700))
	testcheck.NoError(t, dataroot.StartReadNotes(notes, filepath.Dir(notes)))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	if chosen := readnotes.Runtime(program); chosen != program {
		t.Fatalf("a noted program is %s, want %s", chosen, program)
	}
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{
		kept: {Commit: head, Lane: "models", Ended: time.Now(), Reads: testcheck.Must(runtimeReads(notes))(t)},
	}))
	if !holds(keyed) || !holds(kept) {
		t.Fatalf("with its program as it was the pass that ran one stands: %t, the other: %t; want both", holds(kept), holds(keyed))
	}
	testcheck.NoError(t, os.WriteFile(program, []byte("#!/bin/sh\nexit 0\n"), 0o700))
	if !holds(keyed) || holds(kept) {
		t.Fatalf("after the program was replaced the pass that ran it stands: %t, the other: %t; want false and true", holds(kept), holds(keyed))
	}
	testcheck.NoError(t, os.WriteFile(read, []byte("retrained weights"), 0o600))
	if holds(keyed) {
		t.Fatal("the pass stands though the model it read changed")
	}
}

// TestAPassHoldsADataReadByItsSizeAndTime holds what a lane test read of the data root to each path's size and time
// (SQA-718): its content is read by neither the recording nor a check, a model of gigabytes as a file none may read
// alike, where each run had hashed hundreds of gigabytes of models, and each new process hashed them again; a path
// outside the data root's data, the test's scratch among it, is not kept; a recording under experiments is, as a model
// is (SQA-1034); a path looked at and not there is kept absent; and the digest moves with the file's time.
func TestAPassHoldsADataReadByItsSizeAndTime(t *testing.T) {
	t.Parallel()
	data := t.TempDir()
	model := filepath.Join(data, "models", "m", "model.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(model), 0o700))
	testcheck.NoError(t, os.WriteFile(model, []byte("weights"), 0o000))
	scratch := filepath.Join(data, "scratch", "link.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(scratch), 0o700))
	testcheck.NoError(t, os.WriteFile(scratch, []byte("scratch"), 0o600))
	recording := filepath.Join(data, "experiments", "h3", "reference.f32")
	testcheck.WriteTextFile(t, data, "experiments/h3/reference.f32", "recorded")
	absent := filepath.Join(data, "models", "absent", "config.json")
	testLog := filepath.Join(t.TempDir(), "test.log")
	testcheck.NoError(t, os.WriteFile(testLog, []byte("open "+model+"\nopen "+recording+"\nopen "+scratch+"\nstat "+absent+"\n"), 0o600))
	reads := testcheck.Must(dataReads(data, t.TempDir(), testLog))(t)
	if len(reads) != 3 || reads[absent] != "absent" || reads[recording] == "" || reads[model] == "" || strings.HasPrefix(reads[model], "unreadable") {
		t.Fatalf("the test kept %v; want the model by its size and time, though none may read it, the recording and the absent path, and not the scratch", reads)
	}
	later := time.Now().Add(time.Hour)
	testcheck.NoError(t, errors.Join(os.Chtimes(model, later, later), os.Remove(recording)))
	if again := testcheck.Must(dataReads(data, t.TempDir(), testLog))(t); again[model] == reads[model] || again[recording] == reads[recording] {
		t.Fatalf("the digests stayed %v once the model's time moved and the recording was removed", again)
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
		if !standing(lane, "./internal/p", key).Holds {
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
		return standing("models", "./p", key).Holds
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

// The fixture of TestAnUnprovenTestdataFileOwesOnlyThePackagesThatCanReadIt: package art's test TestIdentity reads its
// archive at testdata/identity.tar.gz and its reference at testdata/reference.json, and docs/verification/origins.json
// lists both; package roots walks docs/ by a name the census cannot follow, as storepolicy.CheckoutRoots does, so it
// may read that list and follow it; package user imports art and its test TestUser runs art's code, reading neither.
const (
	unprovenArt   = "package art\n\n// Unpack unpacks.\nfunc Unpack(s string) string { return s }\n"
	unprovenRoots = "package roots\n\nimport (\n\t\"io/fs\"\n\t\"path/filepath\"\n)\n\n// Roots lists the documents beneath docs.\n" +
		"func Roots(checkout string) (files []string, err error) {\n\terr = filepath.WalkDir(filepath.Join(checkout, \"docs\"), " +
		"func(path string, entry fs.DirEntry, err error) error {\n\t\tfiles = append(files, path)\n\t\treturn err\n\t})\n\treturn files, err\n}\n"
	unprovenUser = "package user\n\nimport \"fixture/internal/art\"\n\n// Use uses art.\nfunc Use(s string) string { return art.Unpack(s) }\n"
	unprovenList = "{\"files\": [\"internal/art/testdata/identity.tar.gz\", \"internal/art/testdata/reference.json\"]}\n"
)

// TestAnUnprovenTestdataFileOwesOnlyThePackagesThatCanReadIt holds the re-test (CurrentTestsAt) and the gate's lanes
// (discover) to what a change to a testdata file owes where the document census measures it but cannot prove its
// readers, because a manifest that lists it, docs/verification/origins.json, is read by a walk of docs the census cannot
// follow: its readers and the packages that may read it unbound (census.known), never every test whose binary links the
// package it lies beneath; and the census measures a tracked archive by name as it does any document
// (census-unbound-readers: over the 300 commits to d4e5ee82c, combine_sharegpt's identity and intake archives, an eval
// reference and a tensorstats jsonl owed 1,928 models-lane runs, 11.8 hours, none with a changed result, each through
// its package's closure). So a change to the archive or to the reference owes TestIdentity, which reads it, and roots'
// TestRoots, which may read it through the list, not TestUser, which only ran art's code.
func TestAnUnprovenTestdataFileOwesOnlyThePackagesThatCanReadIt(t *testing.T) {
	// Serial: the data root is set to one of the test's own.
	t.Setenv("OVERGO_DATA_ROOT", t.TempDir())
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	cudaTest := func(pkg, body string) string {
		return "//go:build cudatest\n\npackage " + pkg + "\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n" + body + "\n\nvar _ = os.ReadFile\n"
	}
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", "internal/art/art.go": unprovenArt,
		"internal/art/art_cuda_test.go": cudaTest("art", "func TestIdentity(t *testing.T) {\n\t_, _ = os.ReadFile(\"testdata/identity.tar.gz\")\n"+
			"\t_, _ = os.ReadFile(\"testdata/reference.json\")\n\t_ = Unpack(\"\")\n}"),
		"internal/art/testdata/identity.tar.gz": "\x1f\x8b\x08\x00", "internal/art/testdata/reference.json": "{\"loss\": 1}\n",
		"docs/verification/origins.json":    unprovenList,
		"internal/roots/roots.go":           unprovenRoots,
		"internal/roots/roots_cuda_test.go": cudaTest("roots", "func TestRoots(t *testing.T) { _, _ = Roots(\".\") }"),
		"internal/user/user.go":             unprovenUser,
		"internal/user/user_cuda_test.go":   cudaTest("user", "func TestUser(t *testing.T) { _ = Use(\"\") }"),
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
	// executed are the tests by package directory, each with the functions its pass executed.
	executed := map[string]map[string][]string{
		"internal/art":   {"TestIdentity": {"internal/art/art.go Unpack"}},
		"internal/roots": {"TestRoots": {"internal/roots/roots.go Roots"}},
		"internal/user":  {"TestUser": {"internal/user/user.go Use", "internal/art/art.go Unpack"}},
	}
	key := func(directory, test string) string { return plan.PassedTest("fixture/"+directory, test) }
	for directory, tests := range executed {
		for test, functions := range tests {
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key(directory, test): {Commit: base, Lane: "cuda", DataDigest: digest, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{key(directory, test): {Functions: functions, Commit: base, Machine: machine}}))
		}
	}
	cuda := lane{name: "cuda", tags: cudaTag, packages: []string{"./internal/art", "./internal/roots", "./internal/user"}}
	for _, row := range []struct {
		name  string
		edits map[string]string
		owed  []string
		lane  []string
	}{
		{name: "nothing"},
		{name: "an archive a listed manifest names", edits: map[string]string{"internal/art/testdata/identity.tar.gz": "\x1f\x8b\x08\x01"},
			owed: []string{"TestIdentity", "TestRoots"}, lane: []string{"./internal/art", "./internal/roots"}},
		{name: "a reference a listed manifest names", edits: map[string]string{"internal/art/testdata/reference.json": "{\"loss\": 2}\n"},
			owed: []string{"TestIdentity", "TestRoots"}, lane: []string{"./internal/art", "./internal/roots"}},
	} {
		t.Run(row.name, func(t *testing.T) {
			t.Cleanup(func() {
				git("checkout", "-q", "--", ".")
			})
			for _, path := range slices.Sorted(maps.Keys(row.edits)) {
				testcheck.WriteTextFile(t, root, path, row.edits[path])
			}
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
			var owed []string
			for directory, tests := range executed {
				for test := range tests {
					if !current("cuda", "./"+directory, key(directory, test)) {
						owed = append(owed, test)
					}
				}
			}
			if slices.Sort(owed); !slices.Equal(owed, row.owed) {
				t.Errorf("the re-test owes %v; want %v", owed, row.owed)
			}
			reached := testcheck.Must(discover(root, nil, cuda))(t)(cuda, slices.Sorted(maps.Keys(row.edits)))
			if got := reached.packages; !slices.Equal(got, row.lane) && len(got)+len(row.lane) > 0 {
				t.Errorf("the gate's lane runs %v for the change (%s); want %v", got, reached.by, row.lane)
			}
		})
	}
}

// TestLegacyReadRequiresAnUnchangedFile holds the credit of a read kept by its size and modification time, as passes
// kept before a read named its file's version are, to a file that has not changed since the test that read it began.
//   - a file that stood well before the test ended keeps its credit, and a pass that says no time it ended has none
//   - a file rewritten to the same size and modification time after the test ended loses it, though the kernel dates
//     the rewrite by its coarse clock, behind the clock the test's end was read from: compared bare, the rewrite read as
//     made before the test ended, and this test refused a landing whenever a tick fell between its first two lines
//     (2026-12-22). The coarse clock is waited past the file's own change first, so the rewrite is dated by it.
func TestLegacyReadRequiresAnUnchangedFile(t *testing.T) {
	directory := t.TempDir()
	path := filepath.Join(directory, "model")
	testcheck.NoError(t, os.WriteFile(path, []byte("old"), 0600))
	info := testcheck.Must(os.Stat(path))(t)
	held := fmt.Sprintf("file:%d:%d", info.Size(), info.ModTime().UnixNano())
	pass := plan.TestResult{Reads: map[string]string{path: held}, Ended: time.Now().Add(time.Hour)}
	current := matchingData(nil).holds
	if !current(pass) {
		t.Fatal("stamp upgrade lost an unchanged input")
	}
	undated := pass
	undated.Ended = time.Time{}
	if current(undated) {
		t.Fatal("a legacy file without an observation date kept credit")
	}
	// A file made anew is dated by the coarse clock alone, where one read since its last change may be dated finely.
	for beside := filepath.Join(directory, "beside"); ; {
		testcheck.NoError(t, os.WriteFile(beside, nil, 0600))
		if fsatomic.ChangedAt(testcheck.Must(os.Stat(beside))(t)).After(fsatomic.ChangedAt(info)) {
			break
		}
		testcheck.NoError(t, os.Remove(beside))
	}
	pass.Ended = time.Now()
	testcheck.NoError(t, os.WriteFile(path, []byte("new"), 0600))
	testcheck.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
	if matchingData(nil).holds(pass) {
		t.Fatal("same-stat edit inherited legacy credit")
	}
}
