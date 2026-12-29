package plan

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// spawnFixture is a checkout of module overgo at root, committed as code says, whose record of what each test executed
// trunk holds, and commit, which writes each file given and commits it, naming the commit it makes.
func spawnFixture(t *testing.T, code map[string]string) (root string, trunk processlock.Trunk, commit func(message string, edits map[string]string) string) {
	t.Helper()
	root = t.TempDir()
	git(t, root, "init", "-q")
	git(t, root, "config", "user.email", "overgo@example.invalid")
	git(t, root, "config", "user.name", "Overgo Test")
	git(t, root, "config", "commit.gpgsign", "false")
	commit = func(message string, edits map[string]string) string {
		t.Helper()
		for name, content := range edits {
			testcheck.WriteTextFile(t, root, name, content)
		}
		git(t, root, "add", "-A")
		git(t, root, "commit", "-q", "-m", message)
		return git(t, root, "rev-parse", "HEAD")
	}
	base := maps.Clone(code)
	base[".gitignore"] = processlock.StateDirectory + "/\n"
	commit("base", base)
	return root, testcheck.Must(processlock.TrunkOf(t.Context(), root))(t), commit
}

// TestATestThatStopsSpawningIsReadAgain holds a kept mark that a test starts a process to the code that decides it
// (SQA-712, SQA-814): the mark stands, so the test runs without the coverage its process's code would waste, while
// nothing changed since its probe in the test's package or in a package the probe executed code in, an edit to notes
// or to code the probe never ran among the nothing; an edit to the code the probe ran, or to the test's package, as a
// test moved into its own process, reads it anew. Where the probe executed nothing it could read, as a child that left
// no counters, what decides the mark is not known, and any edit reads it anew. A reach that never spawned, one kept at
// a commit the checkout cannot compare to, and a mark no probe read are read anew.
func TestATestThatStopsSpawningIsReadAgain(t *testing.T) {
	t.Parallel()
	code := map[string]string{
		"go.mod":               "module overgo\n\ngo 1.26\n",
		"internal/p/p_test.go": "package p\n\nimport \"testing\"\n\nfunc TestExecuted(t *testing.T) {}\n\nfunc TestReadNothing(t *testing.T) {}\n",
		"internal/q/q.go":      "package q\n\nfunc Start() {}\n",
		"internal/r/r.go":      "package r\n\nfunc Other() {}\n",
		"docs/notes.md":        "notes\n",
	}
	root, trunk, _ := spawnFixture(t, code)
	head := git(t, root, "rev-parse", "HEAD")
	const pkg = "./internal/p"
	executed, readNothing := PassedTest("overgo/internal/p", "TestExecuted"), PassedTest("overgo/internal/p", "TestReadNothing")
	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{
		executed:    {Commit: head, Machine: "m", Spawns: true, Functions: []string{"internal/q/q.go Start"}},
		readNothing: {Commit: head, Machine: "m", Spawns: true},
	}))
	known := testcheck.Must(ReadTestReach(trunk))(t)
	stands := func(stage string, want map[string]bool) {
		t.Helper()
		for _, key := range slices.Sorted(maps.Keys(want)) {
			if got := StillSpawns(root, pkg, known[key]); got != want[key] {
				t.Errorf("%s: the mark of %s stands: %t; want %t", stage, key, got, want[key])
			}
		}
	}
	stands("nothing changed", map[string]bool{executed: true, readNothing: true})
	for name, reach := range map[string]TestReach{"never spawned": {Commit: head}, "was kept at an unknown commit": {Commit: strings.Repeat("ab", 20), Spawns: true},
		"no probe read": {Commit: head, Spawns: true}} {
		if StillSpawns(root, pkg, reach) {
			t.Errorf("a reach that %s was read as still spawning", name)
		}
	}
	for _, edit := range []struct {
		name, file string
		executed   bool
	}{
		{"an edit to the notes", "docs/notes.md", true},
		{"an edit to code the probe never ran", "internal/r/r.go", true},
		{"an edit to the code the probe ran", "internal/q/q.go", false},
		{"an edit to the test's package", "internal/p/p_test.go", false},
	} {
		testcheck.WriteTextFile(t, root, edit.file, code[edit.file]+"\n// Edited.\n")
		stands(edit.name, map[string]bool{executed: edit.executed, readNothing: false})
		testcheck.WriteTextFile(t, root, edit.file, code[edit.file])
	}
}

// TestAnExternalChildChangeRechecksCoverage holds a spawning mark to the probe that read it over one history, as the
// landing's lanes and the re-test both run a lane test (StillSpawns, NewCoveredRun, RecordTestReaches), so a fix to a
// test's child outside its package reads it again (SQA-814). A run that let the mark stand read nothing, and refreshes
// nothing: the record had kept its commit as the probe's, and the mark then stood while the test's own package was
// unchanged since, so TestModelJourneyFirstRun and TestTrainingCommandRunsAWorkbenchRewardRun stayed on their package
// reach whatever was fixed in cmd/server, internal/modelswap or internal/processcontrol. Three tests of one package:
// TestStarts, whose starter in internal/modelswap starts a child through processcontrol's moduleChild until its fix
// builds it covered; TestServes, whose child, started covered, is ended before it writes its counters until the
// child's own fix in cmd/child; and TestCrashes, whose crash child is built over an overlay and never covered, as
// TestLongStoreLifecycles's is. A mark stands over an edit to notes or to code its probe never ran, and is read again
// once code its probe ran changes; a child that left no counters leaves what decides its mark unknown, so any edit reads
// it again. Known functions replace the package reach only once a covered run reads nonempty coverage: a run whose
// profile names nothing keeps no reach, its test judged by its package reach and covered again at its next run. Over
// the history no fixed child stays on its package reach, and the probes that read a mark again are counted.
func TestAnExternalChildChangeRechecksCoverage(t *testing.T) {
	t.Parallel()
	root, trunk, commit := spawnFixture(t, map[string]string{
		"go.mod":               "module overgo\n\ngo 1.26\n",
		"internal/p/p_test.go": "package p\n\nimport \"testing\"\n\nfunc TestStarts(t *testing.T) {}\n\nfunc TestServes(t *testing.T) {}\n\nfunc TestCrashes(t *testing.T) {}\n",
		"internal/processcontrol/module_child.go": "package processcontrol\n\nfunc moduleChild() {}\n\nfunc Start() {}\n",
		"internal/modelswap/launch.go":            "package modelswap\n\nfunc Launch() {}\n",
		"internal/overlay/crash.go":               "package overlay\n\nfunc Crash() {}\n",
		"cmd/child/main.go":                       "package main\n\nfunc main() {}\n",
		"internal/unrelated/unrelated.go":         "package unrelated\n\nfunc Other() {}\n",
		"docs/notes.md":                           "notes\n",
	})
	const pkg = "./internal/p"
	ran := func(file string, line int) string { return fmt.Sprintf("overgo/%s:%d.1,%d.2 1 1\n", file, line, line) }
	var (
		moduleChild, start = ran("internal/processcontrol/module_child.go", 3), ran("internal/processcontrol/module_child.go", 5)
		launch, crash      = ran("internal/modelswap/launch.go", 3), ran("internal/overlay/crash.go", 3)
		child              = ran("cmd/child/main.go", 3)
	)
	// fixed says each child's fix is in: the starter's, then the served child's; cutShort names the test whose next
	// covered run ends before its binary writes its profile.
	fixed, cutShort := map[string]bool{}, ""
	// probe is what a covered run of test writes to its coverage folder: the profile its binary wrote, and the child it
	// named in the folder's started file, which wrote no counters, where its child is ended before it can.
	probe := func(test string) (profile, unread string) {
		switch {
		case test == cutShort:
			return "", ""
		case test == "TestStarts" && !fixed[test]:
			return launch + moduleChild, ""
		case test == "TestStarts":
			return launch + start + child, ""
		case test == "TestServes" && !fixed[test]:
			return start, "4242\n"
		case test == "TestServes":
			return start + child, ""
		}
		return crash + moduleChild, ""
	}
	tests := []string{"TestStarts", "TestServes", "TestCrashes"}
	scratch := t.TempDir()
	var unnecessary, missed []string
	// step runs each test as a lane runs it at the commit at and keeps what it read, saying which ran covered.
	step := func(stage, at string) map[string]bool {
		t.Helper()
		known := testcheck.Must(ReadTestReach(trunk))(t)
		covered, reaches := map[string]bool{}, map[string]ExecutedReach{}
		for _, test := range tests {
			key := PassedTest("overgo/internal/p", test)
			run := NewCoveredRun(root, "overgo", scratch, []string{"test", "-count=1", "-run", "^" + test + "$", pkg}, pkg, test, StillSpawns(root, pkg, known[key]))
			if covered[test] = run.profile != ""; covered[test] {
				profile, unread := probe(test)
				testcheck.NoError(t, os.WriteFile(run.profile, []byte("mode: set\n"+profile), 0o600))
				if unread != "" {
					testcheck.NoError(t, os.WriteFile(filepath.Join(run.folder, "started"), []byte(unread), 0o600))
				}
			}
			// A run that spawns or wrote a profile of what it ran has a reach. One that did neither, or was cut short before
			// its binary wrote its counters, has none to read (SQA-678), and is kept as a lane keeps a reach its run did not
			// read: the machine alone (landing.LaneTestRun).
			reach := ExecutedReach{Machine: MachineIdentity()}
			read, err := run.Reach()
			run.Close()
			if !run.spawns && (!covered[test] || test == cutShort) {
				if err == nil {
					t.Errorf("%s: a run of %s that recorded nothing it ran read as reach %+v", stage, test, read)
				}
			} else {
				testcheck.NoError(t, err)
				reach = read
			}
			reach.Commit = at
			switch {
			case covered[test] && known[key].Spawns && reach.Spawns:
				unnecessary = append(unnecessary, stage+": "+test)
			case !covered[test] && fixed[test]:
				missed = append(missed, stage+": "+test)
			}
			reaches[key] = reach
		}
		testcheck.NoError(t, RecordTestReaches(trunk, reaches))
		return covered
	}
	record := func(test string) TestReach {
		return testcheck.Must(ReadTestReach(trunk))(t)[PassedTest("overgo/internal/p", test)]
	}
	for _, change := range []struct {
		stage, fix, cutShort string
		edits                map[string]string
		want                 map[string]bool
	}{
		{stage: "the first runs", want: map[string]bool{"TestStarts": true, "TestServes": true, "TestCrashes": true}},
		{stage: "an edit to the notes", edits: map[string]string{"docs/notes.md": "notes, edited\n"},
			want: map[string]bool{"TestServes": true}},
		{stage: "an edit to code no probe ran", edits: map[string]string{"internal/unrelated/unrelated.go": "package unrelated\n\nfunc Other() { _ = 1 }\n"},
			want: map[string]bool{"TestServes": true}},
		{stage: "the starter's fix in internal/modelswap", edits: map[string]string{"internal/modelswap/launch.go": "package modelswap\n\nfunc Launch() { _ = 1 }\n"}, fix: "TestStarts",
			want: map[string]bool{"TestStarts": true, "TestServes": true}},
		{stage: "the child's fix in cmd/child", edits: map[string]string{"cmd/child/main.go": "package main\n\nfunc main() { _ = 1 }\n"}, fix: "TestServes",
			want: map[string]bool{"TestStarts": true, "TestServes": true}},
		{stage: "a change to internal/processcontrol", edits: map[string]string{"internal/processcontrol/module_child.go": "package processcontrol\n\nfunc moduleChild() {}\n\nfunc Start() { _ = 1 }\n"},
			want: map[string]bool{"TestStarts": true, "TestServes": true, "TestCrashes": true}},
		{stage: "a run of TestStarts cut short", cutShort: "TestStarts", want: map[string]bool{"TestStarts": true, "TestServes": true}},
		{stage: "the run after it", want: map[string]bool{"TestStarts": true, "TestServes": true}},
	} {
		at := git(t, root, "rev-parse", "HEAD")
		if change.edits != nil {
			at = commit(change.stage, change.edits)
		}
		if change.fix != "" {
			fixed[change.fix] = true
		}
		cutShort = change.cutShort
		covered := step(change.stage, at)
		for _, test := range tests {
			if covered[test] != change.want[test] {
				t.Errorf("after %s, %s ran covered: %t; want %t", change.stage, test, covered[test], change.want[test])
			}
		}
		if cutShort == "" {
			continue
		}
		// A run whose profile names nothing keeps neither functions nor a mark: its package reach judges it.
		if kept := record(cutShort); kept.Spawns || len(kept.Executed) != 0 || kept.Machine == "" {
			t.Errorf("a run of %s whose profile named nothing kept a reach that spawns: %t, of %d functions, on machine %q; want the machine alone, its package reach judging it",
				cutShort, kept.Spawns, len(kept.Executed), kept.Machine)
		}
	}
	for _, test := range []string{"TestStarts", "TestServes"} {
		if kept := record(test); kept.Spawns || !slices.Contains(slices.Collect(kept.Functions()), "cmd/child/main.go main") {
			t.Errorf("once its child was fixed, %s kept a reach that spawns: %t, naming %v; want the functions its child ran in place of its package reach",
				test, kept.Spawns, slices.Collect(kept.Functions()))
		}
	}
	if kept := record("TestCrashes"); !kept.Spawns || kept.Machine == "" {
		t.Errorf("TestCrashes, whose crash child is never covered, kept a reach that spawns: %t; want its mark kept, its package reach judging it", kept.Spawns)
	}
	if len(missed) != 0 {
		t.Errorf("a fixed child stayed on its package reach, its mark standing unread, at %v", missed)
	}
	t.Logf("probes that read a spawning mark again: %d, %v", len(unnecessary), unnecessary)
}

// TestExecutedFunctionsParsesAFileOnceWhileItIsUnchanged holds the reach of each lane test to one parse of each file
// its profile covers, while the file is unchanged (SQA-717: 28,133 parses in one web UI lane): two profiles over one
// file read its functions from one parse, and an edit to the file is read anew.
func TestExecutedFunctionsParsesAFileOnceWhileItIsUnchanged(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(source string) {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "x"), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, "x", "x.go"), []byte(source), 0o600))
	}
	write("package x\n\nfunc A() {\n\t_ = 1\n}\n")
	profile := filepath.Join(t.TempDir(), "cover.out")
	testcheck.NoError(t, os.WriteFile(profile, []byte("mode: set\nm/x/x.go:3.10,5.2 1 1\n"), 0o600))
	first := testcheck.Must(profileFunctions(root, "m", profile, nil))(t)
	stat := testcheck.Must(os.Stat(filepath.Join(root, "x", "x.go")))(t)
	key := fmt.Sprintf("%s %d %d", filepath.Join(root, "x", "x.go"), stat.Size(), stat.ModTime().UnixNano())
	if _, kept := parsedFiles.Load(key); !kept || !slices.Equal(first, []string{"x/x.go A"}) {
		t.Fatalf("the first profile read %v and kept the file's parse: %t; want x/x.go A, kept", first, kept)
	}
	// The kept parse answers the next profile: a parse that names B where the file says A shows it was read from there.
	parsedFiles.Store(key, []functionSpan{{key: "x/x.go B", first: 3, last: 5}})
	if again := testcheck.Must(profileFunctions(root, "m", profile, nil))(t); !slices.Equal(again, []string{"x/x.go B"}) {
		t.Fatalf("the second profile read %v; want the kept parse's x/x.go B", again)
	}
	write("package x\n\nfunc C() {\n\t_ = 22\n}\n")
	testcheck.NoError(t, os.Chtimes(filepath.Join(root, "x", "x.go"), time.Now(), stat.ModTime().Add(time.Second)))
	if edited := testcheck.Must(profileFunctions(root, "m", profile, nil))(t); !slices.Equal(edited, []string{"x/x.go C"}) {
		t.Fatalf("after an edit the profile read %v; want the file read anew, x/x.go C", edited)
	}
}
