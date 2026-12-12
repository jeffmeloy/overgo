package scorecard

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestCycleSurfaceNamesTheFilesItsCommandsEmbed holds the closure go list reports to name, beside each
// package, the files its non-test sources embed by name, a production input under testdata among
// them, and nothing a test embeds: the fixture is a module of its own whose commands depend on
// one package that embeds, so the answer is the Go tool's and not a map a test wrote.
func TestCycleSurfaceNamesTheFilesItsCommandsEmbed(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, command := range surfaceCommands {
		testcheck.WriteTextFile(t, root, command+"/main.go", "package main\n\nimport _ \"overgo/internal/model\"\n\nfunc main() {}\n")
	}
	// Both sources import embed: the Go tool reads a directive only in a file that does, so a
	// test file without it would keep its embed out for the wrong reason.
	testcheck.WriteTextFile(t, root, "internal/model/catalog.go", "package model\n\nimport \"embed\"\n\n//go:embed architecture_profiles.json\nvar catalog []byte\n\n//go:embed webui\nvar webui embed.FS\n\n//go:embed assets/*.json\nvar assets embed.FS\n\n//go:embed all:private\nvar private embed.FS\n\n//go:embed testdata/profile.json\nvar profile []byte\n")
	testcheck.WriteTextFile(t, root, "internal/model/catalog_test.go", "package model\n\nimport _ \"embed\"\n\n//go:embed testdata/oracle.json\nvar oracle []byte\n")
	for _, name := range []string{"architecture_profiles.json", "testdata/profile.json", "testdata/oracle.json", "webui/composer.js", "webui/keep.js", "webui/space name.js", "webui/_ignored.js", "assets/old.json", "assets/keep.json", "assets/notes.md", "private/_kept.js", "notes.md"} {
		testcheck.WriteTextFile(t, root, "internal/model/"+name, "{}\n")
	}
	closure, err := SurfaceClosure(t.Context(), root)
	testcheck.NoError(t, err)
	for file, want := range map[string]bool{
		"internal/model/webui/composer.js":          true,
		"internal/model/catalog.go":                 true,
		"kernels/cuda/ops.cu":                       true,
		"internal/model/architecture_profiles.json": true,
		"internal/model/testdata/profile.json":      true,
		"internal/model/testdata/oracle.json":       false,
		"internal/model/catalog_test.go":            false,
		"internal/model/notes.md":                   false,
		"docs/notes.md":                             false,
	} {
		if got := TouchesSurface(root, file, closure); got != want {
			t.Errorf("%s moves what a cycle measures = %t, want %t (closure %v)", file, got, want, closure)
		}
	}
	for _, change := range []struct{ name, old, next string }{
		{"delete", "webui/composer.js", ""},
		{"rename", "webui/keep.js", "webui/renamed.js"},
		{"glob deletion", "assets/old.json", ""},
	} {
		old := filepath.Join(root, "internal/model", change.old)
		if change.next == "" {
			err = os.Remove(old)
		} else {
			err = os.Rename(old, filepath.Join(root, "internal/model", change.next))
		}
		testcheck.NoError(t, err)
		closure = testcheck.Must(SurfaceClosure(t.Context(), root))(t)
		if !TouchesSurface(root, "internal/model/"+change.old, closure) {
			t.Errorf("%s of an embedded directory child was excluded", change.name)
		}
	}
}

// TestPublishedRecordCarryingOlderReadingLeavesSurfaceUncovered holds SQA-645:
// a newer scorecard published at c2 after a surface-moving commit while carrying
// a re-measured serving reading taken at c1 (either via CodeCommit or a legacy
// Carried flag) does not cover HEAD — LandingsThatMovedTheSurface counts the
// surface move since c1 and CheckPublishedCoversSurface refuses it, while
// Unchosen/MeasuredOnce rows carrying c1 readings and fresh c2 readings pass.
func TestPublishedRecordCarryingOlderReadingLeavesSurfaceUncovered(t *testing.T) {
	t.Parallel()
	root, move := surfaceRepository(t)
	c1, c2 := move(1), move(2)
	records := t.TempDir()
	baseRow := servingRowAt(t)
	t1 := time.Date(2026, time.December, 4, 14, 0, 0, 0, time.UTC)
	t2 := time.Date(2026, time.December, 6, 17, 0, 0, 0, time.UTC)
	testcheck.Must(Publish(records, t1, Record{Commit: c1, Rows: []Row{baseRow(c1, false, t1.Add(-time.Minute).UnixNano())}}))(t)

	// Case 1: newer record at c2 carries a cell whose CodeCommit is c1.
	testcheck.Must(Publish(records, t2, Record{Commit: c2, Rows: []Row{baseRow(c1, true, t1.Add(-time.Minute).UnixNano())}}))(t)
	closure := testcheck.Must(SurfaceClosure(t.Context(), root))(t)
	last, moved, err := LandingsThatMovedTheSurface(t.Context(), root, records, closure)
	testcheck.NoError(t, err)
	if last != c1 || moved != 1 {
		t.Fatalf("CodeCommit carried case: got (last=%s, moved=%d), want (%s, 1)", last, moved, c1)
	}
	if err := CheckPublishedCoversSurface(t.Context(), root, records); err == nil {
		t.Fatal("CheckPublishedCoversSurface passed a record carrying a pre-move CodeCommit reading")
	}

	// Case 2: legacy carried cell (empty CodeCommit, Carried=true, Newest from t1).
	t3 := t2.Add(time.Minute)
	testcheck.Must(Publish(records, t3, Record{Commit: c2, Rows: []Row{baseRow("", true, t1.Add(-time.Minute).UnixNano())}}))(t)
	last, moved, err = LandingsThatMovedTheSurface(t.Context(), root, records, closure)
	testcheck.NoError(t, err)
	if last != c1 || moved != 1 {
		t.Fatalf("legacy Carried case: got (last=%s, moved=%d), want (%s, 1)", last, moved, c1)
	}

	// Case 3: fresh reading at c2 plus an Unchosen and MeasuredOnce row still at c1 covers HEAD.
	t4 := t3.Add(time.Minute)
	unchosen := baseRow(c1, true, t1.Add(-time.Minute).UnixNano())
	unchosen.Unchosen = true
	measuredOnce := baseRow(c1, false, t1.Add(-time.Minute).UnixNano())
	measuredOnce.MeasuredOnce = true
	testcheck.Must(Publish(records, t4, Record{Commit: c2, Rows: []Row{baseRow(c2, false, t4.UnixNano()), unchosen, measuredOnce}}))(t)
	last, moved, err = LandingsThatMovedTheSurface(t.Context(), root, records, closure)
	testcheck.NoError(t, err)
	if last != c2 || moved != 0 {
		t.Fatalf("fresh c2 case: got (last=%s, moved=%d), want (%s, 0)", last, moved, c2)
	}
	testcheck.NoError(t, CheckPublishedCoversSurface(t.Context(), root, records))
}

// surfaceRepository is a repository whose every cycle command reads one package, and move, which commits that package
// at a version, a change to what a cycle measures, and gives the commit.
func surfaceRepository(t *testing.T) (root string, move func(version int) string) {
	t.Helper()
	root = t.TempDir()
	runGit := func(args ...string) string { return surfaceGit(t, root, args...) }
	runGit("init", "-q", "-b", "master")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "user.name", "Test")
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, command := range surfaceCommands {
		testcheck.WriteTextFile(t, root, command+"/main.go", "package main\n\nimport _ \"overgo/internal/model\"\n\nfunc main() {}\n")
	}
	return root, func(version int) string {
		t.Helper()
		testcheck.WriteTextFile(t, root, "internal/model/model.go", fmt.Sprintf("package model\nconst V = %d\n", version))
		runGit("add", ".")
		runGit("commit", "-q", "-m", fmt.Sprintf("the model at %d", version))
		return runGit("rev-parse", "HEAD")
	}
}

// surfaceGit runs git with args in the repository at root and gives what it printed.
func surfaceGit(t *testing.T, root string, args ...string) string {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), "git", args...)
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

// servingRowAt gives a row whose one serving reading was taken at commit, carried or not, its newest attempt at newestNS.
func servingRowAt(t *testing.T) func(commit string, carried bool, newestNS int64) Row {
	t.Helper()
	src := testutil.ArtifactID(t, artifact.KindEvidence, "reading")
	return func(commit string, carried bool, newestNS int64) Row {
		cells := map[metric.Name]Cell{}
		for _, col := range metric.Columns {
			cells[col] = inapplicable("fixture")
		}
		cells[metric.FirstOutput] = Cell{
			Value: 100, Unit: "ms", Source: src, CodeCommit: commit, Carried: carried, Newest: newestNS,
			Contract: Contract{Metric: "time to the whole output", Origin: originServing},
		}
		return Row{Name: "Wan2.1-T2V-1.3B", Task: recipe.TaskVideoGen, Cells: cells}
	}
}

// TestACyclesRecordCoversWhatItCredited holds a record its measurement run published once its cells phase had passed
// to that run's commit (Record.Cycle): the run credited the reading it carries, taken before a landing that moved what
// a cycle measures, so the record covers HEAD, where the same record naming no cycle does not; and a landing after the
// cycle that moves what it measures leaves it uncovered again, counted from the cycle's commit. The Linux baseline of
// 2026-12-11 measured 8 cells and credited 109 taken one landing earlier, and its measurement row's check refused the
// scorecard it published for that landing, as it would have refused every later one.
func TestACyclesRecordCoversWhatItCredited(t *testing.T) {
	t.Parallel()
	root, move := surfaceRepository(t)
	c1, c2 := move(1), move(2)
	records := t.TempDir()
	row := servingRowAt(t)
	taken := time.Date(2026, time.December, 11, 10, 54, 0, 0, time.UTC)
	published := time.Date(2026, time.December, 11, 18, 44, 0, 0, time.UTC)
	credited := Record{Commit: c2, Rows: []Row{row(c1, false, taken.UnixNano())}}
	testcheck.Must(Publish(records, published, credited))(t)
	if err := CheckPublishedCoversSurface(t.Context(), root, records); err == nil {
		t.Fatal("a record naming no cycle covers HEAD with a reading taken before a landing that moved what a cycle measures")
	}
	credited.Cycle = c2
	testcheck.Must(Publish(records, published.Add(time.Minute), credited))(t)
	closure := testcheck.Must(SurfaceClosure(t.Context(), root))(t)
	last, moved, err := LandingsThatMovedTheSurface(t.Context(), root, records, closure)
	if err != nil || last != c2 || moved != 0 {
		t.Fatalf("a cycle's record that credited an earlier reading = (%s, %d, %v), want it counted from its cycle %s with no move since", last, moved, err, c2)
	}
	testcheck.NoError(t, CheckPublishedCoversSurface(t.Context(), root, records))
	move(3)
	if last, moved, err = LandingsThatMovedTheSurface(t.Context(), root, records, closure); err != nil || last != c2 || moved != 1 {
		t.Fatalf("after a landing that moved what a cycle measures the cycle's record = (%s, %d, %v), want one move since its cycle %s", last, moved, err, c2)
	}
	if err := CheckPublishedCoversSurface(t.Context(), root, records); err == nil {
		t.Fatal("a cycle's record covers HEAD after a later landing moved what a cycle measures")
	}
}

// TestAssemblyMovesTheSurface holds what a cycle measures to the assembly its commands compile (SQA-787): in a module
// whose every cycle command links a package of Go and an assembly kernel, an edit of the kernel alone, its renaming
// (under both names, the one it left deleted) each touch the surface and count as a landing that moved it, a change to a test
// of that package or a kernel of a package no command links does not, and a kernel renamed to a name no build compiles
// still moves it by the name it left. Go files alone had been read, so an edit of internal/hostexpert's AVX2 kernels
// counted no move.
func TestAssemblyMovesTheSurface(t *testing.T) {
	t.Parallel()
	root, move := surfaceRepository(t)
	git := func(args ...string) string { return surfaceGit(t, root, args...) }
	testcheck.WriteTextFile(t, root, "internal/model/rows.s", "// base\n")
	testcheck.WriteTextFile(t, root, "internal/model/model_test.go", "package model\n")
	testcheck.WriteTextFile(t, root, "internal/model/wide.go", "package model\n")
	testcheck.WriteTextFile(t, root, "internal/unlinked/unlinked.go", "package unlinked\n")
	testcheck.WriteTextFile(t, root, "internal/unlinked/rows.s", "// base\n")
	base := move(1)
	records := t.TempDir()
	row := servingRowAt(t)
	taken := time.Date(2026, time.December, 11, 10, 0, 0, 0, time.UTC)
	testcheck.Must(Publish(records, taken.Add(time.Minute), Record{Commit: base, Rows: []Row{row(base, false, taken.UnixNano())}}))(t)
	moves := 0
	for _, change := range []struct {
		name    string
		make    func()
		touched []string
		moved   bool
	}{
		{"an edit of the kernel alone", func() { testcheck.WriteTextFile(t, root, "internal/model/rows.s", "// shipped\n") },
			[]string{"internal/model/rows.s"}, true},
		{"the kernel renamed", func() { git("mv", "internal/model/rows.s", "internal/model/kernel.s") },
			[]string{"internal/model/rows.s", "internal/model/kernel.s"}, true},
		{"a test of the kernel's package", func() { testcheck.WriteTextFile(t, root, "internal/model/model_test.go", "package model // changed\n") },
			nil, false},
		{"a kernel of a package no command links", func() { testcheck.WriteTextFile(t, root, "internal/unlinked/rows.s", "// shipped\n") },
			nil, false},
		{"the kernel renamed to a name no build compiles", func() { git("mv", "internal/model/kernel.s", "internal/model/kernel.s.orig") },
			[]string{"internal/model/kernel.s"}, true},
		{"a source edited so its build constraint leaves it out", func() {
			testcheck.WriteTextFile(t, root, "internal/model/wide.go", "//go:build never\n\npackage model\n")
		}, []string{"internal/model/wide.go"}, true},
	} {
		change.make()
		git("add", "-A")
		git("commit", "-q", "-m", change.name)
		closure := testcheck.Must(SurfaceClosure(t.Context(), root))(t)
		for _, file := range change.touched {
			if !TouchesSurface(root, file, closure) {
				t.Errorf("after %s, %s does not touch what a cycle measures", change.name, file)
			}
		}
		if change.moved {
			moves++
		}
		if _, moved, err := LandingsThatMovedTheSurface(t.Context(), root, records, closure); err != nil || moved != moves {
			t.Errorf("after %s, %d landings moved what a cycle measures (%v), want %d", change.name, moved, err, moves)
		}
	}
	// A deleted kernel is a name only the tree before held, and a deleted test touches nothing a command compiles.
	closure := testcheck.Must(SurfaceClosure(t.Context(), root))(t)
	if !TouchesSurface(root, "internal/model/rows.s", closure) || TouchesSurface(root, "internal/model/gone_test.go", closure) {
		t.Error("a deleted kernel of a package the commands link does not touch what a cycle measures, or a deleted test does")
	}
}
