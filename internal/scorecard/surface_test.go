package scorecard

import (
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
		if got := touchesSurface(root, file, closure); got != want {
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
		if !touchesSurface(root, "internal/model/"+change.old, closure) {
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
	root := t.TempDir()
	runGit := func(args ...string) string {
		t.Helper()
		cmd := exec.CommandContext(t.Context(), "git", args...)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	runGit("init", "-q", "-b", "master")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "user.name", "Test")
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, command := range surfaceCommands {
		testcheck.WriteTextFile(t, root, command+"/main.go", "package main\n\nimport _ \"overgo/internal/model\"\n\nfunc main() {}\n")
	}
	testcheck.WriteTextFile(t, root, "internal/model/model.go", "package model\nconst V = 1\n")
	runGit("add", ".")
	runGit("commit", "-q", "-m", "initial")
	c1 := runGit("rev-parse", "HEAD")

	testcheck.WriteTextFile(t, root, "internal/model/model.go", "package model\nconst V = 2\n")
	runGit("add", ".")
	runGit("commit", "-q", "-m", "move surface")
	c2 := runGit("rev-parse", "HEAD")

	records := t.TempDir()
	src := testutil.ArtifactID(t, artifact.KindEvidence, "reading")
	baseRow := func(commit string, carried bool, newestNS int64) Row {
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
