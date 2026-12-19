package main

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheReadmeTableIsWrittenFromTheScorecard holds the README's speed table to the newest scorecard record beside the
// store: with no record -readme refuses; a hand-typed table fails -check; -readme writes the newest record's table
// between the two marker lines and leaves the rest of the README as it was, after which -check passes; a figure typed
// into the written table fails -check again; a README without the markers is refused, and -check alone is refused.
func TestTheReadmeTableIsWrittenFromTheScorecard(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	roots := dataroot.ForBase(t.TempDir())
	overgodbtest.Create(t, roots.Store)
	records := scorecard.Directory(roots.Store)
	readme := filepath.Join(root, readmeFile)
	run := func(args ...string) error {
		return runArgsIn(t.Context(), roots, append([]string{"-root", root}, args...), io.Discard)
	}
	opening, closing := "# overgo\n\n### Speed\n\n", "\nStrata reads the same prompts.\n"
	testcheck.NoError(t, os.WriteFile(readme, []byte(opening+readmeSpeedBegin+"\n| hand | 67 tok/s |\n"+readmeSpeedEnd+closing), readmeMode))
	if err := run("-readme"); err == nil || !strings.Contains(err.Error(), "no scorecard record") {
		t.Fatalf("-readme with no record = %v, want it refused", err)
	}
	row := scorecard.Row{Name: "served", Task: recipe.TaskInference, Cells: map[metric.Name]scorecard.Cell{}}
	for _, column := range metric.Columns {
		row.Cells[column] = scorecard.Cell{Reason: "a fixture measures nothing"}
	}
	published := time.Date(2026, time.November, 7, 12, 0, 0, 0, time.UTC)
	for _, offset := range []time.Duration{0, time.Hour} {
		testcheck.Must(scorecard.Publish(records, published.Add(offset), scorecard.Record{Rows: []scorecard.Row{row}}))(t)
	}
	if err := run("-readme", "-check"); err == nil {
		t.Fatal("-readme -check passed a hand-typed speed table")
	}
	testcheck.NoError(t, run("-readme"))
	all := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t).Records()
	want := opening + readmeSpeedBegin + "\n" + all[len(all)-1].SpeedTable() + readmeSpeedEnd + closing
	if got := string(testcheck.Must(os.ReadFile(readme))(t)); got != want {
		t.Fatalf("the README after -readme =\n%s\nwant\n%s", got, want)
	}
	testcheck.NoError(t, run("-readme", "-check"))
	typed := strings.Replace(want, readmeSpeedEnd, "| served | 2,540 tok/s (1.61 s) |\n"+readmeSpeedEnd, 1)
	testcheck.NoError(t, os.WriteFile(readme, []byte(typed), readmeMode))
	if err := run("-readme", "-check"); err == nil || !strings.Contains(err.Error(), all[len(all)-1].Name) {
		t.Fatalf("-readme -check on a typed figure = %v, want it refused naming the newest record", err)
	}
	testcheck.NoError(t, os.WriteFile(readme, []byte(opening+closing), readmeMode))
	if err := run("-readme"); err == nil || !strings.Contains(err.Error(), "holds no speed table") {
		t.Fatalf("-readme on a README without its markers = %v, want it refused", err)
	}
	if err := run("-check"); err == nil {
		t.Fatal("-check alone was admitted")
	}
}

// TestAMediaCellRecordsThePresetItRan holds the README's generated pictures and clips to the newest record: -readme
// writes, after the speed table, each image or video row's time with the preset its attempts ran, so no hand types a
// size or a step count beside a time.
func TestAMediaCellRecordsThePresetItRan(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	roots := dataroot.ForBase(t.TempDir())
	overgodbtest.Create(t, roots.Store)
	readme := filepath.Join(root, readmeFile)
	testcheck.NoError(t, os.WriteFile(readme, []byte(readmeSpeedBegin+"\n"+readmeSpeedEnd+"\n"), readmeMode))
	row := scorecard.Row{Name: "Wan", Task: recipe.TaskVideoGen, Cells: map[metric.Name]scorecard.Cell{}}
	for _, column := range metric.Columns {
		row.Cells[column] = scorecard.Cell{Reason: "a fixture measures nothing"}
	}
	row.Cells[metric.FirstOutput] = scorecard.Cell{Value: 13_000, Unit: "ms", Source: testutil.ArtifactID(t, artifact.KindEvidence, "clip attempt"),
		Preset: media.Preset{Width: 32, Height: 16, Frames: 21, Steps: 2, Guidance: 5, Sampler: "flow UniPC", Shift: 5}}
	testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), time.Date(2026, time.November, 8, 12, 0, 0, 0, time.UTC), scorecard.Record{Rows: []scorecard.Row{row}}))(t)
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-root", root, "-readme"}, io.Discard))
	want := "| Wan | — | 13.0 s (32 x 16, 21 frames, 2 steps, flow UniPC, guidance 5, shift 5) | — |\n" + readmeSpeedEnd
	if written := string(testcheck.Must(os.ReadFile(readme))(t)); !strings.Contains(written, want) {
		t.Fatalf("the README after -readme =\n%s\nwant the clip's time with its preset:\n%s", written, want)
	}
}

// TestTheReadmeSummaryAndWorkflowParityComeFromTheScorecard verifies that
// -readme writes both the at-a-glance highlights summary and the ComfyUI
// workflow reference parity table from the newest scorecard record and refuses
// hand-edited figures under -check. The record is of the machine the ComfyUI
// references were measured on, Windows, so its reading is compared with them;
// one of another machine is compared with none, and the table says so.
func TestTheReadmeSummaryAndWorkflowParityComeFromTheScorecard(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	roots := dataroot.ForBase(t.TempDir())
	overgodbtest.Create(t, roots.Store)
	readme := filepath.Join(root, readmeFile)
	content := "# Overgo\n\n" +
		readmeSummaryBegin + "\nstale\n" + readmeSummaryEnd + "\n\n" +
		readmeParityBegin + "\nstale\n" + readmeParityEnd + "\n"
	testcheck.NoError(t, os.WriteFile(readme, []byte(content), readmeMode))
	source := testutil.ArtifactID(t, artifact.KindEvidence, "wan-user-size")
	row := scorecard.Row{
		Name: "Wan2.1-Fun-1.3B-InP", Task: recipe.TaskVideoGen,
		Cells: map[metric.Name]scorecard.Cell{},
		Warm: []scorecard.Cell{
			{Value: 200_100, Unit: "ms", Source: source, Contract: scorecard.Contract{Metric: "time to the whole output, at the size a person asks for"}},
			{Value: 27 * gibibytes, Unit: "bytes", Source: source, Contract: scorecard.Contract{Metric: "peak device memory, at the size a person asks for"}},
		},
	}
	for _, column := range metric.Columns {
		row.Cells[column] = scorecard.Cell{Reason: "a fixture measures nothing"}
	}
	row.Cells[metric.Failures] = scorecard.Cell{Value: 0, Source: source}
	referenceMachine := runrecord.Machine{Host: "AI", OS: "windows", Arch: "amd64"}
	testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), time.Date(2026, time.December, 6, 17, 0, 0, 0, time.UTC), scorecard.Record{
		Commit: strings.Repeat("a", 40), Machine: referenceMachine, Rows: []scorecard.Row{row},
	}))(t)
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-root", root, "-readme"}, io.Discard))
	written := string(testcheck.Must(os.ReadFile(readme))(t))
	for _, want := range []string{"1 served models across 1 tasks", "Wan2.1-Fun-1.3B-InP", "ComfyUI 0.46.0", "200.1 s"} {
		if !strings.Contains(written, want) {
			t.Fatalf("README after -readme missing %q:\n%s", want, written)
		}
	}
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-root", root, "-readme", "-check"}, io.Discard))
	edited := strings.Replace(written, "200.1 s", "99.9 s", 1)
	testcheck.NoError(t, os.WriteFile(readme, []byte(edited), readmeMode))
	if err := runArgsIn(t.Context(), roots, []string{"-root", root, "-readme", "-check"}, io.Discard); err == nil {
		t.Fatal("-readme -check admitted a hand-edited workflow parity figure")
	}
	elsewhere := runrecord.Machine{Host: "fixture-host-elsewhere", OS: "linux", Arch: "amd64"}
	testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), time.Date(2026, time.December, 10, 17, 0, 0, 0, time.UTC), scorecard.Record{
		Commit: strings.Repeat("b", 40), Machine: elsewhere, Rows: []scorecard.Row{row},
	}))(t)
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-root", root, "-readme"}, io.Discard))
	written = string(testcheck.Must(os.ReadFile(readme))(t))
	if strings.Contains(written, "200.1 s") || !strings.Contains(written, "no reference stands on "+elsewhere.String()) {
		t.Fatalf("README after -readme from a record of %s compares its reading with a reference measured on %s, or does not say none stands on its machine:\n%s", elsewhere, referenceMachine, written)
	}
}

// TestTheReadmeRefusesAStalePublishedScorecard verifies SQA-645: in a git
// checkout, cmd/validate -readme refuses to render README tables from a
// scorecard published at HEAD whose re-measured readings were taken before a
// surface-moving commit, and succeeds once readings cover HEAD.
func TestTheReadmeRefusesAStalePublishedScorecard(t *testing.T) {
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
	for _, cmdPath := range []string{"cmd/evaluate", "cmd/train", "cmd/longform", "cmd/recipe", "cmd/server", "cmd/validate"} {
		testcheck.WriteTextFile(t, root, cmdPath+"/main.go", "package main\n\nimport _ \"overgo/internal/model\"\n\nfunc main() {}\n")
	}
	testcheck.WriteTextFile(t, root, "internal/model/model.go", "package model\nconst V = 1\n")
	testcheck.WriteTextFile(t, root, readmeFile, "# Overgo\n\n"+readmeSummaryBegin+"\n"+readmeSummaryEnd+"\n")
	runGit("add", ".")
	runGit("commit", "-q", "-m", "initial")
	c1 := runGit("rev-parse", "HEAD")

	testcheck.WriteTextFile(t, root, "internal/model/model.go", "package model\nconst V = 2\n")
	runGit("add", ".")
	runGit("commit", "-q", "-m", "move surface")
	c2 := runGit("rev-parse", "HEAD")

	roots := dataroot.ForBase(t.TempDir())
	overgodbtest.Create(t, roots.Store)
	records := scorecard.Directory(roots.Store)
	src := testutil.ArtifactID(t, artifact.KindEvidence, "wan-reading")
	makeRow := func(commit string) scorecard.Row {
		cells := map[metric.Name]scorecard.Cell{}
		for _, col := range metric.Columns {
			cells[col] = scorecard.Cell{Reason: "fixture", NotApplicable: true}
		}
		cells[metric.FirstOutput] = scorecard.Cell{
			Value: 100, Unit: "ms", Source: src, CodeCommit: commit,
			Contract: scorecard.Contract{Metric: "time to the whole output", Origin: "serving"},
		}
		return scorecard.Row{Name: "Wan2.1-T2V-1.3B", Task: recipe.TaskVideoGen, Cells: cells}
	}
	t1 := time.Date(2026, time.December, 4, 14, 0, 0, 0, time.UTC)
	t2 := time.Date(2026, time.December, 6, 17, 0, 0, 0, time.UTC)
	testcheck.Must(scorecard.Publish(records, t1, scorecard.Record{Commit: c1, MachineIdentity: plan.MachineIdentity(), Rows: []scorecard.Row{makeRow(c1)}}))(t)
	testcheck.Must(scorecard.Publish(records, t2, scorecard.Record{Commit: c2, MachineIdentity: plan.MachineIdentity(), Rows: []scorecard.Row{makeRow(c1)}}))(t)
	if err := runArgsIn(t.Context(), roots, []string{"-root", root, "-readme"}, io.Discard); err == nil {
		t.Fatal("cmd/validate -readme accepted a scorecard carrying pre-move readings")
	}
	testcheck.Must(scorecard.Publish(records, t2.Add(time.Minute), scorecard.Record{Commit: c2, MachineIdentity: plan.MachineIdentity(), Rows: []scorecard.Row{makeRow(c2)}}))(t)
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-root", root, "-readme"}, io.Discard))
}
