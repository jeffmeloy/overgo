package main

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestDeclineFilingPreservesItsReferenceAcrossRepublication holds a decline's row to the record it was filed from
// (linux-evidence/filing): the row the loop files names its target and the published record whose decline it is, by
// the record's name and the SHA-256 of its bytes (-filed), the one filing whose reference sets the target. A held-out
// accuracy read 0.5 and then 0.4 files a row restoring it to 0.5, bound to the second record. Published again at 0.3, the
// decline stands at the same target, 0.5, found now on a third record: the row keeps the second record's filing, and so
// it does when a cycle cut short after its publication files that record again.
func TestDeclineFilingPreservesItsReferenceAcrossRepublication(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "measured")
	measured := gitFixture(t, repository, "rev-parse", "HEAD")
	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-decline-filing")
	store := judgingStore(t)
	published := time.Date(2026, time.December, 13, 0, 0, 0, 0, time.UTC)
	var paths []string
	publish := func(accuracy float64) {
		published = published.Add(time.Hour)
		record := scorecard.Record{Commit: measured, Rows: []scorecard.Row{scoredRow(t, source, "alpha", recipe.TaskInference, accuracy, 0, scorecard.Cell{Value: 1, Source: source})}}
		paths = append(paths, testcheck.Must(scorecard.Publish(scorecard.Directory(store), published, record))(t))
	}
	improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: emptyPlan(t), store: store}
	filed := func() []string {
		var verifies []string
		for _, item := range testcheck.Must(plan.Load(improver.plan))(t).Items {
			for _, step := range item.Steps {
				verifies = append(verifies, step.Verify)
			}
		}
		return verifies
	}

	publish(0.5)
	publish(0.4)
	testcheck.NoError(t, improver.file(measured))
	digest := sha256.Sum256(testcheck.Must(os.ReadFile(paths[1]))(t))
	first := filed()
	if len(first) != 1 || !strings.HasPrefix(first[0], "go run ./cmd/validate -scorecard -gap scorecard-regressed-") ||
		!strings.HasSuffix(first[0], " -target 0.5 -filed "+filepath.Base(paths[1])+"@"+hex.EncodeToString(digest[:])) {
		t.Fatalf("0.4 after 0.5 filed %q; want one decline restoring 0.5, filed from %s by the SHA-256 of its bytes", first, filepath.Base(paths[1]))
	}

	publish(0.3)
	history := testcheck.Must(scorecard.OpenHistory(t.Context(), store))(t)
	newest, _ := history.Newest()
	again := slices.DeleteFunc(newest.Gaps(scorecard.Reference(history)), func(gap scorecard.Gap) bool { return gap.Kind != metric.Regressed })
	if len(again) != 1 || again[0].Target != 0.5 || !strings.Contains(first[0], " -gap "+again[0].Key+" ") {
		t.Fatalf("0.3 after 0.4 declines %+v; want the same decline, found again on %s at the same target 0.5", again, newest.Name)
	}
	for _, pass := range []string{"the record published after", "the same record filed again after a restart"} {
		testcheck.NoError(t, improver.file(measured))
		if now := filed(); !slices.Equal(now, first) {
			t.Errorf("after %s the plan's rows are %q; want the row as filed, %q, bound to the record it was filed from", pass, now, first)
		}
	}
}

// TestAReadingOfOlderCodeFilesNoDecline files a decline only where the reading's code contains the code its reference
// was read at: a held-out accuracy read 0.5 at one commit and kept at 0.4 from a commit before it files no row, since no
// change since the reference can have caused it, and the same 0.4 read at a commit after it files one.
func TestAReadingOfOlderCodeFilesNoDecline(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	var commits []string
	for _, message := range []string{"before", "reference", "after"} {
		gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", message)
		commits = append(commits, gitFixture(t, repository, "rev-parse", "HEAD"))
	}
	source := testutil.ArtifactID(t, artifact.KindEvidence, "loop-older-code")
	read := func(accuracy float64, commit string) scorecard.Record {
		row := scoredRow(t, source, "alpha", recipe.TaskInference, accuracy, 0, scorecard.Cell{Value: 1, Source: source})
		cell := row.Cells[metric.Quality]
		cell.CodeCommit = commit
		row.Cells[metric.Quality] = cell
		return scorecard.Record{Commit: commits[2], Name: "scorecard-20261225T000000Z.json", Digest: "d0", Rows: []scorecard.Row{row}}
	}
	reference := read(0.5, commits[1])
	for _, reading := range []struct {
		commit string
		rows   int
	}{{commits[0], 0}, {commits[2], 1}} {
		improver := improvement{ctx: t.Context(), root: repository, trunk: trunkAt(t, repository), plan: emptyPlan(t)}
		published := read(0.4, reading.commit)
		if added := testcheck.Must(improver.Propose(published, published.Gaps(&reference)))(t); added != reading.rows {
			t.Errorf("0.4 read at %.12s against 0.5 read at %.12s filed %d rows; want %d", reading.commit, commits[1], added, reading.rows)
		}
	}
}
