package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// TestAPublicationNamesTheCycleThatCreditedItsCells holds the record a measurement run publishes to name the run's
// commit as its cycle exactly when the run's cells phase passed there, or was credited from the interrupted run of its
// key: the run then measured or credited every cell it chose, which is what lets the record cover a reading taken at
// an earlier commit (scorecard.Record.Cycle). A run whose cells did not pass publishes all the same and names none, as
// do a run at another commit, one that recorded no cells phase and a publication outside any run. The Linux baseline of
// 2026-12-11 named none, so its 109 credited readings each stood at the commit it was taken at. Within a run, whatever
// it names, the publication phase keeps the record's file name and the SHA-256 of its bytes in the run's record, which
// validate -check-cycle holds the newest record to: no record published beside the run, or changed since, is its.
func TestAPublicationNamesTheCycleThatCreditedItsCells(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	git := func(args ...string) string { return runTestGit(t, repo, args...) }
	git("init", "-q", "-b", "master")
	git("config", "user.name", "Overgo Test")
	git("config", "user.email", "overgo@example.invalid")
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	git("add", "-A")
	git("commit", "-q", "-m", "fixture")
	head := git("rev-parse", "HEAD")
	began := time.Date(2026, 12, 11, 18, 32, 0, 0, time.UTC)
	phases := func(cells ...plan.MeasurementPhase) []plan.MeasurementPhase {
		return append(append([]plan.MeasurementPhase{{Name: "preflight", Started: began, Ended: began, Passed: true}}, cells...), plan.MeasurementPhase{Name: "publication", Started: began})
	}
	for name, test := range map[string]struct {
		run  *plan.MeasurementRun
		want string
	}{
		"cells passed":              {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began, Passed: true})}, head},
		"cells credited":            {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Credited: true})}, head},
		"cells did not pass":        {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began})}, ""},
		"cells failed when retried": {&plan.MeasurementRun{Commit: head, Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began, Passed: true}, plan.MeasurementPhase{Name: "cells", Started: began, Ended: began})}, ""},
		"no cells phase":            {&plan.MeasurementRun{Commit: head, Phases: phases()}, ""},
		"a run at another commit":   {&plan.MeasurementRun{Commit: "0123456789abcdef0123456789abcdef01234567", Phases: phases(plan.MeasurementPhase{Name: "cells", Started: began, Ended: began, Passed: true})}, ""},
		"outside a run":             {nil, ""},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			record := ""
			if test.run != nil {
				record = filepath.Join(t.TempDir(), "run.json")
				test.run.Started = began
				testcheck.NoError(t, jsonfile.Write(record, test.run, clioptions.PrivateFileMode))
				ctx = withRecords(ctx, runRecords{record: record})
			}
			roots := scorecardFixture(t)
			var output bytes.Buffer
			testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
			published := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Records()
			if len(published) != 1 || published[0].Commit != head || published[0].Cycle != test.want {
				t.Fatalf("published %d record(s), the newest at %q naming the cycle %q; want one at %s naming %q\n%s", len(published), published[len(published)-1].Commit, published[len(published)-1].Cycle, head, test.want, output.String())
			}
			if record == "" {
				return
			}
			// Read as the file it is, so the check holds whatever the run's record is decoded into.
			var kept struct {
				Phases []map[string]any `json:"phases"`
			}
			testcheck.NoError(t, jsonfile.Decode(record, &kept))
			data := testcheck.Must(os.ReadFile(filepath.Join(scorecard.Directory(roots.Store), published[0].Name)))(t)
			want := fmt.Sprintf("%s %x", published[0].Name, sha256.Sum256(data))
			if publication := kept.Phases[len(kept.Phases)-1]; publication["name"] != "publication" || publication["publication"] != want {
				t.Fatalf("the run's publication phase kept %v; want it to name %q", publication, want)
			}
		})
	}
}
