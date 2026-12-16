package main

import (
	"bytes"
	"fmt"
	"maps"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/finding"
	"overgo/internal/gitauthority"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestFindingsRequireEvidenceForEveryDisposition reads the findings ledger over a store that holds each live finding a
// check can read, beside one it cannot and one already disposed. A failed attempt its recipe's newest success clears
// from the failure rate, and a left-out path a later trunk commit changed, are each proposed closed beside the record
// that proves it. A failure newer than its recipe's newest success, one whose success ran the same code, a path no later
// commit changed and a landing the trunk never held all stay live with what was checked, and so does every left-out
// path once the ledger is read outside a checkout. Findings group by cause and the recipe it affects, and a disposed
// finding is no row.
func TestFindingsRequireEvidenceForEveryDisposition(t *testing.T) {
	ctx := t.Context()
	checkout := t.TempDir()
	git := func(arguments ...string) string {
		t.Helper()
		command := exec.Command("git", arguments...)
		command.Dir = checkout
		command.Env = append(gitauthority.RepositoryEnvironment(), "GIT_CONFIG_GLOBAL="+filepath.Join(checkout, ".no-config"), "GIT_CONFIG_NOSYSTEM=1",
			"GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
		output, err := command.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", arguments, err, output)
		}
		return strings.TrimSpace(string(output))
	}
	git("init", "-q")
	testcheck.WriteTextFile(t, checkout, "landed.go", "package p\n")
	git("add", "landed.go")
	git("commit", "-q", "-m", "step-a/do")
	landing := git("rev-parse", "HEAD")
	testcheck.WriteTextFile(t, checkout, "kept.go", "package p\n")
	git("add", "kept.go")
	git("commit", "-q", "-m", "step-b/do")
	later := git("rev-parse", "HEAD")

	root := filepath.Join(t.TempDir(), "store")
	store := overgodbtest.Create(t, root)
	commit := func(batch artifact.Batch) {
		t.Helper()
		testcheck.Must(store.Commit(ctx, batch))(t)
	}
	leftOut := func(path, landedAs string) finding.Document {
		t.Helper()
		document, batch, _, err := finding.NewLeftOutBatch(ctx, store, "step-a/do", path, landedAs)
		testcheck.NoError(t, err)
		commit(batch)
		return document
	}
	kept, lost, ghost := leftOut("kept.go", landing), leftOut("lost.go", landing), leftOut("ghost.go", "0123456789ab")

	model := testutil.ArtifactID(t, artifact.KindModel, "ledger model")
	fixed, flaky := testutil.ArtifactID(t, artifact.KindRecipe, "fixed recipe"), testutil.ArtifactID(t, artifact.KindRecipe, "flaky recipe")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "ledger environment")
	commit(artifact.Batch{Key: "ledger/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: fixed}, {ID: flaky}, {ID: environment}}})
	started := int64(0)
	attempt := func(recipeID artifact.ID, outcome runrecord.Outcome, code string) (runrecord.ServingObservation, finding.Document) {
		t.Helper()
		started++
		failure := ""
		if outcome == runrecord.OutcomeFailed {
			failure = "execution_failed"
		}
		observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{
			Model: model, Recipe: recipeID, Environment: environment, Task: recipe.TaskInference,
			Outcome: outcome, Failure: failure, StartedUnixNS: started, MeasuredNS: 1, CodeCommit: code,
			Verification: string(modelrecipe.StateVerified),
		}))(t)
		commit(testcheck.Must(observation.Batch(fmt.Sprintf("ledger/attempt-%d", started)))(t))
		if outcome != runrecord.OutcomeFailed {
			return observation, finding.Document{}
		}
		parked, batch, err := finding.NewTextBatch("A inference serving attempt failed: "+failure, finding.SeverityHigh,
			[]string{recipeID.String()}, []string{observation.ID.String()}, "fix what the failed attempt records", "the scorecard shows the failure")
		testcheck.NoError(t, err)
		commit(batch)
		return observation, parked
	}
	firstFailure, clearedFinding := attempt(fixed, runrecord.OutcomeFailed, "old")
	success, _ := attempt(fixed, runrecord.OutcomeSucceeded, "new")
	recurring, recurringFinding := attempt(fixed, runrecord.OutcomeFailed, "new")
	sameCode, sameCodeFinding := attempt(flaky, runrecord.OutcomeFailed, "same")
	attempt(flaky, runrecord.OutcomeSucceeded, "same")

	// A newer success can age a failure out of the tally without showing
	// that the same request now works. Keep both records visible for review.
	for _, change := range []func(failure, later *runrecord.ServingObservation){
		func(failure, later *runrecord.ServingObservation) { failure.CodeCommit = "" },
		func(failure, later *runrecord.ServingObservation) { later.CodeCommit = "" },
		func(failure, later *runrecord.ServingObservation) {
			later.Verification = string(modelrecipe.StateOutOfDate)
		},
		func(failure, later *runrecord.ServingObservation) { later.Lost = []string{"policy"} },
		func(failure, later *runrecord.ServingObservation) {
			later.Environment = testutil.ArtifactID(t, artifact.KindEvidence, "another machine")
		},
		func(failure, later *runrecord.ServingObservation) {
			later.Policy = testutil.ArtifactID(t, artifact.KindProfile, "changed policy")
		},
		func(failure, later *runrecord.ServingObservation) { failure.UserSize = true },
		func(failure, later *runrecord.ServingObservation) { later.Preset.Width = 512 },
		func(failure, later *runrecord.ServingObservation) { later.SessionReused = true },
	} {
		failure, later := firstFailure, success
		change(&failure, &later)
		read := liveFinding{document: clearedFinding, attempt: failure}
		_, line, proposed := read.said(map[artifact.ID]runrecord.ServingObservation{failure.ID: later}, trunkHistory{})
		if proposed || !strings.HasPrefix(line, "live "+clearedFinding.ID.String()) ||
			!strings.Contains(line, failure.ID.String()) || !strings.Contains(line, later.ID.String()) {
			t.Errorf("insufficient evidence for a fix came back as %q", line)
		}
	}

	agent, batch, err := finding.NewTextBatch("the ranking document is stale", finding.SeverityLow,
		[]string{"docs/report.md"}, []string{"the report ranks a fixed defect"}, "bind the report to evidence", "go test ./cmd/gate")
	testcheck.NoError(t, err)
	commit(batch)
	disposed, batch, err := finding.NewTextBatch("a defect already fixed", finding.SeverityMedium,
		[]string{"internal/x"}, []string{"seen once"}, "fix it", "go test ./internal/x")
	testcheck.NoError(t, err)
	commit(batch)
	_, batch, err = finding.NewDispositionBatch(ctx, store, disposed, finding.StatusClosed, "fixed by the commit that tested it")
	testcheck.NoError(t, err)
	commit(batch)

	read := func(directory string) string {
		t.Helper()
		t.Chdir(directory)
		var output bytes.Buffer
		testcheck.NoError(t, writeFindings(&output, root))
		return output.String()
	}
	proposal := regexp.MustCompile(`^  propose closed (\S+) .*evidence=(\S+): \S`)
	proposals := func(ledger string) map[artifact.ID]string {
		t.Helper()
		proposed := map[artifact.ID]string{}
		for line := range strings.SplitSeq(ledger, "\n") {
			if !strings.HasPrefix(line, "  ") || strings.HasPrefix(line, "  live ") {
				continue
			}
			match := proposal.FindStringSubmatch(line)
			if match == nil {
				t.Errorf("a finding's row is neither live nor a proposed disposition beside its evidence: %q", line)
				continue
			}
			proposed[testcheck.Must(artifact.ParseID(match[1]))(t)] = match[2]
		}
		return proposed
	}
	holds := func(ledger string, lines ...string) {
		t.Helper()
		for _, want := range lines {
			if !slices.ContainsFunc(strings.Split(ledger, "\n"), func(line string) bool { return strings.HasPrefix(line, want) }) {
				t.Errorf("the ledger has no line %q:\n%s", want, ledger)
			}
		}
	}

	ledger := read(checkout)
	if got, want := proposals(ledger), map[artifact.ID]string{clearedFinding.ID: success.ID.String(), kept.ID: later}; !maps.Equal(got, want) {
		t.Errorf("proposed closures = %v, want the cleared failure by %s and the landed path by %s:\n%s", got, success.ID, later, ledger)
	}
	fixedCause := fmt.Sprintf(`cause "inference serving attempt failed: execution_failed" model=%s recipe=%s: 2 live`, model, fixed)
	holds(ledger,
		fixedCause,
		fmt.Sprintf("  propose closed %s attempt=%s evidence=%s: ", clearedFinding.ID, firstFailure.ID, success.ID),
		fmt.Sprintf("  live %s attempt=%s: no newer success of the recipe clears it", recurringFinding.ID, recurring.ID),
		fmt.Sprintf(`cause "inference serving attempt failed: execution_failed" model=%s recipe=%s: 1 live`, model, flaky),
		fmt.Sprintf("  live %s attempt=%s: no newer success of the recipe clears it", sameCodeFinding.ID, sameCode.ID),
		fmt.Sprintf(`cause "left out when step-a/do landed as %s": 2 live`, landing[:12]),
		fmt.Sprintf("  propose closed %s path=kept.go evidence=%s: ", kept.ID, later),
		fmt.Sprintf("  live %s path=lost.go: no trunk commit after the landing changed the path", lost.ID),
		`cause "left out when step-a/do landed as 0123456789ab": 1 live`,
		fmt.Sprintf(`  live %s path=ghost.go: the trunk's history holds 0 commits named "0123456789ab"`, ghost.ID),
		`cause "the ranking document is stale": 1 live`,
		fmt.Sprintf("  live %s severity=low", agent.ID),
		"7 live finding(s) in 5 cause(s), 2 with a proposed closure and the evidence that proves it; 1 closed, 0 refuted, 0 deferred by disposition;",
	)
	if strings.Contains(ledger, disposed.ID.String()) {
		t.Errorf("the disposed finding %s reads as a row:\n%s", disposed.ID, ledger)
	}

	outside := read(t.TempDir())
	if got, want := proposals(outside), map[artifact.ID]string{clearedFinding.ID: success.ID.String()}; !maps.Equal(got, want) {
		t.Errorf("proposed closures outside a checkout = %v, want only the cleared failure:\n%s", got, outside)
	}
	holds(outside,
		fmt.Sprintf("  live %s path=kept.go: no trunk history: the ledger was read outside a checkout", kept.ID),
		"7 live finding(s) in 5 cause(s), 1 with a proposed closure",
	)
}
