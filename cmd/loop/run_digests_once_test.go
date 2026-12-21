package main

import (
	"context"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/testcheck"
)

// TestEveryValidateOfARunReadsItsRecord holds a measurement run to one hash of each unchanged model file (SQA-525):
// the same record and cell credit across phases, without a second catalog pass.
func TestEveryValidateOfARunReadsItsRecord(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	gitFixture(t, repository, "commit", "-q", "--allow-empty", "-m", "measured")
	checkout := filepath.Join(repository, "cycle")
	gitFixture(t, repository, "worktree", "add", "-q", "--detach", checkout, "HEAD")
	run := &runRecorder{trunk: trunkAt(t, repository)}
	record := run.environment()[0]
	started := map[string][]string{}
	start := func(_ context.Context, output io.Writer, _, _ string, environment []string, arguments ...string) error {
		name := strings.Join(arguments, " ")
		started[name] = environment
		if name != "-reached" {
			return nil
		}
		_, err := io.WriteString(output, `{"run":[],"background":[]}`)
		return err
	}
	testcheck.NoError(t, measureScorecard(t.Context(), checkout, t.TempDir(), nil, run, trunkAt(t, repository), start))
	for _, name := range []string{"-reached", preflightStep, lanesStep, cellsStep, publicationStep} {
		environment, ran := started[name]
		if !ran || !slices.Contains(environment, record) {
			t.Errorf("validate %s was started (%t) with %q; want the run's record %q among it", name, ran, environment, record)
		}
	}
	if environment := started[cellsStep]; !slices.ContainsFunc(environment, func(setting string) bool {
		return strings.HasPrefix(setting, clioptions.CycleCreditEnvironment+"=")
	}) {
		t.Errorf("the cells phase was started with %q; want the cycle's credit beside the run's record", environment)
	}
}
