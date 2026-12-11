package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
	"overgo/internal/testevidence"
)

// RunLikeOptions configures RunLikeLanding to execute named tests, packages,
// or all packages in the landing's own stable environment without stopping at
// the first failure and record every result into test_passes.json.
type RunLikeOptions struct {
	Repo     string
	Packages []string
	Tags     string
	Card     bool
	Log      io.Writer
}

// RunLikeReport summarizes one RunLikeLanding invocation.
type RunLikeReport struct {
	Commit   string   `json:"commit,omitzero"`
	Passed   []string `json:"passed,omitempty"`
	Failed   []string `json:"failed,omitempty"`
	TempDir  string   `json:"temp_dir"`
	Recorded int      `json:"recorded"`
	// Unkept says why nothing ran was recorded, where nothing was.
	Unkept string `json:"unkept,omitzero"`
}

// RunLikeLanding runs go test over opts.Packages (defaulting to ./...) in the
// landing's own stable environment (TMPDIR, PATH, driver identity, and
// OVERGO_CUDA_TEST=1 when opts.Card is true) without -failfast, recording every
// top-level pass and failure in test_passes.json, held to the data as its
// build tags say (plan.DataHeld) (tools-not-hands/run-like-a-landing).
func RunLikeLanding(ctx context.Context, opts RunLikeOptions) (RunLikeReport, error) {
	repo, err := filepath.Abs(opts.Repo)
	if err != nil {
		return RunLikeReport{}, err
	}
	env, err := stableTestEnvironment(nil)
	if err != nil {
		return RunLikeReport{}, err
	}
	tempDir := ""
	for _, entry := range env {
		if value, ok := strings.CutPrefix(entry, "TMPDIR="); ok {
			tempDir = value
			break
		}
	}
	// The data a run's results are held to is read as it starts, and none for a run built without the cycle's tags.
	reads, digest, err := plan.DataHeld(opts.Tags, plan.CurrentDataDigest)
	if err != nil {
		return RunLikeReport{}, err
	}
	env = append(env,
		driver.IdentityEnvironment+"="+driver.LibraryIdentity(),
		quietmachine.HeldEnvironment+"=1",
	)
	if opts.Card {
		env = append(env, cudaTestEnvironment)
	}
	args := []string{"test", "-json", "-p=1", "-timeout=0"}
	if tags := strings.TrimSpace(opts.Tags); tags != "" {
		args = append(args, "-tags", tags)
	}
	packages := opts.Packages
	if len(packages) == 0 {
		packages = []string{"./..."}
	}
	args = append(args, packages...)

	// What ran is kept under HEAD only where HEAD is what ran: a checkout with uncommitted changes ran them, and its
	// results kept under HEAD would read as HEAD's, a reverted pass skipping a test that fails there and a reverted
	// failure turning a green trunk red (SQA-684). They are kept in the trunk's checkout, whose records every runner reads.
	commit, clean, err := gitauthority.CleanHead(ctx, repo)
	if err != nil {
		return RunLikeReport{}, err
	}
	report, runErr := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "go", Args: args, Dir: repo, Env: env},
		testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes, Tests: testProgress(opts.Log, "run-tests")})
	passed, failed, _ := plan.ReportResults(report)
	slices.Sort(passed)
	slices.Sort(failed)
	ran := RunLikeReport{Commit: commit, Passed: passed, Failed: failed, TempDir: tempDir}
	var recordErr error
	if !clean {
		ran.Unkept = "the checkout holds uncommitted changes, so what ran is not kept as " + ran.Commit + "'s"
		if opts.Log != nil {
			_, _ = fmt.Fprintln(opts.Log, "run-tests: "+ran.Unkept)
		}
	} else {
		trunk, err := gitauthority.TrunkCheckout(ctx, repo)
		if err != nil {
			return ran, err
		}
		kept, ended, each := cmp.Or(trunk, repo), time.Now(), map[string]plan.TestResult{}
		for _, outcome := range []struct {
			failed bool
			tests  []string
		}{{false, passed}, {true, failed}} {
			for _, test := range outcome.tests {
				each[test] = plan.TestResult{Commit: ran.Commit, DataDigest: digest, Reads: reads, Failed: outcome.failed, Ended: ended}
			}
		}
		if recordErr = plan.RecordEachTestResult(kept, each, RetestLaneNames(ctx)...); recordErr == nil {
			ran.Recorded = len(each)
		}
	}
	if runErr != nil {
		// What failed and why, a failing test's assertion tail or the compiler's diagnostic, comes from the run's own
		// report, so no separate raw go test is needed to read it.
		detail := strings.Join(report.Diagnostics, "\n")
		if opts.Log != nil && detail != "" {
			_, _ = fmt.Fprintln(opts.Log, detail)
		}
		failure := fmt.Errorf("go test: %w (%d passed, %d failed)", runErr, len(passed), len(failed))
		if detail != "" {
			failure = fmt.Errorf("%w\n%s", failure, detail)
		}
		return ran, errors.Join(failure, recordErr)
	}
	return ran, recordErr
}
