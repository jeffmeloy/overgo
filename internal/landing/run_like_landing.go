package landing

import (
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
	"overgo/internal/dataroot"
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
}

// RunLikeLanding runs go test over opts.Packages (defaulting to ./...) in the
// landing's own stable environment (TMPDIR, PATH, driver identity, external
// data digest, and OVERGO_CUDA_TEST=1 when opts.Card is true) without
// -failfast, recording every top-level pass and failure in test_passes.json
// (tools-not-hands/run-like-a-landing).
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
	digest, err := plan.CurrentDataDigest()
	if err != nil {
		return RunLikeReport{}, err
	}
	env = append(env,
		driver.IdentityEnvironment+"="+driver.LibraryIdentity(),
		dataroot.DataDigestEnvironment+"="+digest,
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

	report, runErr := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "go", Args: args, Dir: repo, Env: env},
		testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes, Tests: testProgress(opts.Log, "run-tests")})
	passed, failed, _ := plan.ReportResults(report)
	slices.Sort(passed)
	slices.Sort(failed)
	commit := ""
	if out, qErr := gitauthority.Query(ctx, repo, "rev-parse", "HEAD"); qErr == nil {
		commit = strings.TrimSpace(string(out))
	}
	ended := time.Now()
	recorded := 0
	var recordErr error
	if len(passed) > 0 {
		if err := plan.RecordTestResults(repo, plan.TestResult{Commit: commit, DataDigest: digest, Ended: ended}, passed...); err != nil {
			recordErr = errors.Join(recordErr, err)
		} else {
			recorded += len(passed)
		}
	}
	if len(failed) > 0 {
		if err := plan.RecordTestResults(repo, plan.TestResult{Commit: commit, DataDigest: digest, Failed: true, Ended: ended}, failed...); err != nil {
			recordErr = errors.Join(recordErr, err)
		} else {
			recorded += len(failed)
		}
	}
	ran := RunLikeReport{
		Commit:   commit,
		Passed:   passed,
		Failed:   failed,
		TempDir:  tempDir,
		Recorded: recorded,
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
