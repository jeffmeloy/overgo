package landing

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"time"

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
	Run      string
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
	digest := plan.CurrentDataDigest()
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
	if pattern := strings.TrimSpace(opts.Run); pattern != "" {
		args = append(args, "-run", pattern)
	}
	packages := opts.Packages
	if len(packages) == 0 {
		packages = []string{"./..."}
	}
	args = append(args, packages...)

	var output, diagnostics bytes.Buffer
	var stdout io.Writer = &output
	if opts.Log != nil {
		stdout = io.MultiWriter(&output, &testEventLogger{lane: "run-tests", log: opts.Log})
	}
	receipt, runErr := processcontrol.Run(ctx, processcontrol.Command{
		Path:   "go",
		Args:   args,
		Dir:    repo,
		Env:    env,
		Stdout: stdout,
		Stderr: &diagnostics,
	})
	passed, failed := parseTestOutcomes(output.String())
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
	report := RunLikeReport{
		Commit:   commit,
		Passed:   passed,
		Failed:   failed,
		TempDir:  tempDir,
		Recorded: recorded,
	}
	if runErr != nil || receipt.ExitCode != 0 {
		detail := formatRunLikeFailure(output.String(), diagnostics.String())
		if opts.Log != nil && detail != "" {
			_, _ = fmt.Fprintln(opts.Log, detail)
		}
		if runErr != nil {
			return report, errors.Join(runErr, recordErr)
		}
		base := fmt.Errorf("go test exited %d (%d passed, %d failed)", receipt.ExitCode, len(passed), len(failed))
		if detail != "" {
			base = fmt.Errorf("%w\n%s", base, detail)
		}
		return report, errors.Join(base, recordErr)
	}
	return report, recordErr
}

// formatRunLikeFailure combines failing test assertion tails and Go 1.24+
// build-output diagnostics from go test -json output with stderr so callers
// never need a separate raw go test run to read why a test or build failed.
func formatRunLikeFailure(stdout, stderr string) string {
	var parts []string
	if summary := strings.TrimSpace(testevidence.FailureSummary(stdout)); summary != "" {
		parts = append(parts, summary)
	}
	if buildOut := extractBuildOutput(stdout); buildOut != "" {
		parts = append(parts, buildOut)
	}
	if diag := strings.TrimSpace(stderr); diag != "" {
		parts = append(parts, diag)
	}
	return strings.Join(parts, "\n")
}

// extractBuildOutput gathers compiler diagnostics from go test -json
// build-output events.
func extractBuildOutput(raw string) string {
	var out strings.Builder
	for line := range strings.Lines(raw) {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "{") {
			continue
		}
		var event struct {
			Action string `json:"Action"`
			Output string `json:"Output"`
		}
		if json.Unmarshal([]byte(trimmed), &event) == nil && event.Action == "build-output" && event.Output != "" {
			out.WriteString(event.Output)
		}
	}
	return strings.TrimSpace(out.String())
}

// parseTestOutcomes extracts sorted, deduplicated top-level passed and failed
// test keys ("<pkg> <TestName>") from go test -json output.
func parseTestOutcomes(raw string) (passed, failed []string) {
	passSet := map[string]bool{}
	failSet := map[string]bool{}
	for line := range strings.Lines(raw) {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "{") {
			continue
		}
		var event struct {
			Action  string `json:"Action"`
			Package string `json:"Package"`
			Test    string `json:"Test"`
		}
		if json.Unmarshal([]byte(trimmed), &event) != nil || event.Package == "" || event.Test == "" || strings.Contains(event.Test, "/") {
			continue
		}
		key := event.Package + " " + event.Test
		switch event.Action {
		case "pass":
			passSet[key] = true
		case "fail":
			failSet[key] = true
		}
	}
	for key := range passSet {
		if !failSet[key] {
			passed = append(passed, key)
		}
	}
	for key := range failSet {
		failed = append(failed, key)
	}
	slices.Sort(passed)
	slices.Sort(failed)
	return passed, failed
}
