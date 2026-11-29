package workflowclock

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheWorkflowClockTimesAnyWorkflowsSections verifies that internal/workflowclock times a stand-in two-section
// workflow across two passes, reads each section's ledger parts (wall, CPU, read bytes), and appends one valid
// committed JSONL record to a repository-relative path.
func TestTheWorkflowClockTimesAnyWorkflowsSections(t *testing.T) {
	t.Setenv(quietmachine.HeldEnvironment, "1")
	root := t.TempDir()
	const record = "docs/verification/standin-workflow-time.jsonl"
	testutil.WriteTextFile(t, root, "sample.bin", strings.Repeat("x", 1<<18), 0o600)
	git := func(args ...string) string {
		t.Helper()
		cmd := exec.CommandContext(t.Context(), "git", append([]string{"-C", root, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "core.hooksPath="}, args...)...)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v %s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "initial")
	head := git("rev-parse", "HEAD")

	samplePath := filepath.Join(root, "sample.bin")
	var out bytes.Buffer
	timing, _, err := MeasureAndAppend(t.Context(), root, record, "overgo-test-workflowclock", &out, nil, []string{"pass-1", "pass-2"}, func(recorded string) ([]SectionSpec, error) {
		return []SectionSpec{
			{
				Name: "text-to-clip",
				Run: func(ctx context.Context) (SectionResult, error) {
					endLoad := processmeasure.Stage(ctx, "load")
					_ = testcheck.Must(os.ReadFile(samplePath))(t)
					endLoad()
					endSample := processmeasure.Stage(ctx, "sampling")
					endSample()
					return SectionResult{Sampling: 12 * time.Millisecond, Passes: 4, PlacedBytes: 4096, ComfyWall: 500 * time.Millisecond}, nil
				},
			},
			{
				Name: "picture-to-clip",
				Run: func(ctx context.Context) (SectionResult, error) {
					endDecode := processmeasure.Stage(ctx, "decode")
					_ = testcheck.Must(os.ReadFile(samplePath))(t)
					endDecode()
					return SectionResult{Sampling: 8 * time.Millisecond, Passes: 2, PlacedBytes: 2048, ComfyWall: 300 * time.Millisecond}, nil
				},
			},
		}, nil
	})
	testcheck.NoError(t, err)
	if timing.Commit != head || !timing.Committed || len(timing.Runs) != 2 {
		t.Fatalf("timing = %+v; want commit %s, committed=true, 2 runs", timing, head)
	}
	raw := strings.TrimSpace(string(testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(record))))(t)))
	var decoded Timing
	testcheck.NoError(t, json.Unmarshal([]byte(raw), &decoded))
	if decoded.Commit != head || !decoded.Committed || len(decoded.Runs) != 2 {
		t.Fatalf("appended record = %+v; want commit %s, committed=true, 2 runs", decoded, head)
	}
	for _, run := range decoded.Runs {
		if run.ComfyMs != 800 || len(run.Sections) != 2 || len(run.Sections[0].Parts) != 2 || len(run.Sections[1].Parts) != 1 {
			t.Errorf("run %s = %+v; want comfy_ms=800 and 2 sections with 2 and 1 parts", run.Recorded, run)
		}
		if run.Sections[0].Parts[0].ReadBytes == 0 {
			t.Errorf("run %s section 0 load part read 0 bytes; want > 0", run.Recorded)
		}
	}
}
