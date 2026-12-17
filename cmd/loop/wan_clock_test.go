package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/landing"
	"overgo/internal/quietmachine"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock/record"
)

// wanBatch loads the complete, unmodified 24-sitting Linux reference. The
// order of the recorded lines is deliberately independent of dispatch.
func wanBatch(t *testing.T) map[record.WanClock]record.Timing {
	raw := testcheck.Must(os.ReadFile("../../internal/scorecard/wan_workflow_time.jsonl"))(t)
	batch := map[record.WanClock]record.Timing{}
	for line := range bytes.Lines(raw) {
		var timing record.Timing
		testcheck.NoError(t, strictjson.DecodeBytes(line, &timing))
		s := timing.Runs[0].Sections[0]
		clock := record.WanClock{Variant: s.Section, Preset: s.Preset, Mode: "wall"}
		if len(s.Launches) > 0 {
			clock.Mode = "launches"
		}
		if s.AllocatedBytes > 0 {
			clock.Mode = "allocations"
		}
		testcheck.NoError(t, clock.Check(timing, timing.Commit, timing.Machine))
		batch[clock] = timing
	}
	if len(batch) != 24 {
		t.Fatalf("got %d baseline sittings", len(batch))
	}
	return batch
}

func TestWorkflowRecordingResumesOnlyMissingSittings(t *testing.T) {
	batch := wanBatch(t)
	var clocks []record.WanClock
	for _, mode := range []string{"wall", "launches", "allocations"} {
		clocks = append(clocks, testcheck.Must(wanSelection(mode, ""))(t)...)
	}
	root := t.TempDir()
	first := batch[clocks[0]]
	build := record.WanBuild{Commit: first.Commit, Machine: first.Machine}
	var ran []record.WanClock
	run := func(c record.WanClock, stage string) error {
		ran = append(ran, c)
		return writeWanJSON(filepath.Join(stage, "timing.jsonl"), batch[c])
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	err := resumeWan(ctx, root, build, clocks, io.Discard, func(c record.WanClock, stage string) error {
		if c == clocks[2] {
			cancel()
		}
		return run(c, stage)
	})
	if !errors.Is(err, context.Canceled) || !slices.Equal(ran, clocks[:3]) {
		t.Fatalf("interrupted run %v: %v", ran, err)
	}
	ran = nil
	for range 2 {
		testcheck.NoError(t, resumeWan(t.Context(), root, build, clocks, io.Discard, run))
	}
	if !slices.Equal(ran, clocks[2:]) {
		t.Fatalf("resumed %v", ran)
	}
	for _, clock := range clocks {
		timing := testcheck.Must(clock.Read(root, build))(t)
		if timing.At != batch[clock].At {
			t.Fatal("incorrect resumed time")
		}

	}
	for _, name := range []string{"t2v-81f", "other/eight-bit-attention", "t2v-81f/workflow-precision,t2v-81f/workflow-precision"} {
		if _, err := wanSelection("wall", name); err == nil {
			t.Errorf("accepted %q", name)
		}
	}
	for _, mode := range []string{"wall", "launches", "allocations", "profile"} {
		c := testcheck.Must(wanSelection(mode, "t2v-33f/eight-bit-attention"))(t)[0]
		cmd := testcheck.Must(wanBenchmark(root, "wan-clock.test", filepath.Join(root, "stage"), nil, c))(t)
		if !slices.Contains(cmd.Args, "-test.bench=^BenchmarkTheOfficialWanT2VWorkflow$/^eight-bit-attention$/^t2v-33f$") ||
			slices.Contains(cmd.Env, record.LaunchProfileEnv+"=1") != (mode == "launches" || mode == "profile") ||
			slices.Contains(cmd.Env, record.AllocationEnv+"=1") != (mode == "allocations") ||
			slices.Contains(cmd.Args, "-wan-frames="+filepath.Join(root, "stage")) != (mode == "profile") {
			t.Fatalf("wrong %s command: %+v", mode, cmd)
		}
	}
	for _, bad := range []record.Timing{batch[clocks[1]], batch[clocks[2]], batch[clocks[8]], batch[clocks[16]], {}} {
		if err := clocks[0].Check(bad, build.Commit, build.Machine); err == nil {
			t.Fatal("accepted a different or partial sitting")
		}
	}
	dir := filepath.Join(root, clocks[0].Name())
	path := filepath.Join(dir, "timing.jsonl")
	raw := testcheck.Must(os.ReadFile(path))(t)
	first.Runs[2].Sections[0].Seed++
	if err := clocks[0].Check(first, build.Commit, build.Machine); err == nil {
		t.Fatal("accepted a different held-out seed")
	}
	for _, bad := range [][]byte{raw[:len(raw)/2], append(slices.Clone(raw), raw...), append(slices.Clone(raw), ' ')} {
		testcheck.NoError(t, os.WriteFile(path, bad, 0o600))
		if err := resumeWan(t.Context(), root, build, clocks, io.Discard, run); err == nil {
			t.Fatal("accepted partial, duplicate or changed evidence")
		}
	}
}

func wanFixtureRoots(t *testing.T) (string, string) {
	t.Helper()
	repo, data := t.TempDir(), t.TempDir()
	t.Setenv(dataroot.Env, data)
	for _, dir := range []string{"overgodb-store", "models/wan-official", "references/comfy/wan-official"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(data, dir), 0o700))
	}
	return repo, data
}

// TestWanClocksUseDataScratchAndPreserveControls checks the same saved pin
// from two checkouts. A corrupt pin must stop both before either builds.
func TestWanClocksUseDataScratchAndPreserveControls(t *testing.T) {
	repo, data := wanFixtureRoots(t)
	gitFixture(t, repo, "init", "-q")
	testcheck.WriteTextFile(t, repo, "tmp", "the checkout cannot hold scratch")
	gitFixture(t, repo, "add", "tmp")
	gitFixture(t, repo, "commit", "-q", "-m", "clock source")
	head := gitFixture(t, repo, "rev-parse", "HEAD")
	other := t.TempDir()
	gitFixture(t, repo, "clone", "-q", repo, other)
	root := filepath.Join(data, "scratch", "wan-clock", head)
	testcheck.WriteTextFile(t, root, "build/pin.json", "{}")
	for _, checkout := range []string{repo, other} {
		err := recordWan(t.Context(), checkout, os.Environ(), head, "", nil, io.Discard)
		if err == nil || !strings.Contains(err.Error(), "wrong source commit") {
			t.Fatalf("ignored existing pin in %s: %v", root, err)
		}
	}
}

// TestWorkflowRecordingRefusesAnUnpinnedBuild exercises the real Go build,
// benchmark selector, publication and turn lifetimes on a private fixture.
func TestWorkflowRecordingRefusesAnUnpinnedBuild(t *testing.T) {
	repo, data := wanFixtureRoots(t)
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("wan-clock"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	testcheck.WriteTextFile(t, repo, "docs/sqa_findings.json", "pinned")
	testcheck.WriteTextFile(t, repo, "docs/plan.json", "pinned")
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, ".gitignore", "/tmp/\n")
	testcheck.WriteTextFile(t, repo, "internal/latentvideo/clock_test.go", `//go:build modeltest

package latentvideo
import ("os";"testing")
func BenchmarkTheOfficialWanT2VWorkflow(b *testing.B){
 for _,preset:=range []string{"workflow-precision","eight-bit-attention"} {
  b.Run(preset+"/t2v-81f",func(b *testing.B){
   if os.Getenv("OVERGO_QUIET_MACHINE_HELD")!="exclusive" || os.Getenv("OVERGO_CUDA_TEST")!="1" {b.Fatal("missing holds")}
   repo:=os.Getenv("WAN_FIXTURE_ROOT")
   if err:=os.WriteFile(repo+"/docs/sqa_findings.json",[]byte("during "+preset),0600);err!=nil{b.Fatal(err)}
   if got,err:=os.ReadFile("../../docs/sqa_findings.json");err!=nil || string(got)!="pinned"{b.Fatal("saw a review edit",err)}
   raw,err:=os.ReadFile(repo+"/tmp/"+preset)
   if err!=nil{b.Fatal(err)}
   if err:=os.WriteFile("../../"+os.Getenv("OVERGO_WORKFLOW_RECORD"),raw,0600);err!=nil{b.Fatal(err)}
  })
 }
}
`)
	const kernel = "attention_sage_128_f32"
	ptx := func(body string) string {
		return "header\n.visible .entry " + kernel + "(\n)\n{\n" + body + "\n}\nend\n"
	}
	change := func(body string) string {
		testcheck.WriteTextFile(t, repo, "internal/cuda/kernel/ops_f32.ptx", ptx(body))
		testcheck.WriteTextFile(t, repo, "internal/cuda/kernel/manifest_generated.go", "package kernel\nconst OpsF32SHA256 = \""+artifact.SHA256Hex([]byte(ptx(body)))+"\"\n")
		gitFixture(t, repo, "add", "-A")
		gitFixture(t, repo, "commit", "-q", "-m", body)
		return gitFixture(t, repo, "rev-parse", "HEAD")
	}
	gitFixture(t, repo, "init", "-q")
	head := change("before")
	root := filepath.Join(data, "scratch", "wan-clock", head)
	machine := record.Machine(testcheck.Must(runrecord.ThisMachine())(t))
	batch := wanBatch(t)
	clocks := testcheck.Must(wanSelection("wall", "t2v-81f/workflow-precision,t2v-81f/eight-bit-attention"))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(repo, "tmp"), 0o700))
	held, taken := false, 0
	turn := landing.CardTurn{Take: func(string, io.Writer) (func() error, error) {
		if held || !strings.HasPrefix(quietmachine.Status(quietmachine.Current()), "exclusive") {
			t.Fatal("wrong machine/card admission order")
		}
		held = true
		taken++
		return func() error { held = false; return nil }, nil
	}, Holders: func() ([]string, error) { return nil, nil }}
	recordBatch := func() error {
		var log bytes.Buffer
		opts := landing.RunLikeOptions{Repo: repo, Card: true, Turn: turn, Log: &log, WanClock: func(ctx context.Context, repo string, env []string) error {
			return recordWan(ctx, repo, append(env, "WAN_FIXTURE_ROOT="+repo), head, "", clocks, &log)
		}}
		err := runTestsCommand(t.Context(), opts, wanPackage, io.Discard)
		if held || quietmachine.Status(quietmachine.Current()) != "" {
			t.Fatal("leaked a turn")
		}
		return err
	}
	testcheck.WriteTextFile(t, repo, "docs/sqa_findings.json", "before")
	testcheck.WriteTextFile(t, repo, "docs/plan.json", "reordered")
	gitFixture(t, repo, "add", "docs/plan.json")
	for _, mode := range []string{"wall", "launches"} {
		for i, c := range clocks {
			c.Mode = mode
			clocks[i] = c
			timing := batch[c]
			timing.Commit, timing.Machine = head, machine
			testcheck.NoError(t, writeWanJSON(filepath.Join(repo, "tmp", record.WanPreset(c.Preset)), timing))
		}
		testcheck.NoError(t, recordBatch())
	}
	if taken != 2 {
		t.Fatalf("took %d card turns for two batches", taken)
	}
	if got := testcheck.Must(os.ReadFile(filepath.Join(repo, "docs/sqa_findings.json")))(t); string(got) != "during eight-bit-attention" {
		t.Fatalf("lost the review written during a sitting: %q", got)
	}
	testcheck.NoError(t, recordBatch())
	for _, file := range []string{"internal/latentvideo/clock_test.go", "kernels/attention.cu"} {
		testcheck.WriteTextFile(t, repo, file, "changed")
		if err := recordBatch(); err == nil || !strings.Contains(err.Error(), "clean pinned checkout") {
			t.Fatalf("dirty %s admitted or wrong refusal: %v", file, err)
		}
		testcheck.NoError(t, os.Remove(filepath.Join(repo, file)))
		gitFixture(t, repo, "restore", "internal/latentvideo/clock_test.go")
	}
	gitFixture(t, repo, "restore", "--staged", "--worktree", "docs")
	build := testcheck.Must(record.ReadWanBuild(root))(t)
	// Replay the entire baseline on a fixture identity, also on hosts with
	// no driver. No actual timing is ever admitted from this fixture.
	control := filepath.Join(t.TempDir(), head)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(control, "build"), 0o700))
	path := filepath.Join(root, "build", "wan-clock.test")
	testcheck.NoError(t, os.Link(path, filepath.Join(control, "build", "wan-clock.test")))
	build.Device = "fixture"
	testcheck.NoError(t, writeWanJSON(filepath.Join(control, "build", "pin.json"), build))
	var all, want []record.WanClock
	for _, mode := range []string{"wall", "launches", "allocations"} {
		for _, c := range testcheck.Must(wanSelection(mode, ""))(t) {
			all = append(all, c)
			if c.Preset != "" {
				want = append(want, c)
			}
		}
	}
	testcheck.NoError(t, resumeWan(t.Context(), control, build, all, io.Discard, func(c record.WanClock, stage string) error {
		timing := batch[c]
		timing.Commit, timing.Machine = head, machine
		return writeWanJSON(filepath.Join(stage, "timing.jsonl"), timing)
	}))
	// Replace the executable as a rebuild would. In-place writes to a
	// recently executed image can be refused with ETXTBSY.
	image := testcheck.Must(os.ReadFile(path))(t)
	testcheck.NoError(t, os.WriteFile(path+".new", append(image, 'x'), 0o700))
	testcheck.NoError(t, os.Rename(path+".new", path))
	if err := recordBatch(); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("accepted altered binary or wrong refusal: %v", err)
	}
	candidate := build
	candidate.Commit = change("after")
	if err := record.CheckWanBuild(path, candidate); err == nil {
		t.Fatal("accepted the wrong commit")
	}
	reached := func() []record.WanClock {
		return record.WanReached(t.Context(), repo, control, candidate, all, io.Discard)
	}
	if got := reached(); !slices.Equal(got, want) {
		t.Fatalf("reached %v, want the 12 affected sittings", got)
	}
	candidate.Inputs += "changed"
	if !slices.Equal(reached(), all) {
		t.Fatal("reused a mismatched control")
	}
	candidate.Inputs = build.Inputs
	testcheck.WriteTextFile(t, repo, "internal/latentvideo/dispatch.go", "package latentvideo\n")
	candidate.Commit = change("other changes")
	if !slices.Equal(reached(), all) {
		t.Fatal("ignored a dispatch change")
	}
	if err := recordBatch(); err == nil || !strings.Contains(err.Error(), "clean pinned checkout") {
		t.Fatalf("accepted stale source or wrong refusal: %v", err)
	}
}

func TestWanPairsChangeOnlyTheAttentionSchedule(t *testing.T) {
	selected := testcheck.Must(wanSelection("paired", ""))(t)
	if len(selected) != 4 {
		t.Fatalf("need exactly four workflow selections, got %v", selected)
	}
	for _, clock := range selected {
		if clock.Mode != "paired" || clock.Preset != "eight-bit-attention" {
			t.Fatalf("wrong selection: %+v", clock)
		}
	}
	for _, bad := range []string{"camera-zoom-in/workflow-precision", "t2v-81f/eight-bit-attention,t2v-81f/eight-bit-attention"} {
		if _, err := wanSelection("paired", bad); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
	for _, base := range []string{"", "unbound"} {
		if err := wanCommand(t.Context(), "paired", "", "", base); err == nil || !strings.Contains(err.Error(), "control commit") {
			t.Fatalf("control %q: %v", base, err)
		}
	}
}
