package main

import (
	"context"
	"debug/buildinfo"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/fsatomic"
	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/runrecord"
	"overgo/internal/workflowclock/record"
	"overgo/internal/worklease"
)

const wanPackage = "./internal/latentvideo"

// wanSelection bounds a turn to one mode of the named benchmarks. The
// shorter, non-scorecard T2V clock is available only by explicit request.
func wanSelection(mode, names string) ([]record.WanClock, error) {
	if !slices.Contains([]string{"wall", "launches", "allocations", "profile", "paired"}, mode) {
		return nil, fmt.Errorf("unknown Wan clock %q", mode)
	}
	var clocks []record.WanClock
	if names == "" {
		for _, variant := range []string{"t2v-81f", "inp-published", "control-published", "camera-zoom-in"} {
			for _, preset := range []string{"", "eight-bit-attention"} {
				if mode == "paired" && preset == "" {
					continue
				}
				clocks = append(clocks, record.WanClock{Variant: variant, Preset: preset, Mode: mode})
			}
		}
		return clocks, nil
	}
	for name := range strings.SplitSeq(names, ",") {
		variant, preset, _ := strings.Cut(name, "/")
		_, known := record.WanRequests[variant]
		if !known || preset != "eight-bit-attention" && (preset != "workflow-precision" || mode == "paired") {
			return nil, fmt.Errorf("unknown Wan variant/precision %q", name)
		}
		if preset == "workflow-precision" {
			preset = ""
		}
		clock := record.WanClock{Variant: variant, Preset: preset, Mode: mode}
		if slices.Contains(clocks, clock) {
			return nil, fmt.Errorf("duplicate Wan sitting %s", name)
		}
		clocks = append(clocks, clock)
	}
	return clocks, nil
}

// wanHead admits edits to the two review documents only. The service
// measures a detached commit, never these edits or the live checkout.
func wanHead(ctx context.Context, repo, commit string) (string, error) {
	revision, err := gitauthority.Query(ctx, repo, "rev-parse", "HEAD")
	if err != nil {
		return "", err
	}
	head := strings.TrimSpace(string(revision))
	status, err := gitauthority.Query(ctx, repo, "status", "--porcelain", "--untracked-files=all", "--",
		".", ":(top,exclude)docs/plan.json", ":(top,exclude)docs/sqa_findings.json")
	if err != nil {
		return "", err
	}
	if len(status) != 0 || commit != "" && head != commit {
		return "", fmt.Errorf("the Wan clocks require a clean pinned checkout except for plan and review edits, got %s: %s", head, status)
	}
	return head, nil
}

// wanCommand starts the same executable under the user manager. Type=exec
// keeps a go run binary alive until the manager has actually executed it.
func wanCommand(ctx context.Context, mode, names, commit, base string) error {
	clocks, err := wanSelection(mode, names)
	if err != nil {
		return err
	}
	if (mode == "paired" || base != "") && !worklease.ValidCommit(base) {
		return errors.New("use -wan-base with a full control commit")
	}
	head, err := wanHead(ctx, loopWorktree, commit)
	if err != nil {
		return err
	}
	if base != "" && (len(base) != len(head) || base == head) {
		return errors.New("use a distinct full Wan control commit")
	}
	if mode == "paired" {
		clocks, err = record.WanPairs(ctx, loopWorktree, base, head, clocks)
		if err != nil {
			return err
		}
	}
	if commit == "" {
		exe, err := os.Executable()
		if err != nil {
			return err
		}
		repo, err := os.Getwd()
		if err != nil {
			return err
		}
		if os.Getenv(dataroot.Env) == "" {
			return fmt.Errorf("set %s for the Wan service", dataroot.Env)
		}
		args := []string{"systemd-run", "--user", "--collect", "--service-type=exec", "--expand-environment=no", "--working-directory=" + repo,
			"--unit=overgo-wan-" + head + "-" + mode, "--setenv=" + dataroot.Env, "--setenv=PATH"}
		for _, name := range []string{"CUDA_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"} {
			if _, set := os.LookupEnv(name); set {
				args = append(args, "--setenv="+name)
			}
		}
		args = append(args, exe, "-run-tests", "-card", "-wan-clock", mode, "-run="+names, "-wan-commit", head, "-wan-base="+base)
		return runToolEnv(ctx, os.Environ(), nil, os.Stdout, os.Stderr, args...)
	}
	// Both schedules execute the changed entry. Never skip one by reach.
	if mode == "paired" {
		base = ""
	}
	opts := landing.RunLikeOptions{Repo: loopWorktree, Run: "Wan " + mode, Card: true, Log: os.Stderr}
	opts.WanClock = func(ctx context.Context, repo string, env []string) error {
		return recordWan(ctx, repo, env, commit, base, clocks, os.Stderr)
	}
	return runTestsCommand(ctx, opts, wanPackage, os.Stdout)
}

// wanInputs uses the same input fingerprints as cell credit, limited to
// the model and reference trees these benchmarks actually read.
func wanInputs(roots dataroot.Roots) (string, error) {
	var hashes []string
	for _, dir := range []string{filepath.Join(roots.Models, "wan-official"), filepath.Join(roots.References(), "comfy", "wan-official")} {
		if _, err := os.Stat(dir); err != nil {
			return "", err
		}
		digest, err := plan.TreeDigest(filepath.Dir(dir), filepath.Base(dir))
		if err != nil {
			return "", err
		}
		hashes = append(hashes, digest)
	}
	return strings.Join(hashes, "/"), nil
}

func writeWanJSON(path string, v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(raw, '\n'), 0o600)
}

func pinWan(ctx context.Context, repo, root string, env []string, build record.WanBuild) (record.WanBuild, error) {
	if _, err := os.Lstat(filepath.Join(root, "build")); errors.Is(err, os.ErrNotExist) {
		_, err = fsatomic.PublishDirectory(root, "build", 0o700, func(stage string) error {
			path := filepath.Join(stage, "wan-clock.test")
			output, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: "go", Dir: repo,
				Args: []string{"test", "-c", "-buildvcs=true", "-tags=modeltest", "-o", path, wanPackage},
				Env:  append(slices.Clone(env), "GOWORK=off", "GOFLAGS=", "GOENV=off")})
			if err != nil {
				return fmt.Errorf("build Wan clock: %w: %s", err, output)
			}
			info, err := buildinfo.ReadFile(path)
			if err != nil {
				return err
			}
			file, err := artifact.IdentifyFile(artifact.KindFile, path)
			if err != nil {
				return err
			}
			build.Compiler, build.SHA256 = info.GoVersion, file.DigestHex()
			if err := record.CheckWanBuild(path, build); err != nil {
				return err
			}
			return writeWanJSON(filepath.Join(stage, "pin.json"), build)
		})
		if err != nil {
			return build, err
		}
	}
	pinned, err := record.ReadWanBuild(root)
	if err != nil {
		return build, err
	}
	if pinned.Inputs != build.Inputs || pinned.Device != build.Device || pinned.Machine != build.Machine {
		return build, errors.New("the Wan machine or inputs changed since the build")
	}
	return pinned, nil
}

// recordWan runs the named clocks one at a time inside RunLikeLanding's turns.
func recordWan(ctx context.Context, repo string, env []string, commit, base string, clocks []record.WanClock, log io.Writer) (err error) {
	// Admission may have waited for the machine. Pin again before building.
	if _, err := wanHead(ctx, repo, commit); err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	// Builds and completed sittings follow the data across checkouts.
	// The private source and its timing file last only for this turn.
	clocksDir := filepath.Join(roots.Scratch(), "wan-clock")
	root := filepath.Join(clocksDir, commit)
	if err := os.MkdirAll(root, 0o700); err != nil {
		return err
	}
	source, err := os.MkdirTemp(root, ".source-")
	if err != nil {
		return err
	}
	remove, err := gitauthority.DetachedCheckout(ctx, repo, source, commit)
	if err != nil {
		return errors.Join(err, os.RemoveAll(source))
	}
	defer func() { err = errors.Join(err, remove()) }()
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return err
	}
	inputs, err := wanInputs(roots)
	if err != nil {
		return err
	}
	build, err := pinWan(ctx, source, root, env, record.WanBuild{Commit: commit, Machine: record.Machine(machine), Device: plan.MachineIdentity(), Inputs: inputs})
	if err != nil {
		return err
	}
	if base != "" {
		clocks = record.WanReached(ctx, repo, filepath.Join(clocksDir, base), build, clocks, log)
	}
	path := filepath.Join(root, "build", "wan-clock.test")
	return resumeWan(ctx, root, build, clocks, log, func(clock record.WanClock, dir string) error {
		check := func() error {
			head, clean, err := gitauthority.CleanHead(ctx, source)
			if err != nil {
				return err
			}
			now, err := wanInputs(roots)
			if err != nil {
				return err
			}
			if !clean || head != commit || inputs != now || plan.MachineIdentity() != build.Device {
				return errors.New("the Wan source, machine or inputs changed")
			}
			return record.CheckWanBuild(path, build)
		}
		if err := check(); err != nil {
			return err
		}
		cmd, err := wanBenchmark(source, path, dir, env, clock)
		if err != nil {
			return err
		}
		cmd.Stdout, cmd.Stderr = log, log
		result, err := processcontrol.Run(ctx, cmd)
		if err != nil {
			return err
		}
		if result.ExitCode != 0 {
			return fmt.Errorf("%s exited %d", clock.Name(), result.ExitCode)
		}
		if err := check(); err != nil {
			return err
		}
		return fsatomic.Replace(filepath.Join(source, wanTiming), filepath.Join(dir, "timing.jsonl"))
	})
}

// The workflow clock appends only inside its source checkout. Move the
// completed record into the same private stage as its RGB before publication.
const wanTiming = "tmp/wan-timing.jsonl"

func wanBenchmark(repo, path, dir string, env []string, clock record.WanClock) (processcontrol.Command, error) {
	if err := os.MkdirAll(filepath.Dir(filepath.Join(repo, wanTiming)), 0o700); err != nil {
		return processcontrol.Command{}, err
	}
	name := "BenchmarkTheOfficialWanConditionedWorkflows"
	if strings.HasPrefix(clock.Variant, "t2v-") {
		name = "BenchmarkTheOfficialWanT2VWorkflow"
	}
	bench := "^" + name + "$/^" + record.WanPreset(clock.Preset) + "$/^" + clock.Variant + "$"
	args := []string{"-test.run=^$", "-test.bench=" + bench, "-test.benchtime=1x", "-test.timeout=0", "-test.v"}
	if clock.OpsCommit != "" {
		args = append(args, "-wan-ops="+clock.OpsCommit)
	}
	launch, allocation := "0", "0"
	if clock.Mode == "launches" || clock.Mode == "profile" {
		launch = "1"
	}
	if clock.Mode == "allocations" {
		allocation = "1"
	}
	if clock.Mode == "profile" {
		args = append(args, "-wan-frames="+dir)
	}
	env = append(slices.Clone(env), record.RecordEnv+"="+wanTiming, record.LaunchProfileEnv+"="+launch, record.AllocationEnv+"="+allocation)
	return processcontrol.Command{Path: path, Dir: filepath.Join(repo, wanPackage), Args: args, Env: env}, nil
}

// resumeWan validates all saved sittings before spending another card minute.
// A killed writer leaves only a private stage. No later run can splice its RGB
// or partial clocks into a completed sitting.
func resumeWan(ctx context.Context, root string, build record.WanBuild, clocks []record.WanClock, log io.Writer, run func(record.WanClock, string) error) error {
	var missing []record.WanClock
	seen := map[string]bool{}
	for _, clock := range clocks {
		if _, err := os.Lstat(filepath.Join(root, clock.Name())); errors.Is(err, os.ErrNotExist) {
			missing = append(missing, clock)
			continue
		}
		timing, err := clock.Read(root, build)
		if err != nil {
			return err
		}
		if seen[timing.At] {
			return fmt.Errorf("duplicate Wan timing at %s", timing.At)
		}
		seen[timing.At] = true
		fmt.Fprintln(log, "verified", clock.Name())
	}
	for _, clock := range missing {
		if err := ctx.Err(); err != nil {
			return err
		}
		fmt.Fprintln(log, "recording", clock.Name())
		_, err := fsatomic.PublishDirectory(root, clock.Name(), 0o700, func(stage string) error {
			if err := run(clock, stage); err != nil {
				return err
			}
			receipt, timing, err := clock.Inspect(stage, build)
			if err != nil {
				return err
			}
			if seen[timing.At] {
				return fmt.Errorf("duplicate Wan timing at %s", timing.At)
			}
			seen[timing.At] = true
			if err := ctx.Err(); err != nil {
				return err
			}
			return writeWanJSON(filepath.Join(stage, "receipt.json"), receipt)
		})
		if err != nil {
			return fmt.Errorf("record %s: %w", clock.Name(), err)
		}
	}
	return nil
}
