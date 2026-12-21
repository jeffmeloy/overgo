package record

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/processmeasure"
	"overgo/internal/worklease"
)

// WanReached narrows a kernel-only experiment when a matched control
// actually executed other attention. Keep its original source and time:
// skipping a clock never manufactures a candidate timing.
func WanReached(ctx context.Context, repo, root string, build WanBuild, clocks []WanClock, log io.Writer) []WanClock {
	control, err := ReadWanBuild(root)
	base := control.Commit
	if err != nil || control.Inputs != build.Inputs || control.Compiler != build.Compiler || control.Machine != build.Machine || control.Device == "" || control.Device != build.Device {
		fmt.Fprintln(log, "no matching Wan control build, running full selection")
		return clocks
	}
	kernel := wanKernelChange(ctx, repo, base, build.Commit, log)
	if kernel == "" {
		fmt.Fprintln(log, "unknown Wan execution reach, running full selection")
		return clocks
	}
	var reached []WanClock
	for _, clock := range clocks {
		sample, err := clock.Read(root, control)
		if err != nil {
			fmt.Fprintln(log, "no matched control, running full selection:", err)
			return clocks
		}
		trace := sample
		if clock.Mode != "launches" && clock.Mode != "profile" {
			launches := clock
			launches.Mode = "launches"
			trace, err = launches.Read(root, control)
			if err != nil {
				fmt.Fprintln(log, "no matched trace, running full selection:", err)
				return clocks
			}
		}
		if wanUses(trace, kernel) {
			reached = append(reached, clock)
		}
	}
	fmt.Fprintf(log, "%s reached %d/%d sittings at %s, unchanged controls remain at their original commit\n", kernel, len(reached), len(clocks), base)
	return reached
}

func wanUses(trace Timing, kernel string) bool {
	if len(trace.Runs) != 3 || kernel == "" {
		return true
	}
	for _, run := range trace.Runs {
		if len(run.Sections) != 1 || run.Sections[0].Passes <= 0 {
			return true
		}
		var blocks int
		for _, launch := range run.Sections[0].Launches {
			if launch.Kernel == kernel {
				return true
			}
			if launch.Phase == processmeasure.LaunchPhaseKernel && launch.Attention != nil && (launch.Kernel == "attention_flash_bf16_f32" || launch.Kernel == "attention_sage_128_f32") {
				blocks += launch.Launches
			}
		}
		if blocks == 0 || blocks%run.Sections[0].Passes != 0 {
			return true
		}
	}
	return false
}

// wanKernelChange only recognizes an isolated attention entry body edit.
// Changes to dispatch, inputs, ABI, shared PTX or any other entry need all
// clocks. Compare the generated Go binding modulo its verified asset digest.
func wanKernelChange(ctx context.Context, repo, base, head string, log io.Writer) string {
	const ptx = "internal/cuda/kernel/ops_f32.ptx"
	const binding = "internal/cuda/kernel/manifest_generated.go"
	files, err := gitauthority.Query(ctx, repo, "diff", "--name-only", "--no-renames", "-z", base, head,
		"--", ".", ":(exclude)docs/verification/exact-pins/*.json")
	if err != nil {
		fmt.Fprintln(log, "reading Wan kernel change:", err)
		return ""
	}
	for file := range strings.SplitSeq(string(files), "\x00") {
		switch file {
		case "", ptx, binding, "kernels/manifest.json", "docs/plan.json", "docs/sqa_findings.json":
		default:
			if !(strings.HasPrefix(file, "kernels/cuda/") && (strings.HasSuffix(file, ".cu") || strings.HasSuffix(file, ".cuh"))) &&
				!(strings.HasPrefix(file, "internal/cuda/executor/") && strings.HasSuffix(file, "_test.go")) {
				return ""
			}
		}
	}
	blobs, err := gitauthority.Objects(ctx, repo, []string{base + ":" + ptx, head + ":" + ptx, base + ":" + binding, head + ":" + binding})
	if err != nil {
		fmt.Fprintln(log, "reading Wan kernel change:", err)
		return ""
	}
	old, next := blobs[base+":"+ptx], blobs[head+":"+ptx]
	a, b := blobs[base+":"+binding], blobs[head+":"+binding]
	oldHash, newHash := fmt.Appendf(nil, "%x", sha256.Sum256(old)), fmt.Appendf(nil, "%x", sha256.Sum256(next))
	if len(a) == 0 || !bytes.Contains(a, oldHash) || !bytes.Equal(bytes.Replace(a, oldHash, newHash, 1), b) {
		return ""
	}
	return wanEntryChange(old, next)
}

func wanEntryChange(old, next []byte) string {
	if bytes.Equal(old, next) {
		return ""
	}
	for _, kernel := range []string{"attention_sage_128_f32", "attention_flash_bf16_f32"} {
		prefix := []byte("\n.visible .entry " + kernel + "(")
		before, left, found := bytes.Cut(old, prefix)
		after, right, other := bytes.Cut(next, prefix)
		if !found || !other || !bytes.Equal(before, after) {
			continue
		}
		header, left, found := bytes.Cut(left, []byte("\n{\n"))
		signature, right, other := bytes.Cut(right, []byte("\n{\n"))
		if !found || !other || !bytes.Equal(header, signature) {
			continue
		}
		_, tail, found := bytes.Cut(left, []byte("\n}\n"))
		_, rest, other := bytes.Cut(right, []byte("\n}\n"))
		if found && other && bytes.Equal(tail, rest) {
			return kernel
		}
	}
	return ""
}

// WanOps reads the compiled module from a full, immutable Git revision.
func WanOps(ctx context.Context, repo, commit string) ([]byte, error) {
	if !worklease.ValidCommit(commit) {
		return nil, fmt.Errorf("invalid Wan module commit %q", commit)
	}
	return gitauthority.Query(ctx, repo, "show", commit+"^{commit}:internal/cuda/kernel/ops_f32.ptx")
}

// WanPairs changes only the Sage entry in the current benchmark. A historical
// executable could change the recorder, contention checks or inference code.
func WanPairs(ctx context.Context, repo, base, head string, selected []WanClock) ([]WanClock, error) {
	old, err := WanOps(ctx, repo, base)
	if err != nil {
		return nil, err
	}
	next, err := WanOps(ctx, repo, head)
	if err != nil {
		return nil, err
	}
	return wanPairs(base, head, old, next, selected)
}

func wanPairs(base, head string, old, next []byte, selected []WanClock) ([]WanClock, error) {
	if wanEntryChange(old, next) != "attention_sage_128_f32" {
		return nil, fmt.Errorf("paired Wan schedules must differ only in the Sage attention entry body")
	}
	control := WanClock{OpsCommit: base, OpsSHA256: fmt.Sprintf("%x", sha256.Sum256(old))}
	trial := WanClock{OpsCommit: head, OpsSHA256: fmt.Sprintf("%x", sha256.Sum256(next))}
	var clocks []WanClock
	for _, c := range selected {
		a, b := control, trial
		// Maintain the same counterbalance even when resuming a subset.
		if c.Variant == "inp-published" || c.Variant == "camera-zoom-in" {
			a, b = b, a
		}
		a.Variant, b.Variant = c.Variant, c.Variant
		a.Preset, b.Preset = c.Preset, c.Preset
		a.Mode, b.Mode = "wall", "wall"
		clocks = append(clocks, a, b)
		ref := trial
		ref.Mode, ref.Variant = "profile", c.Variant
		a.Mode, b.Mode = ref.Mode, ref.Mode
		clocks = append(clocks, ref, b, a)
	}
	return clocks, nil
}
