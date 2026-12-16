package scorecard

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock/record"
)

// These clocks share the baseline's inference sources except for the storage
// calls in block_conditioned_diffusion.go. Both capture RGB only on separate
// launch profiles. The vision-only control keeps the old unfused GELU.
const (
	wanSiteRevision   = "6b2dd650e7a7b746a44915755cd0222ac30e5563"
	wanVisionRevision = "1bd378a3148524aaf751e3828e2dd32478ded9db"
)

// wanClipPair retains the sufficient statistics for pixelPSNR before lossy
// encoding. Each digest covers the concatenated RGB frames in decode order.
type wanClipPair struct {
	ControlAt string   `json:"control_at"`
	TrialAt   string   `json:"trial_at"`
	Run       string   `json:"run"`
	Seed      int64    `json:"seed"`
	Control   string   `json:"control_sha256"`
	Trial     string   `json:"trial_sha256"`
	Squared   []uint64 `json:"frame_squared_errors"`
}

var wanReplay = flag.String("wan-replay", "", "verify the original pre-encode RGB captures or a loop Wan clock build directory")
var wanControl = flag.String("wan-control", "", "with -wan-replay: original build folder supplying proven unaffected profiles")
var wanReduce = flag.String("wan-reduce", "", "with -wan-replay: write the replayed profile pairs to a new JSON file")

func (tc wanCase) compareFrames(t *testing.T, reference, candidate string, control, trial record.Timing, index int) wanClipPair {
	t.Helper()
	run := trial.Runs[index]
	pair := wanClipPair{ControlAt: control.At, TrialAt: trial.At, Run: run.Recorded, Seed: run.Sections[0].Seed}
	read := func(dir string, source record.RunTime, i int) []byte {
		clock := record.WanClock{Variant: tc.variant, Preset: source.Sections[0].Preset}
		name := clock.WanFrame(dir, source, i)
		pixels := testcheck.Must(os.ReadFile(name))(t)
		if len(pixels) != 3*tc.width*tc.height {
			t.Fatalf("%s has %d bytes", name, len(pixels))
		}
		return pixels
	}
	ref, got := sha256.New(), sha256.New()
	for frame := range tc.frames {
		a, b := read(reference, control.Runs[index], frame), read(candidate, run, frame)
		ref.Write(a)
		got.Write(b)
		var squared uint64
		for i, value := range a {
			d := int(value) - int(b[i])
			squared += uint64(d * d)
		}
		pair.Squared = append(pair.Squared, squared)
	}
	pair.Control, pair.Trial = hex.EncodeToString(ref.Sum(nil)), hex.EncodeToString(got.Sum(nil))
	return pair
}

func (tc wanCase) checkClips(t *testing.T, all []wanClipPair, arm string, control, trial record.Timing) {
	t.Helper()
	var fit wanClipPair
	for _, run := range trial.Runs {
		var pair wanClipPair
		for _, clip := range all {
			if clip.TrialAt == trial.At && clip.Run == run.Recorded {
				if pair.TrialAt != "" {
					t.Fatalf("duplicate clip %s %s", trial.At, run.Recorded)
				}
				pair = clip
			}
		}
		if pair.ControlAt != control.At || pair.Seed != run.Sections[0].Seed || len(pair.Squared) != tc.frames ||
			!artifact.ValidHexDigest(pair.Control) || !artifact.ValidHexDigest(pair.Trial) || pair.Control == pair.Trial {
			t.Errorf("incomplete or mismatched %s clip at %s", run.Recorded, trial.At)
			continue
		}
		switch run.Recorded {
		case "pass-1":
			fit = pair
		case "pass-2":
			if pair.Control != fit.Control || pair.Trial != fit.Trial || !slices.Equal(pair.Squared, fit.Squared) {
				t.Errorf("fit clip changed on warm replay at %s", trial.At)
			}
		case "seed-2":
			if pair.Control == fit.Control || pair.Trial == fit.Trial {
				t.Errorf("held-out clip repeated the fit clip at %s", trial.At)
			}
		}
		peak := uint64(3 * tc.width * tc.height * 255 * 255)
		mean, worst := 0.0, math.Inf(1)
		changed := false
		for _, squared := range pair.Squared {
			if squared > peak {
				t.Fatalf("invalid RGB error %d above %d", squared, peak)
			}
			psnr := 99.0
			if squared != 0 {
				changed = true
				psnr = 10 * math.Log10(float64(peak)/float64(squared))
			}
			mean += psnr / float64(tc.frames)
			worst = min(worst, psnr)
		}
		t.Logf("%s %s seed %d: %d frames, mean %.2f dB, worst %.2f dB", arm, pair.Run, pair.Seed, tc.frames, mean, worst)
		// wanEightBitFramePSNR in the real-model test applies per clip.
		if mean < 22 || !changed {
			t.Errorf("seed %d misses the 22 dB mean or has no changed frame", pair.Seed)
		}
	}
}

func wanSitting(t *testing.T, timings []record.Timing, preset string, profile bool) record.Timing {
	t.Helper()
	var match record.Timing
	for _, timing := range timings {
		first := timing.Runs[0].Sections[0]
		if first.Preset != preset || (len(first.Launches) > 0) != profile || first.AllocatedBytes != 0 {
			continue
		}
		if match.At != "" {
			t.Fatalf("duplicate preset %q profile %t", preset, profile)
		}
		for _, run := range timing.Runs {
			s := run.Sections[0]
			if s.Preset != preset || (len(s.Launches) > 0) != profile || s.AllocatedBytes != 0 || s.AllocatedObjects != 0 ||
				run.Milliseconds != s.Milliseconds || run.ComfyMs != s.ComfyMs ||
				s.Milliseconds < s.SamplingMs || s.SamplingMs <= 0 || s.PeakDeviceBytes == 0 || s.KernelLaunches == 0 ||
				(s.GraphLaunches == 0) != profile {
				t.Fatalf("inconsistent %s %s at %s", s.Section, run.Recorded, timing.At)
			}
		}
		match = timing
	}
	if match.At == "" {
		t.Fatalf("missing preset %q profile %t", preset, profile)
	}
	return match
}

// Cold prompt encoding has GELUs of its own. Match their count to the same
// pass of the workflow-precision control, then account for every block.
func wanEpilogues(s record.SectionTime) (adds, gelu, fused int) {
	for _, l := range s.Launches {
		switch {
		case l.Phase == processmeasure.LaunchPhaseLibrary && l.Part == "bf16_round" && l.Kernel == "cublaslt_bf16_matmul":
			fused += l.Launches
		case l.Phase == processmeasure.LaunchPhaseKernel && l.Part == "add" && l.Kernel == "gelu_tanh_exact_f32":
			gelu += l.Launches
		case l.Phase == processmeasure.LaunchPhaseKernel && l.Part == "add" && l.Kernel == "add_f32":
			adds += l.Launches
		}
	}
	return adds, gelu, fused
}

// TestWanSitePrecisionBindsMatchedProfilesAndQuality prices only graph-enabled
// clocks. Launch traces and pre-encode pixels come from independent sittings.
func TestWanSitePrecisionBindsMatchedProfilesAndQuality(t *testing.T) {
	t.Parallel()
	machine := runrecord.Machine{Host: "linux", OS: "linux", Arch: "amd64"}
	base := readWanSittings(t, machine, wanWorkflowTimeRecord, wanBaselineRevision)
	sites := readWanSittings(t, machine, "wan_site_time.jsonl", wanSiteRevision)
	vision := readWanSittings(t, machine, "wan_vision_time.jsonl", wanVisionRevision)
	var clips []wanClipPair
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile("wan_site_clips.json"))(t), &clips))
	cases := wanCases()
	var reduced []wanClipPair
	var build record.WanBuild
	if *wanReplay != "" {
		if _, err := os.Stat(filepath.Join(*wanReplay, "build")); !errors.Is(err, os.ErrNotExist) {
			build = testcheck.Must(record.ReadWanBuild(*wanReplay))(t)
		}

	}

	if len(vision) != 1 || len(vision["camera-zoom-in"]) != 1 || len(clips) != 3*(len(cases)+1) {
		t.Fatal("require all four paired workflows and the separate Camera vision comparison")
	}
	// The vision ablation and the combined trial share one Camera control.
	controls := map[[2]string]string{}
	for _, pair := range clips {
		key := [2]string{pair.ControlAt, pair.Run}
		if digest, ok := controls[key]; ok && digest != pair.Control {
			t.Fatalf("conflicting control frames at %s %s", pair.ControlAt, pair.Run)
		}
		controls[key] = pair.Control
	}
	textKeys := readWanBlock(t, "t2v").context
	for _, tc := range cases {
		t.Run(tc.variant, func(t *testing.T) {
			if len(sites[tc.variant]) != 3 {
				t.Fatalf("want two launch traces and a separate wall clock for %s", tc.variant)
			}
			control := wanSitting(t, sites[tc.variant], "", true)
			trial := wanSitting(t, sites[tc.variant], wanEightBitPreset, true)
			before := wanSitting(t, base[tc.variant], wanEightBitPreset, false)
			after := wanSitting(t, sites[tc.variant], wanEightBitPreset, false)
			oldProfile := wanSitting(t, base[tc.variant], wanEightBitPreset, true)
			reduce := func(left, right string, a, b record.Timing) []wanClipPair {
				var pairs []wanClipPair
				for i := range b.Runs {
					pairs = append(pairs, tc.compareFrames(t, left, right, a, b, i))
				}
				reduced = append(reduced, pairs...)
				return pairs
			}
			original := func(arm string, other record.Timing) {
				if *wanReplay != "" && build.Commit == "" {
					for _, actual := range reduce(filepath.Join(*wanReplay, "profiles"), filepath.Join(*wanReplay, arm), control, other) {
						if !slices.ContainsFunc(clips, func(pair wanClipPair) bool {
							return pair.TrialAt == actual.TrialAt && pair.ControlAt == actual.ControlAt && pair.Run == actual.Run &&
								pair.Seed == actual.Seed && pair.Trial == actual.Trial && pair.Control == actual.Control && slices.Equal(pair.Squared, actual.Squared)
						}) {
							t.Fatalf("capture differs at %s %s", actual.TrialAt, actual.Run)
						}
					}
				}
				tc.checkClips(t, clips, arm, control, other)
			}
			if build.Commit != "" {
				ref := record.WanClock{Variant: tc.variant, Mode: "profile"}
				candidate := ref
				candidate.Preset = wanEightBitPreset
				left, right := filepath.Join(*wanReplay, ref.Name()), filepath.Join(*wanReplay, candidate.Name())
				_, aErr := os.Stat(left)
				_, bErr := os.Stat(right)
				if !errors.Is(aErr, os.ErrNotExist) || !errors.Is(bErr, os.ErrNotExist) {
					read := func(clock record.WanClock, folder *string, missing error) record.Timing {
						if errors.Is(missing, os.ErrNotExist) && *wanControl != "" {
							if len(record.WanReached(t.Context(), testcheck.RepoRoot(t), *wanControl, build, []record.WanClock{clock}, os.Stderr)) != 0 {
								t.Fatalf("control is not proven unaffected for %s", clock.Name())
							}
							*folder = filepath.Join(*wanControl, clock.Name())
							pin := testcheck.Must(record.ReadWanBuild(*wanControl))(t)
							return testcheck.Must(clock.Read(*wanControl, pin))(t)
						}
						return testcheck.Must(clock.Read(*wanReplay, build))(t)
					}
					a, b := read(ref, &left, aErr), read(candidate, &right, bErr)
					tc.checkClips(t, reduce(left, right, a, b), build.Commit, a, b)
				}
			}
			traces := []record.Timing{oldProfile, control, trial}
			if isolated := vision[tc.variant]; len(isolated) > 0 {
				only := wanSitting(t, isolated, wanEightBitPreset, true)
				traces = append(traces, only)
				original("vision", only)
			}
			original("profiles", trial)
			block := readWanBlock(t, tc.block)
			tokens := ((tc.frames-1)/4 + 1) * (tc.height / 16) * (tc.width / 16)
			for i, run := range before.Runs {
				old, now := run.Sections[0], after.Runs[i].Sections[0]
				seed := tc.fit
				if run.Recorded == "seed-2" {
					seed = tc.heldOut
				}
				for _, sitting := range append(traces, after) {
					s := sitting.Runs[i].Sections[0]
					if s.Seed != seed || old.Seed != seed || s.Steps != tc.steps || old.Steps != tc.steps ||
						s.Passes != old.Passes || s.Passes <= 0 || s.PlacedBytes != old.PlacedBytes || s.ComfyMs != old.ComfyMs {
						t.Fatalf("unmatched %s at %s", run.Recorded, sitting.At)
					}
				}
				adds, gelu, blocks := wanEpilogues(control.Runs[i].Sections[0])
				for _, trace := range traces {
					s := trace.Runs[i].Sections[0]
					count := block.bindAttention(t, s, tokens, textKeys, trace.Commit != wanBaselineRevision)
					if count != blocks || count%s.Passes != 0 {
						t.Fatalf("%s: %d attention blocks vs %d FFNs across %d passes", trace.At, count, blocks, s.Passes)
					}
					wantAdds, wantGelu, wantFused := adds, gelu, blocks
					if trace.Commit != wanSiteRevision {
						wantGelu, wantFused = gelu+blocks, 0
					}
					if trace.Commit == wanBaselineRevision && block.context > textKeys {
						wantAdds += blocks
					}
					a, g, f := wanEpilogues(s)
					if a != wantAdds || g != wantGelu || f != wantFused {
						t.Errorf("%s: add/GELU/fused %d/%d/%d, want %d/%d/%d", trace.At, a, g, f, wantAdds, wantGelu, wantFused)
					}
				}
				t.Logf("%s: wall %d -> %d ms, peak %d -> %d bytes", run.Recorded, old.Milliseconds, now.Milliseconds, old.PeakDeviceBytes, now.PeakDeviceBytes)
				if now.Milliseconds >= old.Milliseconds || now.PeakDeviceBytes > old.PeakDeviceBytes || now.GraphLaunches != old.GraphLaunches {
					t.Errorf("%s: no wall gain at protected peak and unchanged graph replay count", run.Recorded)
				}
			}
		})
	}
	if (*wanReplay != "" || *wanReduce != "") && len(reduced) == 0 {
		t.Fatal("no paired captures to replay")
	}
	if *wanReduce != "" && !t.Failed() {
		raw := testcheck.Must(json.Marshal(reduced))(t)
		out := testcheck.Must(os.OpenFile(*wanReduce, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600))(t)
		_, err := out.Write(append(raw, '\n'))
		testcheck.NoError(t, errors.Join(err, out.Close()))
	}
}
