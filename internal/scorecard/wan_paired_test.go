package scorecard

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock/record"
)

// The same clean executable runs both schedules. The pin covers its source,
// SHA-256, toolchain, device, libraries, model and reference inputs.
const (
	wanPairRevision  = "5fa3f50a07e5b1565a0e9b9876029396d65b0599"
	wanPairPin       = "56e5f6786ad090361e0d49a6ebe084057d40439c52e3c2a4573b89512acf762e"
	wanSyncRevision  = "e803ae250082f4427f5c6a86c6b7887435a0325a"
	wanSyncModule    = "fa91746681789c41b6205273ef73e473c8418a7f8490c9911fa2901913206032"
	wanOverlapModule = "d05400a397152ecd67acaa180bbc63bb282d4b2fb79b50b721f1ccbe61133077"
	wanPairTimes     = "wan_paired_time.jsonl"
	wanPairClips     = "wan_paired_clips.json"
)

type wanPairEvidence struct {
	Receipts []record.WanReceipt `json:"receipts"`
	Clips    []wanClipPair       `json:"clips"`
}

// reduceWanPairs checks each published sitting against the pinned binary and
// raw frames. Keep the recorder's original bytes for the timing digests.
func reduceWanPairs(t *testing.T, root string) (wanPairEvidence, []byte) {
	t.Helper()
	build := testcheck.Must(record.ReadWanBuild(root))(t)
	var evidence wanPairEvidence
	var lines []byte
	cases := map[string]wanCase{}
	var selected []record.WanClock
	for _, tc := range wanCases() {
		cases[tc.variant] = tc
		selected = append(selected, record.WanClock{Variant: tc.variant, Preset: wanEightBitPreset})
	}
	clocks := testcheck.Must(record.WanPairs(t.Context(), testcheck.RepoRoot(t), wanSyncRevision, build.Commit, selected))(t)
	var reference record.Timing
	var left string
	for _, clock := range clocks {
		tc := cases[clock.Variant]
		sitting := testcheck.Must(clock.Read(root, build))(t)
		dir := filepath.Join(root, clock.Name())
		var receipt record.WanReceipt
		testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(filepath.Join(dir, "receipt.json")))(t), &receipt))
		evidence.Receipts = append(evidence.Receipts, receipt)
		lines = append(lines, testcheck.Must(os.ReadFile(filepath.Join(dir, "timing.jsonl")))(t)...)
		if clock.Mode != "profile" {
			continue
		}
		if clock.Preset == "" {
			reference, left = sitting, dir
			continue
		}
		for i := range sitting.Runs {
			evidence.Clips = append(evidence.Clips, tc.compareFrames(t, left, dir, reference, sitting, i))
		}
	}
	return evidence, lines
}

// TestWanPairedClipsBindQualityTimeAndPeak reads all four workflows. With
// -wan-replay=<build folder> it checks the raw RGB, and -wan-reduce=<new
// folder> retains the receipts and per-frame squared errors for host replay.
func TestWanPairedClipsBindQualityTimeAndPeak(t *testing.T) {
	var evidence wanPairEvidence
	var lines []byte
	if *wanReplay != "" {
		evidence, lines = reduceWanPairs(t, *wanReplay)
	} else {
		testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(wanPairClips))(t), &evidence))
		lines = testcheck.Must(os.ReadFile(wanPairTimes))(t)
	}
	cases := wanCases()
	if len(evidence.Receipts) != len(cases)*5 || len(evidence.Clips) != len(cases)*6 {
		t.Fatal("need two wall clocks, three profiles and six clip pairs per workflow")
	}
	build := evidence.Receipts[0].Build
	if build.Commit != wanPairRevision || artifact.SHA256Hex(append(testcheck.Must(json.Marshal(build))(t), '\n')) != wanPairPin {
		t.Fatal("wrong Wan executable, device or inputs")
	}
	byWorkflow := map[string][]record.Timing{}
	captures := map[string][3]string{}
	seen := map[string]bool{}
	count := 0
	for line := range bytes.Lines(lines) {
		if count >= len(evidence.Receipts) {
			t.Fatal("extra Wan timing")
		}
		receipt := evidence.Receipts[count]
		count++
		clock := receipt.Clock
		var sitting record.Timing
		testcheck.NoError(t, strictjson.DecodeBytes(line, &sitting))
		testcheck.NoError(t, clock.Check(sitting, build.Commit, build.Machine))
		if receipt.Build != build || artifact.SHA256Hex(line) != receipt.TimingSHA256 || seen[clock.Name()] || sitting.At == "" {
			t.Fatalf("unmatched or repeated receipt at %s", sitting.At)
		}
		if _, exists := captures[sitting.At]; exists {
			t.Fatalf("duplicate timing %s", sitting.At)
		}
		if clock.OpsCommit == wanSyncRevision {
			if clock.OpsSHA256 != wanSyncModule || clock.Preset != wanEightBitPreset {
				t.Fatalf("wrong synchronous control at %s", sitting.At)
			}
		} else if clock.OpsCommit != build.Commit || clock.OpsSHA256 != wanOverlapModule {
			t.Fatalf("wrong candidate at %s", sitting.At)
		}
		if clock.Mode != "profile" && (clock.Mode != "wall" || receipt.RGB != [3]string{} || clock.Preset != wanEightBitPreset) {
			t.Fatalf("instrumented or unexpected wall timing at %s", sitting.At)
		}
		seen[clock.Name()] = true
		byWorkflow[clock.Variant] = append(byWorkflow[clock.Variant], sitting)
		captures[sitting.At] = receipt.RGB
	}
	if count != len(evidence.Receipts) || len(byWorkflow) != len(cases) {
		t.Fatal("missing Wan timing or workflow")
	}
	// Derive the worst-frame floor from the independent site experiment.
	// Its separate vision ablation is excluded by the profile timestamps.
	var history []wanClipPair
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile("wan_site_clips.json"))(t), &history))
	sites := readWanSittings(t, runrecord.Machine(build.Machine), "wan_site_time.jsonl", wanSiteRevision)
	textKeys := readWanBlock(t, "t2v").context
	for _, tc := range cases {
		t.Run(tc.variant, func(t *testing.T) {
			site := wanSitting(t, sites[tc.variant], wanEightBitPreset, true)
			var ceiling uint64
			paired := 0
			for _, p := range history {
				if p.TrialAt == site.At && len(p.Squared) == tc.frames {
					ceiling = max(ceiling, slices.Max(p.Squared))
					paired++
				}
			}
			if paired != len(site.Runs) {
				t.Fatal("incomplete historical frame bound")
			}
			tc.checkSchedules(t, byWorkflow[tc.variant], captures, evidence.Clips, ceiling, textKeys)
		})
	}
	if *wanReduce != "" && !t.Failed() {
		if *wanReplay == "" {
			t.Fatal("reduction requires original pre-encode captures")
		}
		testcheck.NoError(t, os.Mkdir(*wanReduce, 0o700))
		for name, raw := range map[string][]byte{wanPairTimes: lines, wanPairClips: append(testcheck.Must(json.Marshal(evidence))(t), '\n')} {
			file := testcheck.Must(os.OpenFile(filepath.Join(*wanReduce, name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600))(t)
			_, err := file.Write(raw)
			testcheck.NoError(t, errors.Join(err, file.Close()))
		}
	}
}

func (tc wanCase) checkSchedules(t *testing.T, all []record.Timing, captures map[string][3]string, clips []wanClipPair, ceiling uint64, textKeys int) {
	t.Helper()
	if len(all) != 5 || ceiling == 0 {
		t.Fatal("missing schedule evidence or independent frame bound")
	}
	var sync, overlap []record.Timing
	for _, sitting := range all {
		if sitting.Runs[0].Sections[0].OpsSHA256 == wanSyncModule {
			sync = append(sync, sitting)
		} else {
			overlap = append(overlap, sitting)
		}
	}
	full := wanSitting(t, all, "", true)
	before, after := wanSitting(t, sync, wanEightBitPreset, false), wanSitting(t, overlap, wanEightBitPreset, false)
	control, trial := wanSitting(t, sync, wanEightBitPreset, true), wanSitting(t, overlap, wanEightBitPreset, true)
	// Counterbalance the wall order across workflows and reverse it for
	// profiles. Check the actual capture times, independent of file order.
	order := []record.Timing{before, after, full, trial, control}
	if tc.block == "inp" || tc.block == "camera" {
		slices.Reverse(order[:2])
		slices.Reverse(order[3:])
	}
	var previous time.Time
	for _, sitting := range order {
		at := testcheck.Must(time.Parse(time.RFC3339, sitting.At))(t)
		if !at.After(previous) {
			t.Fatalf("schedule out of order at %s", sitting.At)
		}
		previous = at
	}
	if captures[control.At] != captures[trial.At] {
		t.Fatal("the schedule changed pre-encode pixels")
	}
	for _, arm := range []record.Timing{control, trial} {
		tc.checkClips(t, clips, arm.At, full, arm)
		for i, run := range arm.Runs {
			for _, pair := range clips {
				if pair.TrialAt != arm.At || pair.Run != run.Recorded {
					continue
				}
				if pair.Trial != captures[arm.At][i] || pair.Control != captures[full.At][i] || len(pair.Squared) != tc.frames || slices.Max(pair.Squared) > ceiling {
					t.Errorf("unbound capture or worse worst frame at %s %s", arm.At, run.Recorded)
				}
				if !slices.ContainsFunc(clips, func(other wanClipPair) bool {
					return other.TrialAt == trial.At && other.Run == pair.Run && slices.Equal(other.Squared, pair.Squared)
				}) {
					t.Errorf("different frame errors for identical pixels at %s %s", arm.At, run.Recorded)
				}
			}
		}
	}
	block := readWanBlock(t, tc.block)
	tokens := ((tc.frames-1)/4 + 1) * (tc.height / 16) * (tc.width / 16)
	for i, run := range before.Runs {
		a, b := run.Sections[0], after.Runs[i].Sections[0]
		fullSection := full.Runs[i].Sections[0]
		adds, gelu, blocks := wanEpilogues(fullSection)
		for _, arm := range []record.Timing{full, control, trial} {
			profile := arm.Runs[i].Sections[0]
			x, y, z := wanEpilogues(profile)
			if x != adds || y != gelu || z != blocks || block.bindAttention(t, profile, tokens, textKeys, true) != blocks || profile.PlacedBytes != a.PlacedBytes || profile.ComfyMs != a.ComfyMs {
				t.Fatalf("different work at %s %s", arm.At, run.Recorded)
			}
		}
		if a.PlacedBytes == 0 || a.PlacedBytes != b.PlacedBytes || a.ComfyMs != b.ComfyMs || a.ComfyMs != fullSection.ComfyMs ||
			a.GraphLaunches != b.GraphLaunches || a.KernelLaunches != b.KernelLaunches || blocks%a.Passes != 0 {
			t.Errorf("unmatched schedules for %s", run.Recorded)
		}
		t.Logf("%s seed %d: %s %d ms %d bytes, %s %d ms %d bytes", run.Recorded, a.Seed, before.At, a.Milliseconds, a.PeakDeviceBytes, after.At, b.Milliseconds, b.PeakDeviceBytes)
		if b.Milliseconds >= a.Milliseconds || b.PeakDeviceBytes > a.PeakDeviceBytes {
			t.Errorf("%s: expected lower elapsed time at protected peak", run.Recorded)
		}
	}
}
