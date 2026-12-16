package scorecard

import (
	"bytes"
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock"
)

const (
	wanWorkflowTimeRecord = "wan_workflow_time.jsonl"
	wanEightBitPreset     = "eight-bit-attention"
)

// wanCase fixes the request and the three receipts used to judge it. The
// middle request changes the seed so the warm repeat must sample again.
type wanCase struct {
	variant, block               string
	width, height, frames, steps int
	fit, heldOut                 int64
	receipts                     []string
}

func wanCases() []wanCase {
	return []wanCase{
		{"t2v-81f", "t2v", 832, 480, 81, 50, 10101, 20101, []string{
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-1/t2v-81f.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/seed-2/t2v-81f.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-2/t2v-81f.json",
		}},
		{"inp-published", "inp", 480, 768, 81, 20, 10201, 20201, []string{
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-1/inp-published.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/seed-2/inp-published.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-2/inp-published.json",
		}},
		{"control-published", "control", 960, 544, 77, 20, 10301, 20301, []string{
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-1/control-published.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/seed-2/control-published.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-2/control-published.json",
		}},
		{"camera-zoom-in", "camera", 832, 480, 81, 20, 10401, 20401, []string{
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-1/camera-zoom-in.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/seed-2/camera-zoom-in.json",
			"fixtures/comfy/wan-official/recordings/linux-linux-amd64/pass-2/camera-zoom-in.json",
		}},
	}
}

// TestWanProfileBindsFourLinuxReferencesAndExecutedAttention checks each
// Linux control against its recorded request and the actual kernels, shapes,
// wall time and allocation measurements against a single Overgo revision.
func TestWanProfileBindsFourLinuxReferencesAndExecutedAttention(t *testing.T) {
	t.Parallel()
	cases := wanCases()
	machine := runrecord.Machine{Host: "linux", OS: "linux", Arch: "amd64"}
	refs := map[string]WorkflowReference{}
	for _, ref := range declaredWorkflowReferences() {
		if ref.Machine == machine {
			if _, ok := refs[ref.Variant]; ok {
				t.Fatalf("duplicate Linux workflow %q", ref.Variant)
			}
			refs[ref.Variant] = ref
		}
	}
	if len(refs) != len(cases) {
		t.Fatalf("have %d references on %s, want the four official workflows", len(refs), machine)
	}
	for _, tc := range cases {
		tc.bindReference(t, refs[tc.variant])
	}
	sittings := readWanSittings(t, machine, wanWorkflowTimeRecord, wanBaselineRevision)
	// The text-only capture gives the text branch length independently
	// of the image tokens concatenated in conditioned captures.
	textKeys := readWanBlock(t, "t2v").context
	for _, tc := range cases {
		t.Run(tc.variant, func(t *testing.T) {
			tc.bindProfile(t, sittings[tc.variant], refs[tc.variant], textKeys)
		})
	}
}

// wanReceipt reads the evidence used for comparison from a ComfyUI recording.
type wanReceipt struct {
	Machine       runrecord.Machine                                    `json:"machine"`
	ComfyUI       string                                               `json:"comfyui_version"`
	Section       string                                               `json:"section"`
	Workflow      string                                               `json:"workflow_sha256"`
	Commits       map[string]string                                    `json:"commits"`
	Precision     map[string]string                                    `json:"precision"`
	Cached        []string                                             `json:"cached"`
	Request       string                                               `json:"request_sha256"`
	Prompt        string                                               `json:"prompt_id"`
	Models        []struct{ Node, Input, Folder, Name, SHA256 string } `json:"models"`
	PeakCardBytes uint64                                               `json:"peak_card_bytes"`
	Resumed       bool                                                 `json:"resumed"`
	NodeSeconds   map[string]float64                                   `json:"node_seconds"`
	Clips         []struct {
		Node, SHA256  string
		Width, Height int
		FPS           float64
		Frames        []struct{ SHA256 string }
	}
	Sigmas map[string][]float64
	Files  []wanFile
}

type wanFile struct{ Node, Kind, Type, SHA256 string }

func readWanReceipt(t *testing.T, path string) wanReceipt {
	t.Helper()
	var receipt wanReceipt
	raw := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, path)))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &receipt))
	return receipt
}

// outputs separates lossless model results from SaveVideo's lossy encode.
// Control also records its input MP4, which must never stand in for the output.
func (tc wanCase) outputs(t *testing.T, r wanReceipt) []wanFile {
	t.Helper()
	var outputs []wanFile
	var frames, videos int
	for _, file := range r.Files {
		if file.Type == "output" && file.Node == r.Clips[0].Node {
			videos++
			continue
		}
		if file.Node == "overgo-save-frames-png" {
			frames++
		}
		outputs = append(outputs, file)
	}
	if frames != tc.frames || videos != 1 {
		t.Errorf("%s: recorded %d lossless frames and %d output videos", r.Prompt, frames, videos)
	}
	return outputs
}

func (tc wanCase) bindReference(t *testing.T, ref WorkflowReference) {
	t.Helper()
	if ref.Variant != tc.variant || !slices.ContainsFunc(declaredWorkflowReferences(), func(old WorkflowReference) bool {
		return old.Machine.OS == "windows" && old.Model == ref.Model && old.Task == ref.Task && old.Variant == ref.Variant && old.Reference == ref.Reference
	}) {
		t.Fatalf("%s: missing or mismatched Linux reference %+v", tc.variant, ref)
	}
	prompts, latents := map[string]bool{}, map[string]string{}
	passes := map[string]wanReceipt{}
	for _, path := range tc.receipts {
		run := filepath.Base(filepath.Dir(path))
		r := readWanReceipt(t, path)
		control := readWanReceipt(t, filepath.Join("fixtures/comfy/wan-official/recordings", run, tc.variant+".json"))
		if r.Machine != ref.Machine || r.Resumed || "ComfyUI "+r.ComfyUI != ref.Reference || r.Section != tc.variant ||
			r.Prompt == "" || prompts[r.Prompt] || r.PeakCardBytes == 0 || r.NodeSeconds["3"] <= 0 || slices.Contains(r.Cached, "3") {
			t.Errorf("%s: missing or reused sampling, machine, version, prompt or peak", path)
		}
		if r.Request != control.Request || r.Workflow != control.Workflow || !maps.Equal(r.Commits, control.Commits) ||
			!maps.Equal(r.Precision, control.Precision) || !slices.Equal(r.Models, control.Models) ||
			len(r.Sigmas["3"]) != tc.steps+1 || !slices.Equal(r.Sigmas["3"], control.Sigmas["3"]) {
			t.Errorf("%s: request, workflow, builds, models or schedule differ from the recorded control", path)
		}
		if len(r.Clips) == 0 || len(r.Clips) != len(control.Clips) {
			t.Fatalf("%s: want %d clips, got %d", path, len(control.Clips), len(r.Clips))
		}
		for i, clip := range r.Clips {
			if clip.Node != control.Clips[i].Node || clip.Width != tc.width || clip.Height != tc.height ||
				clip.FPS != control.Clips[i].FPS || len(clip.Frames) != tc.frames {
				t.Fatalf("%s: want node %s, %dx%d clip of %d frames at %v fps", path, control.Clips[i].Node, tc.width, tc.height, tc.frames, control.Clips[i].FPS)
			}
			if !slices.ContainsFunc(r.Files, func(f wanFile) bool {
				return f.Node == clip.Node && f.SHA256 == clip.SHA256 && (f.Type == "output") == (i == 0)
			}) {
				t.Errorf("%s: unbound clip at node %s", path, clip.Node)
			}
		}
		if !slices.Equal(tc.outputs(t, r), tc.outputs(t, control)) {
			t.Errorf("%s: input, conditioning, latent or lossless frames differ from the control", path)
		}
		for _, file := range r.Files {
			if file.Node == "overgo-latent-3" && file.Kind == "latents" {
				latents[run] = file.SHA256
			}
		}
		prompts[r.Prompt], passes[run] = true, r
	}
	first, warm, other := passes["pass-1"], passes["pass-2"], passes["seed-2"]
	if first.Request != warm.Request || first.Request == other.Request || latents["pass-1"] == "" ||
		latents["pass-1"] != latents["pass-2"] || latents["seed-2"] == "" || latents["pass-1"] == latents["seed-2"] ||
		!slices.Equal(tc.outputs(t, first), tc.outputs(t, warm)) || slices.Equal(first.Clips[0].Frames, other.Clips[0].Frames) {
		t.Errorf("%s: expected repeatable fit and distinct held-out requests, latents and frames", tc.variant)
	}
	if !slices.Equal(first.Clips[0].Frames, warm.Clips[0].Frames) {
		t.Logf("%s: repeat differs after lossy encoding", tc.variant)
	}
	// Follow pass_budget.json's warm wall and two-pass peak convention.
	seconds := 0.0
	for node, duration := range warm.NodeSeconds {
		if !strings.HasPrefix(node, "overgo-") {
			seconds += duration
		}
	}
	ms := math.Round(seconds*100000) / 100
	peak := min(first.PeakCardBytes, warm.PeakCardBytes)
	if ref.WarmMs != ms || ref.PeakCardBytes != peak {
		t.Errorf("%s: declared %.2f ms and %d bytes, recorded %.2f ms and %d bytes", tc.variant, ref.WarmMs, ref.PeakCardBytes, ms, peak)
	}
}

const wanBaselineRevision = "486efa55d38d1bde6a2104493ef31d5e6092bfd1"

// readWanSittings checks the source and the three runs of each isolated clock.
func readWanSittings(t *testing.T, machine runrecord.Machine, path, revision string) map[string][]workflowclock.Timing {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(path))(t)
	sittings := map[string][]workflowclock.Timing{}
	cases := wanCases()
	seen := map[string]bool{}
	for line := range bytes.Lines(raw) {
		var sitting workflowclock.Timing
		testcheck.NoError(t, strictjson.DecodeBytes(line, &sitting))
		if sitting.Machine != workflowclock.Machine(machine) || !sitting.Committed || len(sitting.Changed) != 0 ||
			sitting.Commit != revision || sitting.At == "" || seen[sitting.At] || len(sitting.Runs) != 3 {
			t.Fatalf("%s: incomplete or inconsistent timing at %s on %v, changed %v", path, sitting.Commit, sitting.Machine, sitting.Changed)
		}
		seen[sitting.At] = true
		for i, name := range []string{"pass-1", "pass-2", "seed-2"} {
			if sitting.Runs[i].Recorded != name {
				t.Fatalf("%s: run %d is %q, want %q", sitting.At, i, sitting.Runs[i].Recorded, name)
			}
			sections := sitting.Runs[i].Sections
			if len(sections) != 1 || sections[0].Section != sitting.Runs[0].Sections[0].Section {
				t.Fatalf("%s %s: expected one isolated workflow per sitting", sitting.At, name)
			}
			if !slices.ContainsFunc(cases, func(tc wanCase) bool { return tc.variant == sections[0].Section }) {
				t.Fatalf("%s: unrecognized workflow %q", sitting.At, sections[0].Section)
			}
			// A cached prompt removes the encoder stage altogether. Every
			// precision pays for its own first pass, including the held files.
			encoded := slices.ContainsFunc(sections[0].Parts, func(p workflowclock.Part) bool {
				return p.Part == "text encoder run" && p.Milliseconds > 0
			})
			if encoded != (i == 0) {
				t.Fatalf("%s %s: unexpected prompt reuse for %s", sitting.At, name, sections[0].Section)
			}
		}
		variant := sitting.Runs[0].Sections[0].Section
		sittings[variant] = append(sittings[variant], sitting)
	}
	return sittings
}

// bindProfile keeps wall timings distinct from launch and allocation
// profiles, including on the held-out seed. It compares whole shape sets,
// independent of the order in which the launches were reported.
func (tc wanCase) bindProfile(t *testing.T, sittings []workflowclock.Timing, ref WorkflowReference, textKeys int) {
	t.Helper()
	block := readWanBlock(t, tc.block)
	tokens := ((tc.frames-1)/4 + 1) * (tc.height / 16) * (tc.width / 16)
	if tc.block != "t2v" && block.tokens != tokens {
		t.Fatalf("captured %d tokens, want %d", block.tokens, tokens)
	}
	if tc.block != "t2v" && block.context <= textKeys {
		t.Fatalf("no vision tokens in %d context keys", block.context)
	}
	type mode struct {
		preset               string
		profile, allocations bool
	}
	type sample struct {
		mode
		run string
	}
	seen := map[sample]bool{}
	blocks, passes := 0, 0
	seeds := map[string]int64{"pass-1": tc.fit, "pass-2": tc.fit, "seed-2": tc.heldOut}
	for _, sitting := range sittings {
		var group mode
		for i, run := range sitting.Runs {
			section := run.Sections[0]
			m := mode{section.Preset, len(section.Launches) > 0, section.AllocatedBytes != 0 || section.AllocatedObjects != 0}
			key := sample{m, run.Recorded}
			if i > 0 && group != m || seen[key] || m.profile && m.allocations || m.preset != "" && m.preset != wanEightBitPreset {
				t.Fatalf("mixed or repeated mode %+v at %s", key, sitting.At)
			}
			seen[key], group = true, m
			if section.Seed == 0 || section.Seed != seeds[run.Recorded] || section.Steps != tc.steps || section.Passes <= 0 ||
				section.Milliseconds <= 0 || section.SamplingMs <= 0 || section.SamplingMs > section.Milliseconds ||
				section.PeakDeviceBytes == 0 || section.KernelLaunches+section.GraphLaunches == 0 {
				t.Fatalf("%+v: unexpected seed %d, steps %d, passes %d, wall %d, sampling %d, peak %d or launches %d/%d", key, section.Seed, section.Steps, section.Passes,
					section.Milliseconds, section.SamplingMs, section.PeakDeviceBytes, section.KernelLaunches, section.GraphLaunches)
			}
			if passes != 0 && section.Passes != passes {
				t.Fatalf("%+v: ran %d denoiser passes, want %d", key, section.Passes, passes)
			}
			passes = section.Passes
			if m.allocations && (section.AllocatedBytes == 0 || section.AllocatedObjects == 0) {
				t.Errorf("%+v: incomplete allocation profile", key)
			}
			switch {
			case m.profile:
				count := block.bindAttention(t, section, tokens, textKeys, false)
				if count%passes != 0 {
					t.Errorf("%+v: %d logical blocks do not divide evenly across %d passes", key, count, passes)
				}
				if blocks != 0 && blocks != count {
					t.Errorf("%+v: executed %d attention blocks, want %d", key, count, blocks)
				}
				blocks = count
			case !m.allocations && run.Recorded == "pass-2":
				// ComfyMs in the frozen clock comes from the Windows budget.
				// Compare only the unprofiled warm run with the Linux receipt.
				t.Logf("%s preset %q warm %d ms, process peak %d B, Linux ComfyUI %.2f ms, peak %d B",
					sitting.At, section.Preset, section.Milliseconds, section.PeakDeviceBytes, ref.WarmMs, ref.PeakCardBytes)
			}
		}
	}
	for run := range seeds {
		for _, preset := range []string{"", wanEightBitPreset} {
			for _, m := range []mode{{preset, false, false}, {preset, true, false}, {preset, false, true}} {
				if !seen[sample{m, run}] {
					t.Errorf("missing %s at %+v", run, m)
				}
			}
		}
	}
}

type wanBlock struct{ tokens, context, hidden, width int }

// readWanBlock reads the head and context sizes from the reference.
// The text-only block has 33 frames, so its token count applies only
// to that capture. The clock also serves an 81-frame clip.
func readWanBlock(t *testing.T, name string) wanBlock {
	t.Helper()
	var block struct {
		Tensors map[string]struct{ Shape []int }
	}
	path := testcheck.FixturePath(t, "fixtures/comfy/wan-official/blocks/"+name+".json")
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &block))
	input, context := block.Tensors["block_input"].Shape, block.Tensors["context"].Shape
	rope := block.Tensors["rope"].Shape
	if len(input) != 3 || len(context) != 3 || input[1] <= 0 || input[2] <= 0 || input[2] != context[2] || context[1] <= 0 ||
		len(rope) != 6 || rope[1] != input[1] || rope[3] <= 0 || rope[4] <= 0 ||
		input[2]%rope[3] != 0 || (input[2]/rope[3])%rope[4] != 0 {
		t.Fatalf("bad block input %v, context %v or rotations %v", input, context, rope)
	}
	// Each rotary pair spans two channels of a head.
	return wanBlock{input[1], context[1], input[2], rope[3] * rope[4]}
}

// bindAttention checks logical blocks against the kernels they actually ran.
// Only the frozen 8-bit preset leaves the vision branch on tiled F32.
func (block wanBlock) bindAttention(t *testing.T, section workflowclock.SectionTime, tokens, textKeys int, fusedVision bool) int {
	t.Helper()
	type submission struct {
		part, kernel string
		shape        processmeasure.AttentionShape
	}
	type operation struct {
		phase, kernel string
		shape         processmeasure.AttentionShape
	}
	host, stream := map[submission]int{}, map[submission]int{}
	actual := map[operation]int{}
	library := false
	for _, launch := range section.Launches {
		if launch.Kernel == "" || launch.Launches <= 0 || launch.Milliseconds < 0 {
			t.Errorf("invalid launch %+v", launch)
		}
		switch launch.Phase {
		case processmeasure.LaunchPhaseLibrary:
			if launch.Part == "" || strings.Contains(launch.Kernel, "+") || launch.Milliseconds <= 0 {
				t.Errorf("unattributed library work %+v", launch)
			}
			library = true
		case processmeasure.LaunchPhaseHostGap, processmeasure.LaunchPhaseStreamGap:
			at := submission{part: launch.Part, kernel: launch.Kernel}
			if launch.Attention != nil {
				at.shape = *launch.Attention
			}
			if launch.Phase == processmeasure.LaunchPhaseHostGap {
				host[at] += launch.Launches
			} else {
				stream[at] += launch.Launches
			}
			continue
		case processmeasure.LaunchPhasePreparation, processmeasure.LaunchPhaseKernel:
		default:
			t.Errorf("unknown launch phase %q", launch.Phase)
			continue
		}
		if launch.Attention == nil || int(launch.Attention.QueryTokens) != tokens {
			continue
		}
		if launch.Part != "attention" || launch.Milliseconds <= 0 {
			t.Errorf("invalid attention launch %+v", launch)
		}
		actual[operation{launch.Phase, launch.Kernel, *launch.Attention}] += launch.Launches
	}
	// Host and stream intervals between consecutive submissions can overlap.
	if !library || len(host) == 0 || !maps.Equal(host, stream) {
		t.Errorf("%s seed %d: missing library calls or unpaired host and stream intervals", section.Section, section.Seed)
	}
	heads := uint32(block.hidden / block.width)
	self := processmeasure.AttentionShape{
		QueryTokens: uint32(tokens), KeyTokens: uint32(tokens), QueryHeads: heads, KeyValueHeads: heads,
		Width: uint32(block.width), Sequences: 1,
	}
	eight := section.Preset == wanEightBitPreset
	fused := "attention_flash_bf16_f32"
	if eight {
		fused = "attention_sage_128_f32"
	}
	blocks := actual[operation{processmeasure.LaunchPhaseKernel, fused, self}]
	if blocks == 0 {
		t.Fatalf("%s seed %d: no %s for %+v", section.Section, section.Seed, fused, self)
	}
	want := map[operation]int{}
	keys := []int{tokens, textKeys}
	if block.context > textKeys {
		keys = append(keys, block.context-textKeys)
	}
	for _, count := range keys {
		shape := self
		shape.KeyTokens = uint32(count)
		vision := block.context > textKeys && count == block.context-textKeys
		if eight && vision && !fusedVision {
			// The recorded revision's blasAttentionTiles uses eight head
			// widths of queries and four of keys. Each tile pair computes
			// QK, online softmax and PV, with one init and finish per strip.
			rows := blocks * ((tokens-1)/(8*block.width) + 1)
			pairs := rows * ((count-1)/(4*block.width) + 1)
			want[operation{processmeasure.LaunchPhaseKernel, "attention_online_init_f32", shape}] = rows
			want[operation{processmeasure.LaunchPhaseKernel, "attention_online_softmax_f32", shape}] = pairs
			want[operation{processmeasure.LaunchPhaseKernel, "attention_online_finalize_f32", shape}] = rows
			want[operation{processmeasure.LaunchPhaseLibrary, "cublas_sgemm_strided", shape}] = 2 * pairs
			continue
		}
		kernel := fused
		if vision {
			kernel = "attention_flash_bf16_f32"
		}
		want[operation{processmeasure.LaunchPhaseKernel, kernel, shape}] = blocks
		pack := func(name string, perBlock int) {
			want[operation{processmeasure.LaunchPhasePreparation, name, shape}] = perBlock * blocks
		}
		switch {
		case eight && !vision:
			pack("sage_quantize_i8_f32", 2)
			pack("sage_block_stats_f32", 1)
			pack("sage_channel_stats_f32", 1)
			pack("sage_quantize_v_fp8_f32", 1)
		case count == tokens:
			pack("f32_to_bf16", 1)
			pack("f32_to_bf16_bias", 1)
		default:
			pack("f32_to_bf16", 2)
		}
	}
	if !maps.Equal(actual, want) {
		t.Errorf("%s seed %d: attention launches %v, want %v", section.Section, section.Seed, actual, want)
	}
	return blocks
}
