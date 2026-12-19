package sampling

import (
	"context"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// comfySchedules is ComfyUI's KSampler's own sigmas under the MOSS Ultra workflow's schedulers, MOSS's model sampling
// and RES4LYF loaded (scripts/python_golden_references/comfy_schedules_golden.py): a schedule ComfyUI could not draw
// holds its error instead.
type comfySchedules struct {
	ModelSampling struct {
		Shift      float64 `json:"shift"`
		Multiplier float64 `json:"multiplier"`
		SigmaMin   float64 `json:"sigma_min"`
		SigmaMax   float64 `json:"sigma_max"`
	} `json:"model_sampling"`
	Schedules []struct {
		Scheduler string    `json:"scheduler"`
		Steps     int       `json:"steps"`
		Denoise   float64   `json:"denoise"`
		Error     string    `json:"error"`
		Sigmas    []float64 `json:"sigmas"`
	} `json:"schedules"`
}

// flowTableLevels is the levels of MOSS's discrete flow sampling in ComfyUI.
const flowTableLevels = 1000

// TestBongTangentEqualsTheRecordedSigmas holds the named schedules (moss-ultra-sections/schedules) to ComfyUI's own:
// bong_tangent, written from its formula, gives exactly the sigmas ComfyUI's KSampler drew with RES4LYF at the Ultra
// workflow's 8 and 50 steps, at its image-to-image denoise of 0.72, and at steps on either side of its slope's scale;
// beta57 over MOSS's flow levels gives the ones drawn at 8 and 50 steps and at denoise 0.72; and where ComfyUI failed,
// bong_tangent at one step, the schedule is refused.
func TestBongTangentEqualsTheRecordedSigmas(t *testing.T) {
	var recorded comfySchedules
	testcheck.NoError(t, jsonfile.Decode("testdata/comfy_schedules.json", &recorded))
	table := testcheck.Must(ShiftedFlowTable(flowTableLevels, recorded.ModelSampling.Shift))(t)
	if float64(table[0]) != recorded.ModelSampling.SigmaMin || float64(table[len(table)-1]) != recorded.ModelSampling.SigmaMax {
		t.Errorf("flow levels run %g to %g, ComfyUI's %g to %g", table[0], table[len(table)-1], recorded.ModelSampling.SigmaMin, recorded.ModelSampling.SigmaMax)
	}
	drawn := map[string]bool{}
	for _, schedule := range recorded.Schedules {
		sigmas, err := NamedSchedule(schedule.Scheduler, schedule.Steps, schedule.Denoise, table)
		if schedule.Error != "" {
			if err == nil {
				t.Errorf("%s at %d steps, denoise %g: drawn %v where ComfyUI failed (%s)", schedule.Scheduler, schedule.Steps, schedule.Denoise, sigmas, schedule.Error)
			}
			continue
		}
		want := make([]float32, len(schedule.Sigmas))
		for i, sigma := range schedule.Sigmas {
			want[i] = float32(sigma)
		}
		if err != nil || !slices.Equal(sigmas, want) {
			t.Errorf("%s at %d steps, denoise %g:\n got %v (%v)\nwant %v", schedule.Scheduler, schedule.Steps, schedule.Denoise, sigmas, err, want)
		}
		if schedule.Scheduler == ScheduleBongTangent && (schedule.Steps == 8 || schedule.Steps == 50) {
			drawn[schedule.Scheduler+map[bool]string{true: " denoised", false: ""}[schedule.Denoise < 1]] = true
		}
	}
	if !drawn[ScheduleBongTangent] || !drawn[ScheduleBongTangent+" denoised"] {
		t.Errorf("the recording holds no bong_tangent at the workflow's steps, whole and denoised: %v", drawn)
	}
}

// TestARequestsOwnSigmasAreHeldToAFlowSchedule holds a request's own sigma list: descending within [0, 1].
func TestARequestsOwnSigmasAreHeldToAFlowSchedule(t *testing.T) {
	for _, sigmas := range [][]float32{{1, 0.5, 0}, {0.9, 0.2}} {
		testcheck.NoError(t, ValidateFlowSigmas(sigmas))
	}
	for _, sigmas := range [][]float32{{1}, {1.5, 0}, {0.5, 0.5, 0}, {0.2, 0.4, 0}, {1, -0.1}} {
		if ValidateFlowSigmas(sigmas) == nil {
			t.Errorf("%v was taken as a flow schedule", sigmas)
		}
	}
	if _, err := NamedSchedule("karras", 8, 1, nil); err == nil {
		t.Error("an unknown schedule was drawn")
	}
}

// TestTheSimpleScheduleGivesTheRecordedSigmas verifies that SimpleSchedule over
// ShiftedFlowTable(1000, shift) reproduces ComfyUI's recorded sigmas bit-for-bit
// across all five official Wan 2.1 workflow recordings (shifts 8 and 5, 20/30/50
// steps) and that ComfyUniPCSampler integrates a known linear flow ODE accurately.
func TestTheSimpleScheduleGivesTheRecordedSigmas(t *testing.T) {
	t.Parallel()
	type wanSigmasReceipt struct {
		Sigmas map[string][]float64 `json:"sigmas"`
	}
	cases := []struct {
		file  string
		shift float64
		steps int
	}{
		{"t2v-33f.json", 8, 30},
		{"t2v-81f.json", 8, 50},
		{"inp-published.json", 5, 20},
		{"control-published.json", 5, 20},
		{"camera-zoom-in.json", 8, 20},
	}
	for _, tc := range cases {
		var rec wanSigmasReceipt
		path := filepath.Join("..", "..", "fixtures", "comfy", "wan-official", "recordings", "pass-1", tc.file)
		testcheck.NoError(t, jsonfile.Decode(path, &rec))
		if len(rec.Sigmas) == 0 {
			t.Fatalf("%s holds no recorded sigmas", tc.file)
		}
		var recorded []float64
		for _, v := range rec.Sigmas {
			recorded = v
			break
		}
		want := make([]float32, len(recorded))
		for i, s := range recorded {
			want[i] = float32(s)
		}
		table := testcheck.Must(ShiftedFlowTable(flowTableLevels, tc.shift))(t)
		got := testcheck.Must(NamedSchedule(ScheduleSimple, tc.steps, 1, table))(t)
		if !slices.Equal(got, want) {
			t.Fatalf("%s (shift=%g, steps=%d):\n got %v\nwant %v", tc.file, tc.shift, tc.steps, got, want)
		}
	}

	// Verify ComfyUniPCSampler on a linear flow ODE x(t) = (1-t)*target + t*x1,
	// whose exact velocity is v(x, t) = (x - target) / t.
	table := testcheck.Must(ShiftedFlowTable(flowTableLevels, 8))(t)
	sigmas := testcheck.Must(SimpleScheduleForUniPC(table, 30))(t)
	if len(sigmas) != 31 || sigmas[0] != 1 || sigmas[30] != 0 {
		t.Fatalf("SimpleScheduleForUniPC(30) len=%d first=%g last=%g", len(sigmas), sigmas[0], sigmas[len(sigmas)-1])
	}
	target := []float32{0.5, -1.25, 2.0, -0.75}
	initial := []float32{-1.0, 0.75, -0.5, 1.5}
	sample := slices.Clone(initial)
	sampler := testcheck.Must(NewComfyUniPCSampler(sigmas, len(sample)))(t)
	final := testcheck.Must(Walk(context.Background(), sampler, sample, func(step int, x []float32) ([]float32, error) {
		tCur := float64(sigmas[step])
		out := make([]float32, len(x))
		for i := range x {
			out[i] = float32((float64(x[i]) - float64(target[i])) / tCur)
		}
		return out, nil
	}))(t)
	for i := range target {
		// ComfyUI's sample_unipc replaces terminal sigma 0 with 0.001, so the exact
		// ODE state at the final knot is (1 - 0.001)*target + 0.001*initial.
		want := (1-comfyUniPCTerminalSigma)*float64(target[i]) + comfyUniPCTerminalSigma*float64(initial[i])
		if diff := math.Abs(float64(final[i]) - want); diff > 1e-4 {
			t.Fatalf("ComfyUniPCSampler ODE element %d = %g, want %g (diff=%g)", i, final[i], want, diff)
		}
	}
}

// TestADenoiseAtComfysBoundaryCutsTheSchedule holds the denoise at which a schedule is drawn whole to ComfyUI's own
// (comfy/samplers.py at 7cebca52, KSampler.set_steps, lines 1434 to 1442: "if denoise is None or denoise > 0.9999" draws
// the whole schedule, and below it "new_steps = int(steps/denoise)" is drawn and "sigmas[-(steps + 1):]" kept). The
// comparison is strict, so at 0.9999 itself the schedule is cut. The two agree until steps / 0.9999 reaches steps + 1,
// at 9999 steps and more: there the cut schedule starts one sigma down a schedule one step longer. Drawn whole at
// 0.9999, as it was, 10000 steps sampled another schedule than ComfyUI's.
func TestADenoiseAtComfysBoundaryCutsTheSchedule(t *testing.T) {
	t.Parallel()
	const boundary = 0.9999
	above, below := math.Nextafter(boundary, 1), math.Nextafter(boundary, 0)
	if !CutsSchedule(boundary) || !CutsSchedule(below) || CutsSchedule(above) || CutsSchedule(1) {
		t.Errorf("a schedule is cut at %g: %t, just below: %t, just above: %t, at 1: %t; want it cut at ComfyUI's boundary and below, and whole above",
			boundary, CutsSchedule(boundary), CutsSchedule(below), CutsSchedule(above), CutsSchedule(1))
	}
	// ramp is a schedule whose sigmas tell its steps: count + 1 of them, from 1 down to 0.
	var drew []int
	ramp := func(count int) ([]float32, error) {
		drew = append(drew, count)
		sigmas := make([]float32, count+1)
		for index := range sigmas {
			sigmas[index] = float32(count-index) / float32(count)
		}
		return sigmas, nil
	}
	const steps = 10000
	whole := testcheck.Must(ramp(steps))(t)
	longer := testcheck.Must(ramp(steps + 1))(t)
	for name, test := range map[string]struct {
		denoise float64
		drawn   int
		want    []float32
	}{
		"at the boundary":         {boundary, steps + 1, longer[1:]},
		"just below the boundary": {below, steps + 1, longer[1:]},
		"just above the boundary": {above, steps, whole},
		"at 1":                    {1, steps, whole},
	} {
		drew = nil
		sigmas, err := Denoised(ramp, steps, test.denoise)
		if err != nil || !slices.Equal(drew, []int{test.drawn}) || !slices.Equal(sigmas, test.want) {
			t.Errorf("%s (%v): %d steps drew schedules of %v steps and kept %d sigmas from %g (%v); want one of %d steps and its last %d sigmas, from %g",
				name, test.denoise, steps, drew, len(sigmas), first(sigmas), err, test.drawn, len(test.want), test.want[0])
		}
		if drawn, err := DrawnSteps(steps, test.denoise); err != nil || drawn != test.drawn {
			t.Errorf("%s (%v): %d steps are drawn from a schedule of %d (%v), want %d", name, test.denoise, steps, drawn, err, test.drawn)
		}
	}
	// Below 9999 steps the cut keeps the whole of a schedule no longer than the one asked for.
	drew = nil
	if sigmas := testcheck.Must(Denoised(ramp, 10, boundary))(t); !slices.Equal(drew, []int{10}) || len(sigmas) != 11 || sigmas[0] != 1 {
		t.Errorf("10 steps at the boundary drew %v and kept %v, want the whole of a 10 step schedule", drew, sigmas)
	}
	// A named schedule is cut the same way: bong_tangent's last steps + 1 sigmas of the schedule one step longer.
	named := testcheck.Must(NamedSchedule(ScheduleBongTangent, steps, boundary, nil))(t)
	if bong := testcheck.Must(BongTangent(steps + 1))(t); !slices.Equal(named, bong[1:]) {
		t.Errorf("bong_tangent at %d steps and the boundary starts at %g over %d sigmas, want %g over %d, the last of its %d step schedule",
			steps, first(named), len(named), bong[1], len(bong)-1, steps+1)
	}
}

// first is a schedule's first sigma, or no number for one that holds none.
func first(sigmas []float32) float32 {
	if len(sigmas) == 0 {
		return float32(math.NaN())
	}
	return sigmas[0]
}

// TestScheduleNumericsRejectUnrepresentableResults holds a schedule's arithmetic to results that are numbers. A
// denoise so small that steps / denoise passes what an int holds converted to no number in particular, and a schedule
// was drawn for it; one a little larger drew a schedule of billions of steps. A count of steps or levels past 2^24,
// which float32 no longer tells apart, is refused before anything is made for it. A shift float32 rounds to nothing,
// to no number, or so near nothing that a level divides by zero made a flow table of levels that are none.
func TestScheduleNumericsRejectUnrepresentableResults(t *testing.T) {
	t.Parallel()
	var drew []int
	two := func(count int) ([]float32, error) {
		drew = append(drew, count)
		return []float32{1, 0}, nil
	}
	for name, test := range map[string]struct {
		steps   int
		denoise float64
		drawn   int
	}{
		"a quotient past an int":                     {10, 1e-300, 0},
		"a quotient past a schedule's points":        {10, 1e-9, 0},
		"one more step than a schedule's points":     {schedulePoints/2 + 1, 0.5, 0},
		"steps past a schedule's points drawn whole": {schedulePoints + 1, 1, 0},
		"the most a schedule holds, cut":             {schedulePoints / 2, 0.5, schedulePoints},
		"the most a schedule holds, whole":           {schedulePoints, 1, schedulePoints},
		"an ordinary cut":                            {30, 0.72, 41},
	} {
		drew = nil
		sigmas, err := Denoised(two, test.steps, test.denoise)
		if refused := test.drawn == 0; refused != (err != nil) || refused != (len(drew) == 0) || !refused && (!slices.Equal(drew, []int{test.drawn}) || len(sigmas) != 2) {
			t.Errorf("%s: %d steps at denoise %g drew %v and answered %v (%v), want %d drawn, none where it is refused", name, test.steps, test.denoise, drew, sigmas, err, test.drawn)
		}
	}
	table := testcheck.Must(ShiftedFlowTable(flowTableLevels, 5))(t)
	if _, err := BongTangent(schedulePoints + 1); err == nil {
		t.Error("bong_tangent drew more steps than a schedule holds")
	}
	if _, err := SimpleSchedule(table, schedulePoints+1); err == nil {
		t.Error("a simple schedule drew more steps than a schedule holds")
	}
	if _, err := BetaSchedule(table, schedulePoints+1, beta57Alpha, beta57Beta); err == nil {
		t.Error("a beta schedule drew more steps than a schedule holds")
	}
	if _, err := NamedSchedule(ScheduleBongTangent, 10, 1e-300, table); err == nil {
		t.Error("a named schedule was drawn at a denoise whose steps no int holds")
	}
	if _, err := ShiftedFlowTable(schedulePoints+1, 5); err == nil {
		t.Error("a flow table holds more levels than float32 tells apart")
	}
	for name, shift := range map[string]float64{
		"a shift float32 rounds to no number":      1e300,
		"a shift float32 rounds to nothing":        1e-300,
		"a shift whose last level divides by zero": 1e-30,
	} {
		if levels, err := ShiftedFlowTable(flowTableLevels, shift); err == nil {
			t.Errorf("%s (%g) made a flow table ending in %g", name, shift, levels[len(levels)-1])
		}
	}
	for _, shift := range []float64{0.5, 1, 5, 17} {
		levels, err := ShiftedFlowTable(flowTableLevels, shift)
		if err != nil || len(levels) != flowTableLevels || levels[len(levels)-1] != 1 || !slices.IsSorted(levels) {
			t.Errorf("a shift of %g makes %d levels ending in %g (%v), want %d rising to 1", shift, len(levels), first(levels[max(len(levels)-1, 0):]), err, flowTableLevels)
		}
	}
}
