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
