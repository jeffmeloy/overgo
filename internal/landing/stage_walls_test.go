package landing

import (
	"encoding/json"
	"os/exec"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

func initStageWallsRepo(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	git := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", root, "-c", "user.name=test", "-c", "user.email=test@example.com"}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	git("init", "-q")
	testcheck.WriteTextFile(t, root, "docs/plan.json", `{"campaign":"fixture","items":[{"id":"row","title":"row","steps":[{"id":"do","title":"do","verify":"true"}]}]}`+"\n")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	return root
}

// TestStatusPrintsEachStagesWall verifies that DayDelivery sums each gate
// stage's wall across the window's landings separately for changes that reached
// card or browser lanes versus changes that reached none, excluding preflights
// and landings from before the window, which opens as the last measurement run began.
func TestStatusPrintsEachStagesWall(t *testing.T) {
	t.Parallel()
	root := initStageWallsRepo(t)
	now := time.Now()
	recent, old := now.Add(-2*time.Hour), now.Add(-30*time.Hour)

	runs := []map[string]any{
		{
			"reference": "old/step",
			"started":   old,
			"ended":     old.Add(5 * time.Minute),
			"outcome":   "landed",
			"kind":      "commit",
			"stages":    map[string]time.Duration{"test": 4 * time.Minute},
		},
		{
			"reference": "cpu/a",
			"started":   recent,
			"ended":     recent.Add(40 * time.Second),
			"outcome":   "landed",
			"kind":      "commit",
			"stages": map[string]time.Duration{
				"vet":        2 * time.Second,
				"invariants": 12 * time.Second,
				"test":       25 * time.Second,
			},
		},
		{
			"reference": "cpu/b",
			"started":   recent.Add(time.Minute),
			"ended":     recent.Add(2 * time.Minute),
			"outcome":   "landed",
			"kind":      "commit",
			"stages": map[string]time.Duration{
				"vet":  3 * time.Second,
				"test": 35 * time.Second,
			},
		},
		{
			"reference":     "gpu/a",
			"started":       recent.Add(5 * time.Minute),
			"ended":         recent.Add(9 * time.Minute),
			"outcome":       "landed",
			"kind":          "commit",
			"reached_lanes": []string{"models", "webui"},
			"lane_walls": map[string]time.Duration{
				"models": 90 * time.Second,
				"webui":  30 * time.Second,
			},
			"stages": map[string]time.Duration{
				"test":      45 * time.Second,
				"lanes":     2 * time.Minute,
				"scorecard": 50 * time.Second,
			},
		},
		{
			"reference": "preflight/a",
			"started":   recent.Add(10 * time.Minute),
			"ended":     recent.Add(10*time.Minute + 5*time.Second),
			"outcome":   "preflight",
			"kind":      "preflight",
			"stages":    map[string]time.Duration{"vet": 9 * time.Second},
		},
	}
	encoded := testcheck.Must(json.Marshal(runs))(t)
	testcheck.WriteTextFile(t, root, ".overgo-runtime/landing_waits.json", string(encoded))
	measured := testcheck.Must(json.Marshal(map[string]any{"commit": "measured", "started": now.Add(-24 * time.Hour), "ended": now.Add(-23 * time.Hour)}))(t)
	testcheck.WriteTextFile(t, root, ".overgo-runtime/measurement_run.json", string(measured))

	delivery := testcheck.Must(DayDelivery(t.Context(), root, now, ""))(t)
	raw := testcheck.Must(json.Marshal(delivery))(t)
	var decoded struct {
		StageWalls struct {
			ReachedCount   int                      `json:"reached_count"`
			UnreachedCount int                      `json:"unreached_count"`
			Reached        map[string]time.Duration `json:"reached"`
			Unreached      map[string]time.Duration `json:"unreached"`
		} `json:"stage_walls"`
		OverheadHours float64                  `json:"overhead_hours"`
		LaneWalls     map[string]time.Duration `json:"lane_walls"`
	}
	testcheck.NoError(t, json.Unmarshal(raw, &decoded))
	if decoded.StageWalls.UnreachedCount != 2 || decoded.StageWalls.ReachedCount != 1 {
		t.Fatalf("stage_walls counts = (unreached %d, reached %d), want (2, 1)", decoded.StageWalls.UnreachedCount, decoded.StageWalls.ReachedCount)
	}
	if decoded.StageWalls.Unreached["test"] != 60*time.Second || decoded.StageWalls.Unreached["vet"] != 5*time.Second || decoded.StageWalls.Unreached["invariants"] != 12*time.Second {
		t.Fatalf("unreached stage walls = %v, want test=1m0s vet=5s invariants=12s", decoded.StageWalls.Unreached)
	}
	if decoded.StageWalls.Reached["lanes"] != 2*time.Minute || decoded.StageWalls.Reached["scorecard"] != 50*time.Second || decoded.StageWalls.Reached["test"] != 45*time.Second {
		t.Fatalf("reached stage walls = %v, want lanes=2m0s scorecard=50s test=45s", decoded.StageWalls.Reached)
	}
	if decoded.LaneWalls["models"] != 90*time.Second || decoded.LaneWalls["webui"] != 30*time.Second {
		t.Fatalf("lane_walls = %v, want models=1m30s webui=30s", decoded.LaneWalls)
	}
	// Overhead excludes only gpu/a's scorecard (50s), counting kernel/browser lanes
	// (models 90s, webui 30s) as overhead: cpu/a (40s) + cpu/b (60s) + gpu/a (240s - 50s = 190s) + preflight (5s) = 295s.
	wantOverhead := (295 * time.Second).Hours()
	if diff := decoded.OverheadHours - wantOverhead; diff < -1e-6 || diff > 1e-6 {
		t.Fatalf("overhead_hours = %.6f, want %.6f (295s)", decoded.OverheadHours, wantOverhead)
	}
}

// TestOverheadDurationCountsKernelLanesAsOverheadAndModelVerifyAsModelTime
// holds gate overhead accounting to counting kernel and browser lanes (and
// untagged verifies) as overhead while counting the scorecard and CycleTags
// model verifies as model time (SQA-587).
func TestOverheadDurationCountsKernelLanesAsOverheadAndModelVerifyAsModelTime(t *testing.T) {
	t.Parallel()
	now := time.Now()
	kernelOnly := spent{
		Reference:    "kernel/do",
		Started:      now.Add(-5 * time.Minute),
		Ended:        now,
		Outcome:      outcomeLanded,
		ReachedLanes: []string{"models", "cuda", "webui"},
		LaneWalls: map[string]time.Duration{
			"models": 90 * time.Second,
			"cuda":   60 * time.Second,
			"webui":  30 * time.Second,
		},
		Stages: map[string]time.Duration{
			"verify":    10 * time.Second,
			"lanes":     3 * time.Minute,
			"scorecard": 20 * time.Second,
		},
	}
	if got, want := kernelOnly.overheadDuration(), 5*time.Minute-20*time.Second; got != want {
		t.Fatalf("kernel-lane landing overhead = %s, want %s (only scorecard excluded)", got, want)
	}

	root := initStageWallsRepo(t)
	recent := now.Add(-10 * time.Minute)
	runs := []map[string]any{
		{
			"reference":    "model-verify/do",
			"started":      recent,
			"ended":        recent.Add(2 * time.Minute),
			"outcome":      "landed",
			"kind":         "commit",
			"model_verify": true,
			"stages": map[string]time.Duration{
				"verify":    80 * time.Second,
				"scorecard": 15 * time.Second,
			},
		},
		{
			"reference":     "plain-verify/do",
			"started":       recent.Add(3 * time.Minute),
			"ended":         recent.Add(5 * time.Minute),
			"outcome":       "landed",
			"kind":          "commit",
			"reached_lanes": []string{"models"},
			"stages": map[string]time.Duration{
				"verify": 30 * time.Second,
				"lanes":  70 * time.Second,
			},
		},
	}
	testcheck.WriteTextFile(t, root, ".overgo-runtime/landing_waits.json", string(testcheck.Must(json.Marshal(runs))(t)))
	delivery := testcheck.Must(DayDelivery(t.Context(), root, now, ""))(t)
	// model-verify/do: 120s - 80s (model verify) - 15s (scorecard) = 25s overhead.
	// plain-verify/do: 120s (no scorecard, verify is untagged, lanes are overhead) = 120s overhead.
	wantOverhead := (145 * time.Second).Hours()
	if diff := delivery.OverheadHours - wantOverhead; diff < -1e-6 || diff > 1e-6 {
		t.Fatalf("DayDelivery OverheadHours = %.6f, want %.6f (145s)", delivery.OverheadHours, wantOverhead)
	}
}
