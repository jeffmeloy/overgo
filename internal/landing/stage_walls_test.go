package landing

import (
	"encoding/json"
	"os/exec"
	"testing"
	"time"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestStatusPrintsEachStagesWall verifies that DayDelivery sums each gate
// stage's wall across the day's landings separately for changes that reached
// card or browser lanes versus changes that reached none, excluding preflights
// and landings older than 24 hours.
func TestStatusPrintsEachStagesWall(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	now := time.Now()
	recent, old := now.Add(-2*time.Hour), now.Add(-30*time.Hour)
	git := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", root, "-c", "user.name=test", "-c", "user.email=test@example.com"}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	git("init", "-q")
	testutil.WriteTextFile(t, root, "docs/plan.json", `{"campaign":"fixture","items":[{"id":"row","title":"row","steps":[{"id":"do","title":"do","verify":"true"}]}]}`+"\n")
	git("add", "-A")
	git("commit", "-q", "-m", "base")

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
			"reached_lanes": []string{"device", "webui"},
			"lane_walls": map[string]time.Duration{
				"device": 90 * time.Second,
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
	testutil.WriteTextFile(t, root, ".overgo-runtime/landing_waits.json", string(encoded))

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
	if decoded.LaneWalls["device"] != 90*time.Second || decoded.LaneWalls["webui"] != 30*time.Second {
		t.Fatalf("lane_walls = %v, want device=1m30s webui=30s", decoded.LaneWalls)
	}
	// Overhead excludes gpu/a's device lane (90s) and scorecard (50s), keeping
	// cpu/a (40s) + cpu/b (60s) + gpu/a non-model (240s - 140s = 100s) + preflight (5s) = 205s.
	wantOverhead := (205 * time.Second).Hours()
	if diff := decoded.OverheadHours - wantOverhead; diff < -1e-6 || diff > 1e-6 {
		t.Fatalf("overhead_hours = %.6f, want %.6f (205s)", decoded.OverheadHours, wantOverhead)
	}
}
