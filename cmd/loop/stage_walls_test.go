package main

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestStatusPrintsEachStagesWall verifies that `cmd/loop -status` prints each
// gate stage's summed wall over the day's landings, separating changes that
// reached no card or browser lane from those that did.
func TestStatusPrintsEachStagesWall(t *testing.T) {
	// Serial: t.Chdir sets the process working directory for plan.Load("").
	root := t.TempDir()
	now := time.Now()
	recent := now.Add(-time.Hour)
	git := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", root, "-c", "user.name=test", "-c", "user.email=test@example.com"}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	git("init", "-q")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "docs"), 0o755))
	testcheck.NoError(t, plan.Save(filepath.Join(root, filepath.FromSlash(plan.Path)), plan.Plan{
		Campaign: "fixture",
		Items: []plan.Item{{
			ID: "row", Title: "row",
			Steps: []plan.Step{{ID: "do", Title: "do", Verify: "true"}},
		}},
	}))
	git("add", "-A")
	git("commit", "-q", "-m", "base")

	runs := []map[string]any{
		{
			"reference": "cpu/one",
			"started":   recent,
			"ended":     recent.Add(35 * time.Second),
			"outcome":   "landed",
			"kind":      "commit",
			"stages": map[string]time.Duration{
				"test":       25 * time.Second,
				"invariants": 8 * time.Second,
				"vet":        2 * time.Second,
			},
		},
		{
			"reference":     "gpu/one",
			"started":       recent.Add(2 * time.Minute),
			"ended":         recent.Add(5 * time.Minute),
			"outcome":       "landed",
			"kind":          "commit",
			"reached_lanes": []string{"models", "webui"},
			"lane_walls": map[string]time.Duration{
				"models": 90 * time.Second,
				"webui":  30 * time.Second,
			},
			"stages": map[string]time.Duration{
				"lanes":     2 * time.Minute,
				"scorecard": 40 * time.Second,
				"test":      20 * time.Second,
			},
		},
	}
	encoded := testcheck.Must(json.Marshal(runs))(t)
	testcheck.WriteTextFile(t, root, ".overgo-runtime/landing_waits.json", string(encoded))

	t.Chdir(root)
	var out bytes.Buffer
	testcheck.NoError(t, writeStatus(t.Context(), root, trunkAt(t, root), &out))
	text := out.String()
	for _, want := range []string{
		"stage walls (no card/browser lane, 1 landing):",
		"test 25s",
		"invariants 8s",
		"stage walls (card/browser lanes, 1 landing):",
		"lanes 2m0s",
		"scorecard 40s",
		"gate overhead:",
		"lanes: models 1m30s, webui 30s",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("loop -status output missing %q:\n%s", want, text)
		}
	}
}
