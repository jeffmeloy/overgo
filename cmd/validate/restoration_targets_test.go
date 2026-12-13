package main

import (
	"maps"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestACloseHoldsEachDeclineToTheTargetItWasFiledWith holds the restoration targets a campaign's close reads
// (restorationTargets) to the plan of the pinned revision and the declines the plan files since: each key, read from its
// check whatever its row is called (a decline filed again after its row landed carries the scorecard's name), keeps the
// target it was filed with. A decline the plan now holds to another target, or checks with no target, has had its
// target moved, and is refused, as is one key held to two targets.
func TestACloseHoldsEachDeclineToTheTargetItWasFiledWith(t *testing.T) {
	t.Parallel()
	row := func(id, key, target string) string {
		verify := "go run ./cmd/validate -scorecard -gap " + key
		if target != "" {
			verify += " -target " + target
		}
		return `{"id": "` + id + `", "steps": [{"id": "do", "verify": "` + verify + `"}]}`
	}
	document := func(rows ...string) string { return `{"items": [` + strings.Join(rows, ", ") + `]}` + "\n" }
	const landed, held, reopened = "scorecard-regressed-0123456789abcdef", "scorecard-regressed-1123456789abcdef", "scorecard-regressed-2123456789abcdef"
	for name, test := range map[string]struct {
		live    string
		targets map[string]float64
		want    string
	}{
		"a decline landed since, one held and one filed since under the scorecard's name": {
			live:    document(row(held, held, "2.5"), row(reopened+"-20261214t000000z", reopened, "7e-05"), `{"id": "other", "steps": [{"id": "do", "verify": "go test ./internal/plan"}]}`),
			targets: map[string]float64{landed: 0.245679, held: 2.5, reopened: 7e-05},
		},
		"a target moved":         {live: document(row(held, held, "2.75")), want: held + " is held to 2.75 in docs/plan.json where"},
		"a target dropped":       {live: document(row(held, held, "")), want: held + " is checked with no target"},
		"one key at two targets": {live: document(row(reopened, reopened, "1"), row(reopened+"-again", reopened, "2")), want: "is held to 1 and to 2"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			repo, _ := fixtureRepository(t)
			testcheck.WriteTextFile(t, repo, "docs/plan.json", document(row(landed, landed, "0.245679"), row(held, held, "2.5")))
			runTestGit(t, repo, "add", "-A")
			runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "pinned")
			pinned := runTestGit(t, repo, "rev-parse", "HEAD")
			testcheck.WriteTextFile(t, repo, "docs/plan.json", test.live)
			targets, err := restorationTargets(t.Context(), repo, pinned)
			switch {
			case test.want == "" && (err != nil || !maps.Equal(targets, test.targets)):
				t.Fatalf("restoration targets %v, %v; want %v", targets, err, test.targets)
			case test.want != "" && (err == nil || !strings.Contains(err.Error(), test.want)):
				t.Fatalf("restoration targets %v, %v; want a refusal saying %q", targets, err, test.want)
			}
		})
	}
}
