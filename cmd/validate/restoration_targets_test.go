package main

import (
	"maps"
	"strings"
	"testing"

	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// TestHistoricalTargetsIgnoreOnlyUnrelatedBrokenChecks keeps prior filings readable after a broken test was replaced.
func TestHistoricalTargetsIgnoreOnlyUnrelatedBrokenChecks(t *testing.T) {
	t.Parallel()
	const key = "scorecard-regressed-0123456789abcdef"
	const gap = "go run ./cmd/validate -scorecard -gap " + key + " -target 2.5"
	const broken = "go test ./p -run '^TestFirst && go test ./q -run '^TestOther$'"
	document := func(check string) string {
		return `{"items":[{"id":"row","steps":[{"id":"other","verify":"` + check + `"},{"id":"decline","verify":"` + gap + `"}]}]}`
	}
	repo, _ := fixtureRepository(t)
	write := func(check string) {
		testcheck.WriteTextFile(t, repo, "docs/plan.json", document(check))
	}
	commit := func() string {
		runTestGit(t, repo, "add", "docs/plan.json")
		runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "filing")
		return runTestGit(t, repo, "rev-parse", "HEAD")
	}
	write(broken)
	pinned := commit()
	write("go test ./p")
	targets, err := restorationTargets(t.Context(), repo, pinned)
	if err != nil || !maps.Equal(targets, map[string]scorecard.Target{key: {Value: 2.5}}) {
		t.Fatalf("historical filing beside an unrelated test: %v, %v", targets, err)
	}
	life := testcheck.Must(planLives(t.Context(), repo, []string{key}))(t)[key]
	if len(life) != 1 || !life[0].held || life[0].target != targets[key] {
		t.Fatalf("lost the original filing: %v", life)
	}
	write(broken)
	if _, err := restorationTargets(t.Context(), repo, pinned); err == nil || !strings.Contains(err.Error(), "row/other") {
		t.Fatalf("malformed live check: %v", err)
	}
	write("go test ./p && " + gap + "'")
	damaged := commit()
	write("go test ./p")
	if _, err := restorationTargets(t.Context(), repo, pinned); err == nil || !strings.Contains(err.Error(), damaged) || !strings.Contains(err.Error(), "row/other") {
		t.Fatalf("malformed historical gap: %v", err)
	}
}

// TestACloseHoldsEachDeclineToTheTargetItWasFiledWith holds the restoration targets a campaign's close reads
// (restorationTargets) to the plan of the pinned revision and the declines the plan files since: each key, read from its
// check whatever its row is called (a decline filed again after its row landed carries the scorecard's name), keeps the
// target it was filed with and the filing it names (-filed). A decline the plan now holds to another target or filing,
// its filing dropped included, or checks with no target, has had its target moved, and is refused, as is one key held
// to two targets and a filing that names a record without its digest.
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
	const landed, held, reopened, bound = "scorecard-regressed-0123456789abcdef", "scorecard-regressed-1123456789abcdef", "scorecard-regressed-2123456789abcdef", "scorecard-regressed-3123456789abcdef"
	for name, test := range map[string]struct {
		live    string
		targets map[string]scorecard.Target
		want    string
	}{
		"a decline landed since, one held and one filed since under the scorecard's name": {
			live:    document(row(held, held, "2.5"), row(reopened+"-20261214t000000z", reopened, "7e-05"), `{"id": "other", "steps": [{"id": "do", "verify": "go test ./internal/plan"}]}`),
			targets: map[string]scorecard.Target{landed: {Value: 0.245679}, held: {Value: 2.5}, reopened: {Value: 7e-05}, bound: {Value: 1.5, Record: "scorecard-a.json", Digest: "aa"}},
		},
		"a target moved":            {live: document(row(held, held, "2.75")), want: held + " is held to 2.75 in docs/plan.json where"},
		"a target dropped":          {live: document(row(held, held, "")), want: held + " is checked with no target"},
		"one key at two targets":    {live: document(row(reopened, reopened, "1"), row(reopened+"-again", reopened, "2")), want: "is held to 1 and to 2"},
		"a filing moved":            {live: document(row(bound, bound, "1.5 -filed scorecard-b.json@bb")), want: bound + " is held to 1.5 filed by scorecard-b.json (sha256 bb) in docs/plan.json where"},
		"a filing dropped":          {live: document(row(bound, bound, "1.5")), want: bound + " is held to 1.5 in docs/plan.json where"},
		"a filing without a digest": {live: document(row(bound, bound, "1.5 -filed scorecard-a.json")), want: `"scorecard-a.json" names no filing`},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			repo, _ := fixtureRepository(t)
			testcheck.WriteTextFile(t, repo, "docs/plan.json", document(row(landed, landed, "0.245679"), row(held, held, "2.5"), row(bound, bound, "1.5 -filed scorecard-a.json@aa")))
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
