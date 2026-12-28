package landing

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

func TestGateReportsIndependentFindingsOnce(t *testing.T) {
	t.Parallel()
	const file = "internal/p/p.go"
	f := newRowFixture(t, map[string]string{file: emptyPackage})
	f.write(file, `package p

import "fmt"

func LoadUrl(x float64, err error) bool {
	if err != nil {
		return false
	}
	fmt.Printf("%s", 3)
	return x > 0.812
}

func SaveUrl() {}
`)
	var log strings.Builder
	_, err := Run(t.Context(), Options{Repo: f.repo, Ref: "row/do", Preflight: true, Log: &log,
		Message: []byte("Change the fixture\n\nCause: exercise the gate.\nPredicted effect: first-output holds.\n")})
	if err == nil {
		t.Fatal("preflight accepted a broken change")
	}
	for _, phrase := range []string{"initialism:LoadUrl", "initialism:SaveUrl", "unanswered error branch", "has no provenance", "land: vet:"} {
		if strings.Count(log.String()+err.Error(), phrase) != 1 {
			t.Errorf("want %q once in the refusal, got %v", phrase, err)
		}
	}
	attempts := testcheck.Must(GateAttempts(t.Context(), f.repo))(t)
	refusals := testcheck.Must(ReadRefusals(trunkAt(t, f.repo)))(t)
	if len(attempts) != 1 || attempts[0].Outcome != "rules" || len(refusals) != 1 || !refusals[0].DryRun {
		t.Errorf("want one dry run refused at rules, got %+v and %+v", attempts, refusals)
	}
	// Progress, and text quoted by a later failure, are not the first failed stage.
	report := log.String() + "gate: " + err.Error() + "\nquoted: new sort.Slice"
	for _, got := range append(refusals, Classify("row/do", report)) {
		if got.Class != "rules" || !strings.HasPrefix(got.Cause, "edit: rename LoadUrl to LoadURL; rules:") || strings.Count(got.Cause, "edit:") != 1 ||
			!slices.Equal(got.Rules, []string{"style", "error-branch", "number-provenance"}) ||
			!slices.Equal(got.By, []string{"style initialism", "error-branch", "number-provenance", "vet"}) {
			t.Errorf("lost first cause or attributed a finding to the wrong stage: %+v", got)
		}
	}

	host := newRepoFixture(t, map[string]string{
		"cmd/a/a_test.go":                    "package a\nimport \"testing\"\nfunc TestOther(t *testing.T) {}\n",
		"internal/repoanalysis/rule_test.go": "package repoanalysis\nimport \"testing\"\nfunc TestRule(t *testing.T) { t.Log(\"shape count: fixtures 1\") }\n",
	})
	want := []string{plan.PassedTest("fixture/cmd/a", "TestOther"), plan.PassedTest("fixture/internal/repoanalysis", "TestRule")}
	for pass := range 2 {
		l := &landing{Options: Options{Repo: host.repo}, details: map[string]string{}}
		testcheck.NoError(t, l.test(t.Context()))
		got := l.passed[""]
		slices.Sort(got)
		if !slices.Equal(got, want) || !slices.Equal(l.shapeCounts, []string{"fixtures 1"}) ||
			pass == 1 && !strings.HasPrefix(l.details["test"], "ran 0 packages:") {
			t.Errorf("pass %d: tests %v, shape %v, details %v", pass, got, l.shapeCounts, l.details)
		}
	}
	// A module error before any test event retains the exact failed command.
	host.write("go.mod", "invalid module\n")
	l := &landing{Options: Options{Repo: host.repo}}
	if err := l.test(t.Context()); err == nil || !strings.Contains(err.Error(), "go test -json ./internal/repoanalysis ./...") {
		t.Errorf("expected the rule suite first in the full host run, got %v", err)
	}
}

func TestAnalysisAfterRulesReleasesTurn(t *testing.T) {
	t.Parallel()
	const file = "internal/p/p.go"
	f := newRowFixture(t, map[string]string{
		file: emptyPackage,
		"internal/repoanalysis/rule_test.go": `package repoanalysis

import (
	"testing"

	"fixture/internal/p"
)

func TestRule(t *testing.T) {
	t.Fatal(p.LoadUrl())
}
`,
		"internal/plan/other_test.go": "package plan\nimport \"testing\"\nfunc TestOther(t *testing.T) { t.Fatal(\"unrelated suite ran\") }\n",
	})
	f.write(file, emptyPackage+"\nfunc LoadUrl() string { return \"candidate finding\" }\n")
	var log strings.Builder
	released := false
	report := freedLog{said: &log, freed: func() {
		lock := testcheck.Must(processlock.Acquire(filepath.Join(f.repo, processlock.StateDirectory, processlock.LandingTurnLock.Name()), clioptions.PrivateFileMode))(t)
		testcheck.NoError(t, lock.Close())
		released = true
	}}
	commit, err := Run(t.Context(), Options{Repo: f.repo, Ref: "row/do", Log: report,
		Message: []byte("Change the fixture\n\nCause: exercise the gate.\nPredicted effect: first-output holds.\n")})
	if err == nil || commit != "" || !released || !strings.Contains(err.Error(), "initialism:LoadUrl") ||
		!strings.Contains(err.Error(), "candidate finding") || strings.Contains(err.Error(), "unrelated suite ran") ||
		strings.Contains(log.String(), ": form\n") {
		t.Fatalf("want both findings and a free turn after rules, got %q, %v\n%s", commit, err, &log)
	}
	refusals := testcheck.Must(ReadRefusals(trunkAt(t, f.repo)))(t)
	if len(refusals) != 1 || refusals[0].Class != "rules" || !slices.Contains(refusals[0].By, "fixture/internal/repoanalysis: TestRule") {
		t.Errorf("lost the rules refusal or the failed test: %+v", refusals)
	}
}
