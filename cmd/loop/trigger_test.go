package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// TestAHandStartedRunWaitsForTheTrigger holds -improve, started by hand, to the trigger's terms with the dispatched step
// beside them (SQA-630): a cycle is due when none has completed, never while the last publication covers every cell a
// cycle measures, and once it does not only when the dispatched step is a measurement row the whole scorecard judges
// (not an empty plan, a fix, or a single-model gap); and a cycle a run left unfinished continues, whatever is covered.
func TestAHandStartedRunWaitsForTheTrigger(t *testing.T) {
	t.Parallel()
	repository := t.TempDir()
	gitFixture(t, repository, "init", "-q", "-b", "master")
	var answer plan.CycleDue
	world := &improvement{ctx: t.Context(), watch: true, root: repository, trunk: trunkAt(t, repository), store: filepath.Join(t.TempDir(), "overgodb-store"),
		due: func() (plan.CycleDue, error) { return answer, nil }}
	fix := plan.Dispatch{Item: "run-lanes", Step: "do", Verify: "go test ./internal/evaluation -run '^TestTheFix$'"}
	gap := plan.Dispatch{Item: "scorecard-regressed-x", Step: proposalStep, Verify: "go run ./cmd/validate -scorecard -gap scorecard-regressed-x -target 1"}
	closing := plan.Dispatch{Item: "campaign-close", Step: "run", Verify: "go run ./cmd/validate -scorecard | grep -c '| image-gen |' && go run ./cmd/validate -readme"}
	check := func(name string, dispatch plan.Dispatch, want bool) {
		t.Helper()
		due, reason, err := world.HandStartDue(dispatch)
		if err != nil || due != want || reason == "" {
			t.Fatalf("%s: a hand-started cycle is due = %t (%q, %v), want %t with a reason", name, due, reason, err, want)
		}
	}
	check("no cycle has completed", fix, true)

	answer = plan.CycleDue{Record: "scorecard-20261031T060000Z.json", Commit: "fc0a24612d07aaaa", Tests: []plan.DueCell{{Cell: "internal/evaluation TestScore", Why: "its code changed"}}}
	check("every cell covered, a gap dispatched", gap, false)
	check("every cell covered, a closing measurement dispatched", closing, false)

	answer.Cells = []plan.DueCell{{Cell: "qwen mmlu-pro", Why: "internal/evaluation/a.go, which its command builds, changed"}}
	check("a fix its own check judges", fix, false)
	check("a decline its own model's cells judge", gap, false)
	check("a closing measurement the whole scorecard judges", closing, true)
	check("an empty plan without a measurement row", plan.Dispatch{Complete: true}, false)

	answer.Cells = nil
	testcheck.WriteTextFile(t, repository, filepath.Join(processlock.StateDirectory, processlock.CycleState.Name()), `{"key":"fc0a24612d07aaaa","lanes":true}`)
	check("a cycle a run left unfinished", fix, true)
}

// TestCycleTriggerAgreesWithPublicationCoverage holds the trigger of a cycle to the answer of the checkout's own
// validate (validate -cycle-due), the rule a publication's check refuses by: it counted the commits since the
// publication that touched any package a cycle's commands link, so a landing no cell ran started a whole cycle that
// measured nothing. A commit alone, and lane tests due, start none; a cell not covered starts one, the reason naming the
// cell, why, and how many tests are due. An answer that cannot be read, and a validate that fails, are errors, never
// that none is due.
func TestCycleTriggerAgreesWithPublicationCoverage(t *testing.T) {
	t.Parallel()
	repository, answers := t.TempDir(), filepath.Join(t.TempDir(), "answer.json")
	gitFixture(t, repository, "init", "-q", "-b", "master")
	testcheck.WriteTextFile(t, repository, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repository, "internal/mediacapability/catalog.go", "package mediacapability\n\nimport _ \"fixture/internal/capabilityruntime\"\n")
	testcheck.WriteTextFile(t, repository, "internal/capabilityruntime/runtime.go", "package capabilityruntime\n")
	testcheck.WriteTextFile(t, repository, "cmd/validate/main.go", fmt.Sprintf(`package main

import (
	"fmt"
	"os"
)

func main() {
	answer, err := os.ReadFile(%q)
	if err != nil || len(os.Args) != 2 || os.Args[1] != "-cycle-due" {
		fmt.Fprintln(os.Stderr, "no answer", os.Args[1:], err)
		os.Exit(1)
	}
	fmt.Print(string(answer))
}
`, answers))
	gitFixture(t, repository, "add", "-A")
	gitFixture(t, repository, "commit", "-q", "-m", "measured")
	store := filepath.Join(t.TempDir(), "overgodb-store")
	testcheck.NoError(t, os.MkdirAll(store, 0o700))
	world := &improvement{ctx: t.Context(), watch: true, root: repository, trunk: trunkAt(t, repository), store: store,
		due: func() (plan.CycleDue, error) { return cycleDue(t.Context(), repository, store) }}
	closing := plan.Dispatch{Item: "campaign-close", Step: "run", Verify: "go run ./cmd/validate -scorecard && go run ./cmd/validate -readme"}
	for _, step := range []struct {
		name, answer string
		due, fails   bool
		says         []string
	}{
		{"no scorecard published", `{"cells": [], "tests": []}`, true, false, []string{"no cycle has completed"}},
		{"a commit that reaches no cell and two lane tests", `{"record": "scorecard-a.json", "commit": "fc0a24612d07aaaa", "cells": [], "tests": [{"cell": "internal/a TestA", "why": "x"}, {"cell": "internal/b TestB", "why": "y"}]}`,
			false, false, []string{"scorecard-a.json covers every cell", "fc0a24612d07;", "2 lane test(s)"}},
		{"a fix two cells run", `{"record": "scorecard-a.json", "commit": "fc0a24612d07aaaa", "cells": [{"cell": "qwen mmlu-pro", "why": "internal/evaluation/a.go changed"}, {"why": "the data root moved"}], "tests": []}`,
			true, false, []string{"2 finding(s)", "qwen mmlu-pro: internal/evaluation/a.go changed", "the data root moved", "0 lane test(s)"}},
		{"an answer cut short", `{"record": "scorecard-a.json"`, false, true, []string{"-cycle-due"}},
		{"a validate that fails", "", false, true, []string{"no answer"}},
	} {
		testcheck.NoError(t, os.RemoveAll(answers))
		if step.answer != "" {
			testcheck.NoError(t, os.WriteFile(answers, []byte(step.answer), 0o600))
		}
		due, reason, err := world.HandStartDue(closing)
		said := reason
		if err != nil {
			said = err.Error()
		}
		if due != step.due || (err != nil) != step.fails {
			t.Errorf("%s: due %t, %v; want due %t, an error %t", step.name, due, err, step.due, step.fails)
		}
		for _, want := range step.says {
			if !strings.Contains(said, want) {
				t.Errorf("%s: the trigger says %q; want %q in it", step.name, said, want)
			}
		}
	}
}

type stubImproveRunner struct {
	due        bool
	reason     string
	measureErr error
	measured   int
}

func (s *stubImproveRunner) HandStartDue(plan.Dispatch) (bool, string, error) {
	return s.due, s.reason, nil
}

func (s *stubImproveRunner) Measure() (*scorecard.Record, *scorecard.Record, error) {
	s.measured++
	if s.measureErr != nil {
		return nil, nil, s.measureErr
	}
	return &scorecard.Record{Commit: "abc"}, nil, nil
}

func (s *stubImproveRunner) Propose(scorecard.Record, []scorecard.Gap) (int, error) { return 0, nil }
func (s *stubImproveRunner) Fill(string, bool)                                      {}

// TestImproveOnceLandsMeasurementRow holds loop -improve to land the dispatched measurement row
// after a published cycle, never landing when measurement fails or when the dispatched row is
// not judged by the whole scorecard (SQA-632).
func TestImproveOnceLandsMeasurementRow(t *testing.T) {
	t.Parallel()
	measurement := plan.Dispatch{Item: "post-wan-measurement", Step: "run", Verify: "go run ./cmd/validate -scorecard"}
	fix := plan.Dispatch{Item: "some-fix", Step: "do", Verify: "go test -count=1 ./internal/plan"}

	var landed []string
	var out bytes.Buffer
	runner := &stubImproveRunner{due: true, reason: "due"}
	err := runImproveOnce(runner, func() (plan.Dispatch, error) { return measurement, nil }, func(ref string) error {
		landed = append(landed, ref)
		return nil
	}, &out)
	testcheck.NoError(t, err)
	if runner.measured != 1 || len(landed) != 1 || landed[0] != "post-wan-measurement/run" {
		t.Fatalf("measured=%d landed=%v, want measured=1 landed=[post-wan-measurement/run]", runner.measured, landed)
	}

	landed = nil
	failing := &stubImproveRunner{due: true, reason: "due", measureErr: errors.New("lanes failed")}
	if err := runImproveOnce(failing, func() (plan.Dispatch, error) { return measurement, nil }, func(ref string) error {
		landed = append(landed, ref)
		return nil
	}, &out); err == nil || len(landed) != 0 {
		t.Fatalf("failing improve err=%v landed=%v, want error and no landing", err, landed)
	}

	landed = nil
	unfinished := &stubImproveRunner{due: true, reason: "unfinished continues"}
	testcheck.NoError(t, runImproveOnce(unfinished, func() (plan.Dispatch, error) { return fix, nil }, func(ref string) error {
		landed = append(landed, ref)
		return nil
	}, &out))
	if unfinished.measured != 1 || len(landed) != 0 {
		t.Fatalf("non-measurement dispatch measured=%d landed=%v, want measured=1 landed=[]", unfinished.measured, landed)
	}
}
