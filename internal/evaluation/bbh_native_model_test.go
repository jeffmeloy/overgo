package evaluation

import (
	"crypto/sha256"
	"fmt"
	"testing"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
)

// TestBBHNativeProtocolAcceptance holds the native BBH assembly to lm-eval's leaderboard_bbh, run natively over a
// sample of the BBH test records (fixtures/evaluation/bbh_native.json). Each record's context hashes as the native one
// does and its answer is the native option; every case of a task offers the task's declared options in order, each
// after the target delimiter and counted by its characters; a demonstration asked as the query is left out of its own
// context unless a field of its own makes it another document; and a character-normalized selection takes the native
// option, a tie the first. Asked as a family from a store holding the records, the records are assembled natively
// under raw completion and by the generated-letter protocol through the chat template, which binds another case
// profile; a record of an undeclared task or target is refused. No model loads.
func TestBBHNativeProtocolAcceptance(t *testing.T) {
	t.Parallel()
	var fixture struct {
		evaluationFixture
		Profile string `json:"profile_sha256"`
		Cases   []struct {
			Group  string `json:"group"`
			Input  string `json:"input"`
			Target string `json:"target"`
			Prompt string `json:"prompt_sha256"`
			Answer int    `json:"answer"`
		} `json:"cases"`
		Controls []struct {
			Group  string `json:"group"`
			Index  int    `json:"index"`
			Prompt string `json:"prompt_sha256"`
		} `json:"controls"`
		Extra []struct {
			Group  string `json:"group"`
			Prompt string `json:"prompt_sha256"`
		} `json:"extra_controls"`
		Scoring []struct {
			Group    string    `json:"group"`
			Values   []float64 `json:"log_likelihoods"`
			Selected int       `json:"selected"`
		} `json:"scoring"`
	}
	readEvaluationFixture(t, "fixtures/evaluation/bbh_native.json", "overgo/bbh-native-contexts/v1", &fixture)
	if fixture.Profile != fmt.Sprintf("%x", sha256.Sum256(bbhNativeProfileData)) {
		t.Fatal("the native contexts were captured over another BBH profile than the one this code asks with")
	}
	groups := testcheck.Must(compiledNativeBBH())(t)
	hash := func(prompt string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(prompt))) }
	ask := func(group string, ordinal int, fields map[string]any) storeCase {
		return storeCase{entry: "bbh/" + group + "/test", subset: group, ordinal: ordinal, fields: rawFields(t, fields)}
	}
	var cases []storeCase
	rows := map[string][]map[string]any{}
	var names []string
	for _, c := range fixture.Cases {
		if _, declared := rows[c.Group]; !declared {
			names = append(names, c.Group)
		}
		row := map[string]any{"input": c.Input, "target": c.Target}
		cases = append(cases, ask(c.Group, len(rows[c.Group]), row))
		rows[c.Group] = append(rows[c.Group], row)
	}
	if len(rows) != len(groups) {
		t.Fatalf("the fixture asks %d of the profile's %d tasks", len(rows), len(groups))
	}
	assembled, dropped, err := assembleNativeBBH(cases, true)
	if err != nil || dropped != 0 {
		t.Fatalf("native BBH assembly: %v dropped=%d", err, dropped)
	}
	suite := assembled.(GroupedChoiceSuite)
	if suite.Normalization != sequencescore.NormalizationCharacters || suite.TieBreak != TieBreakFirst || len(suite.Cases) != len(cases) {
		t.Fatal("native BBH scoring contract changed")
	}
	for index, c := range suite.Cases {
		if hash(c.Prompt) != fixture.Cases[index].Prompt || c.Answer != fixture.Cases[index].Answer {
			t.Errorf("%s is asked another context than the native one, or its target is another option", c.Name)
		}
		group := groups[c.Group]
		if len(c.Candidates) != len(group.Choices) || len(c.CandidateCharacters) != len(group.Choices) {
			t.Fatalf("native option extent differs: %s", c.Name)
		}
		for j, choice := range group.Choices {
			if c.Candidates[j] != targetDelimiter+choice || c.CandidateCharacters[j] != uint64(utf8.RuneCountInString(choice)) {
				t.Fatalf("native option order or denominator differs: %s", c.Name)
			}
		}
	}
	for _, control := range fixture.Controls {
		group := groups[control.Group]
		doc := bbhNativeExample{Input: "protocol probe\nΩ", Target: group.Choices[0]}
		if control.Index > 0 {
			doc = group.Examples[control.Index-1]
		}
		value, _, err := assembleNativeBBH([]storeCase{ask(control.Group, 0, map[string]any{"input": doc.Input, "target": doc.Target})}, true)
		testcheck.NoError(t, err)
		if hash(value.(GroupedChoiceSuite).Cases[0].Prompt) != control.Prompt {
			t.Errorf("native example exclusion control differs: %s/%d", control.Group, control.Index)
		}
	}
	for _, control := range fixture.Extra {
		example := groups[control.Group].Examples[0]
		value, _, err := assembleNativeBBH([]storeCase{ask(control.Group, 0, map[string]any{"input": example.Input, "target": example.Target, "_probe_extra": true})}, true)
		testcheck.NoError(t, err)
		if hash(value.(GroupedChoiceSuite).Cases[0].Prompt) != control.Prompt {
			t.Errorf("native complete-document equality differs: %s", control.Group)
		}
	}
	for _, control := range fixture.Scoring {
		group := groups[control.Group]
		scores := make([]sequencescore.Score, len(group.Choices))
		if len(control.Values) != len(scores) {
			t.Fatal("native score extent changed")
		}
		for index, choice := range group.Choices {
			scores[index] = sequencescore.Score{LogProbability: control.Values[index], Tokens: 1, Characters: uint64(utf8.RuneCountInString(choice))}
		}
		selected, err := sequencescore.Select(scores, suite.Normalization)
		if err != nil || selected.Index != control.Selected {
			t.Fatalf("native normalized selection differs: %s %v", control.Group, err)
		}
		if !choiceCorrect(choiceObservation{Selected: selected.Index, Answer: control.Selected, Tied: selected.Tied}, suite.TieBreak) {
			t.Fatal("native first-option tie was rejected")
		}
	}
	legacy, _, err := assembleChoiceGroups("bbh", "lm-eval/leaderboard-bbh/v1.0", cases)
	testcheck.NoError(t, err)
	generated := testcheck.Must(CompileGroupedChoice(legacy.(GroupedChoiceSuite)))(t)
	native := testcheck.Must(CompileGroupedChoice(suite))(t)
	if native.Choice.identity == generated.Choice.identity {
		t.Fatal("native raw protocol reused the generated case identity")
	}
	store := overgodbtest.Open(t, t.TempDir())
	benchmarks := make([]fixtureBenchmark, len(names))
	for index, name := range names {
		benchmarks[index] = fixtureBenchmark{name: "bbh/" + name + "/test", split: "test", rows: rows[name]}
	}
	catalogFixtureBenchmarks(t, store, "lm-eval/bbh/v1", []string{"input", "target"}, benchmarks)
	authorities := ExactAuthorities{ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"), Environment: planEnvironment(t, "environment"), CodeCommit: planTestCommit, Execution: ExecutionPolicy{Lifecycle: LifecycleResident}}
	for prompting, want := range map[prompting]artifact.ID{PromptingRawCompletion: native.Choice.identity, PromptingChatTemplate: generated.Choice.identity} {
		authorities.Execution.Prompting = prompting
		derived, dropped, err := DeriveStoreSuiteFamily(t.Context(), store, authorities, "bbh"+wholeFamily)
		if err != nil || len(derived) != 1 || len(dropped) != 0 || derived[0].Descriptor().Cases != uint64(len(cases)) {
			t.Fatalf("BBH protocol dispatch failed under %s: %v drops=%v", prompting.Label(), err, dropped)
		}
		if derived[0].plan.body.CaseProfile != want {
			t.Errorf("under %s the BBH family is asked by the other protocol", prompting.Label())
		}
	}
	for _, change := range []func(*storeCase){func(c *storeCase) { c.subset = "unknown" }, func(c *storeCase) { c.fields = rawFields(t, map[string]any{"input": "input", "target": "unknown"}) }} {
		c := cases[0]
		change(&c)
		if _, _, err := assembleNativeBBH([]storeCase{c}, true); err == nil {
			t.Fatal("unresolved native task or target admitted")
		}
	}
}
