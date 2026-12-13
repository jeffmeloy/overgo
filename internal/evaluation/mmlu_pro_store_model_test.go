package evaluation

import (
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestTheStoresMMLUProCasesKeepTheirIdentities holds a sample of the store's MMLU-Pro records
// (fixtures/evaluation/mmlu_pro_cases.json) to the identities the MMLU-Pro kind binds them to, recorded beside them,
// as TestMMLUProIsAGroupedChoiceWithItsIdentitiesUnchanged holds records written to vary every field: the part a
// measurement run scores, the whole, cases taken evenly through it and each case alone, under every protocol. A store
// whose catalog holds the records as its MMLU-Pro test split, and the validation split's first five records beside
// them, derives for a likelihood reading the part a measurement run scores, given those five as its demonstrations.
func TestTheStoresMMLUProCasesKeepTheirIdentities(t *testing.T) {
	t.Parallel()
	type record struct {
		Question string   `json:"question"`
		Options  []string `json:"options"`
		Answer   int      `json:"answer_index"`
		Category string   `json:"category"`
	}
	var fixture struct {
		evaluationFixture
		Spaced  int                          `json:"spaced"`
		Digests map[string]map[string]string `json:"digests"`
		Shots   []record                     `json:"shots"`
		Records []record                     `json:"records"`
	}
	readEvaluationFixture(t, "fixtures/evaluation/mmlu_pro_cases.json", "overgo/mmlu-pro-cases/v1", &fixture)
	asked := func(entry string, records []record) ([]storeCase, []map[string]any) {
		cases, rows := make([]storeCase, len(records)), make([]map[string]any, len(records))
		for index, r := range records {
			rows[index] = map[string]any{"question": r.Question, "options": r.Options, "answer_index": r.Answer, "category": r.Category}
			cases[index] = storeCase{entry: entry, subset: "default", ordinal: index, fields: rawFields(t, rows[index])}
		}
		return cases, rows
	}
	whole, wholeRows := asked("mmlu-pro/default/test", fixture.Records)
	shots, shotRows := asked("mmlu-pro/default/validation", fixture.Shots)
	share, spaced := slices.Clone(whole), slices.Clone(whole)
	testcheck.NoError(t, drawShare(share, suiteShares["mmlu-pro"]))
	testcheck.NoError(t, drawSpaced(spaced, fixture.Spaced, true))
	protocols := mmluProProtocols()
	if len(fixture.Digests) != len(protocols) {
		t.Fatalf("the fixture records identities under %d protocols; MMLU-Pro is asked under %d", len(fixture.Digests), len(protocols))
	}
	for label, protocol := range protocols {
		want := fixture.Digests[label]
		for name, cases := range map[string][]storeCase{"share": share, "whole": whole, "spaced": spaced} {
			if got, ids := mmluProIdentities(t, cases, protocol.authorities); got != want[name] {
				t.Errorf("under %s the sample's %s draw binds %v, digest %s, want digest %s", label, name, ids, got, want[name])
			}
		}
		each := sha256.New()
		for index := range whole {
			digest, _ := mmluProIdentities(t, whole[index:index+1], protocol.authorities)
			each.Write([]byte(digest + "\n"))
		}
		if got := hex.EncodeToString(each.Sum(nil)); got != want["each"] {
			t.Errorf("under %s the sample's %d cases alone digest to %s, want %s", label, len(whole), got, want["each"])
		}
	}
	raw := protocols[PromptingRawCompletion.Label()].authorities
	assembled, _, err := assembleMMLUProSuite(share, shots)
	testcheck.NoError(t, err)
	compiled := testcheck.Must(CompileGroupedChoice(assembled.(GroupedChoiceSuite)))(t)
	sharePlan := testcheck.Must(BindMultipleChoice(compiled.Choice, raw))(t).Identity()
	store := overgodbtest.Open(t, t.TempDir())
	catalogFixtureBenchmarks(t, store, "lm-eval/mmlu-pro/v1", []string{"question", "options", "answer_index", "category"}, []fixtureBenchmark{
		{name: "mmlu-pro/default/test", split: "test", rows: wholeRows}, {name: "mmlu-pro/default/validation", split: "validation", rows: shotRows},
	})
	suites, _, err := DeriveStoreSuiteFamily(t.Context(), store, raw, "mmlu-pro")
	if err != nil || len(suites) != 1 || suites[0].Plan().Identity() != sharePlan || suites[0].Descriptor().Kind != GroupedChoiceKind {
		t.Fatalf("the derived MMLU-Pro family is %d suites, the first binding another plan than %s or of another kind: %v", len(suites), sharePlan, err)
	}
}
