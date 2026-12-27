package evaluation

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

// The scored tenth and development must be disjoint by content. A repeated
// prompt still gets every answer scored, but supplies just one unit.
func TestDevelopmentReportsCountIndependentUnits(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	t.Run("MuSR shared scenes", checkNarrativeUnits)
	t.Run("MATH problems", checkProblemUnits)
	t.Run("MMLU-Pro and BBH demonstrations", checkChoiceDevelopment)
	runtime := &observedRuntime{}
	campaign, store := fixtureCampaign(t, "development", runtime)
	var rows []map[string]any
	for i := range 120 {
		rows = append(rows, map[string]any{"prompt": fmt.Sprintf("Write about item %d.", i/2), "instruction_id_list": []string{"punctuation:no_comma"}, "kwargs": []map[string]any{{}}})
	}
	catalogFixtureBenchmarks(t, store, "lm-eval/ifeval/v1", []string{"prompt", "instruction_id_list", "kwargs"}, []fixtureBenchmark{{"ifeval/default/train", "train", rows}})
	derive := func(name string) CompiledSuite {
		suites, skipped, err := DeriveStoreSuiteFamily(ctx, store, campaign.Authorities(), name)
		if err != nil || len(suites) != 1 || len(skipped) > 0 {
			t.Fatalf("derive %s: %v %v", name, err, skipped)
		}
		return suites[0]
	}
	scored := derive("ifeval")
	dev := derive("ifeval/development")
	if scored.Descriptor().Cases != 12 || scored.Descriptor().Dataset == dev.Descriptor().Dataset || derive("ifeval/development").Descriptor() != dev.Descriptor() {
		t.Fatal("changed or unstable draw")
	}
	checkDevelopmentDraw(t, scored, dev)
	for _, name := range []string{"math/development", "ifeval/whole/development", "ifeval/1/development"} {
		if _, _, err := DeriveStoreSuiteFamily(ctx, store, campaign.Authorities(), name); err == nil {
			t.Fatalf("accepted ambiguous draw %s", name)
		}
	}
	result := testcheck.Must(campaign.Evaluate(ctx, dev))(t)
	n := testcheck.Must(AuditFamilies(ctx, store, result.Evaluation, "", dev.Descriptor().Cases, nil))(t)
	summaries := LatestEvidence(ctx, store, map[artifact.ID]string{dev.Descriptor().Dataset: "store/ifeval"}, 0, nil).EvaluationsByRecipe[campaign.identity.Recipe]
	if len(summaries) != 1 || summaries[0].Units != uint64(n) || summaries[0].Developed != dev.Descriptor().Cases || summaries[0].Units != dev.Descriptor().Units {
		t.Fatalf("stored report differs: %+v", summaries)
	}
	testcheck.Must(RequireEvaluationEvidence(ctx, store, result.Evidence))(t)
	if n == 0 || n*2 != runtime.generateCalls {
		t.Fatalf("%d units for %d answers", n, runtime.generateCalls)
	}
}

func TestLegacyMMLUProSourceBindsDevelopment(t *testing.T) {
	// Serial: the legacy importer resolves its Arrow source through the process data root.
	root := t.TempDir()
	t.Setenv(dataroot.Env, root)
	testcheck.NoError(t, os.Mkdir(filepath.Join(root, "overgodb-store"), 0700))
	testcheck.WriteTextFile(t, root, "datasets/TIGER-Lab___mmlu-pro/default/1/pin/mmlu-pro-test.arrow", "changed")
	spec := dataset.BenchmarkImportSpec{Format: dataset.BenchmarkFormatArrow, Source: "mmlu-pro:default", Revision: "1/pin", Split: "test", SHA256: strings.Repeat("0", 64)}
	cases := []storeCase{{entry: "test", fields: rawFields(t, map[string]any{"question": "legacy"})}}
	if err := restoreMMLUProKeys(spec, cases); err == nil || !strings.Contains(err.Error(), "digest") {
		t.Fatalf("changed source: %v", err)
	}
	if units, err := suiteUnits("mmlu-pro", cases, nil, false); err != nil || len(units) != 0 {
		t.Fatal("legacy reading lost or credited", units, err)
	}
	if _, err := suiteUnits("mmlu-pro", cases, make([]storeCase, leaderboardShots), true); err == nil || !strings.Contains(err.Error(), "src") {
		t.Fatalf("unidentified development source: %v", err)
	}
}

func checkDevelopmentDraw(t *testing.T, scored, dev CompiledSuite) {
	t.Helper()
	if dev.units.Partition != dataset.SliceViewDevelopment || scored.units.Partition != dataset.SliceViewComparison || len(dev.units.Records) == 0 {
		t.Fatal("missing or mislabeled partition")
	}
	blocked := map[string]bool{}
	for _, r := range scored.units.Records {
		blocked[r.Group] = true
	}
	for _, r := range dev.units.Records {
		if blocked[r.Group] || testcheck.Must(dataset.FamilyView(r.Group))(t) != dataset.SliceViewDevelopment {
			t.Fatalf("ineligible development record %+v", r)
		}
	}
}

// Equality pattern of the catalog's three MuSR imports. Each placement
// story has four questions. These five pairs of mystery ordinals share
// the setup and first scene but have different endings.
func checkNarrativeUnits(t *testing.T) {
	var cases []storeCase
	pairs := map[int]int{224: 42, 228: 46, 240: 52, 241: 53, 244: 56}
	narratives := map[string]bool{}
	for subset, size := range map[string]int{"murder_mysteries": 250, "team_allocation": 250, "object_placements": 256} {
		for i := range size {
			text := fmt.Sprintf("allocation %d", i)
			switch subset {
			case "object_placements":
				text = fmt.Sprintf("placement %d", i/4)
			case "murder_mysteries":
				scene := i
				if first, ok := pairs[i]; ok {
					scene = first
				}
				text = fmt.Sprintf("opening\n\nscene %d\n\nending %d", scene, i)
			}
			narratives[text] = true
			cases = append(cases, storeCase{entry: "musr/default/" + subset, subset: subset, ordinal: i, fields: rawFields(t, map[string]any{"narrative": text})})
		}
	}
	units := testcheck.Must(suiteUnits("musr", cases, nil, false))(t)
	unique := map[string]bool{}
	for _, group := range units {
		unique[group] = true
	}
	if len(units) != 756 || len(narratives) != 564 || len(unique) != 559 {
		t.Fatalf("%d cases, %d narratives, %d units", len(units), len(narratives), len(unique))
	}
}

func checkProblemUnits(t *testing.T) {
	campaign, store := fixtureCampaign(t, "math-units", &observedRuntime{})
	var rows []map[string]any
	for i, problem := range []string{"Find x", "Find  x", "Find y", "Unscored"} {
		solution := "no box"
		if i != 3 {
			solution = `\boxed{1}`
		}
		rows = append(rows, map[string]any{"problem": problem, "solution": solution})
	}
	catalogFixtureBenchmarks(t, store, "lm-eval/math/v1", []string{"problem", "solution"}, []fixtureBenchmark{{"math/algebra/test", "test", rows}})
	suites, dropped, err := DeriveStoreSuiteFamily(t.Context(), store, campaign.Authorities(), "math")
	testcheck.NoError(t, err)
	if dropped["math"] != 1 || suites[0].Descriptor().Cases != 3 || suites[0].Descriptor().Units != 2 {
		t.Fatal("wrong MATH denominator", suites[0].Descriptor(), dropped)
	}
	result := testcheck.Must(campaign.Evaluate(t.Context(), suites[0]))(t)
	if got := testcheck.Must(AuditFamilies(t.Context(), store, result.Evaluation, "", 3, nil))(t); got != 2 || len(result.Metrics) != 2 {
		t.Fatalf("one report group and two problems gave %v, %d units", result.Metrics, got)
	}
}

func checkChoiceDevelopment(t *testing.T) {
	for _, family := range []string{"mmlu-pro", "bbh"} {
		campaign, store := fixtureCampaign(t, family+"-units", recordingScorer{new([]string), new([][]string)})
		var rows, shots []map[string]any
		for i := range 120 {
			if family == "mmlu-pro" {
				rows = append(rows, map[string]any{"question": fmt.Sprintf("item %d", i), "options": []string{"left", "right"}, "answer_index": 0, "category": "science", "src": "origin", "question_id": i})
			} else {
				rows = append(rows, map[string]any{"input": fmt.Sprintf("item %d", i), "target": "True"})
			}
		}
		var demo string
		if family == "mmlu-pro" {
			for i := range leaderboardShots {
				shots = append(shots, map[string]any{"question": fmt.Sprintf("validation %d", i), "options": []string{"left", "right"}, "answer_index": 1, "category": "science", "src": "validation", "question_id": i})
			}
			demo = shots[0]["question"].(string)
			rows[0]["question"] = demo
			rows[1]["src"] = "validation"
			rows[1]["question_id"] = 1
			rows[2]["question_id"] = 3
			rows[4]["question"] = rows[2]["question"]
			catalogFixtureBenchmarks(t, store, "lm-eval/mmlu-pro/v1", []string{"question", "options", "answer_index", "category", "src", "question_id"}, []fixtureBenchmark{{"mmlu-pro/default/test", "test", rows}, {"mmlu-pro/default/validation", "validation", shots}})
		} else {
			demo = testcheck.Must(compiledNativeBBH())(t)["boolean_expressions"].Examples[1].Input
			rows[0]["input"] = demo
			rows[2]["input"] = "shared stem\nOptions: first"
			rows[3]["input"] = "shared stem\nOptions: second"
			catalogFixtureBenchmarks(t, store, "lm-eval/bbh/v1", []string{"input", "target"}, []fixtureBenchmark{{"bbh/boolean_expressions/test", "test", rows}})
		}
		derive := func(suffix string) CompiledSuite {
			suites, _, err := DeriveStoreSuiteFamily(t.Context(), store, campaign.Authorities(), family+suffix)
			testcheck.NoError(t, err)
			return suites[0]
		}
		scored, dev, whole := derive(""), derive("/development"), derive("/whole")
		checkDevelopmentDraw(t, scored, dev)
		if scored.Descriptor().Cases != 12 {
			t.Fatal("moved scored draw", family)
		}
		var profile MultipleChoiceSuite
		testcheck.NoError(t, json.Unmarshal(dev.plan.authorities[0].Data, &profile))
		if profile.Prefix != "" {
			t.Fatal("development received validation demonstrations")
		}
		for _, c := range profile.Cases {
			if strings.Contains(c.Prompt, demo) || family == "mmlu-pro" && strings.HasSuffix(c.Name, "/1") {
				t.Fatalf("demonstration leaked: %s", c.Name)
			}
		}
		want := uint64(119)
		if family == "mmlu-pro" {
			want = 118
		}
		if whole.Descriptor().Units != want {
			t.Fatalf("%s has %d units, want %d", family, whole.Descriptor().Units, want)
		}
		result := testcheck.Must(campaign.Evaluate(t.Context(), dev))(t)
		if count := testcheck.Must(AuditFamilies(t.Context(), store, result.Evaluation, "", dev.Descriptor().Cases, nil))(t); uint64(count) != dev.Descriptor().Units {
			t.Fatalf("%s audit counted %d independent units", family, count)
		}
	}
}
