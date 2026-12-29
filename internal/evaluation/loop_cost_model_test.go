//go:build modeltest

package evaluation

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"io"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/inference"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type loopPanel struct {
	family string
	cases  []MultipleChoiceCase
	groups map[string]string
}

// Rebuild the two chat draws in isolation. Link shared sources over the
// entire test split before combining related subjects into one flip.
func loopPanels(t *testing.T) []loopPanel {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	raw := testcheck.Must(os.ReadFile(roots.Dataset("TIGER-Lab___mmlu-pro", "default", "0.0.0", "9126953e3e196ff1073499437322f9e2c51ed79a", "mmlu-pro-test.arrow")))(t)
	if artifact.SHA256Hex(raw) != "4d08dde82e686e4f80c071727a0e7597c953132f4dfb5e9989c6f332736b6f38" {
		t.Fatal("changed MMLU-Pro split")
	}
	var mmlu, bbh []storeCase
	testcheck.NoError(t, dataset.DecodeArrowStream(bytes.NewReader(raw), func(i uint64, fields map[string]json.RawMessage) error {
		mmlu = append(mmlu, storeCase{entry: "mmlu-pro/default/test", subset: "default", ordinal: int(i), fields: fields})
		return nil
	}))
	// The 24 test imports of the active catalog, in order, with the import
	// ID and each record's fields. Tests never open the live store.
	raw = testcheck.Must(os.ReadFile(roots.References("dory2-c7a20095", "bbh.json")))(t)
	if artifact.SHA256Hex(raw) != "dfb79a3d1712b4676efb599b39dba74be1eafc519d6ffd51a5e6b0db0ce25714" {
		t.Fatal("changed BBH export")
	}
	var imports []struct {
		Name  string
		Cases []map[string]json.RawMessage
	}
	testcheck.NoError(t, json.Unmarshal(raw, &imports))
	for _, entry := range imports {
		for i, fields := range entry.Cases {
			bbh = append(bbh, storeCase{entry: entry.Name, subset: strings.Split(entry.Name, "/")[1], ordinal: i, fields: fields})
		}
	}
	var panels []loopPanel
	for _, p := range []struct {
		family, digest   string
		rows             []storeCase
		n, units, groups int
	}{
		{"mmlu-pro", "70f14988292128bf12b55051b54373e3d1c7f9e6a238f0bb629cb7532ad1d9eb", mmlu, 1209, 1203, 14},
		{"bbh", "69b98c4889ac86d3d40d228067446e4e53c785e01d31bbc415d12e2786d03569", bbh, 577, 528, 24},
	} {
		testcheck.NoError(t, drawShare(p.rows, suiteShares[p.family]))
		units := testcheck.Must(suiteUnits(p.family, p.rows, nil, false))(t)
		var source any
		var dropped int
		var err error
		if p.family == "mmlu-pro" {
			source, dropped, err = assembleMMLUProSuite(p.rows, nil)
		} else {
			source, dropped, err = assembleChoiceGroups("bbh", "lm-eval/leaderboard-bbh/v1.0", p.rows)
		}
		testcheck.NoError(t, err)
		compiled := testcheck.Must(CompileGroupedChoice(source.(GroupedChoiceSuite)))(t)
		cases := compiled.Choice.delimited().Cases
		if dropped != 0 || len(cases) != p.n || compiled.Choice.dataset.DigestHex() != p.digest {
			t.Fatal("changed comparison draw", p.family, len(cases), compiled.Choice.dataset)
		}
		var linked []dataset.RelatedRecord
		seen := map[string]bool{}
		for i, c := range cases {
			if units[c.Name] == "" || compiled.groups[i] == "" {
				t.Fatal("missing source or comparison group", c.Name)
			}
			seen[units[c.Name]] = true
			linked = append(linked, dataset.RelatedRecord{ID: c.Name, Keys: []string{"unit/" + units[c.Name], "topic/" + compiled.groups[i]}})
		}
		groups := testcheck.Must(dataset.EvidenceUnits(linked))(t)
		distinct := map[string]bool{}
		for _, g := range groups {
			distinct[g] = true
		}
		power := SignPower(len(distinct))
		if len(seen) != p.units || len(distinct) != p.groups || power.Wins == 0 {
			t.Fatal("changed independent groups", p.family, len(seen), len(distinct))
		}
		t.Logf("%s dataset=%s questions=%d units=%d excluded=0 %s", p.family, compiled.Choice.dataset, len(cases), len(seen), power.WinDesign())
		panels = append(panels, loopPanel{p.family, cases, groups})
	}
	return panels
}

type loopArm struct {
	Count uint32
	Cache string
}

type loopAnswer struct {
	Arm           loopArm
	Name, Text    string
	Input, Output int
	Card          time.Duration
}

type loopRuntime struct {
	*inference.Runner
	loopArm
	card time.Duration
}

func (r *loopRuntime) ShapeChatPrompt(prompt string) (string, error) {
	return modelapi.FormatUserTurn(r.Runner, prompt, false)
}

func (r *loopRuntime) Generate(ctx context.Context, prompt string, opts modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	opts.LoopCount, opts.LoopCache, opts.PlainDecode = r.Count, r.Cache, true
	start := time.Now()
	ids, text, err := r.Runner.Generate(ctx, prompt, opts)
	r.card = time.Since(start)
	return ids, text, err
}

var loopModels = []struct{ path, id string }{
	{"NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf", "model:sha256:3537f85258a7002edb68859604c1319cb4bf33731f0080ebbd0853ffa1bdbd0b"},
	{"Qwen3.5-4B", "model:sha256:731de849206bdc40565de1b8f596c0a4f581e92f2e6711eb542dbe97e8336256"},
}

func loopArms(t *testing.T) []loopArm {
	pin := testcheck.Must(model.OpenPinnedRecipe("dory2", modeltest.Directory(t, "NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF")))(t)
	if !slices.Equal(pin.Loop.Counts, []uint32{1, 2, 3, 4}) || pin.Loop.KVCacheMode != "per_loop" {
		t.Fatal("changed loop schedules")
	}
	var arms []loopArm
	for _, mode := range []string{"per_loop", "last_loop"} {
		for _, n := range pin.Loop.Counts {
			arms = append(arms, loopArm{n, mode})
		}
	}
	return arms
}

// Rotate the starting arm on each question within a family. The control
// model has one native schedule, identified by the zero value.
func loopSchedule(panels []loopPanel, arms []loopArm, modelIndex int, visit func(MultipleChoiceCase, loopArm)) {
	if modelIndex != 0 {
		arms = []loopArm{{}}
	}
	for _, p := range panels {
		for j, c := range p.cases {
			for k := range arms {
				visit(c, arms[(j+k)%len(arms)])
			}
		}
	}
}

func captureLoopAnswers(t *testing.T, panels []loopPanel, arms []loopArm) {
	out := testcheck.Must(os.OpenFile(*recordLoopCost, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600))(t)
	defer func() { testcheck.NoError(t, out.Close()) }()
	enc := json.NewEncoder(out)
	ctx := t.Context()
	for i, m := range loopModels {
		t.Run(m.path, func(t *testing.T) {
			start := time.Now()
			loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, modeltest.Directory(t, m.path), recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
			defer loaded.Close()
			id := testcheck.Must(loaded.Identity())(t)
			if id.Model.String() != m.id {
				t.Fatal("changed model", id.Model)
			}
			runner := testcheck.Must(inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{}))(t)
			defer func() { testcheck.NoError(t, runner.Close()) }()
			t.Logf("model=%s recipe=%s policy=%s device=%s load=%s", id.Model, id.Recipe, runner.RuntimePolicy().ID, testcheck.Must(runner.DeviceUUID(ctx))(t), time.Since(start))
			loopSchedule(panels, arms, i, func(c MultipleChoiceCase, arm loopArm) {
				rt := &loopRuntime{Runner: runner, loopArm: arm}
				a := testcheck.Must(answerChoiceByGeneration(ctx, rt, c, chatAnswerOpener))(t)
				row := loopAnswer{arm, c.Name, a.Text, a.PromptTokens, a.GeneratedTokens, rt.card}
				testcheck.NoError(t, enc.Encode(row))
			})
			t.Logf("model=%s peak=%d process peak=%d", id.Model, testcheck.Must(runner.DeviceMemoryStats())(t).PeakBytes, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t))
		})
		if t.Failed() {
			return
		}
	}
}

var recordLoopCost = flag.String("record-loop-cost", "", "write a fresh loop comparison to a new file instead of replaying the frozen run")

// The capture is one greedy generation per schedule and question. Read
// records in the order issued so missing, duplicated and swapped rows fail
// before any verdict. Re-score the text through the suite's own parser.
func TestLoopCountCostOnHeldOutTasks(t *testing.T) {
	t.Parallel()
	panels := loopPanels(t)
	arms := loopArms(t)
	if *recordLoopCost != "" {
		captureLoopAnswers(t, panels, arms)
		return
	}
	roots := testcheck.Must(dataroot.Resolve())(t)
	raw := testcheck.Must(os.ReadFile(roots.References("dory2-c7a20095", "loop-cost.jsonl")))(t)
	if artifact.SHA256Hex(raw) != "a9c53ec2bcc3c5c13807e9a6802791d99d8028b9f2c5e100c1e481ddd736c524" {
		t.Fatal("changed loop cost capture")
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	attempts := map[string]map[loopArm][]ArmAttempt{}
	for i := range loopModels {
		input := map[string]int{}
		loopSchedule(panels, arms, i, func(c MultipleChoiceCase, arm loopArm) {
			var row loopAnswer
			testcheck.NoError(t, decoder.Decode(&row))
			if row.Name != c.Name || row.Arm != arm || row.Input <= 0 || row.Output <= 0 || row.Output > chatAnswerTokens || row.Card <= 0 {
				t.Fatal("invalid loop answer", c.Name, arm)
			}
			if attempts[c.Name] == nil {
				attempts[c.Name] = map[loopArm][]ArmAttempt{}
			}
			if attempts[c.Name][arm] != nil {
				t.Fatal("repeated answer", c.Name, arm)
			}
			if input[c.Name] != 0 && input[c.Name] != row.Input {
				t.Fatal("prompt length changed across schedules", c.Name)
			}
			input[c.Name] = row.Input
			o := testcheck.Must(scoreChoice(c, choiceAnswer{Written: &ExactResult{Text: row.Text}}, ""))(t)
			attempts[c.Name][arm] = []ArmAttempt{{Card: row.Card, OutputTokens: row.Output, Solved: choiceCorrect(o, "")}}
		})
	}
	if decoder.Decode(new(loopAnswer)) != io.EOF {
		t.Fatal("unexpected trailing answers")
	}
	// The first column is the native control, followed by per_loop 1–4
	// and last_loop 1–4. These are checks on a fixed recording only.
	want := map[string]struct {
		solved   [9]int
		lost     [8]uint64
		costTail [2]float64
	}{
		"mmlu-pro": {
			[9]int{567, 462, 552, 577, 577, 462, 552, 577, 576},
			[8]uint64{230, 68, 38, 31, 230, 68, 38, 32},
			[2]float64{16352.0 / 16384, 16367.0 / 16384},
		},
		"bbh": {
			[9]int{291, 207, 267, 280, 293, 207, 263, 278, 284},
			[8]uint64{143, 30, 16, 5, 143, 31, 15, 8},
			[2]float64{15523727.0 / 16777216, 16088893.0 / 16777216},
		},
	}
	qualified := true
	for _, p := range panels {
		expected := want[p.family]
		var second, later int
		var quality, cheaper bool
		for i, arm := range arms {
			reference := loopArm{}
			if arm.Count > 1 {
				reference = loopArm{arm.Count - 1, arm.Cache}
			}
			var pairs []PairedTask
			for _, c := range p.cases {
				a := attempts[c.Name]
				pairs = append(pairs, PairedTask{ID: c.Name, Group: p.groups[c.Name], Reference: a[reference], Candidate: a[arm]})
			}
			r := testcheck.Must(CompareArms(p.family, "comparison", pairs))(t)
			t.Logf("%s %v vs %v %s", p.family, arm, reference, testcheck.Must(json.Marshal(r))(t))
			if r.Candidate.Solved != expected.solved[i+1] || r.Losses != expected.lost[i] ||
				arm.Count == 1 && r.Reference.Solved != expected.solved[0] {
				t.Fatalf("changed %s outcomes for %v", p.family, arm)
			}
			net := r.Candidate.Solved - r.Reference.Solved
			switch arm.Count {
			case 2:
				second, later = net, 0
				quality = r.Verdict == "gain"
				tail := cheaperSolveTail(t, pairs, r)
				before, after := r.Reference.PerSolved, r.Candidate.PerSolved
				cheaper = before != nil && after != nil && after.CardSeconds < before.CardSeconds && tail <= r.Power.Alpha
				t.Logf("%s %s two vs one cost tail=%.12g", p.family, arm.Cache, tail)
				if !quality || tail != expected.costTail[i/4] || before == nil || after == nil || after.CardSeconds <= before.CardSeconds {
					t.Fatalf("expected a quality gain at higher cost on %s with %s", p.family, arm.Cache)
				}
			case 3, 4:
				later += net
			}
			if arm.Count == 4 {
				t.Logf("%s %s gain=%t second=%+d later=%+d cheaper=%t", p.family, arm.Cache, quality, second, later, cheaper)
				if arm.Cache == "per_loop" {
					qualified = qualified && quality && second > later && cheaper
				}
			}
		}
	}
	t.Logf("two loops qualified on both families=%t", qualified)
	if qualified {
		t.Fatal("the second loop failed the cost requirement on both draws")
	}
}
