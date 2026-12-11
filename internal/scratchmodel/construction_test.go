package scratchmodel

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/adaptiveparity"
	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

func TestScratchInputExtent(t *testing.T) {
	oracle := loadOracle(t)
	c := testcheck.Must(Compile(CorpusFacts{Documents: oracle.Documents, Seed: oracle.Seed, Steps: oracle.Steps}, testDerivationProfile(t)))(t)
	boundary := make([]int, c.config.BlockSize+1)
	negative, outside := slices.Clone(boundary), slices.Clone(boundary)
	negative[len(negative)-1], outside[len(outside)-1] = -1, c.config.VocabSize
	for _, test := range []struct {
		name   string
		tokens []int
		valid  bool
	}{
		{"absent", nil, false}, {"no target", boundary[:1], false},
		{"single target", boundary[:2], true}, {"exact context", boundary, true},
		{"overflow", append(slices.Clone(boundary), 0), false},
		{"negative tail", negative, false}, {"out of vocabulary tail", outside, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			graph, err := c.CompileForwardGraph(test.tokens)
			if (err == nil) != test.valid {
				t.Fatalf("input accepted=%v want=%v: %v", err == nil, test.valid, err)
			}
			if test.valid && graph.Positions != len(test.tokens)-1 {
				t.Fatal("accepted a partial input")
			}
		})
	}
	// BOS and the terminal target each occupy one token; the latter is one
	// additional prediction position beyond the document's characters.
	for _, characters := range []int{c.config.BlockSize - 1, c.config.BlockSize} {
		tokens, err := c.Tokens(strings.Repeat(c.config.Characters[0], characters))
		if (err == nil) != (characters < c.config.BlockSize) {
			t.Fatalf("tokenized extent=%d accepted=%v: %v", characters+1, err == nil, err)
		}
		if err != nil && tokens != nil {
			t.Fatal("invalid input returned usable tokens")
		}
	}
}

func testDerivationProfile(t testing.TB) DerivationProfile {
	t.Helper()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	defer store.Close()
	profile := testcheck.Must(PublishDerivationProfileCatalog(context.Background(), store))(t)
	return profile
}

// TestDerivationProfileContentRoundTrip parses a profile's published
// content back to the same identity.
func TestDerivationProfileContentRoundTrip(t *testing.T) {
	profile := testDerivationProfile(t)
	content := testcheck.Must(profile.Content())(t)
	parsed, err := derivationProfileCodec().Parse(content.Data)
	if err != nil || parsed.ID != profile.ID {
		t.Fatalf("profile round trip = (%s, %v)", parsed.ID, err)
	}
}

func loadOracle(t *testing.T) adaptiveparity.ScratchOracle {
	t.Helper()
	raw := testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash("fixtures/adaptive_scratch_oracle.json"))))(t)
	oracle, _, err := adaptiveparity.NormalizeScratchOracle(raw)
	testcheck.NoError(t, err)
	return oracle
}

func TestScratchProgramOwnsResidentExecution(t *testing.T) {
	oracle := loadOracle(t)
	construction := testcheck.Must(Compile(CorpusFacts{Documents: oracle.Documents, Seed: oracle.Seed, Steps: oracle.Steps}, testDerivationProfile(t)))(t)
	plan, program := construction.OptimizerPlan(), construction.Program()
	if plan.ParameterCount() != oracle.ParameterCount || plan.GroupCount() != len(oracle.Groups) {
		t.Fatalf("optimizer coverage=%d/%d want=%d/%d", plan.ParameterCount(), plan.GroupCount(), oracle.ParameterCount, len(oracle.Groups))
	}
	if program.OptimizerIdentity() != plan.Identity() || program.ID().Kind() != artifact.KindRecipe {
		t.Fatalf("program/optimizer authority=%s/%s", program.ID(), program.OptimizerIdentity())
	}
	wantOperators := []struct {
		id    string
		phase trainingprogram.OperatorPhase
	}{
		{ScratchOperatorBatch, trainingprogram.PhaseBatch},
		{ScratchOperatorForward, trainingprogram.PhaseForward},
		{ScratchOperatorLossVJP, trainingprogram.PhaseBackward},
		{ScratchOperatorMuon, trainingprogram.PhaseOptimize},
		{ScratchOperatorEvaluate, trainingprogram.PhaseEvaluate},
	}
	var executed []string
	bindings := make([]trainingprogram.Binding[struct{}], len(wantOperators))
	for index, op := range wantOperators {
		id := op.id
		bindings[index] = trainingprogram.Binding[struct{}]{
			Operator: id,
			Execute:  func(*struct{}) error { executed = append(executed, id); return nil },
		}
	}
	execution := testcheck.Must(trainingprogram.Bind(program, bindings))(t)
	testcheck.NoError(t, execution.Run(&struct{}{}))
	fullOrder := append([]string(nil), executed...)
	if len(fullOrder) != len(wantOperators) {
		t.Fatalf("operator count=%d want=%d", len(fullOrder), len(wantOperators))
	}
	for index, op := range wantOperators {
		if fullOrder[index] != op.id {
			t.Fatalf("operator %d=%q want=%q", index, fullOrder[index], op.id)
		}
		phaseExec := testcheck.Must(execution.Select(op.phase))(t)
		executed = nil
		testcheck.NoError(t, phaseExec.Run(&struct{}{}))
		if len(executed) != 1 || executed[0] != op.id {
			t.Fatalf("phase %s operators=%v want=[%s]", op.phase, executed, op.id)
		}
	}
	for index := 0; index < plan.GroupCount(); index++ {
		group, _ := plan.Group(index)
		parameter := program.Parameters()[index]
		if group.Name != parameter.Name || group.Rows != parameter.Rows || group.Cols != parameter.Cols || !parameter.Trainable {
			t.Fatalf("shared group %d differs: %+v / %+v", index, group, parameter)
		}
	}
}

func TestScratchConstructionAuthority(t *testing.T) {
	oracle := loadOracle(t)
	construction := testcheck.Must(Compile(CorpusFacts{Documents: oracle.Documents, Seed: oracle.Seed, Steps: oracle.Steps}, testDerivationProfile(t)))(t)
	wantDataset := testcheck.Must(oracle.CorpusID())(t)
	wantSplit := testcheck.Must(oracle.SplitID())(t)
	if construction.ID().Kind() != artifact.KindModel || construction.Dataset() != wantDataset || construction.SplitID() != wantSplit {
		t.Fatalf("construction identities = %s / %s / %s", construction.ID(), construction.Dataset(), construction.SplitID())
	}
	if construction.Authority().InitializedModel() != construction.ID() || construction.Authority().Dataset() != wantDataset {
		t.Fatal("training authority differs from construction")
	}
	split := construction.Split()
	if !reflect.DeepEqual(split.Train, oracle.Train) || !reflect.DeepEqual(split.Validation, oracle.Validation) || !reflect.DeepEqual(split.Test, oracle.Test) {
		t.Fatalf("split differs: %+v", split)
	}
	config := construction.config
	wantConfig := oracle.Config
	if config.VocabSize != wantConfig.VocabSize || config.BlockSize != wantConfig.BlockSize ||
		config.Embedding != wantConfig.Embedding || config.HeadDim != wantConfig.HeadDim ||
		config.HeadCount != wantConfig.Heads || config.LayerCount != wantConfig.Layers ||
		config.MLPWidth != wantConfig.MLPWidth || config.AttentionWindow != wantConfig.AttentionWindow ||
		trainingprogram.BuiltinOptimizerPolicy().InitializationLearningRate(config.EstimatedParams) != wantConfig.BaseLearningRate ||
		config.InitStd != wantConfig.Initialization ||
		config.Epsilon != wantConfig.Epsilon || config.BOS != wantConfig.BOS ||
		config.EstimatedParams != wantConfig.EstimatedParams ||
		!reflect.DeepEqual(config.Characters, wantConfig.Characters) ||
		!reflect.DeepEqual(config.CharacterIndex, wantConfig.CharacterToIndex) {
		t.Fatalf("derived config differs: %+v", config)
	}
	for index, document := range split.Train {
		tokens := testcheck.Must(construction.Tokens(document))(t)
		if !reflect.DeepEqual(tokens, oracle.Tokens[index]) {
			t.Fatalf("tokens[%d] = %v, want %v", index, tokens, oracle.Tokens[index])
		}
	}
	parameters := construction.Parameters()
	if len(parameters) != len(oracle.Groups) {
		t.Fatalf("parameter groups = %d, want %d", len(parameters), len(oracle.Groups))
	}
	count := 0
	for index, parameter := range parameters {
		want := oracle.Groups[index]
		if parameter.Name != want.Name || parameter.Rows != want.Rows || parameter.Cols != want.Cols || parameter.Digest != want.WeightSHA256 {
			t.Fatalf("parameter %d differs: %+v", index, parameter)
		}
		wantInitializer := InitializerUniform
		if parameter.Name == "lt" || parameter.Name == "pos_bias" {
			wantInitializer = InitializerZero
		}
		if parameter.Role == "" || parameter.Initializer != wantInitializer || parameter.TiedTo != "" {
			t.Fatalf("parameter %q policy differs: %+v", parameter.Name, parameter)
		}
		count += parameter.Rows * parameter.Cols
	}
	if count != oracle.ParameterCount {
		t.Fatalf("parameter count = %d, want %d", count, oracle.ParameterCount)
	}
}

func TestActiveDerivationProfileAuthority(t *testing.T) {
	oracle := loadOracle(t)
	facts := CorpusFacts{Documents: oracle.Documents, Seed: oracle.Seed, Steps: oracle.Steps}
	profile := testDerivationProfile(t)
	construction := testcheck.Must(Compile(facts, profile))(t)
	firstAuthority := construction.Authority().ID()
	if !firstAuthority.Valid() {
		t.Fatal("construction authority absent")
	}
	if construction.config.Epsilon != profile.Epsilon {
		t.Fatal("construction ignored profile numerical policy")
	}
	changed := profile
	changed.Epsilon *= 2
	changed = testcheck.Must(NewDerivationProfile(changed))(t)
	second := testcheck.Must(Compile(facts, changed))(t)
	if second.config.Epsilon != changed.Epsilon || second.Authority().ID() == firstAuthority {
		t.Fatal("changed derivation profile did not change authority")
	}
	if _, err := Compile(facts, DerivationProfile{}); err == nil {
		t.Fatal("implicit derivation policy accepted")
	}
}

func TestScratchConstructionRejectsEmptyCorpus(t *testing.T) {
	for _, documents := range [][]string{{"", "", ""}, {"abc", "", "cab"}} {
		if _, err := Compile(CorpusFacts{Documents: documents, Seed: 7, Steps: 3}, testDerivationProfile(t)); err == nil {
			t.Fatalf("empty corpus document accepted: %q", documents)
		}
	}
}

func TestScratchInitializedArtifactIdentity(t *testing.T) {
	oracle := loadOracle(t)
	facts := CorpusFacts{Documents: oracle.Documents, Seed: oracle.Seed, Steps: oracle.Steps}
	profile := testDerivationProfile(t)
	first := testcheck.Must(Compile(facts, profile))(t)
	second := testcheck.Must(Compile(facts, profile))(t)
	if first.ID() != second.ID() || first.Authority().ID() != second.Authority().ID() {
		t.Fatal("identical corpus facts changed construction identity")
	}
	config := cloneConfig(first.config)
	config.Characters[0] = "mutated"
	config.CharacterIndex["a"] = 99
	if first.config.Characters[0] == "mutated" || first.config.CharacterIndex["a"] == 99 {
		t.Fatal("construction exposed mutable config")
	}
	weights, ok := first.Weights("wte")
	if !ok {
		t.Fatal("wte absent")
	}
	weights[0]++
	stable, _ := first.Weights("wte")
	if weights[0] == stable[0] {
		t.Fatal("construction exposed mutable weights")
	}
	changed := facts
	changed.Documents = append([]string(nil), facts.Documents...)
	changed.Documents[0] += "a"
	third := testcheck.Must(Compile(changed, profile))(t)
	if third.ID() == first.ID() || third.Dataset() == first.Dataset() {
		t.Fatal("corpus mutation preserved initialized model identity")
	}
}

func (c Construction) Parameters() []Parameter { return slices.Clone(c.parameters) }

func (c Construction) Weights(name string) ([]float32, bool) {
	values, ok := c.weightView(name)
	return slices.Clone(values), ok
}

func (c Construction) weightView(name string) ([]float32, bool) {
	binding, ok := c.bindings[name]
	if !ok || binding.start < 0 || binding.start > binding.end || binding.end > len(c.weights) {
		return nil, false
	}
	return c.weights[binding.start:binding.end], true
}
