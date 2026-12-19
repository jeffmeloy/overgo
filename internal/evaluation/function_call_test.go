package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type textGenerator string

func (g textGenerator) Generate(context.Context, string, modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	return nil, string(g), nil
}

// fadingCalls is a campaign's runtime that writes its call to the first requests it is asked, as many as written, and
// no call to any after: a suite it is asked twice reads otherwise the second time.
type fadingCalls struct {
	textGenerator
	written  int
	requests *int
}

func (g fadingCalls) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	if *g.requests++; *g.requests > g.written {
		return nil, "no call", nil
	}
	return g.textGenerator.Generate(ctx, prompt, options)
}

func (fadingCalls) ScoreContinuations(context.Context, string, []string) ([]sequencescore.Score, error) {
	return nil, errors.New("a function-calling session scores no continuation")
}

func triangleCase() FunctionCallCase {
	return FunctionCallCase{
		Name: "triangle", Prompt: "Find the area. <tools> []", MaxTokens: 64, Function: "calculate_triangle_area",
		Arguments: map[string][]json.RawMessage{
			"base": {json.RawMessage(`10`)}, "height": {json.RawMessage(`5`)}, "unit": {json.RawMessage(`"units"`), json.RawMessage(`""`)},
		},
	}
}

// TestScoreFunctionCallAcceptsWhatTheLeaderboardAccepts holds the scorer to
// the call a case accepts and to each way a call can differ from it.
func TestScoreFunctionCallAcceptsWhatTheLeaderboardAccepts(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		output  string
		outcome string
		calls   int
	}{
		"the call":                  {`[{"name":"calculate_triangle_area","arguments":{"base":10,"height":5,"unit":"units"}}]`, callAccepted, 1},
		"the call with its marker":  {`<tool_call>[{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}]`, callAccepted, 1},
		"a number written as float": {`[{"name":"calculate_triangle_area","arguments":{"base":10.0,"height":5}}]`, callAccepted, 1},
		"a string by its standard":  {`[{"name":"calculate_triangle_area","arguments":{"base":10,"height":5,"unit":"Units."}}]`, callAccepted, 1},
		"a qualified name":          {`[{"name":"geometry.calculate_triangle_area","arguments":{"base":10,"height":5}}]`, callAccepted, 1},
		"another function":          {`[{"name":"calculate_area","arguments":{"base":10,"height":5}}]`, callFunction, 1},
		"a wrong value":             {`[{"name":"calculate_triangle_area","arguments":{"base":11,"height":5}}]`, callArguments, 1},
		"a string for a number":     {`[{"name":"calculate_triangle_area","arguments":{"base":"10","height":5}}]`, callArguments, 1},
		"a missing parameter":       {`[{"name":"calculate_triangle_area","arguments":{"base":10}}]`, callArguments, 1},
		"an unknown parameter":      {`[{"name":"calculate_triangle_area","arguments":{"base":10,"height":5,"depth":1}}]`, callArguments, 1},
		"a call repeated":           {`[{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}},{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}]`, callAccepted, 2},
		"a wrong call first":        {`[{"name":"calculate_triangle_area","arguments":{"base":11,"height":5}},{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}]`, callArguments, 2},
		"an empty list":             {`<tool_call> []`, callMissing, 0},
		"no list":                   {`calculate_triangle_area(10, 5)`, callMalformed, 0},
	} {
		got := testcheck.Must(scoreFunctionCall(test.output, triangleCase()))(t)
		if got.outcome != test.outcome || got.calls != test.calls || (got.why == "") != (test.outcome == callAccepted) {
			t.Errorf("%s: reads as %q of %d call(s) because %q, want %q of %d with a reason for all but the accepted call",
				name, got.outcome, got.calls, got.why, test.outcome, test.calls)
		}
	}
	// A call of several faults gives the reason of the first by its parameter's name, the same at every reading.
	const faults, first = `[{"name":"calculate_triangle_area","arguments":{"depth":1,"width":2,"base":11,"angle":3}}]`, `passes "angle", which the function does not take`
	for range 64 {
		if got := testcheck.Must(scoreFunctionCall(faults, triangleCase()))(t); got.why != first {
			t.Fatalf("a call of several faults reads because %q, want %q at every reading", got.why, first)
		}
	}
	const bare, left = `[{"name":"calculate_triangle_area","arguments":{}}]`, `leaves out "base", which the call needs`
	for range 64 {
		if got := testcheck.Must(scoreFunctionCall(bare, triangleCase()))(t); got.why != left {
			t.Fatalf("a call of no argument reads because %q, want %q at every reading", got.why, left)
		}
	}
}

// TestAnAcceptedValueThatIsNoJSONValueRefusesTheReading: a case whose accepted value is no JSON value refuses the
// reading that meets it, naming the case and its argument, and is never a call merely not accepted.
func TestAnAcceptedValueThatIsNoJSONValueRefusesTheReading(t *testing.T) {
	t.Parallel()
	broken := triangleCase()
	broken.Arguments["base"] = []json.RawMessage{json.RawMessage(`{"ten"`)}
	reading, err := scoreFunctionCall(`[{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}]`, broken)
	if err == nil || !strings.Contains(err.Error(), `case "triangle"'s argument "base"`) {
		t.Fatalf("a call against an accepted value that is no JSON value reads %q (%v), want the reading refused naming the case's argument", reading.why, err)
	}
}

// TestFunctionCallSuiteScoresAGeneratorAndRefusesWhatItCannotCompile runs a
// suite through a generator that always writes one call, and holds the
// compiler to a case that names no function or accepts no value.
func TestFunctionCallSuiteScoresAGeneratorAndRefusesWhatItCannotCompile(t *testing.T) {
	t.Parallel()
	wrong := triangleCase()
	wrong.Name = "wrong"
	wrong.Arguments = map[string][]json.RawMessage{"base": {json.RawMessage(`99`)}, "height": {json.RawMessage(`5`)}}
	suite := FunctionCallSuite{Kind: functionCallKind, Schema: "fixture/v1", Source: "fixture", Cases: []FunctionCallCase{triangleCase(), wrong}}
	compiled := testcheck.Must(compileFunctionCall(suite))(t)
	plan := testcheck.Must(bindFunctionCall(compiled, ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"),
		CodeCommit: planTestCommit, Environment: planEnvironment(t, "environment"),
		Execution: ExecutionPolicy{Lifecycle: LifecycleResident},
	}))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishPlanFixtureAuthorities(t, store, plan)
	report := testcheck.Must(evaluateFunctionCall(t.Context(), store, textGenerator(`[{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}]`), compiled, plan))(t)
	if report.Accuracy != 0.5 || !report.Observations[0].Accepted || report.Observations[1].Accepted || report.Observations[1].Why == "" {
		t.Fatalf("report = %+v, want the first case accepted and the second refused with its reason", report)
	}
	for name, change := range map[string]func(*FunctionCallSuite){
		"no function":     func(s *FunctionCallSuite) { s.Cases[0].Function = "" },
		"no value":        func(s *FunctionCallSuite) { s.Cases[0].Arguments = map[string][]json.RawMessage{"base": nil} },
		"a repeated case": func(s *FunctionCallSuite) { s.Cases[1].Name = s.Cases[0].Name },
		"no cases":        func(s *FunctionCallSuite) { s.Cases = nil },
	} {
		broken := FunctionCallSuite{Kind: suite.Kind, Schema: suite.Schema, Source: suite.Source, Cases: append([]FunctionCallCase(nil), suite.Cases...)}
		broken.Cases[0].Arguments = suite.Cases[0].Arguments
		change(&broken)
		if _, err := compileFunctionCall(broken); err == nil {
			t.Errorf("a suite with %s compiled", name)
		}
	}
}

// promptedCalls writes, to each prompt, the output it holds for it.
type promptedCalls map[string]string

func (g promptedCalls) Generate(_ context.Context, prompt string, _ modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	output, known := g[prompt]
	if !known {
		return nil, "", errors.New("no output is held for the prompt " + prompt)
	}
	return nil, output, nil
}

// TestFunctionCallOutcomesAreCountedApart: a report counts its outputs by what each read as, every case in exactly
// one of accepted, missing, malformed, another function and other arguments, and counts beside them the outputs that
// wrote several calls, each read by its first and so counted there too, with how many of those were accepted. The
// operator is told the same counts when the suite ends, and the accuracy is the accepted share, as it was.
func TestFunctionCallOutcomesAreCountedApart(t *testing.T) {
	t.Parallel()
	const call, wrong = `{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}`, `{"name":"calculate_triangle_area","arguments":{"base":11,"height":5}}`
	outputs := []struct {
		name, output, outcome string
		calls                 int
	}{
		{"alone", "[" + call + "]", callAccepted, 1},
		{"repeated", "[" + call + "," + call + "]", callAccepted, 2},
		{"followed", "[" + wrong + "," + call + "," + call + "]", callArguments, 3},
		{"empty", "<tool_call> []", callMissing, 0},
		{"prose", "The area is 25 square units.", callMalformed, 0},
		{"cut short", "[" + call, callMalformed, 0},
		{"other", `[{"name":"calculate_area","arguments":{"base":10,"height":5}}]`, callFunction, 1},
		{"value", "[" + wrong + "]", callArguments, 1},
	}
	suite := FunctionCallSuite{Kind: functionCallKind, Schema: "fixture/v1", Source: "fixture"}
	generator := promptedCalls{}
	for _, output := range outputs {
		testCase := triangleCase()
		testCase.Name, testCase.Prompt = output.name, "Find the area, "+output.name+". <tools> []"
		suite.Cases = append(suite.Cases, testCase)
		generator[testCase.Prompt] = output.output
	}
	compiled := testcheck.Must(compileFunctionCall(suite))(t)
	plan := testcheck.Must(bindFunctionCall(compiled, ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"),
		CodeCommit: planTestCommit, Environment: planEnvironment(t, "environment"),
		Execution: ExecutionPolicy{Lifecycle: LifecycleResident},
	}))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishPlanFixtureAuthorities(t, store, plan)
	var told []string
	ctx := WithProgress(t.Context(), func(progress Progress) {
		if progress.Sample != "" {
			told = append(told, progress.Sample)
		}
	})
	report := testcheck.Must(evaluateFunctionCall(ctx, store, generator, compiled, plan))(t)
	for index, output := range outputs {
		observed := report.Observations[index]
		if observed.Name != output.name || observed.Outcome != output.outcome || observed.Calls != output.calls ||
			observed.Accepted != (output.outcome == callAccepted) || (observed.Why == "") != observed.Accepted {
			t.Errorf("case %s reads as %+v, want %q of %d call(s), accepted only as the accepted call and with a reason otherwise",
				output.name, observed, output.outcome, output.calls)
		}
	}
	want := functionCallOutcomes{Accepted: 2, Missing: 1, Malformed: 2, Function: 1, Arguments: 2, Several: 2, SeveralAccepted: 1}
	if report.Outcomes != want {
		t.Errorf("the report counts %+v, want %+v", report.Outcomes, want)
	}
	counted := report.Outcomes
	if apart := counted.Accepted + counted.Missing + counted.Malformed + counted.Function + counted.Arguments; apart != len(outputs) {
		t.Errorf("the outcomes count %d outputs apart, want each of the %d in exactly one", apart, len(outputs))
	}
	if report.Accuracy != float64(want.Accepted)/float64(len(outputs)) {
		t.Errorf("accuracy = %v, want the accepted %d of %d", report.Accuracy, want.Accepted, len(outputs))
	}
	const said = "of 8 outputs 2 accepted, 1 missing, 2 malformed, 1 another function, 2 other arguments; 2 wrote several calls and were read by their first, 1 of them accepted"
	if !slices.Contains(told, said) {
		t.Errorf("the operator was told %q, want %q among it", told, said)
	}
}

// TestFunctionCallSuiteDescribesEachTool holds the builder to the form a
// function-calling model's own examples and data give a tool: after the
// request, the one tool with its name, its description, and each parameter's
// type, description and whether it is required, the parameters in the order
// the leaderboard's definition lists them and not in the order of their
// names. A definition with no description and no required list describes its
// tool with empty descriptions and nothing required.
func TestFunctionCallSuiteDescribesEachTool(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	questions := filepath.Join(directory, "questions.json")
	answers := filepath.Join(directory, "answers.json")
	testcheck.NoError(t, os.WriteFile(questions, []byte(`{"id":"simple_0","question":[[{"role":"user","content":"Find the area of a triangle."}]],"function":[{"name":"geometry.area","description":"The area of a <triangle> & more.","parameters":{"type":"dict","properties":{"unit":{"type":"string","description":"The unit, \"cm\" by default."},"base":{"type":"integer","description":"The base."},"height":{"type":"float","description":"The height."}},"required":["base","height"]}}]}
{"id":"simple_1","question":[[{"role":"user","content":"Second."}]],"function":[{"name":"second","parameters":{"type":"dict","properties":{"only":{"type":"boolean"}}}}]}
`), 0o600))
	testcheck.NoError(t, os.WriteFile(answers, []byte(`{"id":"simple_0","ground_truth":[{"area":{"base":[10],"height":[5.0],"unit":["cm",""]}}]}
{"id":"simple_1","ground_truth":[{"second":{"only":[true]}}]}
`), 0o600))
	suite := testcheck.Must(BuildBFCLFunctionCalls(FunctionCallSpec{Questions: questions, Answers: answers}))(t)
	for index, want := range []string{
		`Find the area of a triangle. <tools> [{"name":"geometry.area","description":"The area of a <triangle> & more.","parameters":{"unit":{"type":"string","description":"The unit, \"cm\" by default.","required":false},"base":{"type":"integer","description":"The base.","required":true},"height":{"type":"float","description":"The height.","required":true}}}]`,
		`Second. <tools> [{"name":"second","description":"","parameters":{"only":{"type":"boolean","description":"","required":false}}}]`,
	} {
		if suite.Cases[index].Prompt != want {
			t.Errorf("case %d asks\n  %s\nwant\n  %s", index, suite.Cases[index].Prompt, want)
		}
		var tools []map[string]any
		_, listed, _ := strings.Cut(suite.Cases[index].Prompt, " <tools> ")
		if err := json.Unmarshal([]byte(listed), &tools); err != nil || len(tools) != 1 {
			t.Errorf("case %d's tools are not a JSON list of one tool: %v", index, err)
		}
	}
	if _, err := compileFunctionCall(suite); err != nil {
		t.Fatalf("the suite does not compile: %v", err)
	}
}

// TestBFCLFunctionCallsReadTheLeaderboardsFiles holds the builder to the form
// a function-calling model reads: the request, then the one tool described,
// and the accepted values as the answer file gives them.
func TestBFCLFunctionCallsReadTheLeaderboardsFiles(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	questions := filepath.Join(directory, "questions.json")
	answers := filepath.Join(directory, "answers.json")
	testcheck.NoError(t, os.WriteFile(questions, []byte(`{"id":"simple_0","question":[[{"role":"user","content":"Find the area of a triangle."}]],"function":[{"name":"calculate_triangle_area","parameters":{"type":"dict","properties":{"base":{"type":"integer"},"unit":{"type":"string"}}}}]}
{"id":"simple_1","question":[[{"role":"user","content":"Second."}]],"function":[{"name":"second","parameters":{"type":"dict","properties":{}}}]}
`), 0o600))
	testcheck.NoError(t, os.WriteFile(answers, []byte(`{"id":"simple_0","ground_truth":[{"calculate_triangle_area":{"base":[10],"unit":["units",""]}}]}
{"id":"simple_1","ground_truth":[{"second":{}}]}
`), 0o600))
	suite := testcheck.Must(BuildBFCLFunctionCalls(FunctionCallSpec{Questions: questions, Answers: answers}))(t)
	if len(suite.Cases) != 2 || suite.Cases[0].Name != "bfcl-v3-simple/simple_0" || suite.Cases[0].Function != "calculate_triangle_area" ||
		suite.Cases[0].Prompt != `Find the area of a triangle. <tools> [{"name":"calculate_triangle_area","description":"","parameters":{"base":{"type":"integer","description":"","required":false},"unit":{"type":"string","description":"","required":false}}}]` ||
		len(suite.Cases[0].Arguments["unit"]) != 2 {
		t.Fatalf("suite = %+v", suite)
	}
	if _, err := compileFunctionCall(suite); err != nil {
		t.Fatalf("the suite does not compile: %v", err)
	}
	// The suite built first lists each tool's parameter types alone, and is still on disk beside the described one
	// under the same case names. It is another set and another plan, read under a campaign of its own, and a rerun of
	// either leaves its campaign with its first reading.
	typed := FunctionCallSuite{Kind: suite.Kind, Schema: suite.Schema, Source: suite.Source, Cases: slices.Clone(suite.Cases)}
	for index := range typed.Cases {
		request, _, _ := strings.Cut(typed.Cases[index].Prompt, " <tools> ")
		typed.Cases[index].Prompt = request + ` <tools> [{"name":"` + typed.Cases[index].Function + `","parameters":{}}]`
	}
	requests := 0
	campaign, store := fixtureCampaign(t, "function-calls", fadingCalls{
		textGenerator: `[{"name":"calculate_triangle_area","arguments":{"base":10,"unit":"units"}}]`, written: len(suite.Cases), requests: &requests,
	})
	described, earlier := campaignSuite(t, campaign, suite), campaignSuite(t, campaign, typed)
	if described.Plan().Identity() == earlier.Plan().Identity() || described.Plan().Dataset() == earlier.Plan().Dataset() {
		t.Fatal("the described suite and the one of the same case names built before it are one plan or one set")
	}
	first, again := evaluatedTwice(t, campaign, store, described)
	if again == first {
		t.Fatal("the rerun that was written no call reports what the first reading did: the campaign's hold tries nothing")
	}
	if other, _ := evaluatedTwice(t, campaign, store, earlier); other == first || other == again {
		t.Fatalf("the suite built first reports %s, a reading of the described suite", other)
	}
	testcheck.NoError(t, os.WriteFile(answers, []byte(`{"id":"simple_0","ground_truth":[{"another":{}}]}`), 0o600))
	if _, err := BuildBFCLFunctionCalls(FunctionCallSpec{Questions: questions, Answers: answers}); err == nil {
		t.Fatal("a suite was built from answers that name another function or are missing")
	}
}
