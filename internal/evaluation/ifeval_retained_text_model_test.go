package evaluation

import (
	"encoding/json"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestIFEvalRetainedTextAcceptance holds the IFEval rules to lm-eval's native IFEval judge over retained responses of
// five acquisitions (fixtures/evaluation/ifeval_native_verdicts.json). Each acquisition's prompts, with the native
// operands captured for a letter-frequency instruction where a prompt has them, assemble into an instruction-rules
// suite that compiles, and the rules give each instruction of a prompt the judge's strict and loose verdict on the
// response written to it. No model loads.
func TestIFEvalRetainedTextAcceptance(t *testing.T) {
	t.Parallel()
	type judged struct {
		Model        string                       `json:"model"`
		Ordinal      int                          `json:"ordinal"`
		Prompt       string                       `json:"prompt"`
		Instructions []string                     `json:"instruction_id_list"`
		Kwargs       []map[string]json.RawMessage `json:"kwargs"`
		Parameters   map[string]struct {
			Strict map[string]json.RawMessage `json:"strict"`
			Loose  map[string]json.RawMessage `json:"loose"`
		} `json:"parameters"`
		Response string `json:"response"`
		Strict   []bool `json:"strict"`
		Loose    []bool `json:"loose"`
	}
	var fixture struct {
		evaluationFixture
		Cases []judged `json:"cases"`
	}
	readEvaluationFixture(t, "fixtures/evaluation/ifeval_native_verdicts.json", "overgo/ifeval-native-verdicts/v1", &fixture)
	// Each acquisition's prompts are a suite of their own, as the judge read each acquisition.
	var models []string
	byModel := map[string][]judged{}
	for _, c := range fixture.Cases {
		if _, seen := byModel[c.Model]; !seen {
			models = append(models, c.Model)
		}
		byModel[c.Model] = append(byModel[c.Model], c)
	}
	for _, model := range models {
		judgedCases := byModel[model]
		cases := make([]storeCase, len(judgedCases))
		for index, c := range judgedCases {
			parameters := map[string]ifevalParameterBinding{}
			for instruction, operands := range c.Parameters {
				parameters[instruction] = ifevalParameterBinding{Instruction: instruction, Strict: operands.Strict, Loose: operands.Loose}
			}
			cases[index] = storeCase{entry: "ifeval/default/train", ordinal: c.Ordinal, parameters: parameters, fields: rawFields(t, map[string]any{
				"prompt": c.Prompt, "instruction_id_list": c.Instructions, "kwargs": c.Kwargs,
			})}
		}
		assembled, dropped, err := assembleIFEvalSuite(cases)
		if err != nil || dropped != 0 {
			t.Fatalf("%s's prompts assemble with %d left out of the rule vocabulary: %v", model, dropped, err)
		}
		compiled := testcheck.Must(compileInstructionRules(assembled.(instructionRulesSuite)))(t)
		if len(compiled.suite.Cases) != len(judgedCases) {
			t.Fatalf("%s's %d prompts assemble into %d cases", model, len(judgedCases), len(compiled.suite.Cases))
		}
		for index, testCase := range compiled.suite.Cases {
			want := judgedCases[index]
			strict, loose, err := evaluateInstructionViews(want.Response, compiled.rules[index])
			testcheck.NoError(t, err)
			if !slices.Equal(strict, want.Strict) || !slices.Equal(loose, want.Loose) {
				t.Errorf("%s's response to %s %v: strict=%v, native %v; loose=%v, native %v", model, testCase.Name, want.Instructions, strict, want.Strict, loose, want.Loose)
			}
		}
	}
}
