package evaluation

import (
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
)

// InstructionScorer names the outcome the instruction pilot is judged by
// and the version of the code that scores it.
const InstructionScorer = "instruction-rules/strict/1"

// InstructionProtocol fixes the answering and scoring rules for instruction prompts.
type InstructionProtocol struct {
	Scorer    string `json:"scorer"`
	Template  string `json:"template"`
	Thinking  string `json:"thinking"`
	Sampling  string `json:"sampling"`
	Stop      string `json:"stop"`
	Window    uint64 `json:"window"`
	MaxTokens uint64 `json:"max_tokens"`
}

// InstructionPrompts is a set of prompts with the rules each asks for, as a
// suite of instruction-rules cases states them, compiled: the cases a reward
// run samples answers to and the scorer it scores them by. The scorer is the
// one the instruction-rules evaluation scores by, the same code reading the
// same rules, so a reward and a verdict are counted alike.
type InstructionPrompts struct {
	plan instructionRulesPlan
}

// ParseInstructionPrompts reads a suite of instruction-rules cases.
func ParseInstructionPrompts(data []byte) (InstructionPrompts, error) {
	var suite instructionRulesSuite
	if err := strictjson.DecodeBytes(data, &suite); err != nil {
		return InstructionPrompts{}, fmt.Errorf("evaluation: instruction prompts: %w", err)
	}
	plan, err := compileInstructionRules(suite)
	return InstructionPrompts{plan: plan}, err
}

// Names lists the prompts' names in the suite's order.
func (prompts InstructionPrompts) Names() []string {
	names := make([]string, len(prompts.plan.suite.Cases))
	for index, asked := range prompts.plan.suite.Cases {
		names[index] = asked.Name
	}
	return names
}

// Evaluator names the scorer the prompts' answers are scored by, as a reward
// group names who gave its rewards.
func (prompts InstructionPrompts) Evaluator() (artifact.ID, error) {
	return artifact.IdentifyBytes(artifact.KindEvidence, []byte("overgo/evaluator/"+InstructionScorer))
}

// Asked is the text of the prompt named and the most tokens an answer to it
// may run to; found says the suite holds it.
func (prompts InstructionPrompts) Asked(name string) (prompt string, limit int, found bool) {
	for _, asked := range prompts.plan.suite.Cases {
		if asked.Name == name {
			return asked.Prompt, asked.MaxTokens, true
		}
	}
	return "", 0, false
}

// Passed is how many of the named prompt's rules an answer passes, strictly,
// and how many rules it has.
func (prompts InstructionPrompts) Passed(name, answer string) (passed, rules uint64, err error) {
	for index, asked := range prompts.plan.suite.Cases {
		if asked.Name != name {
			continue
		}
		strict, _, err := evaluateInstructionViews(answer, prompts.plan.rules[index])
		for _, ok := range strict {
			if ok {
				passed++
			}
		}
		return passed, uint64(len(strict)), err
	}
	return 0, 0, fmt.Errorf("evaluation: no instruction prompt is named %q", name)
}
