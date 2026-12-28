package inference

import (
	"errors"

	"overgo/internal/model"
	"overgo/internal/modelapi"
)

// ValidateReasoningBudget checks the selected generator before a stream opens.
func (r *Runner) ValidateReasoningBudget(options modelapi.GenerateOptions) error {
	return r.prepareReasoning(&options)
}

// ValidateReasoningBudget also checks whether the scheduler admits the request.
func (g *ContinuousGenerator) ValidateReasoningBudget(options modelapi.GenerateOptions) error {
	if err := g.validateOptions(options); err != nil {
		return err
	}
	return g.runner.ValidateReasoningBudget(options)
}

func (r *Runner) prepareReasoning(options *modelapi.GenerateOptions) error {
	if r.spec.NonCausalAttention || r.forwardProgram().Operation == model.ForwardOperationEncoder ||
		r.forwardProgram().Session == model.ForwardSessionEncoderDecoder {
		return errors.New("reasoning budget requires causal decoder generation")
	}
	return options.PrepareReasoning(r.chatTemplateSource(nil), r.vocab)
}
