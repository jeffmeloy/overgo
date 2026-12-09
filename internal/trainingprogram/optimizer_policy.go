package trainingprogram

import (
	"context"
	_ "embed"
	"errors"
	"math"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/hostoptimizer"
	"overgo/internal/recipe"
)

const (
	optimizerPolicyMedia  = "application/vnd.overgo.optimizer-policy+json"
	optimizerPolicySchema = "overgo/optimizer-policy/v1"
)

type OptimizerSchedule string

const OptimizerScheduleConstant OptimizerSchedule = "constant"

// OptimizerPolicy derives Muon's rate from the parameter count of the run's
// plan, a frozen table among them. Counting only what a frozen-lexical run
// trains read worse: on Qwen2.5-0.5B, 200 resident steps of real text at the
// 7.4e-6 that count gives held out at 3.855, and at the plan's 6.1e-6 at 3.844,
// runs of one rate agreeing to 0.003, so the count stays the plan's. It takes
// ParameterExponent for a model that already learned, whose fixed-size
// spectral steps must stay small enough not to walk it off its optimum, and
// InitializationParameterExponent for weights trained from their
// initialization. A policy recorded before the two were told apart declares
// only ParameterExponent, which then serves both.
type OptimizerPolicy struct {
	ID                              artifact.ID       `json:"-"`
	ParameterExponent               float64           `json:"parameter_exponent"`
	InitializationParameterExponent float64           `json:"initialization_parameter_exponent,omitempty"`
	MomentumEffectiveSamples        int               `json:"momentum_effective_samples"`
	Schedule                        OptimizerSchedule `json:"schedule"`
}

var optimizerPolicyCodec = sync.OnceValue(func() artifact.DocumentCodec[OptimizerPolicy] {
	return artifact.JSONDocumentCodec(
		"optimizer policy", artifact.KindProfile, optimizerPolicyMedia, optimizerPolicySchema,
		validateOptimizerPolicy, func(value OptimizerPolicy) artifact.ID { return value.ID },
		func(value *OptimizerPolicy, id artifact.ID) { value.ID = id },
	)
})

//go:embed optimizer_policy.json
var builtinOptimizerPolicyJSON []byte

// builtinOptimizerPolicy is the embedded optimizer policy, normalized at its first use.
var builtinOptimizerPolicy = sync.OnceValue(func() OptimizerPolicy {
	policy, _, err := optimizerPolicyCodec().Normalize(builtinOptimizerPolicyJSON)
	if err != nil {
		panic(err)
	}
	return policy
})

func BuiltinOptimizerPolicy() OptimizerPolicy { return builtinOptimizerPolicy() }

func (policy OptimizerPolicy) Content() (artifact.Content, error) {
	return optimizerPolicyCodec().Content(policy)
}

func RequireOptimizerPolicy(ctx context.Context, reader artifact.Reader, id artifact.ID) (OptimizerPolicy, error) {
	return optimizerPolicyCodec().Require(ctx, reader, id)
}

func OptimizerPolicyFromRecipe(ctx context.Context, reader artifact.Reader, definition recipe.Definition) (OptimizerPolicy, error) {
	id, ok := definition.PrimaryDependency(recipe.DependencyOptimizer)
	if !ok {
		return OptimizerPolicy{}, errors.New("training program: optimizer policy dependency absent")
	}
	return RequireOptimizerPolicy(ctx, reader, id)
}

// BaseLearningRate is the rate for training a model that already learned.
func (policy OptimizerPolicy) BaseLearningRate(parameters int) float64 {
	if parameters <= 0 {
		return 0
	}
	return math.Pow(float64(parameters), policy.ParameterExponent)
}

// InitializationLearningRate is the rate for weights trained from their
// initialization.
func (policy OptimizerPolicy) InitializationLearningRate(parameters int) float64 {
	if policy.InitializationParameterExponent == 0 {
		return policy.BaseLearningRate(parameters)
	}
	if parameters <= 0 {
		return 0
	}
	return math.Pow(float64(parameters), policy.InitializationParameterExponent)
}

func (policy OptimizerPolicy) Momentum() float64 {
	samples := float64(policy.MomentumEffectiveSamples)
	return (samples - 1) / (samples + 1)
}

// Config is the policy's configuration for training a model that already
// learned.
func (policy OptimizerPolicy) Config(parameters int) (hostoptimizer.Config, error) {
	return policy.config(parameters, policy.BaseLearningRate(parameters))
}

// InitializationConfig is the policy's configuration for weights trained
// from their initialization.
func (policy OptimizerPolicy) InitializationConfig(parameters int) (hostoptimizer.Config, error) {
	return policy.config(parameters, policy.InitializationLearningRate(parameters))
}

func (policy OptimizerPolicy) config(parameters int, rate float64) (hostoptimizer.Config, error) {
	if err := optimizerPolicyCodec().ValidateIdentity(policy); err != nil {
		return hostoptimizer.Config{}, err
	}
	if parameters <= 0 {
		return hostoptimizer.Config{}, errors.New("training program: optimizer policy requires positive parameters")
	}
	return hostoptimizer.Config{BaseLearningRate: rate, Momentum: policy.Momentum(), Schedule: hostoptimizer.ScheduleConstant}, nil
}

func validateOptimizerPolicy(policy *OptimizerPolicy) error {
	if policy == nil || !finite(policy.ParameterExponent) || policy.ParameterExponent >= 0 ||
		!finite(policy.InitializationParameterExponent) || policy.InitializationParameterExponent > 0 ||
		policy.MomentumEffectiveSamples <= 1 || policy.Schedule != OptimizerScheduleConstant {
		return errors.New("training program: invalid optimizer policy")
	}
	return nil
}
