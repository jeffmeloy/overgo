package modelrecipe

import (
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/bridgegraph"
	"overgo/internal/recipe"
	"overgo/internal/representation"
	"overgo/internal/safetensors"
	"overgo/internal/tensor/dtype"
)

// ConditioningSite names a linear layer in the compiled generator and its checkpoint matrix.
// The bridge maps to its input. A weight-space correction must preserve both axes.
type ConditioningSite struct {
	Name    string      `json:"name"`
	Inputs  uint64      `json:"inputs"`
	Outputs uint64      `json:"outputs"`
	Weight  artifact.ID `json:"weight"`
}

// Checkpoint matches the graph's named BF16 projection to its bytes in safetensors row order.
func (s ConditioningSite) Checkpoint(weight safetensors.Tensor) (ConditioningSite, error) {
	if s.Name == "" || weight.Name != s.Name || weight.DType != "BF16" || s.Inputs == 0 || s.Outputs == 0 || !slices.Equal(weight.Shape, []uint64{s.Outputs, s.Inputs}) {
		return ConditioningSite{}, errors.New("model recipe: incompatible conditioning projection")
	}
	id, n, err := artifact.Identify(artifact.KindTensorSet, weight.Reader())
	if err != nil || n != uint64(weight.Size()) || s.Weight.Valid() && s.Weight != id {
		return ConditioningSite{}, errors.Join(err, errors.New("model recipe: changed conditioning weight"))
	}
	s.Weight = id
	return s, nil
}

// ConditioningContract describes the unpadded last hidden states as the graph sees them.
// The native graph rounds the F32 input to the checkpoint precision at the projection.
func ConditioningContract(d recipe.Definition, definition artifact.ID, width, tokens uint64) (representation.Contract, error) {
	profile, ok := d.PrimaryDependency(recipe.DependencyProfile)
	if !ok || width == 0 || tokens == 0 {
		return representation.Contract{}, errors.New("model recipe: missing conditioning profile or geometry")
	}
	return representation.NewContract(representation.Contract{
		Producer: representation.Producer{Model: d.Model, Definition: definition, Tap: representation.TapEncoderOutput},
		Modality: representation.ModalityText,
		Tensor: representation.TensorContract{DataType: dtype.F32, Axes: []representation.Axis{
			{Kind: representation.AxisChannel, Bounds: representation.AxisBounds{Extent: width}},
			{Kind: representation.AxisSequence, Bounds: representation.AxisBounds{Minimum: 1, Maximum: tokens}},
		}},
		Sequence:      representation.SequenceContract{Axis: representation.AxisSequence, Mask: representation.MaskNone, Padding: representation.PaddingNone, Position: representation.PositionSequential, PositionAxes: []representation.AxisKind{representation.AxisSequence}},
		Normalization: representation.NormalizationContract{Kind: representation.NormalizationNone, Magnitude: representation.MagnitudeNative},
		Authorities:   []representation.Authority{{Role: representation.AuthorityProfile, Artifact: profile}},
	})
}

// Admit checks both serving entries and the two interfaces before fitting any weights.
func (s ConditioningSite) Admit(donor, generator recipe.Definition, source, target representation.Contract) error {
	if donor.Task != recipe.TaskInference || generator.Task != recipe.TaskImageGen || donor.Model == generator.Model || s.Weight.Kind() != artifact.KindTensorSet || s.Name == "" || s.Outputs == 0 {
		return errors.New("model recipe: missing local text donor, image generator or edit site")
	}
	donorID, ok := donor.PrimaryDependency(recipe.DependencyDefinition)
	nativeID, err := TaskModelDefinitionID(generator)
	if !ok || err != nil || source.Producer.Definition != donorID || target.Producer.Definition != nativeID {
		return errors.Join(err, errors.New("model recipe: foreign conditioning definition"))
	}
	for i, d := range []recipe.Definition{donor, generator} {
		c := []representation.Contract{source, target}[i]
		profile, found := d.PrimaryDependency(recipe.DependencyProfile)
		if !found || c.Producer.Model != d.Model || c.Producer.Tap != representation.TapEncoderOutput || c.Modality != representation.ModalityText || !slices.Equal(c.Authorities, []representation.Authority{{Role: representation.AuthorityProfile, Artifact: profile}}) {
			return errors.New("model recipe: incompatible conditioning producer")
		}
		if closure := ValidateCandidateRecipe(d); !closure.Runnable {
			return fmt.Errorf("model recipe: invalid serving entry: %v", closure.Refusals)
		}
	}
	from, err := source.Content()
	if err != nil {
		return err
	}
	to, err := target.Content()
	if err != nil {
		return err
	}
	graph, err := (bridgegraph.Compiler{}).Compile(bridgegraph.Definition{Operator: bridgegraph.OperatorLinear, Source: source.ID, Target: target.ID}, from.Data, to.Data)
	if err != nil {
		return err
	}
	_, input := graph.Boundaries()
	if input.Channels != s.Inputs {
		return errors.New("model recipe: target width differs from edit site")
	}
	return nil
}
