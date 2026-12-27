package latentimage

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"path/filepath"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/cuda/cublas"
	"overgo/internal/graphruntime"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

type mossStageTolerance struct {
	Absolute float64 `json:"atol"`
	Relative float64 `json:"rtol"`
}

func compareMOSSValues(actual, want []float32, tolerance mossStageTolerance) (int, int, float64) {
	var failures, unequal int
	var worst float64
	if len(actual) != len(want) {
		return max(len(actual), len(want)), max(len(actual), len(want)), math.Inf(1)
	}
	for i, x := range actual {
		difference := math.Abs(float64(x) - float64(want[i]))
		if !checked.Finite32(x) || !checked.Finite32(want[i]) || difference > tolerance.Absolute+tolerance.Relative*math.Abs(float64(want[i])) {
			failures++
		}
		if checked.Finite64(difference) {
			worst = max(worst, difference)
		}
		if math.Float32bits(x) != math.Float32bits(want[i]) {
			unequal++
		}
	}
	return failures, unequal, worst
}

// mossExactBoundary says a generation boundary requires exact bitwise equality
// within its numeric environment: everything except the FP32 VAE Conv2d pixels
// output (where native Conv2d vs cuDNN Conv2d differs by <= 4.77e-7).
func mossExactBoundary(boundary string) bool {
	return boundary != "pixels"
}

// mossBoundaryAccepted judges one compared boundary of a generation. A distance
// of zero is not equality at an exact boundary: -0 and +0 are no distance apart
// and differ in their bits, and a repeat of the same drift would pass the
// repeat check too.
func mossBoundaryAccepted(boundary string, failed, unequal int, repeat bool) bool {
	return failed == 0 && repeat && (!mossExactBoundary(boundary) || unequal == 0)
}

// VerifyMOSSTransformer compares a resident transformer stage with pinned native cases.
// Checkpoint and oracle documents must retain their frozen content identities.
// Every case must meet upstream BF16 tolerance and repeat bitwise.
func VerifyMOSSTransformer(ctx context.Context, modelRoot, referenceRoot, contractRoot, stage string, output io.Writer) error {
	return verifyMOSSTransformer(ctx, modelRoot, referenceRoot, contractRoot, stage, output, artifact.IdentifyFile)
}

func verifyMOSSTransformer(ctx context.Context, modelRoot, referenceRoot, contractRoot, stage string, output io.Writer, identify func(artifact.Kind, string) (artifact.ID, error)) (err error) {
	if stage != "refinement" && stage != "joint" && stage != "denoiser" && stage != "sampling" && stage != "decoder" && stage != "conditioning-delta" && stage != "conditioning-math" && stage != "conditioning-attention" && stage != "conditioning-rotary" && stage != "conditioning-l2" && stage != "conditioning-model" && stage != "conditioning" && stage != "generation" {
		return fmt.Errorf("MOSS stage %q must be refinement, joint, denoiser, sampling, decoder, conditioning-delta, conditioning-math, conditioning-attention, conditioning-rotary, conditioning-l2, conditioning-model, conditioning or generation", stage)
	}
	verify := func(path, digest string) error {
		defer processmeasure.Stage(ctx, "file identity checked")()
		id, err := identify(artifact.KindFile, path)
		if err != nil {
			return err
		}
		if id.DigestHex() != digest {
			return fmt.Errorf("MOSS reference identity differs: %s", path)
		}
		return nil
	}
	checkpointPath := filepath.Join(contractRoot, "checkpoint.json")
	contractPath := filepath.Join(contractRoot, "oracle-contract.json")
	if err := verify(checkpointPath, "0d9b600f6232957565c26e86c9f9b0d19411b87fe97d665bbe7b93bd7770a9db"); err != nil {
		return err
	}
	if err := verify(contractPath, "0c2767456a75075671de88538d8c1ce0f673ef41c2bae897c4e59449fad0ca86"); err != nil {
		return err
	}
	var checkpoint struct {
		Files []struct{ Path, SHA256 string }
	}
	if err := readJSON(checkpointPath, &checkpoint); err != nil {
		return err
	}
	for _, f := range checkpoint.Files {
		if stage == "generation" || filepath.Dir(f.Path) == "transformer" || (stage == "sampling" && filepath.Dir(f.Path) == "scheduler") || (stage == "decoder" && filepath.Dir(f.Path) == "vae") || ((stage == "conditioning-model" || stage == "conditioning") && filepath.Dir(f.Path) == "text_encoder") || (stage == "conditioning" && filepath.Dir(f.Path) == "tokenizer") {
			if err := verify(filepath.Join(modelRoot, f.Path), f.SHA256); err != nil {
				return err
			}
		}
	}
	spec, err := ReadRotaryTransformer(modelRoot)
	if err != nil {
		return err
	}
	type stageCase struct {
		Name     string
		Artifact artifact.ID
		Tensors  struct {
			Initial struct{ Shape []uint64 } `json:"initial_latents"`
		}
	}
	var contract struct {
		Cases      []stageCase
		Comparison struct {
			Tolerances map[string]mossStageTolerance `json:"dtype_tolerances"`
		}
	}
	if err := readJSON(contractPath, &contract); err != nil {
		return err
	}
	jointPath := filepath.Join(referenceRoot, "joint-checkpoint.safetensors")
	if stage == "joint" {
		if err := verify(jointPath, "17497c2fffae48c580104e1cd2b9f849af064802d45777895cc38122fd793347"); err != nil {
			return err
		}
	}
	var runtime *graphruntime.ResidentSession
	draws := mossDraws{root: modelRoot}
	if stage == "generation" {
		// Group the two square draws before the rectangle. The verified
		// request still decides whether the resident decoder can be reused.
		slices.SortStableFunc(contract.Cases, func(a, b stageCase) int {
			return slices.Compare(b.Tensors.Initial.Shape, a.Tensors.Initial.Shape)
		})
		draws.profile, err = ResolveProfile(modelRoot)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, draws.Close()) }()
	} else {
		runtime, err = graphruntime.NewResidentSession(0)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, runtime.Close()) }()
	}
	if stage == "conditioning-model" || stage == "conditioning" {
		return verifyMOSSConditioningModel(ctx, runtime, modelRoot, referenceRoot, stage == "conditioning", output)
	}
	if stage == "conditioning-delta" {
		return verifyMOSSConditioningDelta(ctx, runtime, referenceRoot, output)
	}
	if stage == "conditioning-math" {
		return verifyMOSSConditioningMath(ctx, runtime, referenceRoot, output)
	}
	if stage == "conditioning-attention" {
		return verifyMOSSConditioningAttention(ctx, runtime, referenceRoot, output)
	}
	if stage == "conditioning-l2" {
		return verifyMOSSConditioningL2(ctx, runtime, referenceRoot, output)
	}
	if stage == "conditioning-rotary" {
		return verifyMOSSConditioningRotary(ctx, runtime, referenceRoot, output)
	}
	var caseRoot string
	var caseDigests map[string]string
	if stage == "refinement" || stage == "denoiser" || stage == "sampling" || stage == "decoder" || stage == "generation" {
		env, err := cublas.DetectNumericEnvironment(0)
		if err != nil {
			return err
		}
		caseRoot, caseDigests, err = resolveMOSSReference(referenceRoot, env)
		if err != nil {
			return err
		}
	}
	var previous []*graphruntime.ResidentProgram
	for _, c := range contract.Cases {
		if !slices.Contains([]string{"full-english", "full-chinese-rectangle", "full-layout"}, c.Name) {
			continue
		}
		path := filepath.Join(referenceRoot, c.Name, "full_reference.safetensors")
		caseArtifact := c.Artifact
		if caseRoot != "" {
			path = filepath.Join(caseRoot, c.Name, "full_reference.safetensors")
			digest := caseDigests[c.Name]
			if err := verify(path, digest); err != nil {
				return err
			}
			parsed, err := artifact.ParseID("tensor-set:sha256:" + digest)
			if err != nil {
				return err
			}
			caseArtifact = parsed
		} else {
			if err := verify(path, c.Artifact.DigestHex()); err != nil {
				return err
			}
		}
		hiddenName, ropeName, wantName, hiddenWidth := "conditioning.0.hidden", "rope", "text_refinement", spec.TextHidden
		if stage == "joint" {
			path = jointPath
			hiddenName, ropeName, wantName, hiddenWidth = c.Name+".input", c.Name+".rope", c.Name+".output", spec.Hidden
		}
		err := func() error {
			source, err := safetensors.OpenFile(path)
			if err != nil {
				return err
			}
			defer source.Close()
			if stage == "generation" {
				return draws.verifyMOSSGeneration(ctx, c.Name, caseArtifact, source, contract.Comparison.Tolerances, output)
			}
			if stage == "decoder" {
				decoderRoot := referenceRoot
				if caseRoot != "" {
					decoderRoot = caseRoot
				}
				return verifyMOSSDecoder(ctx, runtime, modelRoot, decoderRoot, referenceRoot, c.Name, caseArtifact, source, contract.Comparison.Tolerances, output)
			}
			if stage == "sampling" {
				return verifyMOSSTrajectory(ctx, runtime, modelRoot, spec, c.Name, caseArtifact, source, output)
			}
			hidden := source.Tensors[hiddenName]
			if len(hidden.Shape) != tensor.TripleExtent || hidden.Shape[0] != tensor.SingletonExtent || hidden.Shape[tensor.PairedExtent] != uint64(hiddenWidth) {
				return fmt.Errorf("MOSS stage input shape differs: %v", hidden.Shape)
			}
			tokens := int(hidden.Shape[1])
			inputs := map[string]*tensor.Tensor{}
			feeds := map[*tensor.Tensor]reference.Value{}
			var result, rotary *tensor.Tensor
			var weights tensor.WeightBindings
			named := map[string]*tensor.Tensor{}
			if stage == "refinement" {
				p, err := compileRotaryRefinementProgram(spec, mossRefinementEpsilon, tokens, dtype.BF16)
				if err != nil {
					return err
				}
				inputs[hiddenName], inputs[ropeName] = p.InEncoder, p.InRoPE
				result, rotary, weights = p.Fused, p.InRoPE, p.weightInputs
			} else if stage == "joint" {
				p, err := compileRotaryJointProgram(spec, mossRefinementEpsilon, tokens, 0, dtype.BF16, rotaryOptions{})
				if err != nil {
					return err
				}
				inputs[hiddenName], inputs[ropeName], inputs[c.Name+".modulation"] = p.input, p.rope, p.modulation
				unit := make([]float32, spec.Hidden)
				for i := range unit {
					unit[i] = tensor.UnitScale
				}
				feeds[p.unit] = reference.Value{Shape: p.unit.Shape, Data: unit}
				result, rotary, weights = p.output, p.rope, p.weightInputs
			} else {
				latent := source.Tensors["initial_latents"]
				if len(latent.Shape) != rotaryCoordinateAxes || latent.Shape[0] != tensor.SingletonExtent || latent.Shape[1] != uint64(spec.InChannels) {
					return fmt.Errorf("MOSS latent input shape differs: %v", latent.Shape)
				}
				p, err := compileRotaryDenoiserProgram(spec, mossRefinementEpsilon, int(latent.Shape[tensor.PairedExtent]), int(latent.Shape[tensor.TripleExtent]), tokens, nil, dtype.BF16, rotaryOptions{})
				if err != nil {
					return err
				}
				values, err := safetensors.ReadF32(latent)
				if err != nil {
					return err
				}
				context, err := safetensors.ReadF32(hidden)
				if err != nil {
					return err
				}
				times, err := safetensors.ReadF32(source.Tensors["schedule.timesteps"])
				if err != nil {
					return err
				}
				if len(times) == 0 {
					return fmt.Errorf("MOSS timestep schedule is empty")
				}
				feeds, err = p.feeds(values, context, times[0])
				if err != nil {
					return err
				}
				result, weights, wantName = p.output, p.weightInputs, "prediction.0"
				for name, node := range p.boundaries {
					if _, ok := source.Tensors[name]; ok {
						named[name] = node
					}
				}
			}
			named[wantName] = result
			names := slices.Sorted(maps.Keys(named))
			outputs := make([]*tensor.Tensor, 0, len(names))
			for _, name := range names {
				outputs = append(outputs, named[name])
			}
			// Bind before releasing the previous graph, as in runRotarySampling.
			// ResidentSession shares only matching source, name, type and shape.
			bound := processmeasure.Stage(ctx, c.Name+" weights bound")
			program, err := compileResidentWeights(ctx, runtime, "MOSS "+stage, filepath.Join(modelRoot, "transformer"), weights, nil, outputs...)
			bound()
			if err != nil {
				return err
			}
			if err := handOver(runtime, &previous); err != nil {
				return err
			}
			previous = append(previous, program)
			for name, node := range inputs {
				values, err := safetensors.ReadF32(source.Tensors[name])
				if err != nil {
					return err
				}
				if node == rotary {
					if len(values) < tokens*spec.HeadDim {
						return fmt.Errorf("MOSS rotary values are truncated")
					}
					values = values[len(values)-tokens*spec.HeadDim:]
				}
				feeds[node] = reference.Value{Shape: node.Shape, Data: values}
			}
			got, err := runtime.Execute(ctx, program, feeds)
			if err != nil {
				return err
			}
			repeat, err := runtime.Execute(ctx, program, feeds)
			if err != nil {
				return err
			}
			for _, name := range names {
				want, err := safetensors.ReadF32(source.Tensors[name])
				if err != nil {
					return err
				}
				actual, repeated := got[named[name]].Data, repeat[named[name]].Data
				if len(actual) != len(want) || len(repeated) != len(want) {
					return fmt.Errorf("MOSS %s output lengths differ", name)
				}
				_, unequal, worst := compareMOSSValues(actual, want, mossStageTolerance{})
				repeatFailures := 0
				for i, x := range actual {
					if math.Float32bits(x) != math.Float32bits(repeated[i]) {
						repeatFailures++
					}
				}
				if err := json.NewEncoder(output).Encode(map[string]any{"stage": stage, "boundary": name, "case": c.Name, "reference": caseArtifact, "values": len(want), "unequal": unequal, "repeat_failed": repeatFailures, "max_abs": worst, "resident_weight_bytes": runtime.StaticBytes()}); err != nil {
					return err
				}
				if unequal != 0 || repeatFailures != 0 {
					return fmt.Errorf("MOSS %s violates exact comparison in %s (%d unequal, max_abs %g)", stage, c.Name, unequal, worst)
				}
			}
			return nil
		}()
		if err != nil {
			return err
		}
	}
	return nil
}
