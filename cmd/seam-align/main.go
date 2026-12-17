// Command seam-align computes the seam alignment residual — the cheap
// causal proxy for whether a linear interface adapter can compose a seam —
// and bias-audits recorded residuals against measured bridge parity.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/bridgetrain"
	"overgo/internal/clioptions"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/hostoptimizer"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/trainingworkflow"
)

func main() { clioptions.MainNamed("seam-align", run) }

func run() error {
	flags := flag.NewFlagSet("seam-align", flag.ContinueOnError)
	activations := flags.String("activations", "", "paired seam activations JSON path ({source, target})")
	audit := flags.String("audit", "", "recorded measurements JSON path ({residuals, parities})")
	enumerate := flags.String("enumerate", "", "target component name: enumerate ranked donor seam candidates from the committed catalog")
	measured := flags.String("measurements", "", "donor seam measurements JSON path for -enumerate ({measurements})")
	limit := flags.Int("limit", 16, "shortlist size for -enumerate")
	realize := flags.String("realize", "", "realization specification JSON path: align-init, train donors-frozen over recorded activations, assemble")
	selectFlag := flags.String("select", "", "composite scores JSON path: judge realized composites on the multidimensional fitness ({scores})")
	emit := flags.String("emit", "", "promotion emission JSON path: emit one fit composite through the ablation-armed gate ({verdict, policy, evidence})")
	drive := flags.String("drive", "", "driver run JSON path: close the improvement loop over recorded evidence under derived budget and saturation")
	capture := flags.String("capture", "", "capture specification JSON path: the training side of a caption-matching suite's split, the image encoder and the text model, written as a capture -rank reads")
	fit := flags.String("fit-bridge", "", "cheap baseline specification JSON path ({capture, source, held, output}): write a capture's closed-form seam adapter, fitted over the samples a run trains on, as a bridge")
	rank := flags.String("rank", "", "captured seam representations, a safetensors file of target [N,t], groups [N] and source/<name> [N,w] each: rank each source by its held-out residual against the target, beside its pairing with another group's target")
	publish := flags.String("publish", "", "judged composite specification JSON path ({encoder, text_model, adapter, encoder_tokens, held_out_split, regression_set, evaluator, training_policy, policy, trials}): publish the image composite to the store as an inactive candidate and print its composition recipe")
	controlSlice := flags.Bool("control-slice", false, "freeze the slice of the one authorized local MOSS task from what the tree records, and print its digest and its views' case counts, or the decline that names what it lacks")
	fixedOrderPass := flags.String("fixed-order-pass", "", "with -control-slice: the resource record (JSON) of one measured fixed-order pass on the slice; print the GPU time each search may spend, or why the pass sets no cap")
	if err := flags.Parse(os.Args[1:]); err != nil {
		return err
	}
	if *controlSlice {
		return printControlSlice(os.Stdout, *fixedOrderPass)
	}
	if strings.TrimSpace(*capture) != "" {
		return captureSeams(context.Background(), *capture)
	}
	if strings.TrimSpace(*rank) != "" {
		return rankSeams(*rank)
	}
	if strings.TrimSpace(*fit) != "" {
		return fitBridge(*fit)
	}
	if strings.TrimSpace(*publish) != "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		authority, err := publishComposite(roots.Store, *publish)
		if err == nil {
			fmt.Println(authority.Recipe.ID)
		}
		return err
	}
	if strings.TrimSpace(*drive) != "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		return driveImprovementLoop(roots.Store, *drive)
	}
	if strings.TrimSpace(*selectFlag) != "" {
		return selectComposites(*selectFlag)
	}
	if strings.TrimSpace(*emit) != "" {
		return emitPromotion(*emit)
	}
	if strings.TrimSpace(*realize) != "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		return realizeCandidate(roots.Store, *realize)
	}
	if strings.TrimSpace(*enumerate) != "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		return enumerateCandidates(roots.Store, *enumerate, *measured, *limit)
	}
	hasActivations, hasAudit := strings.TrimSpace(*activations) != "", strings.TrimSpace(*audit) != ""
	if hasActivations == hasAudit || flags.NArg() != 0 {
		return errors.New("usage: seam-align -activations <pairs.json> | -audit <measurements.json> | -rank <capture.safetensors> | -enumerate <component> -measurements <m.json>")
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	if hasActivations {
		var pairs struct {
			Source [][]float64 `json:"source"`
			Target [][]float64 `json:"target"`
		}
		if err := jsonfile.DecodeStrict(*activations, &pairs); err != nil {
			return err
		}
		residual, err := composition.SeamAlignmentResidual(pairs.Source, pairs.Target)
		if err != nil {
			return err
		}
		return encoder.Encode(struct {
			Residual float64 `json:"residual"`
		}{Residual: residual})
	}
	var measurements struct {
		Residuals []float64 `json:"residuals"`
		Parities  []float64 `json:"parities"`
	}
	if err := jsonfile.DecodeStrict(*audit, &measurements); err != nil {
		return err
	}
	verdict, err := composition.AlignmentResidualBiasAudit(measurements.Residuals, measurements.Parities)
	if err != nil {
		return err
	}
	return encoder.Encode(verdict)
}

// realizationSpecification binds one realization's recorded evidence, as
// -realize and every -drive target record it: the target model, the
// recorded seam activations, and the training and assembly authorities.
type realizationSpecification struct {
	Activations struct {
		Source [][]float64 `json:"source"`
		Target [][]float64 `json:"target"`
	} `json:"activations"`
	Target   artifact.ID `json:"target"`
	Training struct {
		Dataset        artifact.ID           `json:"dataset"`
		Examples       []bridgetrain.Example `json:"examples"`
		TrainingPolicy artifact.ID           `json:"training_policy"`
		Config         hostoptimizer.Config  `json:"config"`
		Epochs         int                   `json:"epochs"`
	} `json:"training"`
	Assembly struct {
		Architecture string      `json:"architecture"`
		Recipe       artifact.ID `json:"recipe"`
	} `json:"assembly"`
}

// realize aligns, trains and assembles the candidate from the recorded
// evidence, replaying the recorded activations as both frozen forwards.
func (specification realizationSpecification) realize(
	ctx context.Context, store *overgodb.Store, candidate composition.CompositionCandidate,
) (trainingworkflow.CandidateRealization, error) {
	return trainingworkflow.RealizeCompositionCandidate(
		ctx, store, candidate, specification.Target,
		trainingworkflow.RealizationSeamActivations{
			Source: specification.Activations.Source, Target: specification.Activations.Target,
		},
		trainingworkflow.RealizationTraining{
			Dataset: specification.Training.Dataset, Examples: specification.Training.Examples,
			SourceForward:  trainingworkflow.RecordedSeamForward{Model: candidate.Donor},
			TargetForward:  trainingworkflow.RecordedSeamForward{Model: specification.Target},
			TrainingPolicy: specification.Training.TrainingPolicy,
			Config:         specification.Training.Config, Epochs: specification.Training.Epochs,
		},
		trainingworkflow.RealizationAssembly{
			Architecture: specification.Assembly.Architecture, Recipe: specification.Assembly.Recipe,
		},
	)
}

// driveTargetSpecification binds one target's recorded evidence: the
// catalog component to improve, the measured donor seams, the realization
// evidence, the evaluation its score cites, and the promotion policy and
// ablation evidence.
type driveTargetSpecification struct {
	Label        string                             `json:"label"`
	Component    string                             `json:"component"`
	Measurements []composition.DonorSeamMeasurement `json:"measurements"`
	realizationSpecification
	// Evaluation is the evidence a score cites; its dimensions are measured from the recorded activations.
	Evaluation artifact.ID `json:"evaluation"`
	Promotion  struct {
		Policy   composition.RepresentationBridgePromotionPolicy `json:"policy"`
		Evidence composition.RepresentationBridgePromotion       `json:"evidence"`
	} `json:"promotion"`
}

// driveImprovementLoop closes the composition improvement loop over
// recorded evidence: every stage binds to the recorded documents in the
// run specification, the budget and saturation derive from the recorded
// attempt history, and every attempt publishes to the store.
func driveImprovementLoop(repository, runPath string) error {
	if strings.TrimSpace(repository) == "" {
		return errors.New("seam-align -drive requires a store")
	}
	var specification struct {
		History []bool                     `json:"history"`
		Limit   int                        `json:"limit"`
		Targets []driveTargetSpecification `json:"targets"`
	}
	if err := jsonfile.DecodeStrict(runPath, &specification); err != nil {
		return err
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	ctx := context.Background()
	components, err := composition.LoadCatalog(ctx, store)
	if err != nil {
		return err
	}
	index, err := composition.NewExactComponentIndex(components)
	if err != nil {
		return err
	}
	limit := specification.Limit
	if limit <= 0 {
		limit = len(components)
	}
	byLabel := make(map[string]driveTargetSpecification, len(specification.Targets))
	targets := make([]trainingworkflow.CompositionTarget, 0, len(specification.Targets))
	for _, target := range specification.Targets {
		// Every stage binds its target's evidence by label, so a label
		// names exactly one target.
		if _, repeated := byLabel[target.Label]; repeated {
			return fmt.Errorf("target label %q repeats; each target needs its own label", target.Label)
		}
		byLabel[target.Label] = target
		var catalogComponent *composition.CatalogComponent
		for componentIndex := range components {
			if components[componentIndex].Name == target.Component {
				catalogComponent = &components[componentIndex]
				break
			}
		}
		if catalogComponent == nil {
			return fmt.Errorf("component %q is not in the committed catalog", target.Component)
		}
		targets = append(targets, trainingworkflow.CompositionTarget{
			Label: target.Label, Component: *catalogComponent,
		})
	}
	stages := trainingworkflow.CompositionDriverStages{
		Enumerate: func(_ context.Context, target trainingworkflow.CompositionTarget) ([]composition.CompositionCandidate, error) {
			candidates, _, err := composition.EnumerateCompositionCandidates(
				index, target.Component, byLabel[target.Label].Measurements, limit,
			)
			return candidates, err
		},
		Realize: func(realizeCtx context.Context, target trainingworkflow.CompositionTarget, candidate composition.CompositionCandidate) (trainingworkflow.CandidateRealization, error) {
			return byLabel[target.Label].realize(realizeCtx, store, candidate)
		},
		Score: func(_ context.Context, target trainingworkflow.CompositionTarget, realization trainingworkflow.CandidateRealization) (composition.CompositeScore, error) {
			bound := byLabel[target.Label]
			seam, err := seamDimension(bound.Activations.Source, bound.Activations.Target)
			if err != nil {
				return composition.CompositeScore{}, err
			}
			return composition.CompositeScore{
				Composite:  realization.Composite.ID,
				Evaluation: bound.Evaluation,
				Dimensions: map[string]composition.CompositeDimension{seamDimensionName: seam},
			}, nil
		},
		Promote: func(promoteCtx context.Context, target trainingworkflow.CompositionTarget, verdict composition.CompositeFitnessVerdict, _ trainingworkflow.CandidateRealization) (artifact.ID, error) {
			bound := byLabel[target.Label]
			policy, err := composition.NewRepresentationBridgePromotionPolicy(bound.Promotion.Policy)
			if err != nil {
				return artifact.ID{}, err
			}
			promotion, err := composition.EmitAblationGatedPromotion(verdict, policy, bound.Promotion.Evidence)
			if err != nil {
				return artifact.ID{}, err
			}
			return promotion.ID, publishPromotion(promoteCtx, store, policy, promotion)
		},
		OperatorStop: func() bool { return false },
	}
	report, err := trainingworkflow.RunCompositionImprovementLoop(
		ctx, store, targets, stages, specification.History,
	)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	return encoder.Encode(report)
}

// publishPromotion commits one emitted promotion with the policy it was
// judged under, so the driver attempt that cites it cites stored evidence;
// a promotion already held changes nothing.
func publishPromotion(
	ctx context.Context, store *overgodb.Store,
	policy composition.RepresentationBridgePromotionPolicy, promotion composition.RepresentationBridgePromotion,
) error {
	policyContent, err := policy.Content()
	if err != nil {
		return err
	}
	promotionContent, err := promotion.Content()
	if err != nil {
		return err
	}
	batch, err := artifact.NewDocumentBatch(
		"composition/promotion/"+promotion.ID.String(),
		[]artifact.Content{policyContent, promotionContent}, promotion.Lineage(), nil,
	)
	if err != nil {
		return err
	}
	_, err = artifact.Publish(ctx, store, batch)
	return err
}

// selectComposites judges realized composites on the multidimensional
// improvement fitness without scalarization and prints the ordered
// verdicts, fit composites first.
func selectComposites(scoresPath string) error {
	var scored struct {
		Scores []composition.CompositeScore `json:"scores"`
	}
	if err := jsonfile.DecodeStrict(scoresPath, &scored); err != nil {
		return err
	}
	verdicts, err := composition.ScoreCompositeSelection(scored.Scores)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	return encoder.Encode(verdicts)
}

// printControlSlice freezes the MOSS control slice under the evaluation package's grouped gain rule and prints its
// digest and each search view's case count, and with a measured fixed-order pass at passPath the GPU time each search
// may spend; a declined slice returns its decline, and a pass that sets no cap returns why.
func printControlSlice(out io.Writer, passPath string) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	slice, levels, err := evaluation.FreezeMOSSControlSlice(context.Background(), store, roots)
	err = errors.Join(err, store.Close())
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "control slice %s\n", slice.Declaration.ID)
	fmt.Fprintf(out, "native development %s over %d pairs, %d draws, photo %d, spatial %d, both %d, grouped tails %g and %g\n",
		slice.Declaration.Protocol.NativeDevelopment, levels.Families, levels.Draws, levels.Photo, levels.Spatial, levels.Both, levels.PhotoToSpatial, levels.SpatialToBoth)
	for _, level := range slice.Declaration.Protocol.Progression {
		fmt.Fprintf(out, "confirmed objective: %s\n", level.Name)
	}
	for _, view := range []composition.SearchView{composition.FitView, composition.DevelopmentView, composition.ComparisonView} {
		fmt.Fprintf(out, "%s: %d cases\n", view.View(), len(slice.Cases(view)))
	}
	if passPath == "" {
		return nil
	}
	var pass runrecord.ResourceFitness
	if err := jsonfile.DecodeStrict(passPath, &pass); err != nil {
		return err
	}
	limit, err := slice.SearchCap(pass)
	if err == nil {
		fmt.Fprintf(out, "search cap: %s of GPU time, one measured fixed-order pass\n", limit)
	}
	return err
}

// emitPromotion emits one fit composite through the existing ablation-
// armed composition promotion gate and prints the validated evidence.
func emitPromotion(emissionPath string) error {
	var emission struct {
		Verdict  composition.CompositeFitnessVerdict             `json:"verdict"`
		Policy   composition.RepresentationBridgePromotionPolicy `json:"policy"`
		Evidence composition.RepresentationBridgePromotion       `json:"evidence"`
	}
	if err := jsonfile.DecodeStrict(emissionPath, &emission); err != nil {
		return err
	}
	policy, err := composition.NewRepresentationBridgePromotionPolicy(emission.Policy)
	if err != nil {
		return err
	}
	promotion, err := composition.EmitAblationGatedPromotion(emission.Verdict, policy, emission.Evidence)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	return encoder.Encode(promotion)
}

// realizeCandidate realizes one enumerated candidate from a strict
// specification: the adapter align-initializes from the recorded seam
// activations, trains donors-frozen through bridgetrain with the recorded
// activations replayed as the frozen forwards, and the assembled
// composite record commits with its checkpoint evidence.
func realizeCandidate(repository, specificationPath string) error {
	if strings.TrimSpace(repository) == "" {
		return errors.New("seam-align -realize requires a store")
	}
	var specification struct {
		Candidate composition.CompositionCandidate `json:"candidate"`
		realizationSpecification
	}
	if err := jsonfile.DecodeStrict(specificationPath, &specification); err != nil {
		return err
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	ctx := context.Background()
	realized, err := specification.realize(ctx, store, specification.Candidate)
	if err != nil {
		return err
	}
	if err := trainingworkflow.PublishCandidateRealization(ctx, store, realized); err != nil {
		return err
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(realized.Composite); err != nil {
		return err
	}
	fmt.Printf("residual %.6f adapter %s composite %s\n",
		realized.Residual, realized.Adapter.BridgeAfter, realized.Composite.ID)
	return nil
}

// enumerateCandidates shortlists donors for one target component from the
// committed catalog and ranks the measured seams by residual then
// predicted fitness, reporting unmeasured shortlist entries by name.
func enumerateCandidates(repository, targetName, measurementsPath string, limit int) error {
	if strings.TrimSpace(repository) == "" || strings.TrimSpace(measurementsPath) == "" {
		return errors.New("seam-align -enumerate requires a store and -measurements")
	}
	var measured struct {
		Measurements []composition.DonorSeamMeasurement `json:"measurements"`
	}
	if err := jsonfile.DecodeStrict(measurementsPath, &measured); err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	ctx := context.Background()
	components, err := composition.LoadCatalog(ctx, store)
	if err != nil {
		return err
	}
	var target *composition.CatalogComponent
	for index := range components {
		if components[index].Name == targetName {
			target = &components[index]
			break
		}
	}
	if target == nil {
		return fmt.Errorf("component %q is not in the committed catalog", targetName)
	}
	index, err := composition.NewExactComponentIndex(components)
	if err != nil {
		return err
	}
	candidates, unmeasured, err := composition.EnumerateCompositionCandidates(
		index, *target, measured.Measurements, limit,
	)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(candidates); err != nil {
		return err
	}
	for _, descriptor := range unmeasured {
		fmt.Printf("unmeasured %s %s\n", descriptor.Model, descriptor.Name)
	}
	return nil
}
