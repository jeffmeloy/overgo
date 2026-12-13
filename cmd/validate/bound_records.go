package main

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// A benchmark cell is re-acquired every cycle under the protocol of its
// recipe's newest evaluation of its family's suite as the active catalog
// compiles it now (a suite imported again since is another dataset, which no
// older record measured). Evaluate reads each case's answer from the store
// where the code that answers now gave it before, and asks the model the rest.

// benchmarkFamilies are the derived-suite families every inference activation
// owes an accuracy benchmark on, besides the family the scorecard
// compares for it.
var benchmarkFamilies = []string{"mmlu-pro", "bbh", "ifeval"}

// familyProtocols are the protocols a family is read under where it is read under more than one, its headline first:
// MMLU-Pro by lm-eval's leaderboard_mmlu_pro reading, raw completion with the validation split's five demonstrations,
// and beside it through the chat template (the owner, 2026-11-10).
var familyProtocols = sync.OnceValue(func() map[string][]string {
	return map[string][]string{
		"mmlu-pro": {evaluation.PromptingRawCompletion.Label(), evaluation.PromptingChatTemplate.Label()},
	}
})

// validationCells are an activation's cells for one validation: one under each protocol its family is read under, or
// one naming none.
func validationCells(cell ModelValidation) []ModelValidation {
	protocols := familyProtocols()[cell.Validation]
	if len(protocols) == 0 {
		return []ModelValidation{cell}
	}
	cells := make([]ModelValidation, len(protocols))
	for index, protocol := range protocols {
		cells[index] = cell
		cells[index].Protocol = protocol
	}
	return cells
}

// templateFamilies score the answer a model generates to an instruction, which
// means something only through the model's own chat template. A first
// measurement of one runs under it; one of any other family takes the
// raw-completion anchor, the only protocol the catalog names BBH under.
var templateFamilies = []string{"ifeval"}

// benchmarkEvidence is the active catalog compiled without binding a model,
// as the scorecard compiles it, and the store's newest evaluation of each
// recipe and suite under each protocol.
type benchmarkEvidence struct {
	suites   []evaluation.CompiledSuite
	evidence evaluation.EvidenceIndex
}

// readBenchmarkEvidence compiles the active catalog and indexes the
// evaluations of its suites. A catalog that compiles no suite indexes none,
// and each benchmark cell's command meets that refusal.
func readBenchmarkEvidence(ctx context.Context, store *overgodb.Store) benchmarkEvidence {
	suites, _, _ := evaluation.DeriveStoreSuites(ctx, store, evaluation.ListingAuthorities())
	names := map[artifact.ID]string{}
	for _, suite := range suites {
		if descriptor := suite.Descriptor(); descriptor.Dataset.Valid() {
			names[descriptor.Dataset] = descriptor.Source
		}
	}
	return benchmarkEvidence{suites: suites, evidence: evaluation.LatestEvidence(ctx, store, names, 0, nil)}
}

// bind gives a benchmark cell the protocol and cost of its
// recipe's newest evaluation of the family's suite, under the protocol the
// cell names when the scorecard compares it, else under whichever
// protocol ran last. A family no record of its recipe measures yet takes the named protocol
// or its first, runs in full, and is costed by comparable work (comparableCost). The cell is inapplicable when its model
// declares evaluation domains that admit no suite of the family, as
// evaluate's own routing finds.
func (benchmarks benchmarkEvidence) bind(ctx context.Context, store *overgodb.Store, cell ModelValidation) (ModelValidation, error) {
	compiles := func(suite evaluation.CompiledSuite) bool { return ofFamily(suite.Descriptor().Source, cell.Validation) }
	domains := strings.Split(cell.Modality, ",")
	if slices.ContainsFunc(benchmarks.suites, compiles) && !slices.ContainsFunc(evaluation.FilterSuitesForDomains(benchmarks.suites, domains, cell.Modality != ""), compiles) {
		cell.Inapplicable = "the model's declared evaluation domains admit no suite of this benchmark: it declares " + cell.Modality
		return cell, nil
	}
	for _, summary := range benchmarks.evidence.EvaluationsByRecipe[cell.Recipe] {
		if !summary.ExecutionKnown || !ofFamily(summary.Suite, cell.Validation) || cell.Protocol != "" && summary.Prompting != cell.Protocol {
			continue
		}
		var err error
		cell.Protocol = summary.Prompting
		cell.Cost, err = measuredWall(ctx, store, summary.Record)
		return cell, err
	}
	protocol := evaluation.PromptingRawCompletion.Label()
	if slices.Contains(templateFamilies, cell.Validation) {
		protocol = evaluation.PromptingChatTemplate.Label()
	}
	cell.Protocol = cmp.Or(cell.Protocol, protocol)
	var err error
	cell.Cost, err = benchmarks.comparableCost(ctx, store, cell)
	return cell, err
}

// comparableCost is what the records keep of work comparable to a benchmark cell its own recipe never measured: the
// wall of the costliest run among every recipe's newest known evaluation of the cell's family under its protocol. Zero
// when no record matches, which orders the cell after every cell a record costs (unmeasured).
func (benchmarks benchmarkEvidence) comparableCost(ctx context.Context, store *overgodb.Store, cell ModelValidation) (int64, error) {
	var cost int64
	for _, summaries := range benchmarks.evidence.EvaluationsByRecipe {
		at := slices.IndexFunc(summaries, func(summary evaluation.EvalSummary) bool {
			return summary.ExecutionKnown && ofFamily(summary.Suite, cell.Validation) && summary.Prompting == cell.Protocol
		})
		if at < 0 {
			continue
		}
		wall, err := measuredWall(ctx, store, summaries[at].Record)
		if err != nil {
			return 0, err
		}
		cost = max(cost, wall)
	}
	return cost, nil
}

// measuredWall is the wall of the run an evaluation record scored.
func measuredWall(ctx context.Context, store *overgodb.Store, record artifact.ID) (int64, error) {
	evaluated, err := runrecord.RequireEvaluation(ctx, store, record)
	if err != nil {
		return 0, err
	}
	run, err := runrecord.RequireRun(ctx, store, evaluated.Run)
	return int64(run.MeasuredNS), err
}

// ofFamily reports whether a suite, named by its source, is of a benchmark
// family: the catalog names a family's suites by it after the source's root.
func ofFamily(source, family string) bool { return strings.HasSuffix(source, "/"+family) }

// benchmark reports whether a cell is an accuracy benchmark: of an inference
// activation's cells, every one but its guard and serving cell.
func benchmark(cell ModelValidation) bool {
	return cell.Kind == recipe.TaskInference && cell.Validation != guardValidation && cell.Validation != servingValidation
}

// proofCost is the wall of the verified run a proof cell's activation
// accepted, which orders the proofs smallest-first; zero when the active
// recipe is not the selected one or none is accepted, which orders the proof after every cell a record costs
// (unmeasured).
func proofCost(ctx context.Context, store *overgodb.Store, cell ModelValidation) (int64, error) {
	activation, found, err := modelrecipe.ActiveRecord(ctx, store, cell.Model, cell.Kind)
	if err != nil || !found || activation.Definition.ID != cell.Recipe {
		return 0, err
	}
	return int64(activation.Verified.Run.MeasuredNS), nil
}

// bindCells gives each cell, in place, what its re-acquisition takes: a
// benchmark the protocol and cost of its newest evaluation, or
// its exclusion by its model's declared domains; a training or projection
// proof the wall of the run its activation accepted, then the command a
// training recipe keeps and the grounding a projection proof takes, then
// what the files its command is given are (consumedFiles), or, where one
// cannot be judged, why its credit is withheld (Withheld). A read of a record that fails fails the command:
// an unread record is no reason to spend a device re-acquiring blind.
func bindCells(ctx context.Context, root string, store *overgodb.Store, cells []ModelValidation) error {
	return discovery.Remembered(ctx, store, func(memo *discovery.Memo) error {
		return bindOver(ctx, root, store, cells, memo)
	})
}

// bindOver is bindCells with each file judged through memo, which the caller keeps or not (measuredSelection).
func bindOver(ctx context.Context, root string, store *overgodb.Store, cells []ModelValidation, memo *discovery.Memo) error {
	var benchmarks *benchmarkEvidence
	for index, cell := range cells {
		var err error
		switch {
		case benchmark(cell):
			if benchmarks == nil {
				read := readBenchmarkEvidence(ctx, store)
				benchmarks = &read
			}
			cells[index], err = benchmarks.bind(ctx, store, cell)
		case cell.Validation == trainingProof || cell.Validation == projectionProof:
			cells[index].Cost, err = proofCost(ctx, store, cell)
		}
		if err != nil {
			return err
		}
	}
	if err := groundTraining(ctx, store, cells); err != nil {
		return err
	}
	if err := groundProjection(ctx, root, store, cells); err != nil {
		return err
	}
	// Last, since the grounding decides which paths a cell's command is given. Each file is judged through the store's
	// digest memo, kept (discovery.Remembered), so a file whose size and modification time are those an earlier judging
	// read it under, in this phase, an earlier one or an earlier run, is not read again, and one whose are not is. A run's
	// phases had kept the digests they took in the run's record, by path alone: a run's dry selection and its preflight
	// each read every consumed file (230.95 GB in 3m24s at fc0a24612), and a file changed during a run was judged as it
	// was when the run first read it (SQA-756).
	for index, cell := range cells {
		consumed, err := consumedFiles(ctx, store, cell, memo.Identify)
		switch {
		case errors.Is(err, errUnjudged):
			cells[index].Withheld = err.Error()
		case err != nil:
			return err
		}
		cells[index].Consumed = consumed
	}
	return nil
}
