package trainingworkflow

import (
	"context"
	"errors"
	"fmt"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
)

// HeldoutExample is one dataset record a model trains on or is judged on:
// its input, and its target values, label or accepted answers.
type HeldoutExample struct {
	// Record is the dataset record the example was read from; the runner
	// sets it before handing the example to Train or Predict.
	Record  string
	Input   []float64
	Target  []float64
	Label   string
	Answers []string
}

// HeldoutPrediction is a model's answer for one example: values, a label,
// or generated text.
type HeldoutPrediction struct {
	Values []float64
	Label  string
	Text   string
}

// HeldoutRun trains a model under a registered objective and judges it on
// the objective's held-out split. Data holds every record of both
// memberships as ObjectiveExamples read them; Train sees only the training
// records, and the recipe the session trains them under, and returns the
// checkpoint the trained model published; Predict answers the held-out
// records before training unless the exact base answers are retained,
// and always after training.
type HeldoutRun struct {
	Alias     string
	ModelPath string
	// Recipe selects exact authority; zero uses the objective's bootstrapped recipe.
	Recipe  artifact.ID
	Data    ObjectiveData
	Train   func(ctx context.Context, recipe artifact.ID, shown []HeldoutExample) (trainingprogram.Checkpoint, error)
	Predict func(HeldoutExample) (HeldoutPrediction, error)
	// Protocol identifies the deterministic predictor's settings, seeds
	// and any inputs beyond the ordered examples. Without it an opaque
	// callback always runs both passes.
	Protocol func([]HeldoutExample) (artifact.ID, error)
	// Load is how long the caller took to load what the run trains. It
	// loads before the run, whose untrained model answers the held-out
	// records first, so the session records the wall as its load phase
	// though its own wall begins at training.
	Load time.Duration
	// Host records the training session as host execution.
	Host bool
	// Proof re-verifies the recipe by the training run alone: neither model
	// is scored and no verdict publishes, so the newest verdict, which the
	// recipe's held-out quality reads, stays a full run's.
	Proof bool
}

// HeldoutResult names what a held-out run published: the session
// observation, the trained checkpoint, the view, plan, both reports and the
// verdict.
type HeldoutResult struct {
	Shared                                                         int
	Observation, Trained, View, Plan, Baseline, Candidate, Verdict artifact.ID
	// Samples is the document of generations a sampled run published, and is
	// zero for a run that did not sample.
	Samples artifact.ID
	// Passed is a strict gain its cases support, which Gain reads either way.
	Passed bool
	Gain   evaluation.HeldoutGain
	Passes evaluation.HeldoutPasses
	// Reads is how many trained candidates the held-out membership has answered, this one among them.
	Reads uint64
	// Skipped is the conversations a conversation run left out because the model's
	// template or tokenizer cannot cut them into the stretches it learns, which the
	// verdict was not judged on and the model was not trained on.
	Skipped []SkippedConversation
}

// ObjectiveData is what a run reads of an objective's dataset through one
// processor: the example of each record of both memberships, keyed by
// record, and each membership's materialized identity. Training is the
// stream a checkpoint records its position in; Heldout is the exact
// evaluation inputs a held-out verdict binds.
type ObjectiveData struct {
	source, seal      artifact.ID
	items             map[string][]TrainingItem
	Examples          map[string]HeldoutExample
	Training, Heldout artifact.ID
	// Order is the training records as a seeded stream read them, the order
	// a run then trains them in; nil trains them in membership order.
	Order []string
}

// LoadObjectiveAlias loads the objective an alias names, refusing an alias
// the store does not bind.
func LoadObjectiveAlias(ctx context.Context, reader artifact.Reader, alias string) (trainingprogram.ObjectiveDocument, error) {
	id, bound, err := reader.ResolveAlias(ctx, alias)
	if err != nil {
		return trainingprogram.ObjectiveDocument{}, err
	}
	if !bound {
		return trainingprogram.ObjectiveDocument{}, fmt.Errorf("training workflow: objective alias %q is absent", alias)
	}
	return trainingprogram.LoadObjective(ctx, reader, id)
}

// RunHeldout trains through run.Train on the objective's training
// membership, records the training session, scores the base and trained
// model on its held-out membership, and publishes the view, plan, both
// reports and the verdict, which binds the checkpoint training published
// and the held-out inputs both models read. Every held-out record must have
// an example: a view that skipped some would judge a chosen subset. A proof
// run stops once training records its session, and verifies the recipe on
// the session and the checkpoint alone, as the dense workflow does.
func RunHeldout(ctx context.Context, store *overgodb.Store, run HeldoutRun) (HeldoutResult, error) {
	modelID, objective, session, err := resolveHeldoutAuthority(ctx, store, run.ModelPath, run.Alias, run.Recipe)
	if err != nil {
		return HeldoutResult{}, err
	}
	return runHeldout(ctx, store, run, modelID, objective, session)
}

// resolveHeldoutAuthority resolves one model, objective alias and exact recipe before execution.
func resolveHeldoutAuthority(ctx context.Context, store *overgodb.Store, modelPath, alias string, recipeID artifact.ID) (artifact.ID, trainingprogram.ObjectiveDocument, SessionAuthority, error) {
	objective, err := LoadObjectiveAlias(ctx, store, alias)
	if err != nil {
		return artifact.ID{}, objective, SessionAuthority{}, err
	}
	modelID, err := identifyAndRecordWeights(ctx, store, modelPath)
	if err != nil {
		return modelID, objective, SessionAuthority{}, err
	}
	if !recipeID.Valid() {
		if recipeID, err = BootstrapObjectiveForModel(ctx, store, modelID, objective); err != nil {
			return modelID, objective, SessionAuthority{}, err
		}
	}
	session, err := ResolveSessionAuthority(ctx, store, modelID, recipeID)
	if err != nil {
		return modelID, objective, session, err
	}
	if bound, found := session.Program.Definition().PrimaryDependency(recipe.DependencyObjective); !found || bound != objective.ID {
		return modelID, objective, session, errors.New("training workflow: selected recipe objective differs from the registered objective")
	}
	return modelID, objective, session, nil
}

// runHeldout uses authority fixed before model execution, without re-resolving a mutable alias.
func runHeldout(ctx context.Context, store *overgodb.Store, run HeldoutRun, modelID artifact.ID, objective trainingprogram.ObjectiveDocument, session SessionAuthority) (HeldoutResult, error) {
	recipeID := session.Program.Definition().ID
	training, heldout, err := objectiveMemberships(ctx, store, objective)
	if err != nil {
		return HeldoutResult{}, err
	}
	if !run.Proof {
		if err := evaluation.CheckHeldoutDesign(heldout, objective.HeldoutRecords); err != nil {
			return HeldoutResult{}, err
		}
	}
	trainingExamples, err := membershipExamples(training, run.Data)
	if err != nil {
		return HeldoutResult{}, err
	}
	view, err := evaluation.CompileSFTEvaluationView(objective, training, heldout)
	if err != nil {
		return HeldoutResult{}, err
	}
	cases := make([]evaluation.HeldoutCase, len(view.Records))
	ordered := make([]HeldoutExample, len(view.Records))
	for i, record := range view.Records {
		example, found := run.Data.Examples[record.ID]
		if !found {
			return HeldoutResult{}, fmt.Errorf("training workflow: held-out record %q has no example", record.ID)
		}
		example.Record = record.ID
		ordered[i] = example
		cases[i] = evaluation.HeldoutCase{Record: record.ID, Values: example.Target, Label: example.Label, Answers: example.Answers}
	}
	shared, err := run.Data.checkInputs(session, trainingExamples, heldout)
	if err != nil {
		return HeldoutResult{}, err
	}
	plan, err := evaluation.CompileHeldoutPlan(objective, view, cases)
	if err != nil {
		return HeldoutResult{}, err
	}
	var baseline evaluation.HeldoutReport
	judgment := evaluation.HeldoutTraining{Model: modelID, Inputs: run.Data.Heldout}
	predict := func() (evaluation.HeldoutReport, error) { return predictHeldout(plan, ordered, run) }
	if !run.Proof {
		baseline, err = scoreHeldoutBase(ctx, store, objective, plan, recipeID, &judgment, func() (artifact.ID, error) {
			if run.Protocol == nil {
				return artifact.ID{}, nil
			}
			protocol, err := run.Protocol(ordered)
			if err != nil || protocol.Kind() != artifact.KindProfile {
				return artifact.ID{}, err
			}
			return artifact.JSONID(artifact.KindProfile, struct {
				Protocol artifact.ID
				Examples []HeldoutExample
			}{protocol, ordered})
		}, predict)
		if err != nil {
			return HeldoutResult{}, err
		}
	}
	observer, err := NewObserver(store, run.Host)
	if err != nil {
		return HeldoutResult{}, err
	}
	if err := observer.Admit(ctx, modelID, recipeID); err != nil {
		return HeldoutResult{}, err
	}
	observer.Phase(runrecord.PhaseLoad, run.Load)
	trained, trainErr := run.Train(context.WithValue(ctx, objectiveReadKey{}, session.use), recipeID, trainingExamples)
	// A cancelled run's outcome records too.
	observation, err := observer.Finish(context.WithoutCancel(ctx), modelID, recipeID, trainErr, uint64(len(trainingExamples)))
	if err := errors.Join(trainErr, err); err != nil {
		return HeldoutResult{}, err
	}
	if err := session.RecordInputs(ctx, store, trained, nil); err != nil {
		return HeldoutResult{}, err
	}
	if run.Proof {
		return HeldoutResult{Observation: observation, Trained: trained.ID()}, observer.Verify(ctx, recipeID, observation, trained.ID())
	}
	reads, err := evaluation.ChargeHeldoutRead(ctx, store, objective, heldout.ID, trained.ID())
	if err != nil {
		return HeldoutResult{}, err
	}
	start := time.Now()
	candidate, err := predict()
	judgment.Passes.CandidateNS = uint64(time.Since(start))
	if err != nil {
		return HeldoutResult{}, err
	}
	judgment.Observation, judgment.Trained = observation, trained
	result, err := publishHeldout(ctx, store, objective, view, plan, baseline, candidate, judgment)
	if err != nil {
		return HeldoutResult{}, err
	}
	result.Reads, result.Shared = reads, shared
	return result, observer.Verify(ctx, recipeID, observation, trained.ID(), result.Verdict)
}

// scoreHeldoutBase binds the scorer independently of training order, updates
// and checkpoint. An unnamed revision or protocol earns no reuse credit.
func scoreHeldoutBase(ctx context.Context, store artifact.Reader, objective trainingprogram.ObjectiveDocument, plan evaluation.HeldoutPlan,
	recipeID artifact.ID, training *evaluation.HeldoutTraining, protocol func() (artifact.ID, error), score func() (evaluation.HeldoutReport, error),
) (evaluation.HeldoutReport, error) {
	start := time.Now()
	defer func() { training.Passes.BaseNS = uint64(time.Since(start)) }()
	inputs, err := protocol()
	if err != nil {
		return evaluation.HeldoutReport{}, err
	}
	if !inputs.Valid() {
		return score()
	}
	commit, err := executableCodeCommit(ctx)
	if err != nil {
		return score()
	}
	code, err := runrecord.NewCodeRevision(commit)
	if err != nil {
		return score()
	}
	host, err := runrecord.CurrentEnvironment("cpu", "host")
	if err != nil {
		return evaluation.HeldoutReport{}, err
	}
	training.Passes.Comparison, err = artifact.JSONID(artifact.KindProfile, struct {
		Model, Recipe, Objective, Plan, Stream, Protocol, Code, Host artifact.ID
	}{training.Model, recipeID, objective.ID, plan.ID(), training.Inputs, inputs, code.ID, host.ID})
	if err != nil {
		return evaluation.HeldoutReport{}, err
	}
	base, source, err := evaluation.ReuseHeldoutBase(ctx, store, objective, plan, *training)
	if err != nil || source.Valid() {
		training.Passes.BaseSource = source
		return base, err
	}
	return score()
}

// publishHeldout judges the base and trained models' reports on the
// objective's held-out view and publishes the view, plan, both reports and
// the verdict as one batch.
func publishHeldout(
	ctx context.Context,
	store artifact.Repository,
	objective trainingprogram.ObjectiveDocument,
	view evaluation.SFTEvaluationView,
	plan evaluation.HeldoutPlan,
	baseline, candidate evaluation.HeldoutReport,
	training evaluation.HeldoutTraining,
) (HeldoutResult, error) {
	// A report is named by what it holds, so models that answer every held-out
	// record alike share one, and a verdict cannot judge a report against itself.
	if baseline.ID() == candidate.ID() {
		return HeldoutResult{}, errors.New("training workflow: the trained model answers every held-out record exactly as the base model does, so there is nothing to judge between them: train for more steps or on more data; the trained model is saved")
	}
	verdict, err := evaluation.JudgeHeldout(objective, view, plan, baseline, candidate, training)
	if err != nil {
		return HeldoutResult{}, err
	}
	batch, err := evaluation.HeldoutBatch(view, plan, baseline, candidate, verdict)
	if err != nil {
		return HeldoutResult{}, err
	}
	if _, err := artifact.Publish(ctx, store, batch); err != nil {
		return HeldoutResult{}, err
	}
	gain := verdict.ReadGain(baseline, candidate)
	return HeldoutResult{
		Observation: training.Observation, Trained: training.Trained.ID(), View: view.ID, Plan: plan.ID(), Passes: training.Passes,
		Baseline: baseline.ID(), Candidate: candidate.ID(), Verdict: verdict.ID, Passed: verdict.Passed && gain.Supported, Gain: gain,
	}, nil
}

// objectiveMemberships loads the objective's training membership and the
// held-out membership its published split pairs it with.
func objectiveMemberships(ctx context.Context, reader artifact.Reader, objective trainingprogram.ObjectiveDocument) (dataset.Membership, dataset.Membership, error) {
	training, found, err := dataset.LoadMembership(ctx, reader, objective.Split)
	if err != nil {
		return dataset.Membership{}, dataset.Membership{}, err
	}
	if !found {
		return dataset.Membership{}, dataset.Membership{}, fmt.Errorf("training workflow: objective %q names no committed training membership", objective.Name)
	}
	heldout, err := dataset.SplitPartner(ctx, reader, training.ID)
	if err != nil {
		return dataset.Membership{}, dataset.Membership{}, fmt.Errorf("training workflow: objective %q: %w", objective.Name, err)
	}
	return training, heldout, nil
}

// ObjectiveExamples materializes both of the objective's memberships through
// the one process the processor profile names, serving modality to itself,
// and decodes each processed record into its example.
func ObjectiveExamples(ctx context.Context, reader artifact.Reader, objective trainingprogram.ObjectiveDocument, profile []byte, modality recipecontract.Modality, process trainingdata.Processor, decode func(trainingdata.Example) (HeldoutExample, error)) (ObjectiveData, error) {
	return seededObjectiveExamples(ctx, reader, objective, 0, profile, modality, process, decode)
}

// seededObjectiveExamples is ObjectiveExamples with the training membership
// read in the order a seed draws: a seed that is not zero shuffles the
// training stream by it, as the training data path shuffles any stream, and
// the data returns that order for the run to train in. The training stream's
// identity then names the seed. The held-out membership is read the same way
// whatever the seed, so every run of an objective is judged on the same
// inputs.
func seededObjectiveExamples(ctx context.Context, reader artifact.Reader, objective trainingprogram.ObjectiveDocument, seed uint64, profile []byte, modality recipecontract.Modality, process trainingdata.Processor, decode func(trainingdata.Example) (HeldoutExample, error)) (ObjectiveData, error) {
	training, heldout, err := objectiveMemberships(ctx, reader, objective)
	if err != nil {
		return ObjectiveData{}, err
	}
	processor, err := artifact.IdentifyBytes(artifact.KindProfile, profile)
	if err != nil {
		return ObjectiveData{}, err
	}
	modalities := []recipecontract.Modality{modality}
	data := ObjectiveData{Examples: map[string]HeldoutExample{}, items: map[string][]TrainingItem{}, source: objective.Dataset}
	if render, ok := ctx.Value(renderingKey{}).(rendering); ok && render.rendered == objective.Dataset {
		for n, items := range render.items {
			data.items[dataset.RecordID(objective.Dataset, dataset.InventoryAssetName, uint64(n))] = items
		}
	}
	for _, membership := range []dataset.Membership{training, heldout} {
		shuffled := seed != 0 && membership.ID == training.ID
		authority := trainingdata.Authority{
			Dataset: objective.Dataset, Split: membership.ID, Processors: []artifact.ID{processor},
			Signature: recipecontract.ModalitySignature{Inputs: modalities, Outputs: modalities},
		}
		if shuffled {
			authority.Seed, authority.Shuffle = seed, true
		}
		materialized, err := trainingdata.Materialize(ctx, reader, authority, []trainingdata.ProcessorBinding{{Artifact: processor, Modalities: modalities, Process: process}})
		if err != nil {
			return ObjectiveData{}, err
		}
		if membership.ID == training.ID {
			data.Training = materialized.Identity()
		} else {
			data.Heldout = materialized.Identity()
		}
		read, err := ReadAll(ctx, materialized)
		closeErr := materialized.Close()
		if err != nil || closeErr != nil {
			return ObjectiveData{}, fmt.Errorf("training workflow: %s membership: %w", membership.Partition, errors.Join(err, closeErr))
		}
		for _, record := range read {
			item, err := exampleItem(ctx, record)
			if err != nil {
				return ObjectiveData{}, err
			}
			data.items[record.ID] = append(data.items[record.ID], item)
			if data.Examples[record.ID], err = decode(record); err != nil {
				return ObjectiveData{}, fmt.Errorf("training workflow: record %s: %w", record.ID, err)
			}
			if shuffled {
				data.Order = append(data.Order, record.ID)
			}
		}
	}
	data.seal, err = data.binding()
	return data, err
}

// membershipExamples is the training membership's examples in the order a
// run trains them: the membership's own, or the data's seeded order, which
// must name each of the membership's records once.
func membershipExamples(membership dataset.Membership, data ObjectiveData) ([]HeldoutExample, error) {
	order := data.Order
	if order == nil {
		for _, record := range membership.Records {
			order = append(order, record.ID)
		}
	}
	members := make(map[string]bool, len(membership.Records))
	for _, record := range membership.Records {
		members[record.ID] = true
	}
	selected := make([]HeldoutExample, 0, len(order))
	for _, id := range order {
		example, found := data.Examples[id]
		if !found {
			return nil, fmt.Errorf("training workflow: training record %q has no example", id)
		}
		if !members[id] {
			return nil, fmt.Errorf("training workflow: the training order names %q, which the training membership does not hold, or names it twice", id)
		}
		delete(members, id)
		example.Record = id
		selected = append(selected, example)
	}
	if len(members) != 0 {
		return nil, fmt.Errorf("training workflow: the training order leaves out %d of the training membership's records", len(members))
	}
	return selected, nil
}

func predictHeldout(plan evaluation.HeldoutPlan, ordered []HeldoutExample, run HeldoutRun) (evaluation.HeldoutReport, error) {
	observations := make([]evaluation.HeldoutObservation, 0, len(ordered))
	for _, example := range ordered {
		prediction, err := run.Predict(example)
		if err != nil {
			return evaluation.HeldoutReport{}, fmt.Errorf("training workflow: held-out record %q: %w", example.Record, err)
		}
		observations = append(observations, evaluation.HeldoutObservation{
			Record: example.Record, Values: prediction.Values, Label: prediction.Label, Text: prediction.Text,
		})
	}
	return plan.Score(observations)
}

// readAllDecodeWorkers decodes a one-time read sequentially: ReadAll serves
// evaluation and small splits, where parallel decode buys nothing.
const readAllDecodeWorkers = 1

// ReadAll reads every record of a materialized dataset once, processed, in
// stream order: the stream cycles epochs, so one batch the size of the
// dataset holds each record exactly once. It suits evaluation and small
// splits; training streams through a trainingdata.Batcher.
func ReadAll(ctx context.Context, materialized *trainingdata.Dataset) ([]trainingdata.Example, error) {
	stream, err := trainingdata.NewStream(materialized, nil)
	if err != nil {
		return nil, err
	}
	records := materialized.Records()
	batcher, err := trainingdata.NewBatcher(stream, trainingdata.BatchPolicy{Examples: records, MicrobatchExamples: records, DecodeWorkers: readAllDecodeWorkers})
	if err != nil {
		return nil, err
	}
	batch, err := batcher.Next(ctx)
	return batch.Examples, err
}
