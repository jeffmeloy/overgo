//overgo:runtime-inputs caller

package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/optimizer"
	"overgo/internal/overgodb"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/tabularicl"
	"overgo/internal/tensor/dtype"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// stepperRanOnHost reports whether the optimizer stepper ran on the host CPU
// rather than a CUDA device: the CUDA device stepper keeps native F32 momentum
// whereas the host stepper keeps F64 momentum.
func stepperRanOnHost(state optimizer.State) bool {
	return len(state.MomentumF32) == 0
}

// tableObjectiveTasks names the head a table-prediction objective trains by
// the metric its verdict declares: label accuracy only a classification head
// answers, squared error only a regression head.
var tableObjectiveTasks = map[trainingprogram.EvaluationMetric]string{
	trainingprogram.MetricTableAccuracy: tabularicl.TaskClassification,
	trainingprogram.MetricTableMSE:      tabularicl.TaskRegression,
}

// trainTabular is the tabular route: fine-tuning the decoder of the TabFM
// head its registered table-prediction objective's metric names, and
// publishing the objective's held-out verdict and the trained checkpoint.
func trainTabular(ctx context.Context, flags *flag.FlagSet, args []string) error {
	model := flags.String("model", "", "TabFM model directory")
	objectiveAlias := flags.String("objective", "", "registered table-prediction objective alias: train on its training membership, one request JSON per dataset file, and judge on its held-out one")
	steps := clioptions.IntOverride(flags, "steps", "required decoder update steps")
	out := flags.String("out", "", "directory the trained decoder's checkpoint publishes to")
	recipeText := flags.String("recipe", "", "training recipe artifact ID to train under; omitted trains under the objective's own")
	proof := flags.Bool("proof", false, "re-verify the recipe by the training run alone, judging no head and publishing no held-out verdict")
	loadFiles := flags.Bool("load-files", false, "print, as JSON, each file the training load reads and its size (runrecord.WriteLoadFiles), as recipe load-files does a serving load's, and train nothing")
	if err := flags.Parse(args); err != nil {
		return err
	}
	// Listing the load's files proves and trains nothing, so a -proof among the arguments it is given asks nothing of it.
	if !*loadFiles {
		if err := provable(*proof); err != nil {
			return err
		}
	}
	if *model == "" || *objectiveAlias == "" || *out == "" || *steps <= 0 {
		return fmt.Errorf("%s: model, objective, out, and positive steps required", flags.Name())
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	if *loadFiles {
		return tableLoadFiles(ctx, roots, *objectiveAlias, *model)
	}
	var recipeID artifact.ID
	if *recipeText != "" {
		var err error
		if recipeID, err = artifact.ParseID(*recipeText); err != nil {
			return fmt.Errorf("training recipe: %w", err)
		}
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	result, err := trainTableObjective(ctx, store, *objectiveAlias, *model, *out, *steps, recipeID, *proof)
	if err != nil {
		return err
	}
	if *proof {
		return reportProof(os.Stdout, result)
	}
	return reportJudged(ctx, store, os.Stdout, result)
}

// trainTableObjective fine-tunes the TabFM head a registered
// table-prediction objective's metric names and publishes its held-out
// verdict and the trained decoder's checkpoint at out: each record of the
// objective's registered dataset is one request file, the head trains only
// on the training membership's requests, and the base and trained heads are
// judged on the held-out requests' query rows. It trains under recipeID, or
// under the objective's own recipe when that is zero, and a proof run trains
// and judges nothing. The session records, as its load, the time from here to
// the first update: the head, the requests and the trainer.
func trainTableObjective(ctx context.Context, store *overgodb.Store, alias, model, out string, steps int, recipeID artifact.ID, proof bool) (_ trainingworkflow.HeldoutResult, err error) {
	loadStarted := time.Now()
	objective, task, headDir, err := tableHead(ctx, store, alias, model)
	if err != nil {
		return trainingworkflow.HeldoutResult{}, err
	}
	head, err := tabularicl.LoadHead(headDir)
	if err != nil {
		return trainingworkflow.HeldoutResult{}, err
	}
	if head.Dims.IsClassifier != (task == tabularicl.TaskClassification) {
		return trainingworkflow.HeldoutResult{}, fmt.Errorf("table metric %q judges a %s head; %s is not one", objective.Metric, task, headDir)
	}
	requests, data, err := objectiveRequests(ctx, store, objective, task)
	if err != nil {
		return trainingworkflow.HeldoutResult{}, err
	}
	weights, err := trainingworkflow.IdentifyModelWeights(headDir)
	if err != nil {
		return trainingworkflow.HeldoutResult{}, err
	}
	plan, err := probeSession(trainingprogram.ObjectiveTablePrediction, steps, head.TrainableParameterCount(), 0)
	if err != nil {
		return trainingworkflow.HeldoutResult{}, err
	}
	trainer, err := tabularicl.NewTrainer(head, plan.Optimizer())
	if err != nil {
		return trainingworkflow.HeldoutResult{}, err
	}
	defer func() { err = errors.Join(err, trainer.Close()) }()
	heldout := tableInputs(requests, trainer.Prepare, true)
	return trainingworkflow.RunHeldout(ctx, store, trainingworkflow.HeldoutRun{
		// Record whether the optimizer stepper ran on the host CPU or on the
		// CUDA device from the stepper's own state, never from runtime.GOOS.
		Alias: alias, ModelPath: weights, Recipe: recipeID, Data: data, Host: stepperRanOnHost(trainer.Snapshot()),
		Load: time.Since(loadStarted), Proof: proof,
		Protocol: func(ordered []trainingworkflow.HeldoutExample) (artifact.ID, error) {
			tables := make([]tabularicl.Request, len(ordered))
			for i, example := range ordered {
				tables[i] = requests[example.Record]
			}
			return artifact.JSONID(artifact.KindProfile, tables)
		},
		Train: func(ctx context.Context, recipeID artifact.ID, shown []trainingworkflow.HeldoutExample) (trainingprogram.Checkpoint, error) {
			if err := trainTable(ctx, trainer, requests, shown, plan.Updates()); err != nil {
				return trainingprogram.Checkpoint{}, err
			}
			// Each update consumed one training request.
			return publishTrained(ctx, store, recipeID, out, trainer, trainingdata.StreamState{Identity: data.Training, Position: uint64(plan.Updates())}, proof)
		},
		Predict: func(example trainingworkflow.HeldoutExample) (trainingworkflow.HeldoutPrediction, error) {
			table, err := heldout(example.Record)
			if err != nil {
				return trainingworkflow.HeldoutPrediction{}, err
			}
			return predictQueryRows(head, requests[example.Record], table.Predict()), nil
		},
	})
}

// tableHead is the registered table-prediction objective alias names, the TabFM head its metric names, and that head's
// folder under the model's.
func tableHead(ctx context.Context, store *overgodb.Store, alias, model string) (trainingprogram.ObjectiveDocument, string, string, error) {
	objective, err := trainingworkflow.LoadObjectiveAlias(ctx, store, alias)
	if err != nil {
		return trainingprogram.ObjectiveDocument{}, "", "", err
	}
	task, found := tableObjectiveTasks[objective.Metric]
	if objective.Kind != trainingprogram.ObjectiveTablePrediction || !found {
		return trainingprogram.ObjectiveDocument{}, "", "", fmt.Errorf("objective %q trains %q judged by %q, which no TabFM head answers", alias, objective.Kind, objective.Metric)
	}
	return objective, task, filepath.Join(model, task), nil
}

// tableLoadFiles prints the files the tabular route's training load reads (runrecord.WriteLoadFiles): those the head
// the objective's metric names is loaded from (tabularicl.LoadHead, safetensors.SourceFiles). A training load drops
// none of them, so a restoration control records how much of them is resident at its start. It loads no head and
// reads the store's objective alone.
func tableLoadFiles(ctx context.Context, roots dataroot.Roots, alias, model string) error {
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	_, _, headDir, err := tableHead(ctx, store, alias, model)
	if err = errors.Join(err, store.Close()); err != nil {
		return err
	}
	files, err := safetensors.SourceFiles(headDir)
	if err != nil {
		return err
	}
	return runrecord.WriteLoadFiles(os.Stdout, files...)
}

// objectiveRequests reads both of the objective's memberships as request
// documents and keys each by its record: the example's target is every query
// row's class or value.
func objectiveRequests(ctx context.Context, store *overgodb.Store, objective trainingprogram.ObjectiveDocument, task string) (map[string]tabularicl.Request, trainingworkflow.ObjectiveData, error) {
	requests := map[string]tabularicl.Request{}
	data, err := trainingworkflow.ObjectiveExamples(ctx, store, objective, []byte("overgo/tabular-request/json/v1"), recipecontract.ModalityTable,
		trainingdata.Passthrough(trainingdata.RoleInput, recipecontract.ModalityTable, "json"),
		func(example trainingdata.Example) (trainingworkflow.HeldoutExample, error) {
			var request tabularicl.Request
			if len(example.Values) != 1 || json.Unmarshal(example.Values[0].Data, &request) != nil {
				return trainingworkflow.HeldoutExample{}, errors.New("not one request document")
			}
			if err := tabularicl.ValidateRequest(request); err != nil || request.Task != task {
				return trainingworkflow.HeldoutExample{}, fmt.Errorf("not a valid %s request: %v", task, err)
			}
			requests[example.ID] = request
			return trainingworkflow.HeldoutExample{Target: dtype.ConvertSlice[float64](request.Y[request.TrainRows:])}, nil
		})
	return requests, data, err
}

// tableInputs prepares only records the objective visits. Each membership
// has its own cache for one trainer. Held-out labels never reach it.
func tableInputs(requests map[string]tabularicl.Request, prepare func(tabularicl.Request) (*tabularicl.PreparedTable, error), heldout bool) func(string) (*tabularicl.PreparedTable, error) {
	cache := make(map[string]*tabularicl.PreparedTable)
	return func(record string) (*tabularicl.PreparedTable, error) {
		if table := cache[record]; table != nil {
			return table, nil
		}
		request, ok := requests[record]
		if !ok {
			return nil, fmt.Errorf("no table for record %q", record)
		}
		if heldout {
			request.Y = slices.Clone(request.Y)
			clear(request.Y[request.TrainRows:])
		}
		table, err := prepare(request)
		if err != nil {
			return nil, err
		}
		cache[record] = table
		return table, nil
	}
}

// trainTable takes updates optimizer steps over the training requests in
// turn until ctx ends, refusing a step whose loss is not finite.
func trainTable(ctx context.Context, trainer *tabularicl.Trainer, requests map[string]tabularicl.Request, shown []trainingworkflow.HeldoutExample, updates int) error {
	if len(shown) == 0 {
		return errors.New("the training membership holds no requests")
	}
	repeated := tableInputs(requests, trainer.Prepare, false)
	for step := range updates {
		if err := ctx.Err(); err != nil {
			return err
		}
		index := step % len(shown)
		record := shown[index].Record
		if err := trainingworkflow.ReadObjective(ctx, record); err != nil {
			return err
		}
		var result tabularicl.TrainStepResult
		var err error
		if index+len(shown) < updates {
			table, prepareErr := repeated(record)
			if prepareErr != nil {
				return prepareErr
			}
			result, err = table.Step()
		} else {
			result, err = trainer.Step(requests[record])
		}
		if err != nil {
			return err
		}
		if !checked.Finite64(result.Loss) {
			return fmt.Errorf("step %d loss is non-finite", step+1)
		}
		fmt.Printf("step %d/%d: loss=%.6f\n", step+1, updates, result.Loss)
	}
	return nil
}

// predictQueryRows answers a request's query rows: a classification head
// with each row's most likely class, a regression head with each row's one
// emitted value. The query rows' own targets are hidden from the head, which
// reads only the context rows' targets.
func predictQueryRows(head *tabularicl.Head, request tabularicl.Request, outputs []float32) trainingworkflow.HeldoutPrediction {
	width := head.Dims.OutDim
	values := make([]float64, 0, request.Rows-request.TrainRows)
	for row := request.TrainRows; row < request.Rows; row++ {
		scores := outputs[row*width : (row+1)*width]
		value := float64(scores[0])
		if head.Dims.IsClassifier {
			value = float64(slices.Index(scores, slices.Max(scores)))
		}
		values = append(values, value)
	}
	return trainingworkflow.HeldoutPrediction{Values: values}
}
