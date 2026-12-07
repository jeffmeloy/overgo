//overgo:runtime-inputs caller

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// taskContractSpec is one operator-authored agent task contract.
type taskContractSpec struct {
	Contract recipe.AgentTaskContract `json:"contract"`
}

// publishTaskContract mints and commits one agent task contract; the
// contract is the delegation ceiling every invocation must name.
func publishTaskContract(root, specPath string, output io.Writer) error {
	var spec taskContractSpec
	if err := jsonfile.DecodeStrict(specPath, &spec); err != nil {
		return err
	}
	contract, err := recipe.NewAgentTaskContract(spec.Contract)
	if err != nil {
		return err
	}
	return commitDocument(root, "loop/agent-task/"+contract.ID.String(), contract, output,
		fmt.Sprintf("published agent task contract %s\n", contract.ID))
}

// delegationSpec is one operator-authored delegated agent invocation.
type delegationSpec struct {
	Invocation recipe.DelegatedAgentInvocation `json:"invocation"`
}

// publishDelegation mints and commits one delegated agent invocation: the
// exact worker, grant, scheduler, catalog, and model a delegated session
// runs under.
func publishDelegation(root, specPath string, output io.Writer) error {
	var spec delegationSpec
	if err := jsonfile.DecodeStrict(specPath, &spec); err != nil {
		return err
	}
	invocation, err := recipe.NewDelegatedAgentInvocation(spec.Invocation)
	if err != nil {
		return err
	}
	return commitDocument(root, "loop/delegation/"+invocation.ID.String(), invocation, output,
		fmt.Sprintf("published delegated invocation %s\n", invocation.ID))
}

// efficiencyTraceSpec is one measured interaction-work record.
type efficiencyTraceSpec struct {
	Trace runrecord.EfficiencyTrace `json:"trace"`
}

// publishEfficiencyTrace mints and commits one efficiency trace: the exact
// work one representative task cost on one surface, bound to the completed
// result and its evidence so a reduction can never take credit for doing
// less of the task.
func publishEfficiencyTrace(root, specPath string, output io.Writer) error {
	var spec efficiencyTraceSpec
	if err := jsonfile.DecodeStrict(specPath, &spec); err != nil {
		return err
	}
	trace, err := runrecord.NewEfficiencyTrace(spec.Trace)
	if err != nil {
		return err
	}
	store, err := overgodb.Open(root)
	if err != nil {
		return err
	}
	defer store.Close()
	content, err := trace.Content()
	if err != nil {
		return err
	}
	if _, err := artifact.CommitBatch(context.Background(), store, artifact.Batch{
		Key:       "loop/efficiency-trace/" + trace.ID.String(),
		Artifacts: []artifact.Descriptor{content.Descriptor},
		Contents:  []artifact.Content{content},
	}); err != nil {
		return err
	}
	_, err = fmt.Fprintf(output, "published efficiency trace %s\n", trace.ID)
	return err
}

// commitDocument commits one content-addressed document with its lineage.
func commitDocument(root, key string, document interface {
	Content() (artifact.Content, error)
	Lineage() []artifact.Lineage
}, output io.Writer, message string) error {
	store, err := overgodb.Open(root)
	if err != nil {
		return err
	}
	defer store.Close()
	content, err := document.Content()
	if err != nil {
		return err
	}
	if _, err := artifact.CommitBatch(context.Background(), store, artifact.Batch{
		Key:       key,
		Artifacts: []artifact.Descriptor{content.Descriptor},
		Contents:  []artifact.Content{content},
		Lineage:   document.Lineage(),
	}); err != nil {
		return err
	}
	_, err = fmt.Fprint(output, message)
	return err
}

// moeCoverageSpec is one indexed router-observation evidence read; a
// summary identity additionally resolves its exact chunk.
type moeCoverageSpec struct {
	Query   runrecord.MoERouterObservationQuery `json:"query"`
	Summary artifact.ID                         `json:"summary,omitzero"`
}

// queryMoECoverage runs one auditable indexed read over MoE router
// observation evidence, optionally resolving one summary's raw chunk.
func queryMoECoverage(root, specPath string, output io.Writer) error {
	var spec moeCoverageSpec
	if err := jsonfile.DecodeStrict(specPath, &spec); err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(root)
	if err != nil {
		return err
	}
	defer store.Close()
	ctx := context.Background()
	result, err := runrecord.QueryMoERouterObservationCoverage(ctx, store, spec.Query)
	if err != nil {
		return err
	}
	payload := struct {
		Result runrecord.MoERouterObservationQueryResult `json:"result"`
		Chunk  *runrecord.MoERouterObservationChunk      `json:"chunk,omitempty"`
	}{Result: result}
	if spec.Summary.Valid() {
		_, chunk, err := runrecord.RequireMoERouterObservationCoverage(ctx, store, spec.Summary)
		if err != nil {
			return err
		}
		payload.Chunk = &chunk
	}
	encoded, err := json.MarshalIndent(payload, "", " ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(output, "%s\n", encoded)
	return err
}

// resourceLanesSpec declares the compared workload lanes.
type resourceLanesSpec struct {
	Lanes []runrecord.ResourceFitnessLane `json:"lanes"`
}

// resourceRunsSpec names two committed runs whose resource observation
// streams form one lane: the baseline and the candidate of a
// no-regression judgment over the metrics the operator requires.
type resourceRunsSpec struct {
	Name        string      `json:"name"`
	BaselineRun artifact.ID `json:"baseline_run"`
	// RepeatRuns are further runs of the baseline work under the identical
	// protocol; their spread against the baseline is the lane's measured
	// noise envelope.
	RepeatRuns      []artifact.ID              `json:"repeat_runs,omitempty"`
	CandidateRun    artifact.ID                `json:"candidate_run"`
	RequiredMetrics []runrecord.ResourceMetric `json:"required_metrics"`
}

// compareResourceRuns judges two runs through the resource no-regression
// owner: each run's committed observation stream is loaded at its current
// head and the lane replays through CompareResourceFitness, which refuses
// any candidate increase on a required metric. The typed comparison, or
// the exact refusal, is the verdict.
func compareResourceRuns(root, specPath string, output io.Writer) error {
	var spec resourceRunsSpec
	if err := jsonfile.DecodeStrict(specPath, &spec); err != nil {
		return err
	}
	if spec.Name == "" || !spec.BaselineRun.Valid() || !spec.CandidateRun.Valid() || len(spec.RequiredMetrics) == 0 {
		return errors.New("loop: resource run comparison requires a lane name, two runs, and required metrics")
	}
	store, err := overgodb.OpenReadOnly(root)
	if err != nil {
		return err
	}
	defer store.Close()
	ctx := context.Background()
	runs := append([]artifact.ID{spec.BaselineRun}, spec.RepeatRuns...)
	runs = append(runs, spec.CandidateRun)
	streams := make([]runrecord.ObservationStream, 0, len(runs))
	for _, run := range runs {
		// The complete stream: every chunk the run committed, whatever
		// its size, is the evidence under judgment.
		stream, found, err := runrecord.LoadObservationStream(ctx, store, run, runrecord.ObservationStreamBounds{
			MaxChunks: math.MaxInt, MaxRawBytes: math.MaxUint64,
		})
		if err != nil {
			return err
		}
		if !found {
			return fmt.Errorf("loop: run %s committed no resource observations", run)
		}
		streams = append(streams, stream)
	}
	comparison, err := runrecord.CompareResourceFitness(ctx, store, []runrecord.ResourceFitnessLane{{
		Name: spec.Name, RequiredMetrics: spec.RequiredMetrics,
		Baseline: streams[0], Repeats: streams[1 : len(streams)-1], Candidate: streams[len(streams)-1],
	}})
	if err != nil {
		return err
	}
	encoded, err := json.MarshalIndent(comparison, "", " ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(output, "%s\n", encoded)
	return err
}

// compareResourceLanes replays a resource no-regression proof over every
// declared lane and prints the typed comparison.
func compareResourceLanes(root, specPath string, output io.Writer) error {
	var spec resourceLanesSpec
	if err := jsonfile.DecodeStrict(specPath, &spec); err != nil {
		return err
	}
	if len(spec.Lanes) == 0 {
		return errors.New("loop: resource comparison requires at least one lane")
	}
	store, err := overgodb.OpenReadOnly(root)
	if err != nil {
		return err
	}
	defer store.Close()
	comparison, err := runrecord.CompareResourceFitness(context.Background(), store, spec.Lanes)
	if err != nil {
		return err
	}
	encoded, err := json.MarshalIndent(comparison, "", " ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(output, "%s\n", encoded)
	return err
}
