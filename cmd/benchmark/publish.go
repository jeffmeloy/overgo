package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/hfconvert"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// publishBenchmarkEvidence commits the measured result as evidence with
// a capability-measured verification claim, so a benchmark run is a
// store fact under the model's identity instead of terminal output
// that scrolls away. The claim carries the clean verifying commit; a
// dirty worktree refuses, the same discipline every claim path holds.
func publishBenchmarkEvidence(ctx context.Context, result benchmarkResult) error {
	commit, err := runrecord.VerifyingCommit(".")
	if err != nil {
		return err
	}
	model, err := publishedModel(ctx, result.ModelPath)
	if err != nil {
		return err
	}
	claim, evidenceData, evidence, err := benchmarkClaim(result, commit, model)
	if err != nil {
		return err
	}
	record, err := runrecord.NewModelVerification(model, result.ModelName, []runrecord.CapabilityClaim{claim})
	if err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer func() { _ = store.Close() }()
	if err := runrecord.CommitVerificationClaim(ctx, store, record, evidenceData, evidence, result.ModelPath); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "benchmark evidence committed: record=%s model=%s evidence=%s commit=%.12s\n",
		record.ID, model, evidence, commit)
	return nil
}

// publishedModel is the identity of the model a benchmark measured at path: every shard its file declares, as the
// runner's loaded program identifies it. A file's own bytes identify no model, not even a model of one file.
func publishedModel(ctx context.Context, path string) (artifact.ID, error) {
	inventory, err := modelartifact.FromGGUFPath(ctx, path, hfconvert.OpenDirectory)
	return inventory.Manifest.ID, err
}

// benchmarkClaim shapes the result into one capability claim over its
// own committed bytes: measured wall is the sum of run totals, span
// tokens count generated output, and the peak device footprint rides
// along so the claim answers capacity questions without the document.
func benchmarkClaim(result benchmarkResult, commit string, model artifact.ID) (runrecord.CapabilityClaim, []byte, artifact.ID, error) {
	if err := validateBenchmarkResult(result); err != nil {
		return runrecord.CapabilityClaim{}, nil, artifact.ID{}, err
	}
	if result.CodeCommit != commit {
		return runrecord.CapabilityClaim{}, nil, artifact.ID{}, errors.New("benchmark: publishing commit differs from the measured producer")
	}
	if result.ModelID != model {
		return runrecord.CapabilityClaim{}, nil, artifact.ID{}, errors.New("benchmark: publishing weights differ from the measured model")
	}
	evidenceData, err := json.Marshal(result)
	if err != nil {
		return runrecord.CapabilityClaim{}, nil, artifact.ID{}, err
	}
	evidence, _, err := artifact.Identify(artifact.KindEvidence, bytes.NewReader(evidenceData))
	if err != nil {
		return runrecord.CapabilityClaim{}, nil, artifact.ID{}, err
	}
	var wall time.Duration
	var promptTokens uint64
	for _, run := range result.Runs {
		wall += time.Duration(run.TotalMilliseconds * float64(time.Millisecond))
		promptTokens += uint64(run.PromptTokens)
	}
	// Span fields stay zero: they declare a training span and demand a
	// dataset identity; a perf run's token counts live in the evidence.
	return runrecord.CapabilityClaim{
		Capability: "benchmark", Tier: runrecord.TierCapabilityMeasured, Commit: commit,
		ContextTokens: promptTokens,
		WallNS:        uint64(wall.Nanoseconds()), PeakDeviceBytes: result.DevicePeakBytes,
		Evidence: []artifact.ID{evidence},
	}, evidenceData, evidence, nil
}
