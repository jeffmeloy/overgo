package evaluation

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestBenchmarkProducerFactsFollowEvidence keeps producer facts separate from
// publication: disagreement cannot invent a source, and a platform identifies
// only its own exact bytes. Legacy measured values stay visible as unknowns.
func TestBenchmarkProducerFactsFollowEvidence(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"known", "legacy", "foreign-code", "foreign-environment", "foreign-model", "missing-workload", "foreign-workload", "foreign-options", "malformed-options", "missing-protocol", "missing-order", "missing-eog"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			roots, store := overgodbtest.DataRoot(t)
			weights := []byte("benchmark producer weights")
			model := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, weights))(t)
			path := filepath.Join(roots.Models, "model.gguf")
			testcheck.NoError(t, os.WriteFile(path, weights, 0o600))
			platform := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "windows", Arch: "amd64", Device: "fixture-gpu", Backend: "cuda", Driver: "fixture"}))(t)
			body, configuration := benchmarkBody(t, model, platform, 100)
			switch mode {
			case "legacy":
				delete(body, "code_commit")
				delete(body, "environment_id")
				delete(body, "environment")
			case "foreign-code":
				body["code_commit"] = strings.Repeat("a", len(planTestCommit))
			case "foreign-environment":
				platform.Driver = "different"
				body["environment"] = platform
			case "foreign-model":
				body["model_id"] = testutil.ArtifactID(t, artifact.KindModel, "different-model")
			case "missing-workload":
				delete(body, "prompt_suite")
			case "foreign-workload":
				body["workload_digest"] = strings.Repeat("c", 64)
			case "foreign-options":
				body["top_k"] = configuration.TopK + 1
			case "malformed-options":
				body["top_k"] = "unknown"
			case "missing-protocol":
				delete(body, "sampling_protocol")
			case "missing-order":
				delete(body, "sampler_order")
			case "missing-eog":
				delete(body, "end_of_sequence_ignored")
			}
			data := testcheck.Must(json.Marshal(body))(t)
			evidence := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, data))(t)
			record := testcheck.Must(runrecord.NewModelVerification(model, "fixture", []runrecord.CapabilityClaim{{Capability: "benchmark", Tier: runrecord.TierCapabilityMeasured, Commit: planTestCommit, WallNS: 200, PeakDeviceBytes: 300, Evidence: []artifact.ID{evidence}}}))(t)
			testcheck.NoError(t, runrecord.CommitVerificationClaim(t.Context(), store, record, data, evidence, path))
			summary := LatestEvidence(t.Context(), store, nil, 0, nil).BenchmarksByLocation[path]
			encoded := testcheck.Must(json.Marshal(summary))(t)
			var facts struct {
				CodeCommit  string      `json:"code_commit"`
				Environment artifact.ID `json:"environment"`
				Comparison  artifact.ID `json:"comparison"`
			}
			testcheck.NoError(t, json.Unmarshal(encoded, &facts))
			wantCode, wantEnvironment := planTestCommit, platform.ID
			if mode == "legacy" || mode == "foreign-code" {
				wantCode = ""
			}
			if mode == "legacy" || mode == "foreign-environment" {
				wantEnvironment = artifact.ID{}
			}
			if summary.Record != record.ID || summary.DecodeTokensPerSecond != 12 || summary.PromptTokensPerSecond != 24 || summary.FirstTokenMS != 5 || summary.LoadMS != 100 || summary.WallNS != 200 || summary.PeakDeviceBytes != 300 || facts.CodeCommit != wantCode || facts.Environment != wantEnvironment {
				t.Fatalf("summary = %+v, facts = %+v; want source %q and environment %s without changing measured values", summary, facts, wantCode, wantEnvironment)
			}
			if facts.Comparison.Valid() != (mode == "known") {
				t.Fatalf("benchmark comparison = %s for %s", facts.Comparison, mode)
			}
		})
	}
}

// TestEvaluationExecutionDoesNotInventMissingAuthorities keeps unknown execution
// facts distinct from a known raw or hosted protocol. The measured value and its
// evidence identity remain visible even when execution authority is absent.
func TestEvaluationExecutionDoesNotInventMissingAuthorities(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"raw", "hosted", "missing-run", "missing-input", "missing-plan", "missing-policy", "missing-environment", "foreign-source", "foreign-recipe", "foreign-dataset", "foreign-environment", "invalid-policy"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			store := overgodbtest.Open(t, t.TempDir())
			platform, err := runrecord.NewEnvironment(runrecord.Environment{
				Host: "fixture", OS: "windows", Arch: "amd64", Device: "cpu", Backend: "host", Driver: "fixture",
			})
			if mode == "hosted" {
				platform, err = runrecord.NewEnvironment(runrecord.Environment{
					Host: "fixture", OS: "windows", Arch: "amd64", Device: "provider", Backend: runrecord.BackendRemote, Driver: "fixture",
				})
			}
			testcheck.NoError(t, err)
			if mode != "missing-environment" {
				batch := testcheck.Must(platform.Batch("execution/environment"))(t)
				if _, err := store.Commit(t.Context(), batch); err != nil {
					t.Fatal(err)
				}
			}
			exact := testcheck.Must(CompileExact(exactFixture()))(t)
			authorities := ListingAuthorities()
			authorities.Environment, authorities.CodeCommit = platform, planTestCommit
			if mode == "hosted" {
				authorities.Execution.Prompting = PromptingHostedChat
			}
			plan := testcheck.Must(BindExact(exact, authorities))(t)
			if mode == "invalid-policy" {
				policy := testcheck.Must(authorityContent(executionContract, ExecutionPolicy{Lifecycle: "automatic"}))(t)
				for index := range plan.authorities {
					if plan.authorities[index].Descriptor.ID == plan.Execution() {
						plan.authorities[index] = policy
					}
				}
				plan.body.Execution = policy.Descriptor.ID
				plan.identity = testcheck.Must(artifact.JSONID(artifact.KindProfile, plan.body))(t)
			}
			publishPlanFixtureAuthorities(t, store, plan)
			if mode == "missing-policy" {
				plan.authorities = slices.DeleteFunc(plan.authorities, func(content artifact.Content) bool { return content.Descriptor.ID == plan.Execution() })
			}
			if mode == "missing-environment" {
				plan.authorities = slices.DeleteFunc(plan.authorities, func(content artifact.Content) bool { return content.Descriptor.ID == platform.ID })
				if _, err := store.Commit(t.Context(), artifact.Batch{Key: "execution/missing-environment-id", Artifacts: []artifact.Descriptor{{ID: platform.ID}}}); err != nil {
					t.Fatal(err)
				}
			}
			output := planID(t, artifact.KindEvaluation, "execution report")
			if _, err := store.Commit(t.Context(), artifact.Batch{Key: "execution/inputs", Artifacts: []artifact.Descriptor{{ID: plan.Identity()}, {ID: plan.Dataset()}, {ID: plan.Execution()}, {ID: output}}}); err != nil {
				t.Fatal(err)
			}
			if mode != "missing-plan" {
				testcheck.NoError(t, publishAuthorities(t.Context(), store, exact, plan))
			}
			inputs, commit := []artifact.ID{plan.Identity()}, planTestCommit
			runRecipe, recordDataset, runEnvironment := plan.body.RuntimeRecipe, plan.Dataset(), platform.ID
			if mode == "missing-input" {
				inputs = nil
			}
			if mode == "foreign-source" {
				commit = strings.Repeat("b", len(planTestCommit))
			}
			if mode == "foreign-recipe" {
				runRecipe = planID(t, artifact.KindRecipe, "other recipe")
			}
			if mode == "foreign-dataset" {
				recordDataset = planID(t, artifact.KindDataset, "other dataset")
			}
			if mode == "foreign-environment" {
				runEnvironment = planID(t, artifact.KindEvidence, "other environment")
			}
			if mode == "foreign-recipe" || mode == "foreign-dataset" || mode == "foreign-environment" {
				if _, err := store.Commit(t.Context(), artifact.Batch{Key: "execution/run-parents", Artifacts: []artifact.Descriptor{{ID: runRecipe}, {ID: recordDataset}, {ID: runEnvironment}}}); err != nil {
					t.Fatal(err)
				}
			}
			run := testcheck.Must(runrecord.NewBoundRun(runRecipe, runrecord.OutcomeSucceeded, inputs, []artifact.ID{output}, "", commit, runEnvironment, 1, nil))(t)
			if mode == "missing-run" {
				if _, err := store.Commit(t.Context(), artifact.Batch{Key: "execution/run", Artifacts: []artifact.Descriptor{{ID: run.ID}}}); err != nil {
					t.Fatal(err)
				}
			} else {
				content := testcheck.Must(run.Content())(t)
				batch := testcheck.Must(artifact.NewDocumentBatch("execution/run", []artifact.Content{content}, run.Lineage(), nil))(t)
				if _, err := store.Commit(t.Context(), batch); err != nil {
					t.Fatal(err)
				}
			}
			record := testcheck.Must(runrecord.NewEvaluation(plan.body.RuntimeRecipe, run.ID, recordDataset, []runrecord.Metric{{Name: "accuracy", Value: 0.5, Direction: runrecord.DirectionMaximize}}))(t)
			evalContent := testcheck.Must(record.Content())(t)
			batch := testcheck.Must(artifact.NewDocumentBatch("execution/evaluation", []artifact.Content{evalContent}, record.Lineage(), []artifact.AliasBinding{{Name: runrecord.EvaluationRunAlias(record.Run), Target: record.ID}}))(t)
			if _, err := store.Commit(t.Context(), batch); err != nil {
				t.Fatal(err)
			}
			summaries := LatestEvidence(t.Context(), store, map[artifact.ID]string{recordDataset: "fixture"}, 0, nil).EvaluationsByRecipe[plan.body.RuntimeRecipe]
			if len(summaries) != 1 {
				t.Fatalf("summaries = %+v, want the recorded measurement", summaries)
			}
			summary := summaries[0]
			data, err := json.Marshal(summary)
			var execution struct {
				Known bool `json:"execution_known"`
			}
			if err == nil {
				err = json.Unmarshal(data, &execution)
			}
			known := mode == "raw" || mode == "hosted"
			prompting := "unknown"
			if known {
				prompting = authorities.Execution.Prompting.Label()
			}
			if err != nil || execution.Known != known || summary.Reproducible != (mode == "raw") || summary.Prompting != prompting || summary.Record != record.ID || summary.Metrics["accuracy"] != 0.5 {
				t.Fatalf("summary = %+v (known=%t), want known=%t protocol=%s reproducible=%t with original measurement: %v", summary, execution.Known, known, prompting, mode == "raw", err)
			}
		})
	}
}

// TestEvaluationAlternativesKeepFullContract retains distinct policies and
// environments despite identical labels, while a later producer replaces only
// its own comparable result. Case and scorer changes also retain alternatives.
func TestEvaluationAlternativesKeepFullContract(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	exact := testcheck.Must(CompileExact(exactFixture()))(t)
	authorities := ListingAuthorities()
	authorities.CodeCommit = planTestCommit
	want := map[artifact.ID]float64{}
	suites := map[artifact.ID]string{}
	for index, mode := range []string{"resident", "isolated", "environment", "cases", "scorer", "new-source"} {
		platform, err := runrecord.NewEnvironment(runrecord.Environment{
			Host: "fixture", OS: "windows", Arch: "amd64", Device: "cpu", Backend: "host", Driver: "fixture",
		})
		if mode == "environment" {
			platform, err = runrecord.NewEnvironment(runrecord.Environment{
				Host: "other-fixture", OS: "windows", Arch: "amd64", Device: "cpu", Backend: "host", Driver: "fixture",
			})
		}
		testcheck.NoError(t, err)
		batch := testcheck.Must(platform.Batch("comparison/environment/" + mode))(t)
		if mode == "resident" || mode == "environment" {
			if _, err := store.Commit(t.Context(), batch); err != nil {
				t.Fatal(err)
			}
		}
		bound := authorities
		bound.Environment = platform
		if mode == "isolated" {
			bound.Execution.Lifecycle = LifecycleIsolated
		}
		if mode == "new-source" {
			bound.CodeCommit = strings.Repeat("b", len(planTestCommit))
		}
		compiled := exact
		if mode == "cases" {
			changed := exactFixture()
			changed.Cases[0].Prompt = "a distinct case"
			compiled = testcheck.Must(CompileExact(changed))(t)
		}
		plan := testcheck.Must(BindExact(compiled, bound))(t)
		if mode == "scorer" {
			scorer := testcheck.Must(authorityContent(scorerProfileContract, struct {
				Version uint16 `json:"version"`
				Kind    string `json:"kind"`
			}{artifact.InitialDocumentVersion, "distinct-fixture-scorer"}))(t)
			plan.authorities = append(plan.authorities, scorer)
			plan.body.Scorer = scorer.Descriptor.ID
			plan.identity = testcheck.Must(artifact.JSONID(artifact.KindProfile, plan.body))(t)
		}
		if mode == "resident" {
			publishPlanFixtureAuthorities(t, store, plan)
		}
		testcheck.NoError(t, publishAuthorities(t.Context(), store, compiled, plan))
		output := planID(t, artifact.KindEvaluation, "comparison-output/"+mode)
		if _, err := store.Commit(t.Context(), artifact.Batch{Key: "comparison/output/" + mode, Artifacts: []artifact.Descriptor{{ID: output}}}); err != nil {
			t.Fatal(err)
		}
		run := testcheck.Must(runrecord.NewBoundRun(bound.RuntimeRecipe, runrecord.OutcomeSucceeded, []artifact.ID{plan.Identity()}, []artifact.ID{output}, "", bound.CodeCommit, platform.ID, 1, nil))(t)
		content := testcheck.Must(run.Content())(t)
		batch = testcheck.Must(artifact.NewDocumentBatch("comparison/run/"+mode, []artifact.Content{content}, run.Lineage(), nil))(t)
		if _, err := store.Commit(t.Context(), batch); err != nil {
			t.Fatal(err)
		}
		value := float64(index+1) / 10
		record := testcheck.Must(runrecord.NewEvaluation(bound.RuntimeRecipe, run.ID, compiled.dataset, []runrecord.Metric{{Name: "accuracy", Value: value, Direction: runrecord.DirectionMaximize}}))(t)
		evalContent := testcheck.Must(record.Content())(t)
		batch = testcheck.Must(artifact.NewDocumentBatch("comparison/evaluation/"+mode, []artifact.Content{evalContent}, record.Lineage(), []artifact.AliasBinding{{Name: runrecord.EvaluationRunAlias(record.Run), Target: record.ID}}))(t)
		if _, err := store.Commit(t.Context(), batch); err != nil {
			t.Fatal(err)
		}
		// The first and last share acceptance and environment, so only the
		// last remains; all the intermediate contracts remain independently.
		if mode != "resident" {
			want[record.ID] = value
		}
		suites[compiled.dataset] = "same-label"
	}
	summaries := LatestEvidence(t.Context(), store, suites, 0, nil).EvaluationsByRecipe[authorities.RuntimeRecipe]
	if len(summaries) != len(want) {
		t.Fatalf("summaries = %+v, want %d distinct contracts", summaries, len(want))
	}
	seen := map[artifact.ID]bool{}
	for _, summary := range summaries {
		data, err := json.Marshal(summary)
		var provenance struct {
			Comparison  artifact.ID `json:"comparison"`
			Environment artifact.ID `json:"environment"`
			CodeCommit  string      `json:"code_commit"`
		}
		if err == nil {
			err = json.Unmarshal(data, &provenance)
		}
		if value, found := want[summary.Record]; err != nil || !found || summary.Metrics["accuracy"] != value || summary.Prompting != "raw-completion" ||
			!summary.ExecutionKnown || !provenance.Comparison.Valid() || !provenance.Environment.Valid() || provenance.CodeCommit == "" || seen[provenance.Comparison] {
			t.Fatalf("summary = %+v, provenance = %+v: %v", summary, provenance, err)
		}
		if summary.Metrics["accuracy"] == 0.6 && provenance.CodeCommit != strings.Repeat("b", len(planTestCommit)) {
			t.Fatalf("new source attributed to %q", provenance.CodeCommit)
		}
		seen[provenance.Comparison] = true
	}
}

// TestASplitModelsBenchmarkIsFoundUnderItsShards holds the benchmark index to the files a model
// is served from. A split GGUF registers each shard on its manifest's parts and no file on the
// model, and the catalog serves it from the first shard, so its benchmark is indexed under each
// shard's file; indexed under the model's own files alone it was found nowhere, and Flash-Next's
// long-form guard was refused for want of one in every cycle from 2026-10-25.
func TestASplitModelsBenchmarkIsFoundUnderItsShards(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	batch := artifact.Batch{Key: "fixture/split-benchmark"}
	var components []artifact.Component
	var shards []string
	for ordinal, payload := range []string{"split shard zero", "split shard one"} {
		part := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte(payload))
		path := filepath.Join(roots.Models, "split-"+string(rune('0'+ordinal))+".gguf")
		testcheck.NoError(t, os.WriteFile(path, []byte(payload), 0o600))
		role := artifact.ComponentWeights
		if ordinal != 0 {
			role = artifact.ComponentWeightsShard
		}
		components = append(components, artifact.Component{Role: role, Ordinal: uint32(ordinal), Name: "weights-" + string(rune('0'+ordinal)), Artifact: part})
		batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: part, Size: uint64(len(payload))})
		batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: artifact.Location{Artifact: part, Kind: artifact.LocationFile, Value: path}, Action: artifact.LocationAdd})
		shards = append(shards, path)
	}
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, components))(t)
	batch.Manifests = []artifact.Manifest{manifest}
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	data := testcheck.Must(json.Marshal(map[string]any{"summary": map[string]float64{"decode_tokens_per_second_p50": 92, "prompt_tokens_per_second_p50": 117, "ttft_ms_p50": 95}}))(t)
	evidence := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, data))(t)
	record := testcheck.Must(runrecord.NewModelVerification(manifest.ID, "fixture", []runrecord.CapabilityClaim{{Capability: "benchmark", Tier: runrecord.TierCapabilityMeasured, Commit: planTestCommit, Evidence: []artifact.ID{evidence}}}))(t)
	testcheck.NoError(t, runrecord.CommitVerificationClaim(t.Context(), store, record, data, evidence, shards[0]))
	// A model served from its own files registers its directory and no file, and its benchmark is found there.
	directory := filepath.Join(roots.Models, "directory-model")
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	image := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("the image a directory serves"))
	served := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: image}}))(t)
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{
		Key: "fixture/directory-benchmark", Manifests: []artifact.Manifest{served},
		Artifacts: []artifact.Descriptor{{ID: image, Size: uint64(len("the image a directory serves"))}},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: image, Kind: artifact.LocationDirectory, Value: directory}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: served.ID, Kind: artifact.LocationDirectory, Value: directory}, Action: artifact.LocationAdd},
		},
	}); err != nil {
		t.Fatal(err)
	}
	viewed := testcheck.Must(runrecord.NewModelVerification(served.ID, "fixture", []runrecord.CapabilityClaim{{Capability: "benchmark", Tier: runrecord.TierCapabilityMeasured, Commit: planTestCommit, Evidence: []artifact.ID{evidence}}}))(t)
	testcheck.NoError(t, runrecord.CommitVerificationClaim(t.Context(), store, viewed, data, evidence, directory))
	index := LatestEvidence(t.Context(), store, nil, 0, nil)
	for _, shard := range shards {
		if summary := index.BenchmarksByLocation[shard]; summary.Record != record.ID || summary.DecodeTokensPerSecond != 92 || summary.PromptTokensPerSecond != 117 {
			t.Errorf("the split model's benchmark under %s = %+v, want record %s with its rates", shard, summary, record.ID)
		}
	}
	if summary := index.BenchmarksByLocation[directory]; summary.Record != viewed.ID {
		t.Errorf("the directory model's benchmark = %+v, want record %s under its directory", summary, viewed.ID)
	}
}

func TestLatestEvidenceIndexesManagedLocationsByLocalPath(t *testing.T) {
	// Serial: binds OVERGO_DATA_ROOT to map a managed:models location onto a local directory.
	dataRoot := t.TempDir()
	modelDir := filepath.Join(dataRoot, "models", "Qwen2.5-0.5B")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o700))
	t.Setenv(dataroot.Env, dataRoot)

	store := overgodbtest.Create(t, filepath.Join(dataRoot, "overgodb-store"))
	weights := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("managed-qwen"))
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: weights,
	}}))(t)
	_ = testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "fixture/managed-benchmark",
		Manifests: []artifact.Manifest{manifest},
		Artifacts: []artifact.Descriptor{{ID: weights, Size: 12}},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: weights, Kind: artifact.LocationDirectory, Value: "managed:models/Qwen2.5-0.5B"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: manifest.ID, Kind: artifact.LocationDirectory, Value: "managed:models/Qwen2.5-0.5B"}, Action: artifact.LocationAdd},
		},
	}))(t)
	data := testcheck.Must(json.Marshal(map[string]any{"summary": map[string]float64{"decode_tokens_per_second_p50": 88, "prompt_tokens_per_second_p50": 144, "ttft_ms_p50": 42}}))(t)
	evidence := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, data))(t)
	record := testcheck.Must(runrecord.NewModelVerification(manifest.ID, "fixture", []runrecord.CapabilityClaim{{Capability: "benchmark", Tier: runrecord.TierCapabilityMeasured, Commit: planTestCommit, Evidence: []artifact.ID{evidence}}}))(t)
	testcheck.NoError(t, runrecord.CommitVerificationClaim(t.Context(), store, record, data, evidence, "managed:models/Qwen2.5-0.5B"))

	index := LatestEvidence(t.Context(), store, nil, 0, nil)
	if summary := index.BenchmarksByLocation[modelDir]; summary.Record != record.ID || summary.DecodeTokensPerSecond != 88 || summary.PromptTokensPerSecond != 144 {
		t.Fatalf("BenchmarksByLocation[%q] = %+v, want record %s with its rates", modelDir, summary, record.ID)
	}
}

// benchmarkBody is the evidence a benchmark claim of model under platform carries, loading in loadMS.
func benchmarkBody(t *testing.T, model artifact.ID, platform runrecord.Environment, loadMS int) (map[string]any, benchmarkrecord.BenchmarkConfiguration) {
	t.Helper()
	body := map[string]any{"code_commit": planTestCommit, "environment_id": platform.ID, "environment": platform,
		"load_ms": loadMS, "summary": map[string]float64{"decode_tokens_per_second_p50": 12, "prompt_tokens_per_second_p50": 24, "ttft_ms_p50": 5}}
	configuration := benchmarkrecord.BenchmarkConfiguration{Tokens: 32, Runs: 2, TopK: 40}
	optionsDigest := testcheck.Must(configuration.Digest())(t)
	prompts := []string{"benchmark fixture prompt"}
	workload := testcheck.Must(artifact.JSONID(artifact.KindEvidence, prompts))(t)
	body["model_id"], body["tokenizer_container"] = model, model
	body["recipe_id"] = testutil.ArtifactID(t, artifact.KindRecipe, "benchmark-recipe")
	body["module_digest"], body["options_digest"] = strings.Repeat("b", 64), optionsDigest
	body["prompt_suite"], body["workload_digest"] = prompts, workload.DigestHex()
	body["tokens_per_sequence"], body["requested_runs"] = configuration.Tokens, configuration.Runs
	body["requested_warmup"], body["top_k"] = configuration.Warmup, configuration.TopK
	body["residency"], body["realized_residency"] = recipe.ResidencyDeviceNative, recipe.RealizedDeviceNative
	body["sampling_protocol"], body["end_of_sequence_ignored"] = "greedy/continue-after-eog/v1", true
	body["sampler_order"] = nil
	return body, configuration
}

// TestTheNewestRecordIsThisMachines holds the evidence index to the newest reading a machine took, where a newer one
// another machine took stands beside it: the scorecard had kept each location's newest claim across machines and then
// dropped it as another machine's, so this machine's reading of the model went missing (SQA-708). Read for every
// environment, the newest stands.
func TestTheNewestRecordIsThisMachines(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	weights := []byte("benchmark machines weights")
	model := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, weights))(t)
	path := filepath.Join(roots.Models, "model.gguf")
	testcheck.NoError(t, os.WriteFile(path, weights, 0o600))
	claim := func(host string, loadMS int) artifact.ID {
		platform := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: host, OS: "linux", Arch: "amd64", Device: "fixture-gpu", Backend: "cuda", Driver: "fixture"}))(t)
		body, _ := benchmarkBody(t, model, platform, loadMS)
		data := testcheck.Must(json.Marshal(body))(t)
		evidence := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, data))(t)
		record := testcheck.Must(runrecord.NewModelVerification(model, host, []runrecord.CapabilityClaim{{Capability: "benchmark", Tier: runrecord.TierCapabilityMeasured, Commit: planTestCommit, WallNS: 200, PeakDeviceBytes: 300, Evidence: []artifact.ID{evidence}}}))(t)
		testcheck.NoError(t, runrecord.CommitVerificationClaim(t.Context(), store, record, data, evidence, path))
		return platform.ID
	}
	here := claim("here", 900)
	there := claim("there", 300)
	if read := LatestEvidence(t.Context(), store, nil, 0, func(environment artifact.ID) bool { return environment == here }).BenchmarksByLocation[path]; read.Environment != here || read.LoadMS != 900 {
		t.Errorf("this machine's reading reads %+v; want its 900 ms load, though another machine's is newer", read)
	}
	if read := LatestEvidence(t.Context(), store, nil, 0, nil).BenchmarksByLocation[path]; read.Environment != there || read.LoadMS != 300 {
		t.Errorf("every machine's newest reading reads %+v; want the other machine's 300 ms", read)
	}
}

// countedStore counts the contents a reader of a store opens, by identity.
type countedStore struct {
	*overgodb.Store
	opened map[artifact.ID]int
}

func (store countedStore) OpenContent(ctx context.Context, id artifact.ID) (artifact.Descriptor, io.Reader, bool, error) {
	store.opened[id]++
	return store.Store.OpenContent(ctx, id)
}

// recordExecution is one record's execution as a scan of the store reads it.
func recordExecution(ctx context.Context, store *overgodb.Store, record runrecord.Evaluation) EvalSummary {
	summary, _ := newEvaluationScan(store, nil).execution(ctx, record)
	return summary
}

// TestAnEvidenceScanReadsEachSharedAuthorityOnce holds one scan of the evaluation records to one read of the case
// profile and the scorer its plans share, to no read of the plan of a record another machine took, and to no read of
// the answers of a record a newer one supersedes, while the index keeps what it kept. A scorecard gap read took 52.7 s
// of wall reading and parsing six profiles up to five times for each of 2,770 records, 2,120 of them another machine's
// (SQA-922).
func TestAnEvidenceScanReadsEachSharedAuthorityOnce(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	exact := testcheck.Must(CompileExact(exactFixture()))(t)
	authorities := ListingAuthorities()
	authorities.CodeCommit = planTestCommit
	authorities.Execution.Prompting = PromptingChatTemplate
	type reading struct{ record, plan, report, environment artifact.ID }
	read := map[string]reading{}
	var profile, scorer artifact.ID
	// Committed oldest first: this machine's earlier reading, the one that supersedes it, and another machine's newer one.
	for _, name := range []string{"superseded", "kept", "elsewhere"} {
		host := "here"
		if name == "elsewhere" {
			host = "there"
		}
		platform := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
			Host: host, OS: "linux", Arch: "amd64", Device: "cpu", Backend: "host", Driver: "fixture",
		}))(t)
		bound := authorities
		bound.Environment = platform
		plan := testcheck.Must(BindExact(exact, bound))(t)
		if name != "kept" {
			_ = testcheck.Must(store.Commit(t.Context(), testcheck.Must(platform.Batch("scan/environment/"+name))(t)))(t)
			publishPlanFixtureAuthorities(t, store, plan)
			testcheck.NoError(t, publishAuthorities(t.Context(), store, exact, plan))
		}
		report := planID(t, artifact.KindEvaluation, "scan-report/"+name)
		_ = testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "scan/report/" + name, Artifacts: []artifact.Descriptor{{ID: report}}}))(t)
		run := testcheck.Must(runrecord.NewBoundRun(bound.RuntimeRecipe, runrecord.OutcomeSucceeded, []artifact.ID{plan.Identity()}, []artifact.ID{report}, "", bound.CodeCommit, platform.ID, 1, nil))(t)
		_ = testcheck.Must(store.Commit(t.Context(), testcheck.Must(artifact.NewDocumentBatch("scan/run/"+name, []artifact.Content{testcheck.Must(run.Content())(t)}, run.Lineage(), nil))(t)))(t)
		record := testcheck.Must(runrecord.NewEvaluation(bound.RuntimeRecipe, run.ID, exact.dataset, []runrecord.Metric{{Name: "accuracy", Value: 0.5, Direction: runrecord.DirectionMaximize}}))(t)
		_ = testcheck.Must(store.Commit(t.Context(), testcheck.Must(artifact.NewDocumentBatch("scan/evaluation/"+name, []artifact.Content{testcheck.Must(record.Content())(t)}, record.Lineage(),
			[]artifact.AliasBinding{{Name: runrecord.EvaluationRunAlias(record.Run), Target: record.ID}}))(t)))(t)
		read[name] = reading{record: record.ID, plan: plan.Identity(), report: report, environment: platform.ID}
		profile, scorer = plan.body.CaseProfile, plan.body.Scorer
	}
	suites := map[artifact.ID]string{exact.dataset: "fixture"}
	kept, elsewhere, superseded := read["kept"], read["elsewhere"], read["superseded"]

	counted := countedStore{Store: store, opened: map[artifact.ID]int{}}
	summaries, err := indexEvaluations(t.Context(), counted, suites, 0, func(environment artifact.ID) bool { return environment == kept.environment })
	ours := summaries[authorities.RuntimeRecipe]
	// The report the fixture names holds no content, so a kept generated reading says its answers are unread: the
	// scan still asks for them.
	if err != nil || len(ours) != 1 || ours[0].Record != kept.record || !ours[0].ExecutionKnown || ours[0].Prompting != PromptingChatTemplate.Label() ||
		len(ours[0].Unknown) != 1 || !strings.HasPrefix(ours[0].Unknown[0], "its unread and developed answers: ") {
		t.Fatalf("this machine's readings = %+v (%v), want its newest alone, known, its answers asked for", ours, err)
	}
	if counted.opened[profile] != 1 || counted.opened[scorer] != 1 {
		t.Errorf("one scan of three records opened their case profile %d times and their scorer %d times, want each once", counted.opened[profile], counted.opened[scorer])
	}
	if counted.opened[elsewhere.plan] != 0 {
		t.Errorf("the plan of another machine's record was opened %d times, want none: its run says whose it is", counted.opened[elsewhere.plan])
	}
	if counted.opened[superseded.report] != 0 || counted.opened[kept.report] != 1 {
		t.Errorf("the superseded record's report was opened %d times and the kept one's %d, want 0 and 1", counted.opened[superseded.report], counted.opened[kept.report])
	}

	// Read for every machine, each machine's newest stands, and the shared authorities are still read once.
	counted = countedStore{Store: store, opened: map[artifact.ID]int{}}
	summaries, err = indexEvaluations(t.Context(), counted, suites, 0, nil)
	every := summaries[authorities.RuntimeRecipe]
	if err != nil || len(every) != 2 || every[0].Record != elsewhere.record || every[1].Record != kept.record {
		t.Fatalf("every machine's readings = %+v (%v), want the other machine's and then this one's newest", every, err)
	}
	if counted.opened[profile] != 1 || counted.opened[scorer] != 1 || counted.opened[superseded.report] != 0 {
		t.Errorf("a scan of every machine opened the case profile %d times, the scorer %d and the superseded report %d, want 1, 1 and 0",
			counted.opened[profile], counted.opened[scorer], counted.opened[superseded.report])
	}
	if whole := LatestEvidence(t.Context(), store, suites, 0, nil).EvaluationsByRecipe[authorities.RuntimeRecipe]; !reflect.DeepEqual(whole, every) {
		t.Errorf("the index reads %+v, want what its scan of the evaluations read: %+v", whole, every)
	}
}
