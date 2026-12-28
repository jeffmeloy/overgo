//go:build modeltest

package audioparity

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/adaptertrain"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/hfbpe"
	"overgo/internal/modelrecipe"
	"overgo/internal/optimizer"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
	"overgo/internal/workflowrecipe"
)

func adapterWeights(t *testing.T, adapter *adaptertrain.LinearCTC, binding adaptertrain.InputProjectionBinding) []float32 {
	t.Helper()
	dir := t.TempDir()
	testcheck.NoError(t, adapter.SaveWeights(dir, binding))
	source := testcheck.Must(safetensors.OpenSource(dir))(t)
	defer source.Close()
	return testcheck.Must(safetensors.ReadF32(source.Tensors["input-projection"]))(t)
}

// These integration budgets are test admission ceilings, not process-peak or
// quality claims. The fixture is one independently pinned training row.
const adapterAcceptanceMemory = 4 << 30

type adapterLifecycle struct {
	audioPublication
	fixture    ctcTrainingFixture
	roots      dataroot.Roots
	storePath  string
	base       recipe.Definition
	binding    adaptertrain.InputProjectionBinding
	transform  trainingdata.TextTransform
	data       *trainingdata.Dataset
	spec       trainingprogram.RunSpec
	plan       trainingprogram.TrainingRunPlan
	adapter    *adaptertrain.LinearCTC
	hidden     []float32
	frames     int
	policy     dataset.AudioInspectionPolicy
	origin     dataset.AudioPayloadOrigin
	rngProfile artifact.ID
}

func (l *adapterLifecycle) content(t *testing.T, content artifact.Content, err error) artifact.ID {
	t.Helper()
	testcheck.NoError(t, err)
	l.commit(t, artifact.Batch{Key: content.Descriptor.ID.String(), Contents: []artifact.Content{content}}, nil)
	return content.Descriptor.ID
}

func newAdapterLifecycle(t *testing.T) *adapterLifecycle {
	t.Helper()
	l := &adapterLifecycle{fixture: loadCTCTrainingFixture(t), roots: newPrivateDataRoot(t)}
	var err error
	l.storePath = l.roots.Store
	l.store = testcheck.Must(overgodb.Create(l.storePath))(t)
	t.Cleanup(func() { l.store.Close() })
	base, profile := l.publishTranscriptionBase(t, l.fixture)
	l.base = base
	l.transform = testcheck.Must(trainingdata.NewTextTransform(true))(t)
	content, err := l.transform.Content()
	l.content(t, content, err)
	l.binding = adaptertrain.InputProjectionBinding{BaseRecipe: l.base.ID, TargetTransform: l.transform.ID}

	// Content identities bind the selected source coordinates and unmodified
	// transcript, not a fabricated dataset name or copied audio file.
	shard, err := artifact.ParseID("file:sha256:" + l.fixture.record.ShardSHA256)
	testcheck.NoError(t, err)
	row := l.fixture.record.Row
	l.origin = dataset.AudioPayloadOrigin{Container: shard, Column: "audio.bytes", Row: &row}
	audio, err := artifact.IdentifyBytes(artifact.KindFile, l.fixture.payload)
	testcheck.NoError(t, err)
	pair := dataset.SpeechRecord{Audio: audio, Origin: l.origin, Target: l.fixture.record.Text}
	encoded, err := json.Marshal(pair)
	testcheck.NoError(t, err)
	content, err = artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindDataset, MediaType: artifact.JSONMediaType, Schema: "overgo/asr-selected-training-row/v1"}, pair)
	datasetID := l.content(t, content, err)
	content, err = artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindDatasetShard, MediaType: artifact.JSONMediaType, Schema: "overgo/asr-selected-training-split/v1"}, pair)
	splitID := l.content(t, content, err)
	livePath := librispeechPath(t, "clean", l.fixture.record.Split, l.fixture.record.Shard)
	path := stageFileInRoot(t, filepath.Join(l.roots.Datasets, "librispeech_asr-clean-xet", "clean", l.fixture.record.Split, l.fixture.record.Shard), livePath)
	location, err := artifact.CanonicalLocalLocation(shard, artifact.LocationFile, path)
	testcheck.NoError(t, err)
	l.commit(t, artifact.Batch{Key: "adapter/source", Artifacts: []artifact.Descriptor{{ID: shard, Size: l.fixture.record.ShardBytes}}, Locations: []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}}}, nil)
	policyBytes, err := os.ReadFile("../dataset/testdata/audio_inspection_policy.json")
	testcheck.NoError(t, err)
	testcheck.NoError(t, json.Unmarshal(policyBytes, &l.policy))
	l.policy.MaximumEncodedBytes = uint64(len(l.fixture.payload))
	l.policy.MaximumSamples = l.fixture.record.Samples
	source, err := dataset.NewAudioPayloadReader(adapterAcceptanceMemory)
	testcheck.NoError(t, err)
	t.Cleanup(func() { source.Close() })
	processor, err := trainingdata.AudioTextProcessor(l.store, source, l.policy)
	testcheck.NoError(t, err)
	signature := recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{recipecontract.ModalityAudio}, Outputs: []recipecontract.Modality{recipecontract.ModalityText}}
	authority := trainingdata.Authority{Dataset: datasetID, Split: splitID, Processors: []artifact.ID{profile.ID}, Signature: signature}
	l.data = testcheck.Must(trainingdata.MaterializeRecords(authority, profile.ID, []trainingdata.RawRecord{{ID: l.fixture.record.RowID, Group: l.fixture.record.Split, Data: encoded}}, trainingdata.ProcessorBinding{Artifact: profile.ID, Modalities: []recipecontract.Modality{recipecontract.ModalityAudio, recipecontract.ModalityText}, Process: processor}))(t)
	t.Cleanup(func() { l.data.Close() })
	// No augmentation and no shuffle: the stream cursor is the only changing
	// sampling state in this real single-record proof. Multi-record sampler
	// permutation coverage belongs to the trainingdata unit suite.
	content, err = artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/asr-deterministic-stream/v1"}, struct{ Shuffle, Augment bool }{})
	l.rngProfile = l.content(t, content, err)
	var workspace speechrecognition.Workspace
	l.adapter = testcheck.Must(l.fixture.encoder.NewOutputAdapter(t.Context(), &workspace, l.fixture.frames, len(l.fixture.targets), l.fixture.blank, trainingprogram.BuiltinOptimizerPolicy()))(t)
	l.hidden, l.frames, err = l.fixture.encoder.Encode(t.Context(), l.fixture.features, l.fixture.frames, &workspace, nil)
	testcheck.NoError(t, err)
	l.hidden = slices.Clone(l.hidden)
	l.spec = l.trainingSpec(t, datasetID, splitID, []artifact.ID{profile.ID, l.transform.ID}, signature)
	l.plan = testcheck.Must(trainingprogram.CompileTrainingRunPlanFromRepository(t.Context(), l.store, l.spec))(t)
	return l
}

func (l *adapterLifecycle) trainingSpec(t *testing.T, datasetID, splitID artifact.ID, processors []artifact.ID, signature recipecontract.ModalitySignature) trainingprogram.RunSpec {
	t.Helper()
	profile := func(role, value string) artifact.ID {
		content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/asr-adapter-acceptance-policy/v1"}, struct{ Role, Value string }{role, value})
		return l.content(t, content, err)
	}
	policies := trainingprogram.PolicySpec{Precision: profile("precision", "host-f32-weights-f64-muon"), Placement: profile("placement", "before-final-output"),
		Memory: profile("memory", "test-admission-4GiB-not-process-peak"), Optimizer: trainingprogram.BuiltinOptimizerPolicy().ID,
		Checkpoint: profile("checkpoint", "update-boundary-full-state"), Evaluation: profile("evaluation", "exact-replay-only-no-quality-claim"), Promotion: profile("promotion", "candidate-only")}
	content, err := trainingprogram.BuiltinOptimizerPolicy().Content()
	l.content(t, content, err)
	evidenceBytes, err := os.ReadFile("testdata/ctc_training_record.json")
	testcheck.NoError(t, err)
	evidenceID, err := artifact.IdentifyBytes(artifact.KindEvidence, evidenceBytes)
	testcheck.NoError(t, err)
	l.content(t, artifact.Content{Descriptor: artifact.Descriptor{ID: evidenceID, Size: uint64(len(evidenceBytes)), MediaType: artifact.JSONMediaType}, Data: evidenceBytes}, nil)
	objective, err := trainingprogram.NewObjective(trainingprogram.ObjectiveSpec{Name: "CTC adapter lifecycle acceptance", Kind: trainingprogram.ObjectiveCTC,
		Signature: signature, Dataset: datasetID, Split: splitID, Processors: processors, Loss: profile("loss", "ctc-sum"), Evaluation: policies.Evaluation,
		Metric: trainingprogram.MetricTokenAccuracy, Evidence: []artifact.ID{evidenceID}, Authority: trainingprogram.ObjectiveDeclared})
	testcheck.NoError(t, err)
	content, err = objective.Content()
	policies.Objective = l.content(t, content, err)
	dependencies := []recipe.Dependency{{Role: recipe.DependencyModel, Artifact: l.base.Model}, {Role: recipe.DependencyObjective, Artifact: policies.Objective},
		{Role: recipe.DependencyPrecision, Artifact: policies.Precision}, {Role: recipe.DependencyPlacement, Artifact: policies.Placement},
		{Role: recipe.DependencyMemory, Artifact: policies.Memory}, {Role: recipe.DependencyOptimizer, Artifact: policies.Optimizer},
		{Role: recipe.DependencyCheckpointPolicy, Artifact: policies.Checkpoint}, {Role: recipe.DependencyEvaluation, Artifact: policies.Evaluation}, {Role: recipe.DependencyPromotion, Artifact: policies.Promotion}}
	definition, err := recipe.NewDefinitionWithDependencies(recipe.TaskTraining, dependencies,
		[]recipe.Node{{ID: "batch", Module: workflowrecipe.ModuleBatchDataset, Placement: recipe.PlacementHost}, {ID: "forward", Module: workflowrecipe.ModuleTrainingForward, Placement: recipe.PlacementHost},
			{ID: "backward", Module: workflowrecipe.ModuleBackward, Placement: recipe.PlacementHost}, {ID: "optimize", Module: workflowrecipe.ModuleOptimize, Placement: recipe.PlacementHost}},
		[]recipe.Edge{{From: recipe.Endpoint{Node: "batch", Port: "batch"}, To: recipe.Endpoint{Node: "forward", Port: "batch"}},
			{From: recipe.Endpoint{Node: "forward", Port: "loss"}, To: recipe.Endpoint{Node: "backward", Port: "loss"}},
			{From: recipe.Endpoint{Node: "backward", Port: "gradients"}, To: recipe.Endpoint{Node: "optimize", Port: "gradients"}}}, nil,
		[]recipe.Output{{Name: "checkpoint", Data: recipe.DataCheckpoint, Source: recipe.Endpoint{Node: "optimize", Port: "checkpoint"}}})
	testcheck.NoError(t, err)
	content, err = definition.ArtifactContent()
	l.content(t, content, err)
	return trainingprogram.RunSpec{Recipe: definition.ID, Initial: trainingprogram.InitialStateSpec{Model: l.base.Model}, Dataset: datasetID, Split: splitID,
		Signature: signature, Processors: processors, Policies: policies, Program: l.adapter.Program()}
}

func (l *adapterLifecycle) rng(position uint64) []trainingprogram.RNGState {
	return []trainingprogram.RNGState{{Name: "augmentation", Algorithm: l.rngProfile}, {Name: "data", Algorithm: l.rngProfile, Counter: position}}
}

func (l *adapterLifecycle) batcher(t *testing.T, state *trainingdata.StreamState) *trainingdata.Batcher {
	t.Helper()
	stream := testcheck.Must(trainingdata.NewStream(l.data, state))(t)
	batcher := testcheck.Must(trainingdata.NewBatcher(stream, trainingdata.BatchPolicy{Examples: 1, DecodeWorkers: 1, MaxBytes: adapterAcceptanceMemory}))(t)
	return batcher
}

type adapterUpdateReceipt struct {
	ID        string
	RawTarget string
	Loss      float64
	Update    optimizer.StepResult
	Stream    trainingdata.StreamState
}

func (l *adapterLifecycle) update(t *testing.T, batcher *trainingdata.Batcher) adapterUpdateReceipt {
	t.Helper()
	batch, err := batcher.Next(t.Context())
	if err != nil || len(batch.Examples) != 1 {
		t.Fatalf("batch: %v", err)
	}
	example := batch.Examples[0]
	if example.ID != l.fixture.record.RowID || len(example.Values) != 2 {
		t.Fatal("source identity differs")
	}
	raw := string(example.Values[1].Data)
	if raw != l.fixture.record.Text {
		t.Fatal("raw target was modified")
	}
	target, err := l.transform.Apply(raw)
	testcheck.NoError(t, err)
	tokenizer, err := hfbpe.Load(l.fixture.modelRoot)
	testcheck.NoError(t, err)
	tokens, err := tokenizer.Encode(target)
	if err != nil || !slices.Equal(tokens, l.fixture.targets) {
		t.Fatalf("target: %v", err)
	}
	// Features are immutable and reused only after the source owner has admitted
	// the same pinned audio. No reference transcript enters inference.
	training := adaptertrain.LinearCTCExample{Hidden: l.hidden, Frames: l.frames, Targets: tokens}
	execution, err := l.adapter.Bind(t.Context())
	testcheck.NoError(t, err)
	testcheck.NoError(t, execution.Run(&training))
	return adapterUpdateReceipt{ID: example.ID, RawTarget: raw, Loss: training.Loss, Update: training.Update, Stream: batch.State}
}

func (l *adapterLifecycle) publish(t *testing.T, directory string, state trainingdata.StreamState) trainingprogram.Checkpoint {
	t.Helper()
	spec := trainingprogram.CheckpointSpec{RunPlan: l.plan.ID(), Program: l.adapter.Program().ID(), Model: l.base.Model, Dataset: l.spec.Dataset, Split: l.spec.Split,
		Stream: trainingprogram.DatasetState{Identity: state.Identity, Position: state.Position}, RNG: l.rng(state.Position), Processors: l.plan.Processors(),
		Lineage: []trainingprogram.LineageParent{{Artifact: l.base.Model, Relation: artifact.RelationDependsOn}, {Artifact: l.spec.Dataset, Relation: artifact.RelationDependsOn}, {Artifact: l.spec.Split, Relation: artifact.RelationDependsOn}}}
	checkpoint := testcheck.Must(trainingworkflow.PublishInputProjection(directory, l.adapter, l.binding, spec))(t)
	return checkpoint
}

func TestASRAdapterPublicationAcceptance(t *testing.T) {
	t.Parallel()
	l := newAdapterLifecycle(t)
	step := l.update(t, l.batcher(t, nil))
	directory := filepath.Join(l.roots.Checkpoints, "checkpoint")
	checkpoint := l.publish(t, directory, step.Stream)
	content, err := checkpoint.Content()
	if err != nil || content.Descriptor.ID != checkpoint.ID() {
		t.Fatalf("canonical checkpoint: %v", err)
	}
	batch, err := checkpoint.Batch("adapter/checkpoint", directory)
	l.commit(t, batch, err)
	// The weights, the checkpoint document, and its resume sidecar's
	// document and momentum.
	const publicationFiles = 4
	entries, err := os.ReadDir(directory)
	if err != nil || len(entries) != publicationFiles {
		t.Fatalf("adapter publication must contain only weights and checkpoint state: %v", err)
	}
	loaded, err := l.fixture.encoder.WithOutputProjection(t.Context(), directory, l.binding, checkpoint.Weights)
	testcheck.NoError(t, err)
	var workspace speechrecognition.Workspace
	hidden, frames, err := loaded.Encode(t.Context(), l.fixture.features, l.fixture.frames, &workspace, nil)
	if err != nil || !slices.Equal(hidden, l.hidden) || frames != l.frames {
		t.Fatalf("frozen encoder changed: %v", err)
	}
	logits, err := loaded.Project(t.Context(), hidden, frames, &workspace)
	testcheck.NoError(t, err)
	execution, err := l.adapter.Bind(t.Context())
	testcheck.NoError(t, err)
	forward, err := execution.Select(trainingprogram.PhaseForward)
	testcheck.NoError(t, err)
	example := adaptertrain.LinearCTCExample{Hidden: l.hidden, Frames: l.frames, Targets: l.fixture.targets}
	if err := forward.Run(&example); err != nil || !slices.Equal(example.Logits, logits) {
		t.Fatalf("loaded adapter logits differ: %v", err)
	}
	tokens, err := speechrecognition.GreedyCTC(t.Context(), make([]int, frames), make([]int, frames), example.Logits, frames, l.fixture.encoder.VocabularySize(), l.fixture.blank)
	testcheck.NoError(t, err)
	tokenizer, err := hfbpe.Load(l.fixture.modelRoot)
	testcheck.NoError(t, err)
	expectedText, err := tokenizer.DecodeStrict(tokens)
	testcheck.NoError(t, err)
	definition, err := modelrecipe.AdaptedTranscriptionDefinition(l.base, checkpoint.ID())
	testcheck.NoError(t, err)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), l.store, "adapter/recipe", definition); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, l.store.Close())
	l.store = testcheck.Must(overgodb.Open(l.storePath))(t)
	session, err := speechrecognition.LoadSession(t.Context(), l.store, definition.ID, adapterAcceptanceMemory)
	testcheck.NoError(t, err)
	defer session.Close()
	transcriber, err := session.Lease(t.Context())
	testcheck.NoError(t, err)
	defer transcriber.Release()
	environment, err := runrecord.CurrentEnvironment("cpu", "go-host")
	testcheck.NoError(t, err)
	content, err = environment.Content()
	l.content(t, content, err)
	commit := strings.TrimSpace(baselineCommand(t, l.fixture.root, "git", "rev-parse", "HEAD"))
	transcript, run, err := transcriber.Transcribe(t.Context(), l.fixture.payload, l.origin, l.policy, recipecontract.SpeechRunBinding{Key: "adapter/reload", CodeCommit: commit, Environment: environment.ID, Dataset: l.spec.Dataset, Split: l.spec.Split})
	if err != nil || run.Outcome != runrecord.OutcomeSucceeded {
		t.Fatalf("adapted transcription: %v", err)
	}
	if transcript.Text != expectedText {
		t.Fatalf("served transcript %q differs from trained adapter %q", transcript.Text, expectedText)
	}
	t.Logf("adapter publication: parameters=%d weights=%s checkpoint=%s; real CPU logits and frozen hidden features exact; transcript=%+v; raw training target preserved; no base copy, activation, held-out WER, HTTP or GPU claim", checkpoint.ParameterCount, checkpoint.Weights, checkpoint.ID(), transcript)
}

func TestASRExactResumeAcceptance(t *testing.T) {
	t.Parallel()
	l := newAdapterLifecycle(t)
	if directory := os.Getenv("OVERGO_ASR_RESUME_CHILD"); directory != "" {
		checkpoint := testcheck.Must(trainingprogram.LoadCheckpoint(directory))(t)
		l.spec.Initial = trainingprogram.InitialStateSpec{Checkpoint: checkpoint.ID()}
		l.plan = testcheck.Must(trainingprogram.CompileTrainingRunPlanFromRepository(t.Context(), l.store, l.spec))(t)
		authority := trainingprogram.ResumeAuthority{Model: l.base.Model, Stream: trainingprogram.DatasetState{Identity: l.data.Identity(), Position: 1}, OptimizerPlan: l.adapter.Program().OptimizerIdentity()}
		restored := testcheck.Must(trainingworkflow.RestoreInputProjection(directory, l.adapter, l.binding, l.plan, authority, l.rng(1)))(t)
		batcher := l.batcher(t, &trainingdata.StreamState{Identity: restored.Stream.Identity, Position: restored.Stream.Position})
		receipts := []adapterUpdateReceipt{l.update(t, batcher), l.update(t, batcher)}
		l.publish(t, directory+"-resumed", receipts[len(receipts)-1].Stream)
		encoded := testcheck.Must(json.Marshal(receipts))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory+"-resumed", "receipts.json"), encoded, 0600))
		return
	}
	verifyAdapterResume(t, l)
}

// verifyAdapterResume shares the actual fresh-process resume proof with the
// served lifecycle. The returned checkpoint contains the third completed update.
func verifyAdapterResume(t *testing.T, l *adapterLifecycle) (trainingprogram.Checkpoint, string) {
	t.Helper()
	batcher := l.batcher(t, nil)
	first := l.update(t, batcher)
	directory := filepath.Join(l.roots.Checkpoints, "resume-checkpoint")
	l.publish(t, directory, first.Stream)
	uninterrupted := []adapterUpdateReceipt{l.update(t, batcher), l.update(t, batcher)}
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: os.Args[0],
		Args: []string{"-test.run=^TestASRExactResumeAcceptance$", "-test.count=1", "-test.v"}, Env: append(os.Environ(), "OVERGO_ASR_RESUME_CHILD="+directory)})
	if err != nil {
		t.Fatalf("fresh process resume: %v\n%s", err, output)
	}
	encoded, err := os.ReadFile(filepath.Join(directory+"-resumed", "receipts.json"))
	testcheck.NoError(t, err)
	var resumed []adapterUpdateReceipt
	testcheck.NoError(t, json.Unmarshal(encoded, &resumed))
	if !reflect.DeepEqual(uninterrupted, resumed) {
		t.Fatal("fresh-process next batches, raw targets, losses or updates differ")
	}
	final, err := trainingprogram.LoadCheckpoint(directory + "-resumed")
	testcheck.NoError(t, err)
	state, err := l.adapter.OptimizerSnapshot()
	if err != nil || !reflect.DeepEqual(state, final.Optimizer) || !reflect.DeepEqual(l.rng(3), final.RNG) {
		t.Fatalf("optimizer/scheduler/RNG differs: %v", err)
	}
	weights, err := adaptertrain.LoadInputProjection(directory+"-resumed", l.binding, final.Weights, l.adapter.Program().Parameters()[0].Rows, l.adapter.StorageBytes())
	if err != nil || !slices.Equal(weights, adapterWeights(t, l.adapter, l.binding)) {
		t.Fatalf("later parameters differ: %v", err)
	}
	t.Logf("fresh-process exact resume: checkpoint after update 1; updates 2 and 3 match next-batch identity, raw targets, losses, parameters, Muon momentum, constant scheduler, RNG and stream cursor; real train.100 rows=1; no shuffle, stochastic augmentation, quality or GPU claim")
	return final, directory + "-resumed"
}
