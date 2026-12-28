package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// activatedImageModel publishes a model with bytes on disk and a verified
// oscillator image activation: the smallest generation recipe the store
// can declare, with no profile and host placement.
func activatedImageModel(t *testing.T, store *overgodb.Store) artifact.ID {
	t.Helper()
	return activateModel(t, store, oscillatorImageDefinition)
}

func oscillatorImageDefinition(modelID artifact.ID) (recipe.Definition, error) {
	return modelrecipe.GenerationDefinition(modelrecipe.ModuleOscillatorImagePrepare, modelID, artifact.ID{})
}

// activateModel publishes a model with bytes on disk and a verified
// activation of the definition built over it.
func activateModel(t *testing.T, store *overgodb.Store, define func(artifact.ID) (recipe.Definition, error)) artifact.ID {
	t.Helper()
	modelsDir := store.DataRoots().Models
	testcheck.NoError(t, os.MkdirAll(modelsDir, 0o755))
	dir := testcheck.Must(os.MkdirTemp(modelsDir, "model-*"))(t)
	location := filepath.Join(dir, "model.safetensors")
	testcheck.NoError(t, os.WriteFile(location, []byte("oscillator-weights"), 0o600))
	return activateModelAt(t, store, location, define)
}

// activateModelAt publishes the weights file at location as a model and a
// verified activation of the definition built over it.
func activateModelAt(t *testing.T, store *overgodb.Store, location string, define func(artifact.ID) (recipe.Definition, error)) artifact.ID {
	t.Helper()
	ctx := t.Context()
	model, definition := candidateModelAt(t, store, location, define)
	if _, _, err := modelrecipe.Transition(ctx, store, "fixture/generation/validated/"+definition.ID.String(), definition, recipe.StatusValidated, nil, nil); err != nil {
		t.Fatal(err)
	}
	verification := testcheck.Must(modelrecipetest.PublishVerification(ctx, store, "fixture/generation/evidence/"+definition.ID.String(), definition.ID))(t)
	if _, _, err := modelrecipe.ActivateVerified(ctx, store, "fixture/generation/active/"+definition.ID.String(), definition, verification,
		recipe.EvidenceVerified, "generation workspace fixture", nil, nil); err != nil {
		t.Fatal(err)
	}
	return model
}

// candidateModelAt publishes the weights file at location as a model and the
// definition built over it as its candidate, as a registration does.
func candidateModelAt(t *testing.T, store *overgodb.Store, location string, define func(artifact.ID) (recipe.Definition, error)) (artifact.ID, recipe.Definition) {
	t.Helper()
	ctx := t.Context()
	payload := testcheck.Must(os.ReadFile(location))(t)
	weights := testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload)
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: weights,
	}}))(t)
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key:       "fixture/generation/model/" + manifest.ID.String(),
		Artifacts: []artifact.Descriptor{{ID: weights, Size: uint64(len(payload))}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{Location: artifact.Location{
			Artifact: weights, Kind: artifact.LocationFile, Value: location,
		}, Action: artifact.LocationAdd}},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(define(manifest.ID))(t)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "fixture/generation/candidate/"+definition.ID.String(), definition); err != nil {
		t.Fatal(err)
	}
	return manifest.ID, definition
}

// writeOscillator writes into a folder of models an oscillator image model of Un-0's geometry with decoder blocks of four
// channels, its weights drawn from a fixed seed, and returns its weights file: a model the oscillator's runtime loads
// and runs on the host, for a test of the path a generation takes rather than of the numbers it makes.
func writeOscillator(t *testing.T, models string) string {
	t.Helper()
	const n, conditioning, classes, channels, side, width, taps = 6, 2, 2, 3, 2, 4, 9
	directory := filepath.Join(models, "oscillator")
	testcheck.NoError(t, os.MkdirAll(directory, 0o755))
	testcheck.NoError(t, jsonfile.Write(filepath.Join(directory, "config.json"), map[string]any{
		"model_type": "un0", "n": n, "n_cond": conditioning, "n_classes": classes, "in_channels": channels, "in_h": side, "in_w": side,
		"out_channels": channels, "num_steps": 4, "dt": 0.25, "k_scale": 1, "k_cond_scale": 1, "k_drive_scale": 1,
		"relativization": "ref_oscillator", "encoding": "sin_cos", "tanh_out": true, "block_channels": []int{width, width},
	}, 0o644))
	random := rand.New(rand.NewPCG(1, 2))
	tensors, shapes := map[string][]float32{}, map[string][]int{}
	draw := func(name string, elements int, scale float32) {
		values := make([]float32, elements)
		for index := range values {
			values[index] = scale * (2*random.Float32() - 1)
		}
		tensors["un0."+name], shapes["un0."+name] = values, []int{elements}
	}
	draw("omega", n, 1)
	draw("omega_cond", conditioning, 1)
	draw("k", n*n, 1)
	draw("k_cond", conditioning*conditioning, 1)
	draw("k_drive", classes*n*conditioning, 1)
	for block, in := range []int{channels, width} {
		draw(fmt.Sprintf("blocks.%d.w1", block), width*in*taps, 0.2)
		draw(fmt.Sprintf("blocks.%d.b1", block), width, 1)
		draw(fmt.Sprintf("blocks.%d.w2", block), width*width*taps, 0.2)
		draw(fmt.Sprintf("blocks.%d.b2", block), width, 1)
	}
	draw("to_out.weight", channels*width*taps, 0.2)
	draw("to_out.bias", channels, 1)
	weights := filepath.Join(directory, "model.safetensors")
	testcheck.NoError(t, safetensors.Save(weights, tensors, shapes, nil))
	return weights
}

// TestGenerationWorkspaceGeneratesAndReplaysAnImage generates an image through the workspace with an oscillator image
// model written for the test (writeOscillator), published as a PNG artifact whose run's input is the runtime's own
// request document; the request resubmitted unchanged answers with the same output behind the same request document (a
// page's regenerate), and the request with another seed with a different output. The test had listed the live store's
// media activations and generated with the oscillator's weights there (store-pins/reasons-first): the listing was the
// live store's state, and the weights' numbers are the oscillator's golden tests' to hold.
func TestGenerationWorkspaceGeneratesAndReplaysAnImage(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	activateModelAt(t, store, writeOscillator(t, store.DataRoots().Models), oscillatorImageDefinition)
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 256)
	capabilities, err := workspace.WorkflowCapabilities(ctx, workflowGeneration)
	if err != nil || len(capabilities) != 1 || capabilities[0].Refusal != "" {
		t.Fatalf("capabilities = %+v, %v", capabilities, err)
	}
	reporter := &recordingReporter{}
	completion := testcheck.Must(workspace.ExecuteWorkflow(ctx, workflowGeneration, capabilities[0], json.RawMessage(`{"class":1,"seed":424242}`), reporter))(t)
	descriptor, found, err := store.Artifact(ctx, completion.Outputs[0])
	if err != nil || !found || descriptor.MediaType != media.PNGMediaType {
		t.Fatalf("output artifact = %+v found=%v err=%v", descriptor, found, err)
	}
	// The runtime's own input document (the decoded request under the capability's input schema) is the run's input,
	// never a second record.
	request, err := requireRecordedRequest(ctx, store, completion.Run)
	if err != nil || !strings.HasSuffix(request.Schema, "-input.v1") {
		t.Fatalf("request record = %+v, %v", request, err)
	}
	replayed := testcheck.Must(workspace.ExecuteWorkflow(ctx, workflowGeneration, capabilities[0], json.RawMessage(`{"class":1,"seed":424242}`), reporter))(t)
	again, err := requireRecordedRequest(ctx, store, replayed.Run)
	if err != nil || again.ID != request.ID || replayed.Outputs[0] != completion.Outputs[0] {
		t.Fatalf("replay = %+v request %s, %v; want output %s behind %s", replayed, again.ID, err, completion.Outputs[0], request.ID)
	}
	varied, err := workspace.ExecuteWorkflow(ctx, workflowGeneration, capabilities[0], json.RawMessage(`{"class":1,"seed":424243}`), reporter)
	if err != nil || varied.Outputs[0] == completion.Outputs[0] {
		t.Fatalf("varied = %+v, %v", varied, err)
	}
}

// tinyPNG is a valid one-pixel RGB PNG as an executor would encode it.
func tinyPNG(t *testing.T) latentimage.EncodedImage {
	t.Helper()
	canvas := image.NewRGBA(image.Rect(0, 0, 2, 2))
	canvas.Set(0, 0, color.RGBA{R: 255, A: 255})
	var buffer bytes.Buffer
	testcheck.NoError(t, png.Encode(&buffer, canvas))
	return latentimage.EncodedImage{Data: buffer.Bytes(), MediaType: media.PNGMediaType, Channels: media.RGBChannels, Height: 2, Width: 2, Maximum: 1}
}

type recordingReporter struct{ published bool }

func (r *recordingReporter) OperationID() artifact.ID { return artifact.ID{} }
func (r *recordingReporter) Progress(uint64, *uint64) {}
func (r *recordingReporter) Metric(operation.Metric)  {}
func (r *recordingReporter) Attempt(artifact.ID)      {}
func (r *recordingReporter) Text(string)              {}
func (r *recordingReporter) Publishing()              { r.published = true }

// TestGenerationWorkspaceIdentityRefresh requires repeated listings to
// retain the digest memo while still rejecting changed model bytes.
func TestGenerationWorkspaceIdentityRefresh(t *testing.T) {
	t.Parallel()
	_, store := overgodbtest.DataRoot(t)
	activatedImageModel(t, store)
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 16)
	capabilities, err := workspace.WorkflowCapabilities(t.Context(), workflowGeneration)
	if err != nil || len(capabilities) != 1 {
		t.Fatalf("initial capabilities = %+v, %v", capabilities, err)
	}
	memo := workspace.memo
	if memo == nil {
		t.Fatal("identity memo was not retained")
	}
	t.Run("concurrent readers", func(t *testing.T) {
		for range 4 {
			t.Run("listing", func(t *testing.T) {
				t.Parallel()
				listed, err := workspace.WorkflowCapabilities(t.Context(), workflowGeneration)
				if err != nil || len(listed) != 1 {
					t.Fatalf("repeat capabilities = %+v, %v", listed, err)
				}
			})
		}
	})
	if workspace.memo != memo {
		t.Fatal("repeated listing discarded verified identities")
	}
	testcheck.NoError(t, os.WriteFile(capabilities[0].Location, []byte("changed oscillator weights"), 0o600))
	if listed, err := workspace.WorkflowCapabilities(t.Context(), workflowGeneration); err != nil || len(listed) != 0 {
		t.Fatalf("changed bytes must not remain present: %+v, %v", listed, err)
	}
	ctx, cancel := context.WithCancelCause(t.Context())
	cancel(nil)
	if _, err := workspace.WorkflowCapabilities(ctx, workflowGeneration); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled listing = %v", err)
	}
}

// TestGenerationWorkspaceListsAndRunsStoreActivations pins the workspace
// over a store: the activation lists with the controls its request type
// declares, the run reaches the catalog's executor with the model bytes,
// and the output comes back as a PNG artifact behind a run record.
func TestGenerationWorkspaceListsAndRunsStoreActivations(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	modelID := activatedImageModel(t, store)
	var executedPath, executedInput string
	// The executor records the request it decoded, as the runtime does, and
	// the envelope carries it out for the run to cite.
	requestContract := artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.test-image-gen-input.v1"}
	catalog := map[recipe.Task]mediacapability.Capability{recipe.TaskImageGen: {
		Execute: func(_ context.Context, _ artifact.Repository, path string, _ modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
			executedPath, executedInput = path, raw
			request, err := requestContract.ContentBytes([]byte(raw))
			if err != nil {
				return nil, err
			}
			return capabilityruntime.Measured{Output: tinyPNG(t), Input: request}, nil
		},
	}}
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(catalog, mediacapability.Controls, mediacapability.OutputContent), 16)
	capabilities, err := workspace.WorkflowCapabilities(ctx, workflowGeneration)
	if err != nil || len(capabilities) != 1 {
		t.Fatalf("capabilities = %+v, %v", capabilities, err)
	}
	capability := capabilities[0]
	if capability.Task != recipe.TaskImageGen || capability.Model != modelID || capability.Refusal != "" || capability.Name != filepath.Base(filepath.Dir(capability.Location)) {
		t.Fatalf("capability = %+v", capability)
	}
	names := map[string]string{}
	for _, control := range capability.Controls {
		names[control.Name] = string(control.Type)
	}
	if names["class"] != "integer" || names["seed"] != "integer" {
		t.Fatalf("controls = %v", names)
	}
	testcheck.NoError(t, validateWorkflowCapabilities(capabilities))
	if training, err := workspace.WorkflowCapabilities(ctx, WorkflowTraining); err != nil || training != nil {
		t.Fatalf("training kind answered %+v, %v", training, err)
	}

	reporter := &recordingReporter{}
	completion := testcheck.Must(workspace.ExecuteWorkflow(ctx, workflowGeneration, capability, json.RawMessage(`{"class":1,"seed":7}`), reporter))(t)
	if !reporter.published || completion.Run.Kind() != artifact.KindRun || len(completion.Outputs) != 1 {
		t.Fatalf("completion = %+v published=%v", completion, reporter.published)
	}
	// Media executors read a repository directory: the one holding the file
	// the catalog resolved.
	if executedPath != filepath.Dir(capability.Location) || !strings.HasSuffix(capability.Location, "model.safetensors") || executedInput != `{"class":1,"seed":7}` {
		t.Fatalf("executor saw path %q input %q for %q", executedPath, executedInput, capability.Location)
	}
	descriptor, found, err := store.Artifact(ctx, completion.Outputs[0])
	if err != nil || !found || descriptor.MediaType != media.PNGMediaType {
		t.Fatalf("output artifact = %+v found=%v err=%v", descriptor, found, err)
	}
	// The run cites the request document the executor recorded as its one
	// input: the stored record a gallery opens and a page regenerates from.
	request, err := requireRecordedRequest(ctx, store, completion.Run)
	if err != nil || request.Schema != requestContract.Schema {
		t.Fatalf("request record = %+v, %v", request, err)
	}
	// A submission's sources (a prompt enhancement the page accepted) are
	// the run's inputs beside the request, so the original stays its source.
	enhancement := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: promptEnhancementSchema}.ContentBytes([]byte(`{"original":"a square","enhanced":"a red square"}`)))(t)
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{Key: "fixture/generation/enhancement", Contents: []artifact.Content{enhancement}}); err != nil {
		t.Fatal(err)
	}
	sourced := testcheck.Must(workspace.ExecuteWorkflow(withWorkflowSources(ctx, []artifact.ID{enhancement.Descriptor.ID}), workflowGeneration, capability, json.RawMessage(`{"class":1,"seed":8}`), reporter))(t)
	run, err := runrecord.RequireRun(ctx, store, sourced.Run)
	if err != nil || len(run.Inputs) != 2 || !slices.Contains(run.Inputs, enhancement.Descriptor.ID) || slices.Contains(run.Inputs, request.ID) {
		t.Fatalf("sourced run = %+v, %v", run, err)
	}
	if _, err := workspace.ExecuteWorkflow(ctx, workflowGeneration, WorkflowCapability{Task: recipe.TaskSpeech, Recipe: capability.Recipe}, json.RawMessage(`{}`), reporter); err == nil {
		t.Fatal("a recipe ran under a task it does not serve")
	}
}

// requireRecordedRequest reads the one input a generation run cites and
// requires it to be a stored JSON document: the request record.
func requireRecordedRequest(ctx context.Context, store *overgodb.Store, runID artifact.ID) (artifact.Descriptor, error) {
	run, err := runrecord.RequireRun(ctx, store, runID)
	if err != nil {
		return artifact.Descriptor{}, err
	}
	if len(run.Inputs) != 1 {
		return artifact.Descriptor{}, fmt.Errorf("run %s cites %d inputs", runID, len(run.Inputs))
	}
	descriptor, reader, found, err := store.OpenContent(ctx, run.Inputs[0])
	if err != nil || !found {
		return descriptor, errors.Join(errors.New("request record is not stored"), err)
	}
	var request map[string]any
	if err := json.NewDecoder(reader).Decode(&request); err != nil || descriptor.MediaType != artifact.JSONMediaType {
		return descriptor, fmt.Errorf("request record is not a JSON document: %v", err)
	}
	return descriptor, nil
}

// The workspace offers candidates that a person can try. Only the
// activated encoder is an MCP tool.
func TestMCPListsActiveImageEncoder(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	define := func(model artifact.ID) (recipe.Definition, error) {
		return modelrecipe.CapabilityDefinition(recipe.TaskImageEmbedding, model)
	}
	location := filepath.Join(roots.Models, "candidate.safetensors")
	testcheck.NoError(t, os.WriteFile(location, []byte("candidate"), 0600))
	candidateModelAt(t, store, location, define)
	model := activateModel(t, store, define)
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 16)
	listed := testcheck.Must(workspace.WorkflowCapabilities(t.Context(), workflowGeneration))(t)
	if len(listed) != 2 || listed[0].Model != model || listed[1].Refusal != "" {
		t.Fatalf("want an activation and a runnable candidate, got %+v", listed)
	}
	h := testcheck.Must(New(Config{Repository: store, Workflows: workspace, APIKey: testAPIKey}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = h.Close() })
	tools := listedMCPTools(t, h)
	if len(tools) != 1 || !strings.Contains(tools[0].Description, listed[0].Recipe.String()) || !slices.Equal(tools[0].InputSchema.Required, []string{"image"}) {
		t.Fatalf("unexpected tools: %+v", tools)
	}
}
