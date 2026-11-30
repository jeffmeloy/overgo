package mediacapability

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/latentimage"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

func TestMOSSResidentSession(t *testing.T) {
	cudatest.Require(t)
	root := testutil.ExtractTarGzip(t, filepath.Join("..", "..", "fixtures", "moss", "generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	source := testcheck.Must(Catalog[recipe.TaskImageGen].Resolve(t.Context(), root))(t)
	if len(source.Manifests) != 3 {
		t.Fatal("component manifests missing")
	}
	definition, facts, err := source.Define(source.Inventory.Manifest.ID)
	testcheck.NoError(t, err)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	store := overgodbtest.Open(t, t.TempDir())
	batch := testcheck.Must(source.Inventory.Batch(t.Name()))(t)
	batch.Contents = append(batch.Contents, facts...)
	batch.Manifests = append(batch.Manifests, source.Manifests...)
	if err = modelrecipe.PublishFacts(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	execution := testcheck.Must(modelrecipe.CompileCandidateExecution(t.Context(), store, program))(t)
	director := pictureService(t)
	serve := func(ctx context.Context, request latentimage.Request) (capabilityruntime.Measured, error) {
		b, err := json.Marshal(request)
		if err != nil {
			return capabilityruntime.Measured{}, err
		}
		output, err := director.Executor()(capabilityruntime.FreshRun(ctx), store, root, execution, string(b))
		if err != nil {
			return capabilityruntime.Measured{}, err
		}
		measured, ok := output.(capabilityruntime.Measured)
		if !ok {
			return measured, errors.New("missing measured output")
		}
		return measured, nil
	}
	check := func(measured capabilityruntime.Measured, request latentimage.Request) []byte {
		t.Helper()
		image, ok := measured.Output.(latentimage.EncodedImage)
		if !ok || image.Width != request.Width || image.Height != request.Height {
			t.Fatal("image extent or type differs")
		}
		content := testcheck.Must(latentimage.PNGContent(image))(t)
		held, found, err := artifact.ReadContent(t.Context(), store, content.Descriptor.ID)
		if err != nil || !found || !bytes.Equal(held.Data, image.Data) {
			t.Fatal("PNG not retained", err)
		}
		if len(measured.Phases) != len(program.Stages()) || !measured.Input.Descriptor.ID.Valid() {
			t.Fatal("stage or input lineage missing")
		}
		run, err := runrecord.RequireExactRun(t.Context(), store, measured.Run)
		if err != nil || run.Outcome != runrecord.OutcomeSucceeded {
			t.Fatal("successful run absent", err)
		}
		return image.Data
	}
	first := latentimage.Request{Prompt: "blue cube", NegativePrompt: "red", Width: 48, Height: 32, Steps: 3, Seed: 42}
	measured := testcheck.Must(serve(t.Context(), first))(t)
	baseline := check(measured, first)
	// Compare the served PNG against a direct latentimage workflow run on this
	// card so serving cannot alter the verified composition regardless of GPU or
	// cuDNN rounding; native numerical acceptance against float authority remains
	// in latentimage tests.
	pixels := measured.Output.(latentimage.EncodedImage)
	profile := testcheck.Must(latentimage.ResolveProfile(root))(t)
	directGen := testcheck.Must(latentimage.LoadGenerator(t.Context(), root, profile, first))(t)
	defer directGen.Close(context.Background())
	directRuntime := testcheck.Must(workflowruntime.NewForProgram(store, program))(t)
	testcheck.NoError(t, latentimage.RegisterRuntime(directRuntime, source.Inventory.Manifest.ID, directGen))
	directInput := testcheck.Must(capabilityruntime.InputContent("overgo.image-gen-input.v1", first))(t)
	directOp := testcheck.Must(workflowruntime.ExecutionID(definition.ID, t.Name()+"/direct"))(t)
	directResult := testcheck.Must(directRuntime.ExecuteProgram(t.Context(), t.Name()+"/direct", directOp, nil, program,
		map[recipe.PortName]workflowruntime.Value{definition.Inputs[0].Name: workflowruntime.ArtifactValue(definition.Inputs[0].Data, first, directInput)}))(t)
	directOut, ok := directResult.Outputs[definition.Outputs[0].Name].Single()
	if !ok {
		t.Fatal("direct workflow image missing")
	}
	directImage, ok := directOut.Value.(latentimage.EncodedImage)
	if !ok || !bytes.Equal(testutil.CanonicalPNG(t, pixels.Data), testutil.CanonicalPNG(t, directImage.Data)) {
		t.Fatal("serving changed verified composition")
	}
	for _, change := range []func(*latentimage.Request){
		func(r *latentimage.Request) { r.Prompt = "green tree" },
		func(r *latentimage.Request) { r.NegativePrompt = "green" },
		func(r *latentimage.Request) { r.Seed++ },
	} {
		request := first
		change(&request)
		measured = testcheck.Must(serve(t.Context(), request))(t)
		if bytes.Equal(check(measured, request), baseline) {
			t.Fatal("request change did not reach generator")
		}
		if measured.Load != 0 {
			t.Fatal("compatible request reloaded model")
		}
	}
	// Two requests share one loaded session and cannot overwrite one another.
	var wg sync.WaitGroup
	outputs := make([]capabilityruntime.Measured, 2)
	errorsSeen := make([]error, len(outputs))
	for i := range outputs {
		wg.Go(func() { ; outputs[i], errorsSeen[i] = serve(t.Context(), first) })
	}
	wg.Wait()
	for i, output := range outputs {
		if errorsSeen[i] != nil {
			t.Fatal(errorsSeen[i])
		}
		if !bytes.Equal(check(output, first), baseline) {
			t.Fatal("concurrent request changed output")
		}
	}
	if snapshot := director.Snapshot(); snapshot.Loads != 1 || snapshot.Active != 0 || snapshot.Entries != 1 {
		t.Fatal("unbounded or unreleased session", snapshot)
	}
	// A prompt met again makes few checks of its context: this is one partway through the denoising.
	ctx, cancel := context.WithCancel(t.Context())
	left := 25
	_, err = serve(checkedContext{ctx, cancel, &left}, first)
	cancel()
	if !errors.Is(err, context.Canceled) || left > 0 {
		t.Fatal("request cancellation lost", err, left)
	}
	measured = testcheck.Must(serve(t.Context(), first))(t)
	if !bytes.Equal(check(measured, first), baseline) || measured.Load <= 0 {
		t.Fatal("cancelled session was not replaced cleanly")
	}
	portrait := latentimage.Request{Prompt: "green tree", Width: 32, Height: 48, Steps: 3, Seed: 7}
	measured = testcheck.Must(serve(t.Context(), portrait))(t)
	check(measured, portrait)
	if measured.Load <= 0 || director.Snapshot().Entries != 1 {
		t.Fatal("extent change did not replace bounded session")
	}
	if err = director.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	if snapshot := director.Snapshot(); snapshot.Active != 0 || snapshot.Entries != 0 || !snapshot.Closed {
		t.Fatal("close leaked session", snapshot)
	}
}

// answeredContext is cancelled from its limit-th question on, so a test stops
// source hashing part way through with no timer.
type answeredContext struct {
	context.Context
	asked, limit int
}

func (c *answeredContext) Err() error {
	if c.asked++; c.asked >= c.limit {
		return context.Canceled
	}
	return nil
}

// TestMOSSSourceInventoryCancels holds the shared image source to its request:
// a registration cancelled while the checkpoint's components are hashed stops
// there and publishes nothing, and the same source still resolves afterwards.
func TestMOSSSourceInventoryCancels(t *testing.T) {
	t.Parallel()
	root := testutil.ExtractTarGzip(t, filepath.Join("..", "..", "fixtures", "moss", "generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	capability := Catalog[recipe.TaskImageGen]
	stopped := &answeredContext{Context: t.Context(), limit: 3}
	if _, err := capability.Resolve(stopped, root); !errors.Is(err, context.Canceled) {
		t.Fatal("cancellation lost", err)
	}
	if stopped.asked != stopped.limit {
		t.Fatal("hashing went on past its cancellation", stopped.asked)
	}
	if source, err := capability.Resolve(t.Context(), root); err != nil || len(source.Manifests) != 3 {
		t.Fatal("the source did not resolve after a cancelled attempt", err)
	}
}

// servedPictures is a store a picture by the installed Krea model is served
// from: the model's artifact and its profile.
type servedPictures struct {
	store     *overgodb.Store
	directory string
	execution modelrecipe.CapabilityEvidenceSelection
}

// request is one small picture's request: the prompt and the seed are what
// the test varies.
func (servedPictures) request(t *testing.T, prompt string, seed int64) string {
	t.Helper()
	raw := testcheck.Must(json.Marshal(latentimage.Request{Prompt: prompt, Width: 256, Height: 256, Steps: 8, Seed: seed, DynamicShiftMu: 1.15}))(t)
	return string(raw)
}

// serve serves one picture and gives what the request measured and the
// picture it made.
func (pictures servedPictures) serve(ctx context.Context, t *testing.T, service capabilityruntime.Executor, prompt string, seed int64) (capabilityruntime.Measured, latentimage.EncodedImage) {
	t.Helper()
	output := testcheck.Must(service(ctx, pictures.store, pictures.directory, pictures.execution, pictures.request(t, prompt, seed)))(t)
	measured, _ := output.(capabilityruntime.Measured)
	picture, ok := measured.Output.(latentimage.EncodedImage)
	if !ok {
		t.Fatalf("a served picture is %T", output)
	}
	return measured, picture
}

// pictureService makes a director of picture sessions of its own, closed
// when the test ends at the latest: the device memory of a session a test
// loads is the test's to give back, and two sessions of the model do not fit
// the device together.
func pictureService(t *testing.T) *pictureDirector {
	t.Helper()
	director := testcheck.Must(pictureSessions())(t)
	t.Cleanup(testutil.Closer(t, context.Background(), director))
	return director
}

// checkedContext is cancelled when its error has been asked for a number of
// times: a request's work asks at each tensor it places on the device, so the
// cancellation falls in the middle of that work, at the same place each run.
type checkedContext struct {
	context.Context
	cancel context.CancelFunc
	left   *int
}

func (ctx checkedContext) Err() error {
	if *ctx.left--; *ctx.left == 0 {
		ctx.cancel()
	}
	return ctx.Context.Err()
}
