package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/latentimage"
	"overgo/internal/libraryintake"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// mossGenerationFixture binds real source registration to hermetic execution and activation.
//   - Model execution is hermetic here and is compared with native fixtures in latentimage.
//   - Functional validation is exercised with the native compact model in libraryintake.
type mossGenerationFixture struct {
	handler   *Handler
	workspace *storeGenerationWorkspace
	store     *overgodb.Store
	root      string
	mu        sync.Mutex
	inputs    []latentimage.Request
	// drawn, where set, is the prompt and negative prompt the stand-in reports each picture drawn from, as the picture
	// capability reports them (moss-prompts-used); unset, a picture reports none.
	drawn func(latentimage.Request) (prompt, negative string)
	// before, where set, is the picture the stand-in says each picture was before its finishing sharpened it, as MOSS's
	// picture says (moss-sharpened-pair); unset, a picture was not sharpened.
	before []byte
	// previewed are the inputs the capability's preview was asked, as they came.
	previewed []string
}

func (fixture *mossGenerationFixture) requests() []latentimage.Request {
	fixture.mu.Lock()
	defer fixture.mu.Unlock()
	return append([]latentimage.Request(nil), fixture.inputs...)
}

// heldSession is a stand-in session's request hook (newMOSSGenerationFixture) that holds the run it is given until
// release is closed, started closed as the run reaches it, so a page is driven while the run draws.
func heldSession() (hold func(context.Context, artifact.Repository, modelrecipe.CapabilityEvidenceSelection, latentimage.Request) error, started, release chan struct{}) {
	started, release = make(chan struct{}), make(chan struct{})
	return func(ctx context.Context, _ artifact.Repository, _ modelrecipe.CapabilityEvidenceSelection, _ latentimage.Request) error {
		close(started)
		select {
		case <-release:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}, started, release
}

func newMOSSGenerationFixture(t *testing.T, onRequest func(context.Context, artifact.Repository, modelrecipe.CapabilityEvidenceSelection, latentimage.Request) error) *mossGenerationFixture {
	t.Helper()
	extracted := testutil.ExtractTarGzip(t, testcheck.FixturePath(t, "fixtures/moss/generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	roots, store := overgodbtest.DataRoot(t)
	root := filepath.Join(roots.Models, "moss-generator")
	testcheck.NoError(t, os.Rename(extracted, root))
	fixture := &mossGenerationFixture{store: store, root: root}
	image := tinyPNG(t)
	inputContract := artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.test-moss-request.v1"}
	catalog := map[recipe.Task]mediacapability.Capability{recipe.TaskImageGen: {
		Execute: func(ctx context.Context, repository artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
			var executed latentimage.Request
			if path != root || len(execution.Program.Stages()) != 3 {
				t.Error("component execution lost", path)
			}
			if err := strictjson.DecodeBytes([]byte(raw), &executed); err != nil {
				return nil, err
			}
			fixture.mu.Lock()
			fixture.inputs = append(fixture.inputs, executed)
			fixture.mu.Unlock()
			if err := latentimage.ValidateRequest(executed); err != nil {
				return nil, err
			}
			if onRequest != nil {
				if err := onRequest(ctx, repository, execution, executed); err != nil {
					return nil, err
				}
			}
			if executed.Prompt == "cancel" {
				<-ctx.Done()
				return nil, ctx.Err()
			}
			input, err := inputContract.ContentBytes([]byte(raw))
			picture := image
			fixture.mu.Lock()
			drawn, before := fixture.drawn, fixture.before
			fixture.mu.Unlock()
			if drawn != nil {
				picture.Prompt, picture.NegativePrompt = drawn(executed)
			}
			if before != nil {
				picture.Drawn = before
			}
			return capabilityruntime.Measured{Output: picture, Input: input}, err
		},
		Preview: func(_ context.Context, _ artifact.Repository, path string, _ modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
			if path != root {
				t.Error("preview lost the model's path", path)
			}
			fixture.mu.Lock()
			fixture.previewed = append(fixture.previewed, raw)
			fixture.mu.Unlock()
			return image, nil
		},
	}}
	intake := LibraryIntake{ModelFiles: libraryintake.ModelFiles, Register: libraryintake.Register,
		Validate: func(ctx context.Context, store *overgodb.Store, path, projector string) (operation.Request, operation.Executor, error) {
			receipt, err := libraryintake.Register(ctx, store, path, projector)
			if err != nil {
				return operation.Request{}, nil, err
			}
			definition, err := recipe.RequireDefinition(ctx, store, receipt["recipe"].(artifact.ID))
			if err != nil {
				return operation.Request{}, nil, err
			}
			return operation.Request{Task: definition.Task, Recipe: definition.ID}, func(ctx context.Context, reporter operation.Reporter) (operation.Completion, error) {
				verification, err := modelrecipetest.PublishVerification(ctx, store, "fixture/moss-http", definition.ID)
				if err == nil {
					err = modelrecipe.ActivateCapability(ctx, store, definition, verification, recipe.EvidenceVerified, "hermetic HTTP activation fixture")
				}
				return operation.Completion{Run: verification.Run}, err
			}, nil
		},
	}
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(catalog, mediacapability.Controls, mediacapability.OutputContent), 16)
	handler := testcheck.Must(New(Config{Repository: store, Workflows: workspace, LibraryIntake: intake}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = handler.Close() })
	fixture.handler, fixture.workspace = handler, workspace
	return fixture
}

// TestMOSSImageGenerationContract checks registration, activation and retained HTTP outcomes.
func TestMOSSImageGenerationContract(t *testing.T) {
	t.Parallel()
	fixture := newMOSSGenerationFixture(t, nil)
	handler, workspace, store, root := fixture.handler, fixture.workspace, fixture.store, fixture.root
	image := tinyPNG(t)
	request := func(method, path string, body any, status int, out any) {
		t.Helper()
		var raw []byte
		if body != nil {
			raw = testcheck.Must(json.Marshal(body))(t)
		}
		response := serveTestRequest(handler, method, path, string(raw))
		if response.Code != status {
			t.Fatalf("%s %s: %d %s", method, path, response.Code, response.Body)
		}
		if out != nil {
			testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), out))
		}
	}
	var receipt struct{ Recipe artifact.ID }
	request(http.MethodPost, "/library/register", map[string]any{"kind": "model", "path": root}, http.StatusOK, &receipt)
	if !receipt.Recipe.Valid() {
		t.Fatal("registered recipe missing")
	}
	// An operation cancelled before it is prepared does not execute; one cancelled as it executes returns no run of its
	// own. Each keeps a cancelled run.
	t.Run("cancelled", func(t *testing.T) {
		for _, prepared := range []bool{false, true} {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if !prepared {
				cancel()
			}
			called := false
			completion, err := handler.executeObservedOperation(ctx, &recordingReporter{}, recipe.TaskImageGen, receipt.Recipe, artifact.ID{}, func(ctx context.Context, _ operation.Reporter) (operation.Completion, error) {
				called = true
				cancel()
				return operation.Completion{}, ctx.Err()
			})
			if called != prepared || !errors.Is(err, context.Canceled) {
				t.Fatalf("a cancelled operation, prepared %t, executed %t and ended %v", prepared, called, err)
			}
			run, err := runrecord.RequireExactRun(t.Context(), store, completion.Run)
			if err != nil || run.Outcome != runrecord.OutcomeCancelled {
				t.Fatalf("a cancelled operation, prepared %t, keeps the run %+v: %v", prepared, run, err)
			}
		}
	})
	listed, err := workspace.WorkflowCapabilities(t.Context(), workflowGeneration)
	// An unvalidated candidate is offered to run, its state beside it.
	if err != nil || len(listed) != 1 || listed[0].Refusal != "" || listed[0].Recipe != receipt.Recipe || listed[0].Verification != modelrecipe.StateNotVerified {
		t.Fatal("unvalidated candidate not offered", listed, err)
	}
	var submission workflowResponse
	request(http.MethodPost, "/library/validate", map[string]any{"path": root}, http.StatusAccepted, &submission)
	var status operation.Status
	request(http.MethodGet, "/operations/wait?id="+submission.Operation.String(), nil, http.StatusOK, &status)
	if status.State != operation.StateCompleted || status.Task != recipe.TaskImageGen {
		t.Fatal("validation task or completion lost", status)
	}
	listed, err = workspace.WorkflowCapabilities(t.Context(), workflowGeneration)
	if err != nil || len(listed) != 1 || listed[0].Refusal != "" || listed[0].Recipe != receipt.Recipe || listed[0].Verification != modelrecipe.StateVerified {
		t.Fatal("activation not offered", listed, err)
	}
	controls := listed[0].Controls
	if len(controls) != 16 {
		t.Fatal("unsupported controls offered", controls)
	}
	for _, c := range controls {
		if c.Name == "guidance_scale" && (!c.Advanced || c.Bounds == nil || c.Bounds.Default != 3) {
			t.Fatal("guidance declaration lost", c)
		}
		// The page offers the MOSS Ultra workflow's six section presets (moss-ultra-compare/section-presets) as its section,
		// first and in the workflow's order, each by its plain name (moss-page/sections), then its authors' tutorial
		// setting and the 8-bit speed tier its readings admit beside their recipe; a guidance preset reaches it only on a
		// measured gain, which none has shown (common-controls/gain-only).
		if c.Name == "preset" && (c.Advanced || c.Role != "section" || c.Names["ultra-depth-control-turbo"] != "Depth control (Turbo)" || !slices.Equal(c.Choices, []string{"ultra-text-to-image",
			"ultra-image-to-image", "ultra-depth-control", "ultra-text-to-image-turbo", "ultra-image-to-image-turbo", "ultra-depth-control-turbo", "comfy-tutorial", "eight-bit-attention"})) {
			t.Fatal("MOSS's presets are not offered as its section", c)
		}
	}
	for _, prompt := range []string{"  blue cube\n", "<objects>\nblue cube (0, 0, 16, 16)\n</objects>"} {
		input := map[string]any{"prompt": prompt, "width": 32, "height": 48, "steps": 3, "guidance_scale": 0}
		request(http.MethodPost, "/generation/run", map[string]any{"task": recipe.TaskImageGen, "recipe": receipt.Recipe, "input": input}, http.StatusAccepted, &submission)
		request(http.MethodGet, "/operations/wait?id="+submission.Operation.String(), nil, http.StatusOK, &status)
		inputs := fixture.requests()
		executed := inputs[len(inputs)-1]
		if status.State != operation.StateCompleted || len(status.Outputs) != 1 || executed.Prompt != prompt || executed.GuidanceScale == nil || *executed.GuidanceScale != 0 {
			t.Fatal("request or output differs", status, executed)
		}
		content, present, err := artifact.ReadContent(t.Context(), store, status.Outputs[0])
		if err != nil || !present || !bytes.Equal(content.Data, image.Data) {
			t.Fatal("published PNG differs", err)
		}
	}
	request(http.MethodPost, "/generation/run", map[string]any{"task": recipe.TaskImageGen, "recipe": receipt.Recipe, "input": map[string]any{"prompt": "cube", "mu": 1}}, http.StatusBadRequest, nil)
	for _, mode := range []string{"invalid", "cancel", "retry"} {
		input := map[string]any{"prompt": "blue cube", "width": 32, "height": 48}
		if mode == "invalid" {
			input["width"] = 0
		}
		if mode == "cancel" {
			input["prompt"] = "cancel"
		}
		request(http.MethodPost, "/generation/run", map[string]any{"task": recipe.TaskImageGen, "recipe": receipt.Recipe, "input": input}, http.StatusAccepted, &submission)
		if mode == "cancel" {
			request(http.MethodPost, "/operations/cancel", map[string]any{"id": submission.Operation}, http.StatusAccepted, nil)
		}
		status = operation.Status{}
		request(http.MethodGet, "/operations/wait?id="+submission.Operation.String(), nil, http.StatusOK, &status)
		want := map[string]operation.State{"invalid": operation.StateFailed, "cancel": operation.StateCancelled, "retry": operation.StateCompleted}[mode]
		if status.State != want || mode != "retry" && len(status.Outputs) != 0 {
			t.Fatal("failure or recovery state differs", mode, status)
		}
	}
}
