//go:build cudatest

package latentimage

import (
	"bytes"
	"context"
	"errors"
	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/graphruntime"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
	"path/filepath"
	"testing"
)

func TestMOSSGeneratorComposition(t *testing.T) {
	root, source := compactGeneratorFixture(t)
	var contract struct {
		Comparison struct {
			Tolerances map[string]mossStageTolerance `json:"dtype_tolerances"`
		}
	}
	testcheck.NoError(t, readJSON(filepath.Join("..", "..", "fixtures", "moss", "oracle-contract.json"), &contract))
	identity := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, "reference.safetensors")))(t)
	for _, test := range []struct {
		name, prompt, negative string
		h, w                   int
		seed                   int64
	}{{"rectangle", "blue cube", "red", 32, 48, 42}, {"portrait", "green tree", "", 48, 32, 7}} {
		t.Run(test.name, func(t *testing.T) {
			request := Request{Prompt: test.prompt, NegativePrompt: test.negative, Height: test.h, Width: test.w, Seed: test.seed, Steps: 3}
			draws := mossDraws{root: root, profile: testcheck.Must(ResolveProfile(root))(t)}
			defer closeReporting(t, &draws)
			var report bytes.Buffer
			if err := draws.compareGeneration(t.Context(), test.name, test.name+".", request, identity, source, contract.Comparison.Tolerances, &report); err != nil {
				t.Log(report.String())
				t.Fatal(err)
			}
			t.Log(report.String())
			if bytes.Count(report.Bytes(), []byte("\n")) != 42 {
				t.Fatal("native boundary coverage")
			}
		})
	}
}

// TestMOSSGeneratorRefusesPicturesBeyondTheCard holds an admitted request to a
// failed operation where its shapes overflow or its activations exceed the
// card, before any host allocation of its extent.
func TestMOSSGeneratorRefusesPicturesBeyondTheCard(t *testing.T) {
	root, _ := compactGeneratorFixture(t)
	profile := testcheck.Must(ResolveProfile(root))(t)
	for _, extent := range []int{1 << 34, 1 << 24} {
		request := Request{Prompt: "blue cube", Width: extent, Height: extent, Steps: 1}
		if _, err := LoadGenerator(t.Context(), root, profile, request); err == nil {
			t.Fatal("picture beyond the card admitted", extent)
		}
	}
}

func TestMOSSGeneratorLifecycle(t *testing.T) {
	root, _ := compactGeneratorFixture(t)
	profile := testcheck.Must(ResolveProfile(root))(t)
	request := Request{Prompt: "blue cube", Width: 48, Height: 32, Steps: 1, Seed: 42}
	for _, stage := range []string{"prepare", "integrate", "decode"} {
		t.Run(stage, func(t *testing.T) {
			g, e := LoadGenerator(t.Context(), root, profile, request)
			if e != nil {
				t.Fatal(e)
			}
			defer g.Close()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			g.observe = func(name string, _ []float32) error {
				if stage == "prepare" && name == "conditioning.0.hidden" || stage == "integrate" && name == "prediction.0" || stage == "decode" && name == "pixels" {
					cancel()
				}
				return nil
			}
			session, e := g.prepare(ctx, request)
			if e == nil {
				session, e = g.integrate(ctx, session)
			}
			if e == nil {
				_, e = g.decode(ctx, session)
			}
			if !errors.Is(e, context.Canceled) {
				t.Fatal("cancellation lost", e)
			}
			// A request cancelled after its sampling ended leaves the transformer's weights its session keeps for the next
			// (moss-resident); one cancelled before leaves none.
			sampled := stage == "decode"
			if g.completed || g.rotary.latent != nil || (g.rotary.runtime.StaticBytes() != 0) != sampled || (len(g.rotary.kept) != 0) != sampled {
				t.Fatal("cancelled request published completion or retained temporary resources")
			}
			if e = g.Reset(t.Context(), request); e == nil {
				t.Fatal("failed request reused as completed")
			}
			if e = g.Close(); e != nil {
				t.Fatal(e)
			}
			if g.rotary != nil {
				t.Fatal("closed state retained")
			}
			if e = g.Close(); e != nil {
				t.Fatal(e)
			}
		})
	}
	for _, change := range []func(*Request){func(r *Request) { r.Width++ }, func(r *Request) { r.DynamicShiftMu = 1 }, func(r *Request) { r.NumTrainTimesteps = 7 }, func(r *Request) { r.Steps = -1 }} {
		invalid := request
		change(&invalid)
		if g, e := LoadGenerator(t.Context(), root, profile, invalid); e == nil {
			g.Close()
			t.Fatal("invalid request accepted", invalid)
		}
	}
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, e := LoadGenerator(cancelled, root, profile, request); !errors.Is(e, context.Canceled) {
		t.Fatal("cancelled load accepted", e)
	}
}

func TestResidentWeightShapeRefusal(t *testing.T) {
	root := t.TempDir()
	testcheck.NoError(t, safetensors.Save(filepath.Join(root, "weights.safetensors"), map[string][]float32{"weight": {1, 2, 3, 4, 5, 6}}, map[string][]int{"weight": {2, 3}}, nil))
	b := tensor.NewBuilder()
	weight := b.Input("weight", dtype.F32, tensor.MustShape(2, 3))
	out := b.Scale(weight, 2)
	session, err := graphruntime.NewResidentSession(0)
	testcheck.NoError(t, err)
	defer session.Close()
	if _, err = compileResidentWeights(t.Context(), session, "shape refusal", root, tensor.WeightBindings{weight}, nil, out); err == nil {
		t.Fatal("equal bytes with transposed dimensions accepted")
	}
	if session.StaticBytes() != 0 {
		t.Fatal("refused shape retained weights")
	}
}

func TestMOSSGeneratorWorkflow(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	root := testutil.ExtractTarGzipInto(t, filepath.Join("..", "..", "fixtures", "moss", "generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db", filepath.Join(roots.Models, "moss"))
	profile, err := ResolveProfile(root)
	testcheck.NoError(t, err)
	inventory := testcheck.Must(modelartifact.FromHFPath(root))(t)
	definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentImagePrepare, inventory.Manifest.ID, profile.ID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	content := testcheck.Must(profile.Content())(t)
	batch := testcheck.Must(inventory.Batch(t.Name()))(t)
	batch.Contents = append(batch.Contents, content)
	if _, err = artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	request := Request{Prompt: "blue cube", NegativePrompt: "red", Width: 48, Height: 32, Steps: 3, Seed: 42}
	input := testcheck.Must(capabilityruntime.InputContent("overgo.image-gen-input.v1", request))(t)
	runtime := testcheck.Must(workflowruntime.NewForProgram(store, program))(t)
	g := testcheck.Must(LoadGenerator(t.Context(), root, profile, request))(t)
	defer g.Close()
	testcheck.NoError(t, RegisterRuntime(runtime, inventory.Manifest.ID, g))
	operation := testcheck.Must(workflowruntime.ExecutionID(definition.ID, t.Name()))(t)
	result := testcheck.Must(runtime.ExecuteProgram(t.Context(), t.Name(), operation, nil, program, map[recipe.PortName]workflowruntime.Value{definition.Inputs[0].Name: workflowruntime.ArtifactValue(definition.Inputs[0].Data, request, input)}))(t)
	if result.Run.Outcome != runrecord.OutcomeSucceeded || result.Run.Recipe != definition.ID || len(result.Run.Outputs) != 1 || len(result.NodeWalls) != len(program.Stages()) {
		t.Fatal("incomplete workflow lineage", result.Run)
	}
	image, ok := result.Outputs[definition.Outputs[0].Name].Single()
	if !ok {
		t.Fatal("image missing")
	}
	encoded, ok := image.Value.(EncodedImage)
	if !ok || encoded.Width != request.Width || encoded.Height != request.Height {
		t.Fatal("workflow image differs")
	}
	held, present, err := artifact.ReadContent(t.Context(), store, result.Run.Outputs[0])
	if err != nil || !present || !bytes.Equal(held.Data, encoded.Data) {
		t.Fatal("workflow image was not durably published", err)
	}
}
