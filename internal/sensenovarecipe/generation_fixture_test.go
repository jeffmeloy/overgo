package sensenovarecipe

import (
	"context"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/mediatest"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/routedlm"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// The shared fixtures of the SenseNova generation tests: the request-resources measurement, whose bytes its retained
// record names and which stays untagged until it is measured again, builds with them beside the tagged suites.

// senseNovaProductionPin is the exact pin (mediatest.ExactPinsPath) of the picture of the 256x256 2-step SenseNova
// production request, the leadership oracle's, as its decoded pixels hash (senseNovaPicture). A production test holds
// the latent the picture decodes to upstream's native trajectory (holdProductionPicture), and a run records the pin
// where that parity holds.
const senseNovaProductionPin = "sensenovarecipe/production"

// senseNovaPicture is the SHA-256 of the decoded RGBA pixels and dimensions
// (testutil.PixelDigest), independent of PNG deflate bitstream or Go version.
func senseNovaPicture(t testing.TB, encoded []byte) string {
	t.Helper()
	return mediatest.PixelDigest(t, encoded)
}

func newProductionGenerationFixture(t testing.TB) (*overgodb.Store, recipe.Program, *Generator) {
	t.Helper()
	ctx := t.Context()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	t.Cleanup(func() {
		if err := store.Close(); err != nil {
			t.Error(err)
		}
	})
	modelID := testutil.ArtifactID(t, artifact.KindModel, "sensenova-production")
	testutil.PublishArtifact(t, store, modelID)
	flowProfile := testcheck.Must(routedlm.InspectFlowProfile(senseNovaModelDir(t)))(t)
	flowContent := testcheck.Must(flowProfile.Content())(t)
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "fixture/sensenova/runtime-flow-profile", Contents: []artifact.Content{flowContent},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleRoutedImagePrepare, modelID, flowProfile.ID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	generator := testcheck.Must(LoadGenerator(ctx, store, senseNovaModelDir(t), definition))(t)
	t.Cleanup(func() {
		if err := generator.Close(context.WithoutCancel(t.Context())); err != nil {
			t.Errorf("close: %v", err)
		}
	})
	return store, program, generator
}

var senseNovaGenerationGold = filepath.FromSlash("../../fixtures/sensenova/generation_native_256.json")

// generationSource names the upstream files a native trajectory was captured from, by their SHA-256
// (checkGenerationSource).
type generationSource struct {
	InferencePath  string `json:"inference_path"`
	InferenceSHA   string `json:"inference_sha256"`
	ModelingPath   string `json:"modeling_path"`
	ModelingSHA    string `json:"modeling_sha256"`
	ConfigSHA      string `json:"config_sha256"`
	TensorIndexSHA string `json:"tensor_index_sha256"`
}

type generationLeadershipOracle struct {
	Schema  string           `json:"schema"`
	Source  generationSource `json:"source"`
	Request struct {
		Prompt        string
		Width, Height int
		Steps         int
		Seed          int64
		CFGScale      float32 `json:"cfg_scale"`
		TimestepShift float64 `json:"timestep_shift"`
	} `json:"request"`
	TextInputs struct {
		Conditional   []int `json:"conditional_ids"`
		Unconditional []int `json:"unconditional_ids"`
	} `json:"text_inputs"`
	Steps []generationStep `json:"steps"`
}

// senseNovaModelDir is the real SenseNova artifact under the model roots. It is resolved by the test that reads it:
// a package variable resolved the data root in every test binary of the package, and refused there, it ended each
// before its first test ran.
func senseNovaModelDir(t testing.TB) string {
	t.Helper()
	return testcheck.Must(dataroot.Resolve())(t).ResolveModelPath("SenseNova-U1-8B-MoT-Infographic-V3")
}

type seededLatentOracle struct {
	Request struct {
		Width  int   `json:"width"`
		Height int   `json:"height"`
		Seed   int64 `json:"seed"`
	} `json:"request"`
	Steps []struct {
		Z struct {
			Shape    []int     `json:"shape"`
			Elements int       `json:"elements"`
			Indices  []int64   `json:"indices"`
			Values   []float32 `json:"values"`
		} `json:"z"`
	} `json:"steps"`
}

type generationStep struct {
	Timestep              float64          `json:"timestep"`
	NextTimestep          float64          `json:"next_timestep"`
	Z                     generationSample `json:"z"`
	ConditionalBoundary   generationSample `json:"conditional_boundary"`
	UnconditionalBoundary generationSample `json:"unconditional_boundary"`
	GuidedVelocity        generationSample `json:"guided_velocity"`
	NextZ                 generationSample `json:"next_z"`
}

type generationSample struct {
	Elements int       `json:"elements"`
	Indices  []int     `json:"indices"`
	Values   []float32 `json:"values"`
}

func (g *Generator) Stats() GenerationStats { return g.stats }
