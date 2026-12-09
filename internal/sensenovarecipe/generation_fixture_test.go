package sensenovarecipe

import (
	"context"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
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

const senseNovaProductionPNG = "e475637b03fabdac25dad12254b80ed266ce007e2c4b5939f8a3cf247e59585f"

// expectedSenseNovaDigest resolves an exact SenseNova pixel digest for the
// active CUDA numeric environment (cuBLASLt version, GPU arch, SM count),
// matching MOSS's runtime-keyed golden scheme (ec126f690).
func expectedSenseNovaDigest(t testing.TB, windowsSM86 string, byEnv map[string]string) string {
	t.Helper()
	env := testcheck.Must(latentimage.DetectMOSSNumericEnv(0))(t)
	if digest, ok := byEnv[env.Key()]; ok {
		return digest
	}
	if env.GPUArch == "sm_86" {
		return windowsSM86
	}
	t.Fatalf("SenseNova has no exact PNG digest pinned for numeric environment %s (cuBLASLt %d, %s, %d SMs)",
		env.Key(), env.CuBLASLtVersion, env.GPUArch, env.SMCount)
	return ""
}

// expectedSenseNovaProductionPNG returns the exact pixel digest of the 256x256
// 2-step SenseNova production reference for the active CUDA numeric environment.
// Parity evidence on cublaslt-130800-sm89-114sm: TestSenseNovaSeededLatentMatchesOracle
// passes exact and TestSenseNovaGenerationLeadership passes every intermediate layer
// and step probe (z cosine 1.000, layers 0.99987-0.99999, boundaries/velocities 0.9983-0.99997).
func expectedSenseNovaProductionPNG(t testing.TB) string {
	t.Helper()
	return expectedSenseNovaDigest(t, senseNovaProductionPNG, map[string]string{
		"cublaslt-130800-sm89-114sm": "cc3557afa2de38465a1cfda4caba03cf632053c11d071a5a095a178d47142c86",
	})
}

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

type generationLeadershipOracle struct {
	Schema string `json:"schema"`
	Source struct {
		InferencePath  string `json:"inference_path"`
		InferenceSHA   string `json:"inference_sha256"`
		ModelingPath   string `json:"modeling_path"`
		ModelingSHA    string `json:"modeling_sha256"`
		ConfigSHA      string `json:"config_sha256"`
		TensorIndexSHA string `json:"tensor_index_sha256"`
	} `json:"source"`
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
