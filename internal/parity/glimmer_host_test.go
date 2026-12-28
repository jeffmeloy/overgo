package parity

import (
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// The host record contains template rendering, vocabulary IDs and the
// CPU projector's outputs. There are no predictions or device results here.
type glimmerHost struct {
	Revision, Model, Projector, Drafter, CPU, Date string
	Threads                                        int
	Build, Recorder                                map[string]string
	Prompts                                        []struct {
		Name, Rendered, IDs string
		Strength, Tokens    int
	}
	Images []struct {
		Name, RGB     string
		Width, Height int
		Embedding     Tensor
	}
}

const glimmerHostDigest = "6241b8fe625be63e0d4613829290c2a3c7a8787d106cce772f4bb30842292bf8"

func readGlimmerHost(t *testing.T) glimmerHost {
	t.Helper()
	data := testcheck.Must(fixtureBytes(filepath.Join("testdata", "muse_glimmer_host.json"), glimmerHostDigest))(t)
	var x glimmerHost
	testcheck.NoError(t, strictjson.DecodeBytes(data, &x))
	return x
}

func TestGlimmerHostInputs(t *testing.T) {
	t.Parallel()
	x := readGlimmerHost(t)
	for _, p := range x.Prompts {
		if !artifact.ValidHexDigest(p.Rendered) || !artifact.ValidHexDigest(p.IDs) || p.Name == "long" && p.Tokens <= 10368 {
			t.Fatalf("incomplete prompt %s", p.Name)
		}
	}
	// 14-pixel patches, merged 2 by 2 after attention. The learned
	// positions span 32 by 32 patches.
	for _, pic := range x.Images {
		rows := pic.Width / 28 * (pic.Height / 28)
		if pic.Width%28 != 0 || pic.Height%28 != 0 || !slices.Equal(pic.Embedding.Shape, []int{rows, 6656}) {
			t.Errorf("grid and projection differ for %s", pic.Name)
		}
	}
}
