//go:build cudatest

package latentimage

import (
	"bytes"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestMOSSImageGenerationContract(t *testing.T) {
	root, _ := compactGeneratorFixture(t)
	path := filepath.Join("..", "..", "fixtures", "moss", "generator-options.safetensors")
	id, err := artifact.IdentifyFile(artifact.KindFile, path)
	if err != nil || id.DigestHex() != "8489f99bbbca59394ebcaf90f2573fc50a7abaf8093cb6914fb398526d443608" {
		t.Fatal("native options identity", err)
	}
	source := testcheck.Must(safetensors.OpenFile(path))(t)
	defer source.Close()
	var contract struct {
		Comparison struct {
			Tolerances map[string]mossStageTolerance `json:"dtype_tolerances"`
		}
	}
	if err = readJSON(filepath.Join("..", "..", "fixtures", "moss", "oracle-contract.json"), &contract); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name                       string
		guidance                   float32
		height, width, steps, rows int
	}{
		{"guidance-zero", 0, 32, 48, 3, 42},
		{"guidance-one", 1, 32, 48, 3, 32},
		{"guidance-fractional", 2.5, 32, 48, 3, 42},
		{"minimum", 3, 16, 16, 1, 26},
	}
	draws := mossDraws{root: root, profile: testcheck.Must(ResolveProfile(root))(t)}
	defer closeReporting(t, &draws)
	reports := map[string][]string{}
	// A different case starts cold in each direction. Poison the previous
	// schedule so a reset that skips configuration fails its next comparison.
	for _, order := range []string{"forward", "reverse"} {
		if order == "reverse" {
			slices.Reverse(cases)
		}
		for _, tc := range cases {
			if !t.Run(order+"/"+tc.name, func(t *testing.T) {
				request := Request{Prompt: "blue cube", NegativePrompt: "red", GuidanceScale: &tc.guidance, Height: tc.height, Width: tc.width, Steps: tc.steps, Seed: 42}
				before := draws.generator
				if before != nil {
					before.schedule.Sigmas[0] = math.NaN()
				}
				var report bytes.Buffer
				if err := draws.compareGeneration(t.Context(), tc.name, tc.name+".", request, id, source, contract.Comparison.Tolerances, &report); err != nil {
					t.Log(report.String())
					t.Fatal(err)
				}
				t.Log(report.String())
				// The schedule map may visit sigmas and timesteps in either
				// order. Compare every row, including both PNG identities.
				rows := strings.Split(strings.TrimSuffix(report.String(), "\n"), "\n")
				if len(rows) != tc.rows {
					t.Fatal("native option boundary coverage")
				}
				slices.Sort(rows)
				if first := reports[tc.name]; first != nil && !slices.Equal(first, rows) {
					t.Fatal("the generation changed with case order")
				}
				reports[tc.name] = rows
				if before != nil && (before == draws.generator) != (before.request.Width == request.Width && before.request.Height == request.Height) {
					t.Fatal("generator reuse differs from the recorded geometry")
				}
			}) {
				return
			}
		}
		testcheck.NoError(t, draws.Close())
	}
	for _, guidance := range []float32{-1, float32(math.NaN()), float32(math.Inf(1))} {
		if err := ValidateRequest(Request{Prompt: "cube", Width: 16, Height: 16, GuidanceScale: &guidance}); err == nil {
			t.Fatal("invalid guidance accepted", guidance)
		}
	}
}
