//go:build cudatest

package latentimage

import (
	"context"
	"errors"
	"maps"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"slices"
	"testing"
)

func TestMOSSConditioningModelGolden(t *testing.T) {
	testConditioningModelGolden(t, "model-small-v3-cuda.safetensors", "c96f1e0e709c9569840b10356bc55a47fd002585477fbe2e2692c37bb150786b", []string{"t1", "t22", "t65", "t151"})
}

func TestMOSSConditioningLongContextGolden(t *testing.T) {
	testConditioningModelGolden(t, "model-long-cuda.safetensors", "2247d845a1546b6501de4e6c979b77d0cd41f7474b9fd8b9872730dc1ecc31b0", []string{"t2049", "t4096"})
}

func testConditioningModelGolden(t *testing.T, fixture, digest string, cases []string) {
	s, root, catalog := mossSmallEncoder(t, fixture, digest)
	if len(s.Tensors) != len(cases)*7 {
		t.Fatal("native model fixture coverage")
	}
	session := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer session.Close(context.Background())
	for _, name := range cases {
		t.Run(name, func(t *testing.T) {
			hidden := refinementValues(t, s, name+".embedding")
			p := testcheck.Must(compileModelEncoder(catalog, len(hidden)/int(catalog.Spec.EmbeddingLength), 0, int(catalog.Spec.BlockCount)))(t)
			names := slices.Sorted(maps.Keys(p.boundaries))
			var outputs []*tensor.Tensor
			for _, label := range names {
				outputs = append(outputs, p.boundaries[label])
			}
			program := testcheck.Must(p.resident(t.Context(), session, catalog, root, nil, nil, outputs...))(t)
			defer session.Release(context.Background(), program)
			p.feeds[p.input] = reference.Value{Shape: p.input.Shape, Data: hidden}
			var previous map[*tensor.Tensor]reference.Value
			for pass := range 2 {
				actual := testcheck.Must(session.Execute(t.Context(), program, p.feeds))(t)
				for _, label := range names {
					got := actual[p.boundaries[label]].Data
					want := refinementValues(t, s, name+"."+label)
					failed, unequal, worst := compareMOSSValues(got, want, mossStageTolerance{})
					t.Logf("%s pass=%d values=%d failed=%d unequal=%d max_abs=%g", label, pass, len(want), failed, unequal, worst)
					if failed != 0 || unequal != 0 {
						t.Error("native model differs", label)
					}
					if pass != 0 {
						_, unequal, _ := compareMOSSValues(got, previous[p.boundaries[label]].Data, mossStageTolerance{})
						if unequal != 0 {
							t.Error("repeat differs", label)
						}
					}
				}
				previous = actual
			}
			conditioner := modelConditioner{catalog: catalog, root: root}
			text := textInput{IDs: make([]int, len(hidden)/int(catalog.Spec.EmbeddingLength))}
			text.Mask = make([]bool, len(text.IDs))
			for i := range text.Mask {
				text.Mask[i] = true
			}
			before := session.StaticBytes()
			final := testcheck.Must(conditioner.encode(t.Context(), session, text, hidden, nil))(t)
			failed, unequal, _ := compareMOSSValues(final, refinementValues(t, s, name+".final_norm"), mossStageTolerance{})
			if failed != 0 || unequal != 0 {
				t.Fatal("final-output-only graph differs from native")
			}
			if session.StaticBytes() != before {
				t.Fatal("conditioner retained temporary weights")
			}
			stop := errors.New("observer stopped")
			if _, err := conditioner.encode(t.Context(), session, text, hidden, func(string, []float32) error { return stop }); !errors.Is(err, stop) {
				t.Fatal("observer failure lost", err)
			}
			if session.StaticBytes() != before {
				t.Fatal("observer failure retained temporary weights")
			}
			cancelled, cancel := context.WithCancel(t.Context())
			cancel()
			if _, err := conditioner.encode(cancelled, session, text, hidden, nil); !errors.Is(err, context.Canceled) {
				t.Fatal("cancelled conditioning accepted", err)
			}
			text.Mask[0] = false
			if _, err := conditioner.encode(t.Context(), session, text, hidden, nil); err == nil {
				t.Fatal("padded conditioner input accepted")
			}
		})
	}
	for _, bounds := range [][3]int{{0, 0, 4}, {1, -1, 4}, {1, 0, 5}, {1, 2, 1}, {1, 1, 1}} {
		if _, err := compileModelEncoder(catalog, bounds[0], bounds[1], bounds[2]); err == nil {
			t.Fatal("invalid encoder range accepted", bounds)
		}
	}
}
