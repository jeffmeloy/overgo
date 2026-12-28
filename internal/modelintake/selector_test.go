package modelintake

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestSelectorReadsPinnedFeaturesAndKeepsSpans(t *testing.T) {
	dir := t.TempDir()
	matrix := filepath.Join(dir, "model.safetensors")
	testcheck.NoError(t, safetensors.Save(matrix, map[string][]float32{
		"0.weight": {1, -1}, "0.bias": {0}, "2.weight": {1}, "2.bias": {0},
	}, map[string][]int{"0.weight": {1, 2}, "0.bias": {1}, "2.weight": {1, 1}, "2.bias": {1}}, nil))
	digest := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, matrix))(t).DigestHex()
	c := compactConfig{ModelType: "lpcompact_selector", Base: "model", Revision: "rev", Weights: digest,
		Architecture: "2-1-1-gelu", Normalization: "x / sqrt(mean(x*x) + 1e-6)", Features: []uint32{9, 2},
		Policy: "positive_spans_gap4_pad2_mean_descending", Prefix: 2, Suffix: 3, MinimumContext: 32, MinimumBudget: 12, DefaultRatio: 4, Ratios: []int{2, 4}}
	pin := adapterCandidate{directory: dir, pin: adapterRelease{Target: "model@rev", Files: map[string]string{"model.safetensors": digest}}}
	write := func() string {
		raw := testcheck.Must(json.Marshal(c))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), raw, 0600))
		return artifact.SHA256Hex(raw)
	}
	pin.pin.Files["config.json"] = write()
	s := testcheck.Must(pin.openSelector(0))(t)
	if keep, reason, err := s.SelectRows(t.Context(), 31, nil); err != nil || keep != nil || reason == "" {
		t.Fatalf("short prompt %v %q %v", keep, reason, err)
	}
	// Two equal padded spans, one fits. The later wins, then the other
	// positive center and the last unprotected tied position fill the budget.
	read := func(layer, start, count uint32) ([]float32, error) {
		v := make([]float32, count)
		for i := range v {
			row := start + uint32(i)
			if layer == 9 && (row == 7 || row == 18) {
				v[i] = 1
			}
		}
		return v, nil
	}
	got, _, err := s.SelectRows(t.Context(), 32, read)
	testcheck.NoError(t, err)
	if !slices.Equal(got, []uint32{0, 1, 7, 16, 17, 18, 19, 20, 28, 29, 30, 31}) {
		t.Fatalf("wrong feature order, padded span or tie: %v", got)
	}
	other := testcheck.Must(pin.openSelector(2))(t)
	got, _, err = other.SelectRows(t.Context(), 35, read)
	testcheck.NoError(t, err)
	if len(got) != 16 || got[len(got)-1] != 34 {
		t.Fatal(got)
	}
	if _, err := pin.openSelector(3); err == nil {
		t.Fatal("unknown ratio accepted")
	}
	bad := func(layer, start, count uint32) ([]float32, error) { return []float32{float32(math.NaN())}, nil }
	if _, _, err := s.SelectRows(t.Context(), 32, bad); err == nil {
		t.Fatal("nonfinite score accepted")
	}
	c.Policy = "other"
	changed := write()
	if _, err := pin.openSelector(0); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("changed config: %v", err)
	}
	pin.pin.Files["config.json"] = changed
	if _, err := pin.openSelector(0); err == nil {
		t.Fatal("unimplemented policy accepted")
	}
}
