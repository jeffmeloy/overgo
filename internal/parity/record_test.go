package parity

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

func TestReferenceRecordsCompareByStage(t *testing.T) {
	t.Parallel()
	model := artifact.SHA256Hex([]byte("weights"))
	distance := 0.25
	exact := Bound{Bits: true}
	measured := Bound{CardHost: &distance}
	counted := Bound{Rounding: &Roundings{F32: 2, Magnitude: 1}}
	write := func(t *testing.T, dir, build string, values []float32, modify func(*Record)) string {
		t.Helper()
		record := Record{ModelSHA256: model, Build: build, Hardware: "host", Precision: "f32", CapturedAt: time.Unix(1, 0), Wall: time.Second, PeakBytes: 64, TokenIDs: []uint32{2, 5}}
		for i, b := range []Bound{exact, measured, counted} {
			name := []string{"embed", "hidden", "output"}[i]
			raw := binaryschema.LittleEndian.Float32s([]float32{values[i], 2})
			asset := build + "-" + name + ".bin"
			testcheck.NoError(t, os.WriteFile(filepath.Join(dir, asset), raw, 0600))
			record.Stages = append(record.Stages, RecordStage{Name: name, Asset: asset, Bound: b, Tensor: Tensor{Shape: []int{1, 2}, Sha256: artifact.SHA256Hex(raw)}})
		}
		if modify != nil {
			modify(&record)
		}
		path := filepath.Join(dir, build+".json")
		testcheck.NoError(t, jsonfile.Write(path, record, 0600))
		return path
	}
	ref := write(t, t.TempDir(), "pinned", []float32{0, 1, 1}, nil)
	if got, want := testcheck.Must(counted.limit())(t), testcheck.MixedRoundingBound(2, 0, 1); got != want {
		t.Fatalf("rounding bound %g, want %g", got, want)
	}
	oneStep := math.Nextafter32(1, 2)
	for _, tc := range []struct {
		name   string
		values []float32
		modify func(*Record)
		passed int
		failed string
	}{
		{"at-bounds", []float32{0, 1.5, oneStep}, nil, 3, ""},
		{"sign-of-zero", []float32{math.Float32frombits(1 << 31), 1, 1}, nil, 0, "embed"},
		{"candidate-limit", []float32{0, math.Nextafter32(1.5, 2), 1}, func(r *Record) { d := 100.0; r.Stages[1].Bound.CardHost = &d }, 1, "hidden"},
		{"outside-roundings", []float32{0, 1, math.Nextafter32(oneStep, 2)}, nil, 2, "output"},
		{"nonfinite", []float32{0, 1, float32(math.NaN())}, nil, 2, "output"},
		{"shape", nil, func(r *Record) { r.Stages[1].Shape = []int{2, 1} }, 1, "hidden"},
		{"digest", nil, func(r *Record) { r.Stages[1].Sha256 = model }, 1, "hidden"},
		{"wrong-model", nil, func(r *Record) { r.ModelSHA256 = artifact.SHA256Hex(nil) }, 0, "model digest"},
		{"different-prompt", nil, func(r *Record) { r.TokenIDs[1]++ }, 0, "tokens"},
		{"ambiguous-bound", nil, func(r *Record) { r.Stages[0].Bound.CardHost = &distance }, 0, "bound source"},
		{"duplicate-stage", nil, func(r *Record) { r.Stages[1].Name = r.Stages[0].Name }, 0, "duplicate"},
		{"path", nil, func(r *Record) { r.Stages[0].Asset = "../tensor.bin" }, 0, "invalid stage"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			values := tc.values
			if values == nil {
				values = []float32{0, 1, 1}
			}
			dir := t.TempDir()
			got := write(t, dir, "observed", values, tc.modify)
			c := NewCampaign(filepath.Join(dir, "compare.log"))
			err := c.CompareRecords(model, ref, got)
			if c.Count(Oracle) != tc.passed || (err == nil) != (tc.failed == "") || (err != nil && !strings.Contains(err.Error(), tc.failed)) {
				t.Fatalf("passed %d, err %v, want %d and %q", c.Count(Oracle), err, tc.passed, tc.failed)
			}
		})
	}
	c := NewCampaign(filepath.Join(t.TempDir(), "compare.log"))
	if err := c.CompareRecords(model, ref, ref); err == nil || c.Total() != 0 {
		t.Fatal("self-comparison admitted")
	}
	for _, shape := range [][]int{nil, {0}, {-1, -1}, {math.MaxInt, 2}} {
		if _, err := (Tensor{Shape: shape}).Load("", "absent"); err == nil || !strings.Contains(err.Error(), "invalid shape") {
			t.Fatalf("shape %v: %v", shape, err)
		}
	}
}
