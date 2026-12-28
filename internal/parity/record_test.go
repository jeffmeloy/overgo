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
	"overgo/internal/representation"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// writeRecord saves a two-token stack as one tensor per requested tap.
func writeRecord(t *testing.T, dir, model, build string, stages []RecordStage, values []float32, modify func(*Record)) string {
	t.Helper()
	record := Record{ModelSHA256: model, Build: build, Hardware: "host", Precision: "f32", CapturedAt: time.Unix(1, 0), Wall: time.Second, PeakBytes: 64, TokenIDs: []uint32{2, 5}}
	stack := reference.Value{Shape: tensor.MustShape(uint64(len(stages)), 2), Data: values}
	for i, stage := range stages {
		var data []float32
		for _, row := range testcheck.Must(representation.TapRows(stack, len(stages), i))(t) {
			data = append(data, row...)
		}
		raw := binaryschema.LittleEndian.Float32s(data)
		stage.Asset = build + "-" + stage.Name + ".bin"
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, stage.Asset), raw, 0600))
		stage.Tensor = Tensor{Shape: []int{1, 2}, Sha256: artifact.SHA256Hex(raw)}
		record.Stages = append(record.Stages, stage)
	}
	if modify != nil {
		modify(&record)
	}
	path := filepath.Join(dir, build+".json")
	testcheck.NoError(t, jsonfile.Write(path, record, 0600))
	return path
}

func TestFirstDifferingStageIsNamed(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	model := artifact.SHA256Hex([]byte("weights"))
	counted := Bound{Rounding: &Roundings{F32: 2, Magnitude: 1}}
	exact := Bound{Bits: true}
	stages := []RecordStage{
		{Name: "input", Bound: counted}, {Name: "early", Bound: exact},
		{Name: "later", Bound: counted}, {Name: "output", Bound: exact},
	}
	// One ULP is inside two roundings. The sign bit at the second token
	// changes earlier in the network than the larger shift at the first.
	one := math.Nextafter32(1, 2)
	ref := writeRecord(t, dir, model, "ref", stages, []float32{1, 0, 1, 0, 1, 0, 1, 0}, nil)
	got := writeRecord(t, dir, model, "got", stages, []float32{one, 0, math.Nextafter32(one, 2), 0, 1, math.Float32frombits(1 << 31), 3, 0}, nil)
	log := filepath.Join(dir, "compare.log")
	c := NewCampaign(log)
	if err := c.CompareRecords(model, ref, got); err == nil || !strings.Contains(err.Error(), `"early"`) || !c.Failed() {
		t.Fatalf("want first difference at early, got %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(testcheck.Must(os.ReadFile(log))(t))), "\n")
	for i, stage := range stages {
		count := []string{"0/2", "1/2", "2/2", "0/2"}[i]
		if i >= len(lines) || !strings.Contains(lines[i], stage.Name) || !strings.Contains(lines[i], count+" outside bound") {
			t.Fatalf("want %s with %s outside bound, got %v", stage.Name, count, lines)
		}
	}
	if c.Count(Oracle) != 1 || c.Count(Failed) != 1 {
		t.Fatalf("diagnostics changed the campaign verdict: %+v", c)
	}
}

func TestReferenceRecordsCompareByStage(t *testing.T) {
	t.Parallel()
	t.Run("dory2", func(t *testing.T) { readDoryCapture(t) })
	t.Run("muse-glimmer", func(t *testing.T) { readGlimmerCapture(t) })
	model := artifact.SHA256Hex([]byte("weights"))
	distance := 0.25
	exact := Bound{Bits: true}
	measured := Bound{CardHost: &distance}
	counted := Bound{Rounding: &Roundings{F32: 2, Magnitude: 1}}
	stages := []RecordStage{
		{Name: "embed", Bound: exact}, {Name: "hidden", Bound: measured}, {Name: "output", Bound: counted},
	}
	ref := writeRecord(t, t.TempDir(), model, "pinned", stages, []float32{0, 1, 1, 2, 2, 2}, nil)
	if got, want := testcheck.Must(counted.Limit())(t), testcheck.MixedRoundingBound(2, 0, 1); got != want {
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
			got := writeRecord(t, dir, model, "observed", stages, append(values, 2, 2, 2), tc.modify)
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
