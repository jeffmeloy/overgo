//go:build modeltest

package latentimage

import (
	"bytes"
	"encoding/binary"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modeltest"
	"overgo/internal/representation"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestScopedMOSSInterventionsReadBackBothExecutedSites holds every probe to
// one resident generator. Two steps complete the shortest native schedule.
// The small independent prompt exercises execution and carries no quality claim.
func TestScopedMOSSInterventionsReadBackBothExecutedSites(t *testing.T) {
	ctx := t.Context()
	root := modeltest.Directory(t, "MOSS-Image-SFT-797fa8e678b4f")
	profile := testcheck.Must(ResolveProfile(root))(t)
	request := Request{Prompt: "a ceramic bowl of lemons on a wooden table", Width: 256, Height: 256, Steps: 2, Seed: 42}
	g := testcheck.Must(LoadGenerator(ctx, root, profile, request))(t)
	defer closeReporting(t, ctx, g)
	source := testcheck.Must(safetensors.OpenSource(filepath.Join(root, "transformer")))(t)
	defer func() { testcheck.NoError(t, source.Close()) }()
	plain := func() artifact.ID {
		t.Helper()
		session := testcheck.Must(g.prepare(ctx, request))(t)
		session = testcheck.Must(g.integrate(ctx, session))(t)
		picture := testcheck.Must(g.decode(ctx, session))(t)
		return testcheck.Must(PNGContent(picture))(t).Descriptor.ID
	}
	baseline := plain()
	draw := func(edit representation.ProjectionEdit) (representation.ProjectionReading, artifact.ID) {
		t.Helper()
		testcheck.NoError(t, g.Reset(ctx, request))
		before := testcheck.Must(g.rotary.runtime.Stats())(t).Execution
		picture, r, err := g.DrawProbed(ctx, edit, nil)
		testcheck.NoError(t, err)
		after := testcheck.Must(g.rotary.runtime.Stats())(t).Execution
		png := testcheck.Must(PNGContent(picture))(t).Descriptor.ID
		if r.Site != edit.Site || !r.Program.Valid() || r.Rows <= 0 || r.Inputs <= 0 || r.Outputs <= 0 ||
			len(r.Input) != r.Inputs*r.Rows || len(r.Output) != r.Outputs*r.Rows || len(r.WeightBF16) != 2*r.Inputs*r.Outputs ||
			after.DeviceToHostBytes-before.DeviceToHostBytes < uint64(len(r.WeightBF16)) {
			t.Fatalf("%s incomplete executed readback: %d input, %d output, %d weight bytes", edit.Site, len(r.Input), len(r.Output), len(r.WeightBF16))
		}
		t.Logf("%s rows %d, %d to %d, program %s, PNG %s, peak-device-memory %d", edit.Site, r.Rows, r.Inputs, r.Outputs, r.Program, png, testcheck.Must(g.PeakDeviceBytes())(t))
		return r, png
	}
	largest := func(values []float32) int {
		at := 0
		for i, v := range values {
			if math.Abs(float64(v)) > math.Abs(float64(values[at])) {
				at = i
			}
		}
		if values[at] == 0 {
			t.Fatal("projection is silent")
		}
		return at
	}
	var previous artifact.ID
	for _, site := range []string{RotaryTextProjection, RotaryAttentionProjection} {
		observe := representation.ProjectionEdit{Site: site}
		base, png := draw(observe)
		weight := source.Tensors[site+".weight"]
		if png != baseline || base.Program == previous || !slices.Equal(weight.Shape, []uint64{uint64(base.Outputs), uint64(base.Inputs)}) {
			t.Fatalf("%s changed the baseline or read the wrong projection: %s, want %s", site, png, baseline)
		}
		previous = base.Program
		checkpoint := testcheck.Must(residentPayload(source, &tensor.Tensor{Name: site + ".weight", Type: dtype.BF16, Shape: tensor.MustShape(uint64(base.Inputs), uint64(base.Outputs))}))(t)
		if !bytes.Equal(testcheck.Must(checkpoint())(t), base.WeightBF16) {
			t.Fatal("device weight differs from checkpoint", site)
		}
		// Reverse one observed output. Independently request the same
		// pre-rounding difference through the largest input on its row.
		at := largest(base.Output)
		delta := -2 * base.Output[at]
		a, _ := draw(representation.ProjectionEdit{Site: site, Offset: at, Activation: []float32{delta}})
		want := slices.Clone(base.Output)
		want[at] = -want[at]
		if a.Program == base.Program || !slices.Equal(base.Input, a.Input) || !bytes.Equal(base.WeightBF16, a.WeightBF16) || !slices.Equal(a.Output, want) {
			t.Fatal("activation changed the wrong operand or failed to reach the selected output", site)
		}
		row := (at / base.Outputs) * base.Inputs
		input := base.Input[row : row+base.Inputs]
		column := largest(input)
		index := (at%base.Outputs)*base.Inputs + column
		edit := delta / input[column]
		w, _ := draw(representation.ProjectionEdit{Site: site, Offset: index, Weight: []float32{edit}})
		expected := slices.Clone(base.WeightBF16)
		bits := expected[2*index:]
		old := dtype.BF16ToFloat32(binary.LittleEndian.Uint16(bits))
		binary.LittleEndian.PutUint16(bits, dtype.Float32ToBF16(old+edit))
		if w.Program != base.Program || !slices.Equal(base.Input, w.Input) || !bytes.Equal(w.WeightBF16, expected) || w.Output[at] == base.Output[at] {
			t.Fatal("weight edit did not change the executed map as specified", site)
		}
		for i, v := range w.Output {
			if i%base.Outputs != at%base.Outputs && v != base.Output[i] {
				t.Fatal("weight edit crossed channels", site, i)
			}
		}
		restored, png := draw(observe)
		if png != baseline || restored.Program != base.Program || !bytes.Equal(restored.WeightBF16, base.WeightBF16) || !slices.Equal(restored.Output, base.Output) {
			t.Fatal("the next draw inherited an edit", site)
		}
	}
	testcheck.NoError(t, g.Reset(ctx, request))
	native := testcheck.Must(g.drawRotary(ctx, nil))(t)
	if testcheck.Must(PNGContent(native))(t).Descriptor.ID != baseline {
		t.Fatal("ordinary generation did not recover")
	}
}
