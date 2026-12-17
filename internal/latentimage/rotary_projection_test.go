package latentimage

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestRotaryProjectionSitesIsolateObservationsAndEdits checks the same text
// graph, feeds and storage boundaries as sampling on the frozen MOSS tensors.
func TestRotaryProjectionSitesIsolateObservationsAndEdits(t *testing.T) {
	const rows = 4
	spec := denoiserSpec()
	plan := testcheck.Must(compileRotaryDenoiserProgram(spec, mossRefinementEpsilon, 2, 3, rows, nil, dtype.BF16, rotaryOptions{}))(t)
	feeds := denoiserFeeds(t, plan, 0, dtype.BF16)
	compile := func(site string, offset int, activation, weight []float32) (*rotaryTextProgram, error) {
		var options rotaryOptions
		if site != "" {
			observer, ok := any(&options).(interface {
				inspectProjection(string, int, []float32, []float32) error
			})
			if !ok {
				t.Fatal("the sampling graph has no request-scoped projection access")
			}
			if err := observer.inspectProjection(site, offset, activation, weight); err != nil {
				return nil, err
			}
		}
		return compileRotaryTextProgram(spec, mossRefinementEpsilon, 2, 3, rows, dtype.BF16, options)
	}
	type reading struct {
		rows, x, w, y []float32
		graph         artifact.ID
	}
	run := func(site string, activation, weight []float32) reading {
		t.Helper()
		p := testcheck.Must(compile(site, 0, activation, weight))(t)
		in := map[*tensor.Tensor]reference.Value{p.context: feeds[plan.context], p.rope: feeds[plan.rope]}
		for _, node := range p.weightInputs {
			in[node] = feeds[plan.weightInputs.Node(node.Name)]
		}
		var result reading
		outputs := []*tensor.Tensor{p.output}
		if site != "" {
			probe := any(p).(interface {
				projectionOutputs() []*tensor.Tensor
				projectionID() (artifact.ID, error)
				projectionFeeds(map[*tensor.Tensor]reference.Value)
				projectWeight([]byte) error
			})
			outputs = probe.projectionOutputs()
			result.graph = testcheck.Must(probe.projectionID())(t)
			if len(outputs) != 3 || outputs[0] != p.output {
				t.Fatal("a probe must retain the denoiser input and the two sides of its projection")
			}
			probe.projectionFeeds(in)
			name := site + ".weight"
			node := p.weightInputs.Node(name)
			gpu := testcheck.Must(executor.CompileIndexed(outputs...))(t)
			if _, ok := gpu.Graph.InputSlot(node); !ok {
				t.Fatal("device graph dropped the selected weight")
			}
			before := in[node]
			data := make([]byte, len(before.Data)*2)
			for i, f := range before.Data {
				binary.LittleEndian.PutUint16(data[2*i:], dtype.Float32ToBF16(f))
			}
			testcheck.NoError(t, probe.projectWeight(data))
			result.w = make([]float32, len(before.Data))
			for i := range result.w {
				result.w[i] = dtype.BF16ToFloat32(binary.LittleEndian.Uint16(data[2*i:]))
			}
			in[node] = reference.Value{Shape: node.Shape, Data: result.w}
		}
		// The reference executor reads F32 buffers. The feeds already hold
		// the decoded BF16 values. Keep every native rounding node.
		for _, node := range p.weightInputs {
			node.Type = dtype.F32
		}
		got := testcheck.Must(reference.Execute(outputs, in))(t)
		result.rows = got[p.output].Data
		if site != "" {
			result.x, result.y = got[outputs[1]].Data, got[outputs[2]].Data
		}
		return result
	}
	base := run("", nil, nil)
	var previous artifact.ID
	for _, site := range []string{RotaryTextProjection, "text_embedder.blocks.0.proj"} {
		plain := run(site, nil, nil)
		width := spec.Hidden
		if site == RotaryTextProjection {
			width = spec.TextHidden
			want := slices.Clone(feeds[plan.context].Data)
			dtype.RoundBF16Slice(want)
			if !slices.Equal(plain.x, want) {
				t.Fatal("wrong input activation")
			}
		}
		bias := feeds[plan.weightInputs.Node(site+".bias")].Data
		if !slices.Equal(base.rows, plain.rows) || len(plain.x) != rows*width || len(plain.y) != rows*spec.Hidden || !slices.Equal(plain.w, feeds[plan.weightInputs.Node(site+".weight")].Data) {
			t.Fatalf("%s changed the unedited graph or read the wrong site", site)
		}
		a := run(site, []float32{2}, nil)
		w := run(site, nil, []float32{2})
		if !plain.graph.Valid() || plain.graph == previous || a.graph == plain.graph || w.graph != plain.graph {
			t.Fatalf("%s did not identify the executed topology and output selection", site)
		}
		previous = plain.graph
		for _, r := range []reading{plain, w} {
			for i, y := range r.y {
				row, channel := i/spec.Hidden, i%spec.Hidden
				var sum float64
				for k := range width {
					sum += float64(r.x[row*width+k]) * float64(r.w[channel*width+k])
				}
				if want := dtype.RoundBF16(float32(sum) + dtype.RoundBF16(bias[channel])); y != want {
					t.Fatalf("%s output %d = %g, want %g", site, i, y, want)
				}
			}
		}
		if !slices.Equal(plain.x, a.x) || !slices.Equal(plain.w, a.w) || a.y[0] != dtype.RoundBF16(plain.y[0]+2) || !slices.Equal(plain.y[1:], a.y[1:]) || slices.Equal(a.rows, base.rows) {
			t.Fatalf("%s output edit did not reach only the selected coordinate before refinement", site)
		}
		if !slices.Equal(plain.x, w.x) || w.w[0] != dtype.RoundBF16(plain.w[0]+2) || !slices.Equal(w.w[1:], plain.w[1:]) || slices.Equal(w.y, plain.y) || slices.Equal(w.rows, base.rows) {
			t.Fatalf("%s weight edit was absent or leaked", site)
		}
		if !slices.Equal(run("", nil, nil).rows, base.rows) || !slices.Equal(run(site, nil, nil).w, plain.w) {
			t.Fatal("an edit escaped its request")
		}
	}
	change := []float32{1}
	for _, bad := range []struct {
		site   string
		offset int
		a, w   []float32
	}{
		{"text_embedder.blocks.1.proj", 0, nil, nil}, {RotaryTextProjection, 0, change, change},
		{RotaryTextProjection, -1, change, nil}, {RotaryTextProjection, rows * spec.Hidden, change, nil},
		{RotaryTextProjection, math.MaxInt, nil, change}, {RotaryTextProjection, 0, nil, []float32{float32(math.Inf(1))}},
	} {
		if _, err := compile(bad.site, bad.offset, bad.a, bad.w); err == nil {
			t.Fatalf("accepted invalid projection %+v", bad)
		}
	}
}
