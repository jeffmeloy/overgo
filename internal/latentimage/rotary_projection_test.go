package latentimage

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/executor"
	"overgo/internal/representation"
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

// TestProjectionTransferPreservesTheOtherRowsAndNativeResidual compares the
// paired graph with two independent projections and the original residual path.
func TestProjectionTransferPreservesTheOtherRowsAndNativeResidual(t *testing.T) {
	const rows = 4
	spec := denoiserSpec()
	plan := testcheck.Must(compileRotaryDenoiserProgram(spec, mossRefinementEpsilon, 2, 3, rows, nil, dtype.BF16, rotaryOptions{}))(t)
	feeds := denoiserFeeds(t, plan, 0, dtype.BF16)
	native := feeds[plan.context].Data
	donor := denoiserFeeds(t, plan, 1, dtype.BF16)[plan.context].Data
	positive := ProjectionRows{IDs: []int{1, 2, 3, 4}, Hidden: native}
	negative := ProjectionRows{IDs: []int{5}, Hidden: native[:spec.TextHidden]}
	type transfer interface {
		transferProjection(representation.ProjectionEdit, []int, ProjectionRows, ProjectionRows, ProjectionRows) ([]ProjectionRows, error)
	}
	compile := func(site string, selected []int, source, delta []float32) (*rotaryTextProgram, error) {
		var options rotaryOptions
		if source != nil || selected != nil {
			probe, ok := any(&options).(transfer)
			if !ok {
				t.Fatal("the refiner cannot transfer a projection between conditioning matrices")
			}
			branches, err := probe.transferProjection(representation.ProjectionEdit{Site: site, Activation: delta}, selected, positive, negative, ProjectionRows{IDs: positive.IDs, Hidden: source})
			if err != nil {
				return nil, err
			}
			if len(branches) != 2 || !slices.Equal(branches[0].Hidden, native) || !slices.Equal(branches[0].IDs, positive.IDs) || !slices.Equal(branches[1].Hidden, negative.Hidden) || !slices.Equal(branches[1].IDs, negative.IDs) {
				t.Fatal("transfer changed the native conditioning branches")
			}
		} else if err := options.inspectProjection(site, 0, delta, nil); err != nil {
			return nil, err
		}
		return compileRotaryTextProgram(spec, mossRefinementEpsilon, 2, 3, rows, dtype.BF16, options)
	}
	run := func(p *rotaryTextProgram, context []float32) [][]float32 {
		t.Helper()
		inputs := map[*tensor.Tensor]reference.Value{p.context: {Shape: p.context.Shape, Data: context}, p.rope: feeds[plan.rope]}
		p.projectionFeeds(inputs)
		nodes := p.projectionOutputs()
		indexed := testcheck.Must(executor.CompileIndexed(nodes...))(t)
		seen := map[string]bool{}
		for _, w := range p.weightInputs {
			if _, ok := indexed.Graph.InputSlot(w); !ok || seen[w.Name] {
				t.Fatalf("missing or duplicate resident weight %s", w.Name)
			}
			seen[w.Name] = true
			inputs[w] = feeds[plan.weightInputs.Node(w.Name)]
			w.Type = dtype.F32
		}
		result := testcheck.Must(reference.Execute(nodes, inputs))(t)
		var out [][]float32
		for _, n := range nodes {
			out = append(out, result[n].Data)
		}
		return out
	}
	for _, site := range []string{RotaryTextProjection, RotaryAttentionProjection} {
		base := run(testcheck.Must(compile(site, nil, nil, nil))(t), native)
		from := run(testcheck.Must(compile(site, nil, nil, nil))(t), donor)
		selected := []int{0, 2}
		source := slices.Clone(donor)
		paired := testcheck.Must(compile(site, selected, source, nil))(t)
		id := testcheck.Must(paired.projectionID())(t)
		selected[0], source[0] = 1, 999
		actual := run(paired, native)
		if len(actual) != 6 || !slices.Equal(actual[1], base[1]) || !slices.Equal(actual[3], base[2]) ||
			!slices.Equal(actual[4], from[1]) || !slices.Equal(actual[5], from[2]) {
			t.Fatalf("%s lost one of the two independent projection operands", site)
		}
		want := slices.Clone(base[2])
		delta := make([]float32, len(want))
		for i := range want {
			if row := i / spec.Hidden; row == 0 || row == 2 {
				want[i] = from[2][i]
				delta[i] = want[i] - base[2][i]
			}
		}
		control := run(testcheck.Must(compile(site, nil, nil, delta))(t), native)
		if !slices.Equal(actual[2], want) || !slices.Equal(actual[0], control[0]) || slices.Equal(actual[0], base[0]) || slices.Equal(actual[0], from[0]) {
			t.Fatalf("%s transferred the wrong values or changed the native residual", site)
		}
		other := testcheck.Must(compile(site, []int{1, 2}, donor, nil))(t)
		if !id.Valid() || id == testcheck.Must(other.projectionID())(t) {
			t.Fatal("program identity omits the row selection")
		}
	}
	invalid := slices.Clone(donor)
	invalid[0] = float32(math.NaN())
	for _, bad := range []struct {
		positions []int
		source    []float32
	}{
		{nil, donor}, {[]int{-1}, donor}, {[]int{rows}, donor}, {[]int{0, 0}, donor},
		{[]int{1, 0}, donor}, {[]int{0}, donor[1:]}, {[]int{0}, invalid}, {[]int{0}, nil},
	} {
		if _, err := compile(RotaryTextProjection, bad.positions, bad.source, nil); err == nil {
			t.Errorf("accepted transfer at %v from %d elements", bad.positions, len(bad.source))
		}
	}

	if _, err := compile(RotaryTextProjection, []int{0}, donor, []float32{1}); err == nil {
		t.Fatal("accepted a second edit")
	}
	var opts rotaryOptions
	if _, err := any(&opts).(transfer).transferProjection(representation.ProjectionEdit{Site: RotaryTextProjection}, []int{0}, positive, negative, ProjectionRows{IDs: []int{1, 2, 4, 3}, Hidden: donor}); err == nil {
		t.Fatal("accepted changed donor token order")
	}
}
