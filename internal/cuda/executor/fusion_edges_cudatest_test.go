//go:build cudatest

package executor

import (
	"context"
	"fmt"
	"math"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestEachFusionMatchesItsChainWhereTheyCouldPart holds each fusion to its chain launched step by step, bit for bit, as
// matchesUnfused does, at the conditions that can tell them apart (fusion-edges, fusion-edges-all): as its model builds
// it, where it folds; with each intermediate the fusion leaves unstored read by a second reader too; with every F32
// input fed as a device view at an address aligned to 4 bytes and not 16, as a session may bind a slice of another
// tensor; and at the kernel's edges, shapes beyond its own, a batch of one token, a cache's last slot, rows that no
// warp, vector or quantized block divides. The fusions' own tests had fed the one condition their model makes, which
// let review find a norm two rotations read left unstored for one (SQA-433) and a kernel reading its tables four floats
// at a time from an address it does not check (SQA-436); fusion-edges had held MOSS's fusions alone.
func TestEachFusionMatchesItsChainWhereTheyCouldPart(t *testing.T) {
	// Serial: device fixtures share the one card.
	worker := newFixtureWorker(t)
	cuda := newFixtureExecutorWithWorker(t, worker)
	placed := map[string]driver.DevicePtr{}
	weight := func(name string, stored dtype.Type, inner, out uint64) driver.DevicePtr {
		key := fmt.Sprintf("%s %d %dx%d", name, stored, inner, out)
		if _, held := placed[key]; !held {
			placed[key] = copyFixtureDeviceBytes(t, worker, storedWeightBytes(t, stored, len(placed)+1, inner, out))
		}
		return placed[key]
	}
	run := func(t *testing.T, fusion fusionEdgeCase, how chainRun) ([][]float32, float64) {
		t.Helper()
		g := newChainGraph(weight)
		chain := fusion.build(g, how.edge)
		outputs := chain.outputs
		if how.shared {
			for _, kept := range chain.kept {
				if kept.Type == dtype.BF16 {
					kept = g.GetRows(kept, []uint32{0})
				}
				outputs = append(outputs, g.Scale(kept, 0.5))
			}
		}
		compiledOutputs := outputs
		if how.keep {
			compiledOutputs = append(append([]*tensor.Tensor(nil), outputs...), chain.kept...)
		}
		testcheck.NoError(t, g.Err())
		compiled := testcheck.Must(Compile(compiledOutputs...))(t)
		if chain.singleLaunch && !how.keep && !how.shared {
			for _, part := range chain.kept {
				if !compiled.nodes[compiled.orderIndexes[part]].skipped {
					t.Fatalf("separate launch for %s", part.Op)
				}
			}
			if compiled.nodes[compiled.orderIndexes[outputs[0]]].fusion == nil {
				t.Fatal("fusion left a separate output pass")
			}
		}
		folded := 0
		for _, frame := range compiled.nodes {
			if frame.fusion != nil && fusion.folds(frame.fusion) {
				folded++
			}
		}
		if how.keep && folded != 0 || !how.keep && !how.edge && !how.shared && folded != fusion.count {
			t.Fatalf("%d of the chain's steps fold as %s, keeping its intermediates %t", folded, fusion.name, how.keep)
		}
		inputs, host := compiled.NewDeviceInputs(), g.feeds
		for node, pointer := range g.weights {
			testcheck.NoError(t, inputs.Set(node, pointer))
		}
		if how.views {
			host = map[*tensor.Tensor]reference.Value{}
			for node, value := range g.feeds {
				view := copyFixtureDeviceBytes(t, worker, append(make([]byte, fusionViewOffset), driver.Bytes(value.Data)...)) + fusionViewOffset
				testcheck.NoError(t, inputs.Set(node, view))
			}
		}
		got := testcheck.Must(cuda.ExecuteCompiled(context.WithoutCancel(t.Context()), compiled, host, inputs))(t)
		values := make([][]float32, len(outputs))
		for index, output := range outputs {
			values[index] = got[output].Data
		}
		return values, chain.maxRelL2
	}
	for _, fusion := range fusionCases() {
		for _, condition := range []struct {
			name string
			how  chainRun
		}{
			{"as the denoiser builds it", chainRun{}},
			{"its intermediates read again", chainRun{shared: true}},
			{"its inputs device views aligned to 4 bytes", chainRun{views: true}},
			{"at the kernels' edges", chainRun{edge: true}},
		} {
			t.Run(fusion.name+"/"+condition.name, func(t *testing.T) {
				unfused := condition.how
				unfused.keep, unfused.views = true, false
				fused, maxRelL2 := run(t, fusion, condition.how)
				launched, _ := run(t, fusion, unfused)
				for index := range launched {
					if maxRelL2 > 0 && !condition.how.shared {
						var diffSq, refSq float64
						for i := range launched[index] {
							d := float64(fused[index][i]) - float64(launched[index][i])
							diffSq += d * d
							refSq += float64(launched[index][i]) * float64(launched[index][i])
						}
						rel := math.Sqrt(diffSq) / math.Sqrt(refSq)
						if math.IsNaN(rel) || rel > maxRelL2 {
							t.Fatalf("output[%d] relL2 = %g, want <= %g", index, rel, maxRelL2)
						}
						continue
					}
					compareBits(t, fused[index], launched[index])
				}
			})
		}
	}
	testcheck.NoError(t, worker.Do(context.WithoutCancel(t.Context()), func(state *device.State) error {
		return state.Driver.StreamSynchronize(state.Stream)
	}))
}

// TestMOSSPrivateProjections compares the complete rounded residual
// against a run that also returns its three intermediate values.
func TestMOSSPrivateProjections(t *testing.T) {
	worker := newFixtureWorker(t)
	cuda := newFixtureExecutorWithWorker(t, worker)
	g := newChainGraph(func(_ string, stored dtype.Type, inner, out uint64) driver.DevicePtr {
		return copyFixtureDeviceBytes(t, worker, storedWeightBytes(t, stored, 1, inner, out))
	})
	const width, tokens = 96, 5
	linear := func(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
		w := g.weight(name, dtype.BF16, x.Shape.Dims[0], out)
		return g.BF16RoundNative(g.MulMatWithCompute(w, x, tensor.MulMatComputeBF16TensorCore))
	}
	x := g.input("stream", 1, 0, width, tokens)
	product := linear("up", x, 2*width)
	part := func(start uint64) *tensor.Tensor {
		return g.Reshape(g.GroupSlice(product, start, width, 1, width), width, tokens)
	}
	act, _ := g.situ(part(width), part(0))
	down := linear("down", act, width)
	gate := g.input("gate", 0.6, 0.2, width)
	output := g.BF16RoundNative(g.Add(x, g.BF16RoundNative(g.Multiply(down, gate))))
	testcheck.NoError(t, g.Err())
	run := func(outputs ...*tensor.Tensor) ([]float32, int) {
		graph := testcheck.Must(Compile(outputs...))(t)
		inputs := graph.NewDeviceInputs()
		for node, pointer := range g.weights {
			testcheck.NoError(t, inputs.Set(node, pointer))
		}
		widened := 0
		ctx, stages := processmeasure.WithStages(t.Context())
		stages.Launches = func(l processmeasure.Launch) {
			if l.Kernel == "bf16_to_f32" {
				widened++
			}
		}
		result := testcheck.Must(cuda.ExecuteCompiled(ctx, graph, g.feeds, inputs))(t)
		return result[output].Data, widened
	}
	want, shared := run(output, product, act, down)
	got, private := run(output)
	compareBits(t, got, want)
	if shared == 0 || private != 0 {
		t.Fatalf("widening events with shared and private projections: %d and %d", shared, private)
	}
}
