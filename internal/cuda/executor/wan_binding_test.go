//go:build cudatest

package executor

import (
	"bytes"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func wanRead(t *testing.T, rows, keys uint32) (*CompiledGraph, *tensor.Tensor) {
	t.Helper()
	b := tensor.NewBuilder()
	input := func(name string, n uint32) *tensor.Tensor {
		return b.Input(name, dtype.F32, tensor.MustShape(sageWidth, wanHeads, uint64(n)))
	}
	node := b.AttentionWithOptions(input("q", rows), input("k", keys), input("v", keys), tensor.AttentionOptions{EightBit: true, Scale: float32(1 / math.Sqrt(sageWidth))})
	testcheck.NoError(t, b.Err())
	return testcheck.Must(Compile(node))(t), node
}

// TestWanCompiledAttentionBindsPrecisionLayoutAndScratch replays each measured
// layout with full and short workspace, then reuses the original binding.
func TestWanCompiledAttentionBindsPrecisionLayoutAndScratch(t *testing.T) {
	t.Setenv("OVERGO_PTX_ARCH", "")
	seen := map[[2]uint32]bool{}
	for _, section := range wanProfiles(t) {
		for _, launch := range section.Launches {
			if launch.Kernel != kernelFunctionNames[kernelAttentionSage128F32] || launch.Attention == nil {
				continue
			}
			shape := launch.Attention
			pair := [2]uint32{shape.QueryTokens, shape.KeyTokens}
			if seen[pair] {
				continue
			}
			seen[pair] = true
			graph, node := wanRead(t, pair[0], pair[1])
			attrs := node.Attrs.(tensor.AttentionAttributes)
			changed := attrs
			changed.EightBit = false
			if graph.NewRuntimeAttributes().Set(node, changed) == nil {
				t.Fatal("replay changed precision")
			}
			changed = attrs
			changed.KeyValueTokens = pair[1] - 1
			if graph.NewRuntimeAttributes().Set(node, changed) == nil {
				t.Fatal("replay changed packed extent")
			}
			want := eightBitGeometryOf(node).stagingBytes()
			if graph.attentionScoreBytes != want {
				t.Fatalf("layout %v reserved %d, want %d", pair, graph.attentionScoreBytes, want)
			}
			for _, space := range []uint64{want, want - 1, 0, want} {
				graph.attentionScoreBytes = space
				trace := probeAttention(t, graph, node, attrs)
				if space == want {
					if trace[kernelFunctionNames[kernelAttentionSage128F32]] != 1 || trace[kernelFunctionNames[kernelSageQuantizeI8F32]] != 2 {
						t.Fatalf("%v: %v", pair, trace)
					}
				} else if len(trace) != 1 || trace[kernelFunctionNames[kernelAttentionTiledF32]] != 1 {
					t.Fatalf("layout %v at %d bytes started packing or missed fallback: %v", pair, space, trace)
				}
			}
		}
	}
	t.Logf("checked %d recorded query/key layouts", len(seen))
	if len(seen) == 0 {
		t.Fatal("no measured layouts")
	}
}

// TestWanAttentionFallsBackOnStaleBindings compares one compiled cross read
// on the device with independent launches, including a partial query block.
func TestWanAttentionFallsBackOnStaleBindings(t *testing.T) {
	const rows = sageBlock + 1
	graph, node := wanRead(t, rows, wanText)
	frame := graph.nodes[graph.orderIndexes[node]]
	attr := node.Attrs.(tensor.AttentionAttributes)
	g := eightBitGeometryOf(node)
	cuda := newFixtureExecutor(t)
	d := newStrataDevice(t, cuda)
	defer d.release(t)
	rng := rand.New(rand.NewPCG(rows, wanText))
	random := func(n uint64) driver.DevicePtr { return d.upload(t, driver.Bytes(normalDraws(rng, n))) }
	q, k, v := random(rows*wanDim), random(wanText*wanDim), random(wanText*wanDim)
	const size = rows * wanDim * 4
	out := d.zeros(t, size)
	stage := d.zeros(t, int(graph.attentionScoreBytes))
	workspace := &blasState{scores: stage, scoreBytes: graph.attentionScoreBytes}
	args := launchPointerFrame{values: []driver.DevicePtr{out, q, k, v}, slots: []int{0, 1, 2, 3}}
	var fp8 bool
	d.do(t, func(s *device.State) error {
		var err error
		fp8, err = kernel.SupportsSM89(s.Driver)
		return err
	})
	compiled := func(s *device.State, f functionSet) error {
		return frame.launcher(s, f, workspace, nil, node, attr, args)
	}
	run := func(fn func(*device.State, functionSet) error) []byte {
		d.write(t, out, bytes.Repeat([]byte{0xff}, size))
		d.run(t, fn)
		return d.read(t, out, size)
	}
	fallback := attr
	fallback.EightBit = false
	want := run(func(s *device.State, f functionSet) error {
		return bindDenseAttention(node, fallback).launch(s, f, nil, nil, node, fallback, args)
	})
	workspace.scoreBytes--
	if !bytes.Equal(want, run(compiled)) {
		t.Fatal("short workspace changed the unpacked read")
	}
	workspace.scoreBytes++
	if !fp8 {
		if !bytes.Equal(want, run(compiled)) {
			t.Fatal("device without FP8 changed the unpacked read")
		}
		return
	}
	fixed := func(s *device.State, f functionSet) error {
		return launchEightBitAttentionKernels(s, f, q, k, v, 0, out, stage, g, attr.Scale)
	}
	observed := func(s *device.State, f functionSet) error {
		if _, err := kernel.SupportsSM89(s.Driver); err != nil {
			return err
		}
		return fixed(s, f)
	}
	packed := run(fixed)
	if bytes.Equal(packed, want) || !bytes.Equal(packed, run(compiled)) {
		t.Fatal("restored workspace missed the original eight-bit read or control did not distinguish paths")
	}
	// Replay one pass of the recorded text-only stack. Its guidance
	// branches both visit every layer, unlike skip guidance.
	reads := 0
	for _, section := range wanProfiles(t) {
		if section.Section != "t2v-81f" || section.Preset == "" {
			continue
		}
		for _, launch := range section.Launches {
			if launch.Kernel == kernelFunctionNames[kernelAttentionSage128F32] && launch.Attention != nil && launch.Attention.KeyTokens == wanText {
				reads += launch.Launches
			}
		}
		if section.Passes <= 0 || reads%section.Passes != 0 {
			t.Fatal("cross reads do not span whole passes")
		}
		reads /= section.Passes
		break
	}
	if reads == 0 {
		t.Fatal("missing text cross reads")
	}
	arms := [...]func(*device.State, functionSet) error{fixed, observed, compiled}
	for round := range arms {
		var elapsed [len(arms)]time.Duration
		for i := range arms {
			arm := (round + i) % len(arms)
			start := time.Now()
			d.run(t, func(s *device.State, f functionSet) error {
				for range reads {
					if err := arms[arm](s, f); err != nil {
						return err
					}
				}
				return nil
			})
			elapsed[arm] = time.Since(start)
			if !bytes.Equal(packed, d.read(t, out, size)) {
				t.Fatalf("arm %d changed packed output", arm)
			}
		}
		t.Logf("%d cross reads, fixed %v, capability observation %v, compiled %v", reads, elapsed[0], elapsed[1], elapsed[2])
	}
}
