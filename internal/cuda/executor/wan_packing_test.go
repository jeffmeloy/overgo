//go:build cudatest

package executor

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/model"
	"overgo/internal/processmeasure"
	"overgo/internal/strictjson"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock/record"
)

// wanProfiles reads the executed shapes, excluding uninstrumented clocks.
func wanProfiles(t *testing.T) []record.SectionTime {
	t.Helper()
	var profiles []record.SectionTime
	raw := testcheck.Must(os.ReadFile("../../scorecard/wan_site_time.jsonl"))(t)
	seen := map[record.WanClock]bool{}
	for line := range bytes.Lines(raw) {
		var timing record.Timing
		testcheck.NoError(t, strictjson.DecodeBytes(line, &timing))
		if len(timing.Runs) == 0 || len(timing.Runs[0].Sections) != 1 {
			t.Fatalf("empty profile at %s", timing.At)
		}
		s := timing.Runs[0].Sections[0]
		if len(s.Launches) == 0 {
			continue
		}
		clock := record.WanClock{Variant: s.Section, Preset: s.Preset, Mode: "launches"}
		testcheck.NoError(t, clock.Check(timing, timing.Commit, timing.Machine))
		if clock.Variant == "t2v-33f" || seen[clock] {
			t.Fatalf("unexpected or duplicate %s", clock.Name())
		}
		seen[clock] = true
		for _, run := range timing.Runs {
			profiles = append(profiles, run.Sections[0])
		}
	}
	if len(seen) != 4*2 {
		t.Fatalf("want four scorecard profiles at both precisions, got %v", seen)
	}
	return profiles
}

// The Wan 1.3B clocks use two guidance branches. Skip guidance reads the
// positive projection again and starts inside the layer stack.
const (
	wanHeads  = 12
	wanLayers = 30
	wanText   = 512
	wanVision = 257
	wanDim    = wanHeads * sageWidth
	wanPack   = wanDim * wanText * 4 // two BF16 arrays
)

func wanPatchCount(r record.WanRequest) uint32 {
	// One causal first frame, VAE stride 4x8x8 and 1x2x2 patches.
	return uint32((1 + (r.Frames-1)/4) * (r.Width / 16) * (r.Height / 16))
}

// TestWanAttentionByPhaseBudget separates device times from overlapping host
// gaps. The joint Q/K quantizer timing cannot be credited to K alone.
func TestWanAttentionByPhaseBudget(t *testing.T) {
	for _, s := range wanProfiles(t) {
		r := record.WanRequests[s.Section]
		rows := wanPatchCount(r)
		sites := []uint32{rows, wanText}
		if s.Section != "t2v-81f" {
			sites = append(sites, wanVision)
		}
		calls := s.Steps * 2 * wanLayers
		// InP and Control skip the first nine blocks by reusing the tap, then blocks 9 and 10 on extra passes.
		if extra := s.Passes - 2*s.Steps; extra > 0 {
			calls += extra * (wanLayers - 11)
		}
		for _, keys := range sites {
			shape := processmeasure.AttentionShape{QueryTokens: rows, KeyTokens: keys, QueryHeads: wanHeads, KeyValueHeads: wanHeads, Width: sageWidth, Sequences: 1}
			eight := s.Preset != "" && keys != wanVision
			kernel, wantPack := kernelAttentionFlashBf16F32, 2
			if eight {
				kernel, wantPack = kernelAttentionSage128F32, 5
			}
			var core, pack, joint float64
			var launches, preparations int
			for _, l := range s.Launches {
				if l.Attention == nil || *l.Attention != shape {
					continue
				}
				switch l.Phase {
				case processmeasure.LaunchPhaseKernel:
					if l.Kernel != kernelFunctionNames[kernel] {
						t.Fatalf("%s: unexpected %s on %+v", s.Section, l.Kernel, shape)
					}
					launches += l.Launches
					core += l.Milliseconds
				case processmeasure.LaunchPhasePreparation:
					preparations += l.Launches
					if l.Kernel == kernelFunctionNames[kernelSageQuantizeI8F32] {
						joint += l.Milliseconds
					} else {
						pack += l.Milliseconds
					}
				}
			}
			if launches != calls || preparations != calls*wantPack || core <= 0 || pack <= 0 || (joint > 0) != eight {
				t.Fatalf("%s %q %+v: %d kernels, %d preparations, want %d x (1+%d)", s.Section, s.Preset, shape, launches, preparations, calls, wantPack)
			}
			if s.Seed != r.Fit {
				t.Logf("%s %q q%d k%d x%d: kernel %.3f ms, preparation %.3f ms including %.3f ms inseparable Q/K, sampling %d ms, peak %d B", s.Section, s.Preset, rows, keys, calls, core, pack+joint, joint, s.SamplingMs, s.PeakDeviceBytes)
			}
			if s.Section == "control-published" && keys != rows && s.Seed != r.Fit {
				// Each branch retains K and V separately from the shared
				// score staging. Count allocator buckets, not logical bytes.
				bucket := testcheck.Must(deviceBufferBucket(uint64(keys) * wanDim * 4))(t)
				perPair := uint64(keys) * wanDim * 4
				if eight {
					// The reader needs neither Q scratch nor K's discarded mean.
					g := eightBitGeometry{wanHeads, wanHeads, rows, keys, 1}
					p := g.stagingParts()
					_, perPair = alignedParts(0, []uint64{p[1], p[2], p[4], p[5]})
				}
				t.Logf("Control k%d: projected pairs %d B in pool, compact reads alone %d B for both branches, %d repeated packs", keys, 4*wanLayers*bucket, 2*wanLayers*perPair, calls-2*wanLayers)
			}
			if eight && keys == rows && s.Seed != r.Fit {
				g := eightBitGeometry{wanHeads, wanHeads, rows, keys, 1}
				parts := g.stagingParts()
				blocks := uint64(g.blocks(keys))
				// Two F32 extrema per tile/channel instead of a single
				// global absolute maximum. Keep the K mean global. Each
				// query restores tile mass times center before rescaling.
				parts[5] *= 2 * blocks
				_, scratch := alignedParts(0, parts[:])
				if scratch-g.stagingBytes() != (2*blocks-1)*wanDim*4 || parts[6] != wanDim*4 {
					t.Fatalf("midpoint pricing changed K or ignored V metadata: %v", parts)
				}
				t.Logf("%s self: staging %d -> %d B, %d tile min/max pairs, %d center restores per call (one scale and center per tile/channel)", s.Section, g.stagingBytes(), scratch, blocks*wanDim, blocks*uint64(rows)*wanDim)
			}
		}
	}
}

// TestWanPackedContextReplay reuses BF16 K/V across changing queries.
func TestWanPackedContextReplay(t *testing.T) { checkWanPacks(t, false) }

// TestWanPackingPreservesNumericsAndAccountsForRemovedPasses reuses only
// the fixed side of Sage attention. Q must still be quantized every time.
func TestWanPackingPreservesNumericsAndAccountsForRemovedPasses(t *testing.T) { checkWanPacks(t, true) }

// checkWanPacks compares the incumbent against a retained read on identical
// inputs. Give each layer and branch its own slot. Replace just the negative
// context of the first layer at step three, without changing its shape.
func checkWanPacks(t *testing.T, eight bool) {
	const pairs = 4
	sources := [...]int{0, 1, 2, 3, 0, 1, 2, 3, 0, 4, 2, 3, 0, 4, 2, 3}
	const calls = len(sources)
	cuda := newFixtureExecutor(t)
	for _, rows := range []uint32{sageBlock + 1, wanPatchCount(record.WanRequests["control-published"])} {
		t.Run(fmt.Sprintf("rows%d", rows), func(t *testing.T) {
			d := newStrataDevice(t, cuda)
			defer d.release(t)
			rng := rand.New(rand.NewPCG(uint64(rows), wanText))
			random := func(n uint64) driver.DevicePtr { return d.upload(t, driver.Bytes(normalDraws(rng, n))) }
			g := eightBitGeometry{wanHeads, wanHeads, rows, wanText, 1}
			b := tensor.NewBuilder()
			input := func(name string, n uint32) *tensor.Tensor {
				return b.Input(name, dtype.F32, tensor.MustShape(sageWidth, wanHeads, uint64(n)))
			}
			scale := float32(1 / math.Sqrt(sageWidth))
			fusion := bf16AttentionFusion{query: input("q", rows), key: input("k", wanText), value: input("v", wanText), scale: scale, registers: true}
			var node *tensor.Tensor
			pack, prep, always := uint64(wanPack), 2, 1
			if eight {
				node = b.AttentionWithOptions(fusion.query, fusion.key, fusion.value, tensor.AttentionOptions{Scale: scale, EightBit: true})
				pack, prep, always = g.stagingBytes(), 4, 2
			} else {
				node = b.AttentionWithOptions(b.BF16Round(fusion.query), b.BF16Round(fusion.key), b.BF16Round(fusion.value), tensor.AttentionOptions{Scale: scale, ScoresInRegisters: true})
			}
			testcheck.NoError(t, b.Err())
			graph := testcheck.Must(Compile(node))(t)
			if graph.attentionScoreBytes != pack {
				t.Fatalf("reserved %d B, want %d B", graph.attentionScoreBytes, pack)
			}
			// Shift Q by one row per call without an upload. Use a distinct
			// slot even for transient Q scratch in the retained arm so that
			// the deployed packing launches can populate every cold slot.
			q := random((uint64(rows) + uint64(calls) - 1) * wanDim)
			var contexts [pairs + 1][2]driver.DevicePtr
			for i := range contexts {
				contexts[i] = [2]driver.DevicePtr{random(wanText * wanDim), random(wanText * wanDim)}
			}
			staging, cache := d.zeros(t, int(pack)), d.zeros(t, pairs*int(pack))
			size := int(rows) * wanDim * 4
			out := d.zeros(t, size)
			type history [pairs]int
			launch := func(s *device.State, f functionSet, i int, live *history) error {
				source, pair := sources[i], i%pairs
				query := q + driver.DevicePtr(i*wanDim*4)
				target := staging
				if live != nil {
					target = cache + driver.DevicePtr(uint64(pair)*pack)
					if live[pair] == source+1 {
						if eight {
							return wanSageRead(s, f, query, target, out, g, scale)
						}
						return wanPackedRead(s, f, query, target, out, rows)
					}
					live[pair] = source + 1
				}
				kv := contexts[source]
				if eight {
					return launchEightBitAttentionKernels(s, f, query, kv[0], kv[1], 0, out, target, g, scale)
				}
				frame := launchPointerFrame{values: []driver.DevicePtr{out, query, kv[0], kv[1]}, slots: []int{0, 1, 2, 3}}
				return launchBF16Attention(s, f, &blasState{scores: target, scoreBytes: pack}, node, fusion, frame)
			}
			// Compare every output byte of every call on the partial tile.
			// Check the replacement on a hot read at full size without copying 8 GB per test.
			var retained history
			poison := bytes.Repeat([]byte{0xff}, size)
			for i := range sources {
				check := rows == sageBlock+1 || i == calls-pairs+1
				var want []byte
				if check {
					d.run(t, func(s *device.State, f functionSet) error { return launch(s, f, i, nil) })
					want = d.read(t, out, size)
					d.write(t, out, poison)
				}
				d.run(t, func(s *device.State, f functionSet) error { return launch(s, f, i, &retained) })
				if check && !bytes.Equal(d.read(t, out, size), want) {
					t.Fatalf("call %d: stale or changed output", i)
				}
			}
			run := func(keep bool) time.Duration {
				var valid *history
				if keep {
					valid = new(history)
				}
				before := testcheck.Must(cuda.worker.ExecutionStats())(t)
				begin := time.Now()
				d.run(t, func(s *device.State, f functionSet) error {
					for i := range sources {
						if err := launch(s, f, i, valid); err != nil {
							return err
						}
					}
					return nil
				})
				elapsed := time.Since(begin)
				after := testcheck.Must(cuda.worker.ExecutionStats())(t)
				packs := calls
				if keep {
					packs = pairs + 1
				}
				if after.KernelLaunches-before.KernelLaunches != uint64(calls*always+prep*packs) ||
					after.ComputeStreamSynchronizations-before.ComputeStreamSynchronizations != 1 ||
					before.HostToDeviceBytes != after.HostToDeviceBytes || before.DeviceToHostBytes != after.DeviceToHostBytes || before.DeviceToDeviceBytes != after.DeviceToDeviceBytes {
					t.Fatalf("retained %t: work changed, before %+v after %+v", keep, before, after)
				}
				return elapsed
			}
			t.Logf("%d calls, %d packs vs %d, %d launches removed, staging %d vs %d B", calls, calls, pairs+1, prep*(calls-pairs-1), pack, pairs*pack)
			for round := range 6 {
				var times [2]time.Duration
				for i := range times {
					arm := (i + round) % 2
					times[arm] = run(arm == 1)
				}
				t.Logf("round %d ns: repeated %d retained %d", round, times[0], times[1])
			}
		})
	}
}

// wanSageRead replaces the Q codes and scales without writing any K/V bytes.
func wanSageRead(s *device.State, f functionSet, q, stage, out driver.DevicePtr, g eightBitGeometry, scale float32) error {
	parts := g.stagingParts()
	p, _ := alignedParts(stage, parts[:])
	var none driver.DevicePtr
	grid := driver.Dim3{X: g.blocks(g.queryTokens), Y: g.queryHeads, Z: g.sequences}
	threads := driver.Dim3{X: eightBitWidth, Y: 1, Z: 1}
	if err := launchGridABI(s, f[kernelSageQuantizeI8F32], grid, threads, &q, &none, &p[0], &p[3], &g.queryHeads, &g.queryTokens, &g.sequences); err != nil {
		return err
	}
	return launchGridABI(s, f[kernelAttentionSage128F32], grid, threads, &p[0], &p[3], &p[1], &p[4], &p[2], &p[5], &none, &out, &g.queryHeads, &g.keyValueHeads, &g.queryTokens, &g.keyValueTokens, &g.sequences, &scale)
}

// wanPackedRead uses the same flash kernel as launchBF16Attention with packed K/V.
func wanPackedRead(s *device.State, f functionSet, query, k, out driver.DevicePtr, rows uint32) error {
	var none driver.DevicePtr
	v := k + wanPack/2
	h, n, w, batch := uint32(wanHeads), uint32(wanText), uint32(sageWidth), uint32(1)
	scale := float32(1 / math.Sqrt(sageWidth))
	grid := driver.Dim3{X: (rows + attentionRegistersRows - 1) / attentionRegistersRows, Y: h, Z: 1}
	return launchGridSharedABI(s, f[kernelAttentionFlashBf16F32], grid, driver.Dim3{X: attentionRegistersThreads, Y: 1, Z: 1}, attentionFlashBF16SharedBytes,
		&query, &k, &v, &none, &out, &none, &none, &h, &h, &rows, &n, &batch, &w, &scale)
}

// TestWanContextLifetime exercises the session's whole-branch projection and
// retained-output pool. Packing after projection still needs a live F32 branch.
// Use synthetic matrices shared across layers with distinct biases per layer.
func TestWanContextLifetime(t *testing.T) {
	var pairs [wanLayers][2]*tensor.Tensor // one projected key and value per Wan layer
	const (
		width, heads, keys, layers = sageWidth, wanHeads, wanText, len(pairs)
		dim                        = width * heads
		elements                   = keys * dim
		pairBytes                  = elements * 4 // two BF16 arrays
		branchBytes                = layers * pairBytes
	)
	options := model.ConditionedDiffusionBlockOptions{Dim: dim, Heads: heads, FFNDim: 8960, Epsilon: 1e-6, RotaryBase: 10000, AxisChannels: model.ThreeAxisRotaryChannels(width), RoundAttentionStorage: true}
	for i := range options.AxisPositions {
		options.AxisPositions[i] = []uint32{0}
	}
	program := testcheck.Must(model.CompileConditionedDiffusionProgram(options))(t)
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
	input := b.Input("context", dtype.F32, tensor.MustShape(dim, keys))
	weight := func(name string) *tensor.Tensor { return b.Input(name, dtype.BF16, tensor.MustShape(dim, dim)) }
	wk, wv := weight("k"), weight("v")
	var projected, biases []*tensor.Tensor
	for layer := range pairs {
		vector := func(name string) *tensor.Tensor {
			node := b.Input(fmt.Sprintf("%s_%d", name, layer), dtype.F32, tensor.MustShape(dim))
			biases = append(biases, node)
			return node
		}
		k, v, err := program.BuildCrossContext(b, input, model.ConditionedDiffusionAttentionWeights{
			Key: wk, Value: wv, KeyBias: vector("kb"), ValueBias: vector("vb"), KeyNorm: vector("kn"),
		})
		testcheck.NoError(t, err)
		pairs[layer] = [2]*tensor.Tensor{k, v}
		projected = append(projected, pairs[layer][:]...)
	}
	graph := testcheck.Must(Compile(projected...))(t)
	ctx := t.Context()
	// Keep every row of every projection in this check. The single-layer
	// replay above covers the full Control query length separately.
	const rows = uint32(sageBlock + 1)
	var control [2][sha256.Size]byte
	var peaks [2]uint64
	var f32Control []float32
	run := func(round int) {
		packed := round == 1
		cuda := newFixtureExecutor(t)
		d := newStrataDevice(t, cuda)
		defer d.release(t)
		draws := rand.New(rand.NewPCG(uint64(rows), uint64(layers)))
		random := func(n uint64) driver.DevicePtr { return d.upload(t, driver.Bytes(normalDraws(draws, n))) }
		feeds := graph.NewDeviceInputs()
		for _, matrix := range []*tensor.Tensor{wk, wv} {
			weights := make([]uint16, dim*dim)
			for i := range weights {
				weights[i] = dtype.Float32ToBF16(float32(draws.NormFloat64() / math.Sqrt(dim)))
			}
			testcheck.NoError(t, feeds.Set(matrix, d.upload(t, driver.Bytes(weights))))
		}
		for _, node := range biases {
			testcheck.NoError(t, feeds.Set(node, random(dim)))
		}
		sources := []driver.DevicePtr{random(elements), random(elements), random(elements)}
		// The second step changes every query and replaces branch one.
		q := random((uint64(rows) + uint64(layers) + 2) * dim)
		outBytes := int(rows) * 2 * layers * dim * 4
		out := d.zeros(t, outBytes)
		testcheck.NoError(t, cuda.PrepareCompiled(ctx, graph))
		start := testcheck.Must(cuda.worker.ResetPeakBytes())(t)
		var retained [2]*RetainedOutputs
		var packs [2]driver.DevicePtr
		packNodes := func(s *device.State, f functionSet, values *RetainedOutputs, nodes []*tensor.Tensor, base driver.DevicePtr) error {
			for i, node := range nodes {
				x, ok := values.Value(node)
				if !ok {
					return fmt.Errorf("lost context %s", node.Name)
				}
				to := base + driver.DevicePtr(i*pairBytes/2)
				n := uint32(elements)
				if err := launch1DABI(s, f[kernelF32ToBf16], n, &x.Pointer, &to, &n); err != nil {
					return err
				}
			}
			return nil
		}
		var scratch driver.DevicePtr
		if !packed {
			scratch = d.zeros(t, pairBytes)
		} else {
			for i := range packs {
				packs[i] = d.zeros(t, branchBytes)
			}
		}

		project := func(branch, source int) {
			t.Helper()
			if retained[branch] != nil {
				testcheck.NoError(t, retained[branch].Release(ctx))
			}
			testcheck.NoError(t, feeds.Set(input, sources[source]))
			values := testcheck.Must(cuda.ExecuteRetainedCompiled(ctx, graph, nil, feeds, nil, nil))(t)
			retained[branch] = values
			if !packed {
				return
			}

			d.run(t, func(s *device.State, f functionSet) error {
				return packNodes(s, f, values, projected, packs[branch])
			})
			testcheck.NoError(t, values.Release(ctx))
			if _, ok := values.Value(projected[0]); ok {
				t.Fatal("packed branch still owns F32 context")
			}
			retained[branch] = nil
		}

		project(0, 0)
		project(1, 1)

		afterProjection := testcheck.Must(cuda.worker.MemoryStats())(t)
		for step := range control {
			if step != 0 {
				project(1, 2)
			}
			d.run(t, func(s *device.State, f functionSet) error {
				for branch := range packs {
					for layer, pair := range pairs {
						base := packs[branch] + driver.DevicePtr(layer*pairBytes)
						if !packed {
							base = scratch
							if err := packNodes(s, f, retained[branch], pair[:], base); err != nil {
								return err
							}
						}
						query := q + driver.DevicePtr((step+layer+branch)*dim*4)
						target := out + driver.DevicePtr((branch*layers+layer)*int(rows)*dim*4)
						if err := wanPackedRead(s, f, query, base, target, rows); err != nil {
							return err
						}
					}
				}
				return nil
			})

			sum := sha256.Sum256(d.read(t, out, outBytes))
			if round == 0 {
				control[step] = sum
			} else if sum != control[step] {
				t.Fatalf("step %d differs from retained F32", step)
			}
		}
		end := testcheck.Must(cuda.worker.MemoryStats())(t)
		peaks[round] = end.PeakBytes - start.CurrentBytes
		// A later unrounded read must retain or reproject the source.
		// Measure this switch separately from the BF16 trajectory.
		if packed {
			testcheck.NoError(t, feeds.Set(input, sources[2]))
			retained[1] = testcheck.Must(cuda.ExecuteRetainedCompiled(ctx, graph, nil, feeds, nil, nil))(t)
		}
		k, okK := retained[1].Value(projected[0])
		v, okV := retained[1].Value(projected[1])
		if !okK || !okV {
			t.Fatal("F32 source unavailable")
		}
		exact := tensor.NewBuilder()
		query := exact.Input("query", dtype.F32, tensor.MustShape(width, heads, 1))
		key := exact.Input("key", dtype.F32, projected[0].Shape)
		value := exact.Input("value", dtype.F32, projected[1].Shape)
		read := exact.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(width))})
		testcheck.NoError(t, exact.Err())
		result := testcheck.Must(cuda.executeWithDeviceFeeds(ctx, []*tensor.Tensor{read}, nil, map[*tensor.Tensor]driver.DevicePtr{query: q, key: k.Pointer, value: v.Pointer}))(t)[read].Data
		if round == 0 {
			f32Control = result
		} else if !bytes.Equal(driver.Bytes(f32Control), driver.Bytes(result)) {
			t.Fatal("F32 fallback changed")
		}
		t.Logf("peak through unrounded switch %d B", testcheck.Must(cuda.worker.MemoryStats())(t).PeakBytes)
		for _, held := range retained {
			if held != nil {
				testcheck.NoError(t, held.Release(ctx))
			}
		}
		if control[0] == control[1] || end.PeakBytes < start.CurrentBytes+uint64(2*branchBytes) {
			t.Fatal("invalid context workload")
		}
		t.Logf("30 layers x 2 branches x 2 steps, one replacement: Q/out and weights included in base %d B, after projection %d B, driver peak %d B, live context %d B", start.CurrentBytes, afterProjection.CurrentBytes, end.PeakBytes, map[bool]int{true: 2 * branchBytes, false: 4 * branchBytes}[packed])
	}
	run(0)
	run(1)
	t.Logf("projection peak beyond common inputs: repeated %d B, retained %d B", peaks[0], peaks[1])
}
