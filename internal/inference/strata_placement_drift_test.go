package inference

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/hostexpert"
	"overgo/internal/modeldevice"
	"overgo/internal/quant"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// strataDriftFormats are the formats of most of Flash-Next's expert layers: IQ3_S gate and up, IQ4_NL down.
var strataDriftFormats = hostexpert.Formats{Gate: dtype.IQ3S, Up: dtype.IQ3S, Down: dtype.IQ4NL}

// strataDriftLayer is a routed layer whose routed experts hold weights of their own, gate, up and down, an expert on
// the card where onCard says so, its blob address strataDriftBlob's.
type strataDriftLayer struct {
	parts  map[int][][]byte
	onCard func(expert int) bool
}

// strataDriftBlobBase is where the layer's blob addresses start: the card reads none of them.
const strataDriftBlobBase = 1 << 20

func (strataDriftLayer) Experts() int { return strataRoundExperts }

func (l strataDriftLayer) Blob(expert int) (driver.DevicePtr, bool) {
	return driver.DevicePtr(strataDriftBlobBase + expert), l.onCard(expert)
}

func (l strataDriftLayer) Host(expert int, parts [][]byte) [][]byte {
	if l.onCard(expert) {
		return parts
	}
	return append(parts, l.parts[expert]...)
}

func (l strataDriftLayer) Parts() []modeldevice.ExpertBlobPart {
	var parts []modeldevice.ExpertBlobPart
	offset := uint64(0)
	for index, format := range []dtype.Type{strataDriftFormats.Gate, strataDriftFormats.Up, strataDriftFormats.Down} {
		bytes := uint64(len(l.parts[strataDriftHot(0)][index]))
		parts = append(parts, modeldevice.ExpertBlobPart{Name: expertBlobPartNames[index], Type: format, Offset: offset, Bytes: bytes})
		offset += bytes
	}
	return parts
}

// strataDriftHot is the window's index-th routed expert, spread over the layer.
func strataDriftHot(index int) int { return 5*index + 1 }

// strataDoorbellSwiGLU is the SwiGLU Overgo's decoding takes for an expert the CPU computes, a gated SiLU without a
// clamp (executor's hostActivation): the reference the round's CPU share is held to.
func strataDoorbellSwiGLU(gate, up float32) float32 {
	return float32(gate/float32(1+math.Exp(-float64(gate)))) * up
}

func newStrataDriftLayer(t *testing.T, draws *rand.Rand, experts int) strataDriftLayer {
	t.Helper()
	// encode draws random blocks, every byte a valid code, index, sign or scale, each block's f16 scale set to scale.
	encode := func(format dtype.Type, rows, width uint64, scale float32) []byte {
		traits, _ := format.Traits()
		blocks := make([]byte, testcheck.Must(format.StorageBytes(rows*width, width))(t))
		for index := range blocks {
			blocks[index] = byte(draws.Uint32())
		}
		for at := 0; at < len(blocks); at += int(traits.TypeSize) {
			binary.LittleEndian.PutUint16(blocks[at:], quant.Float32ToFloat16(scale))
		}
		return blocks
	}
	layer := strataDriftLayer{parts: make(map[int][][]byte, experts)}
	for index := range experts {
		layer.parts[strataDriftHot(index)] = [][]byte{
			encode(strataDriftFormats.Gate, strataPoolIntermediate, strataPoolHidden, 1.0/strataPoolHidden),
			encode(strataDriftFormats.Up, strataPoolIntermediate, strataPoolHidden, 1.0/strataPoolHidden),
			encode(strataDriftFormats.Down, strataPoolHidden, strataPoolIntermediate, 1.0/strataPoolIntermediate),
		}
	}
	return layer
}

// TestPlacementChangesCannotMaskDecodeDrift holds the round's pool to computing each route's row as Overgo's decoding
// computes a slot the CPU takes - the route's expert's products on its own token's activations - wherever its expert
// lies: with the card's arithmetic replaced by the CPU's (the card computing its groups and the PCIe share as the
// plan names them), every placement, all on the host, all on the card and mixed, with and without the link's share,
// gives the reference rows bit for bit, and no row twice. So between two placements the plan changes only which
// arithmetic computes a route, the card's or the CPU's, never its expert, token or row: the tokens two placements give
// on the card part by those two arithmetics' bits alone (TestFlashNextGreedyTokensPartOnlyAtNearTies measures how far), and a
// drift in the plan or in the CPU's share - a route to the wrong token or expert, one dropped, doubled or computed by
// another formula - fails here under every placement that routes it there.
func TestPlacementChangesCannotMaskDecodeDrift(t *testing.T) {
	t.Parallel()
	const tokens = strataRoundMaxTokens
	// Each token routes strataPoolRouted of the window's experts, its neighbours sharing all but one.
	experts := strataPoolRouted + tokens - 1
	draws := rand.New(rand.NewPCG(83, 89))
	layer := newStrataDriftLayer(t, draws, experts)
	ids := make([]int32, tokens*strataPoolRouted)
	for entry := range ids {
		ids[entry] = int32(strataDriftHot((entry/strataPoolRouted + entry%strataPoolRouted) % experts))
	}
	x := make([]float32, tokens*strataPoolHidden)
	for index := range x {
		x[index] = float32(draws.NormFloat64())
	}
	cpu := hostexpert.NewPool(1)
	t.Cleanup(cpu.Close)
	values, activations := make([][]float32, tokens), make([][]byte, tokens)
	for token := range tokens {
		values[token], activations[token] = x[token*strataPoolHidden:(token+1)*strataPoolHidden], make([]byte, hostexpert.Q8KBytes(strataPoolHidden))
	}
	testcheck.NoError(t, cpu.QuantizeQ8K(values, activations))
	// product computes an expert's row on a token's activations as Overgo's decoding computes a slot the CPU takes.
	product := func(expert, token int, row []float32) {
		parts := layer.parts[expert]
		testcheck.NoError(t, cpu.Layer([]hostexpert.Expert{{Gate: parts[0], Up: parts[1], Down: parts[2],
			Activations: [][]byte{activations[token]}, Out: [][]float32{row}}},
			strataDriftFormats, strataPoolHidden, strataPoolIntermediate, strataDoorbellSwiGLU))
	}
	want := make([]float32, len(ids)*strataPoolHidden)
	for entry, expert := range ids {
		product(int(expert), entry/strataPoolRouted, want[entry*strataPoolHidden:(entry+1)*strataPoolHidden])
	}
	var groups, fetches, onCPU int
	for _, placement := range []struct {
		name   string
		onCard func(int) bool
	}{
		{"every expert on the host", func(int) bool { return false }},
		{"every expert on the card", func(int) bool { return true }},
		{"every third expert on the card", func(expert int) bool { return expert%3 == 0 }},
		{"the other experts on the card", func(expert int) bool { return expert%3 != 0 }},
	} {
		for _, pcieNum := range []int{0, strataRoundPCIeNum(strataRoundPCIeShare)} {
			layer.onCard = placement.onCard
			pool := testcheck.Must(newStrataRoundPool([]strataDriftLayer{layer}, cpu, pcieNum, nil))(t)
			out := make([]float32, len(want))
			for index := range out {
				out[index] = float32(math.NaN())
			}
			plan := strataServe(t, pool, 0, x, ids, out)
			// The card's entries, its groups' and the PCIe share's, as the plan names them, computed on the CPU.
			card := func(blob uint64, from, to int32) {
				for _, entry := range plan.Dst[from:to] {
					row := out[entry*strataPoolHidden : (entry+1)*strataPoolHidden]
					if !math.IsNaN(float64(row[0])) {
						t.Errorf("%s, share %d/256: route %d is computed twice", placement.name, pcieNum, entry)
					}
				}
				for at := from; at < to; at++ {
					product(int(blob)-strataDriftBlobBase, int(plan.Tok[at]), out[plan.Dst[at]*strataPoolHidden:(plan.Dst[at]+1)*strataPoolHidden])
				}
			}
			counts := plan.Counts
			for g := range counts[strataPlanGroups] {
				card(plan.Pointers[g], plan.Start[g], plan.Start[g+1])
			}
			for q := range counts[strataPlanFetches] {
				card(plan.PCIe[q], plan.PCIeStart[q], plan.PCIeStart[q+1])
			}
			groups, fetches, onCPU = groups+int(counts[strataPlanGroups]), fetches+int(counts[strataPlanFetches]), onCPU+len(ids)-int(counts[strataPlanEntries])
			for entry := range ids {
				at := entry * strataPoolHidden
				got, reference := out[at:at+strataPoolHidden], want[at:at+strataPoolHidden]
				if !slices.EqualFunc(got, reference, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					t.Errorf("%s, share %d/256: route %d (token %d, expert %d) differs from the CPU's product of its expert on its token",
						placement.name, pcieNum, entry, entry/strataPoolRouted, ids[entry])
				}
			}
		}
	}
	if groups == 0 || fetches == 0 || onCPU == 0 {
		t.Fatalf("the placements took %d card groups, %d PCIe blobs and %d CPU routes, want each", groups, fetches, onCPU)
	}
}
