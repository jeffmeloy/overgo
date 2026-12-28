package inference

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"overgo/internal/hostexpert"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestRouteRecordKeepsCommittedTokens drives the real pool and tier on the host.
// Each window overwrites the previous one's layer buffers. Only its kept inputs
// belong to the record, including a token that occurs at two different positions.
func TestRouteRecordKeepsCommittedTokens(t *testing.T) {
	t.Parallel()
	const layers = 2
	draws := rand.New(rand.NewPCG(23, 53))
	layer := newStrataDriftLayer(t, draws, strataPoolRouted+1)
	layer.onCard = func(int) bool { return false }
	layer.parts[strataRoundExperts-1] = layer.parts[strataDriftHot(strataPoolRouted)]
	cpu := hostexpert.NewPool(1)
	t.Cleanup(cpu.Close)
	x := make([]float32, strataRoundMaxTokens*strataPoolHidden)
	for i := range x {
		x[i] = float32(draws.NormFloat64())
	}
	// Rank order varies with both layer and position. Rejected rows alone
	// route the extra expert, and committed IDs include the highest expert.
	expert := func(token, layer, rank int) int32 {
		index := (token + 3*layer + rank) % strataPoolRouted
		if index == 0 {
			return strataRoundExperts - 1
		}
		return int32(strataDriftHot(index))
	}
	decode := func(routes *runrecord.StrataRoutes) ([]float32, []float32) {
		pool := testcheck.Must(newStrataRoundPool([]strataDriftLayer{layer, layer}, cpu, 0, nil))(t)
		tier := newStrataTier(pool.layers)
		pool.tier = tier
		tier.committed = strataAdaptTokens - 1
		var outputs []float32
		position := 0
		for _, w := range []struct {
			window []int32
			kept   int
		}{{[]int32{71, 42, 99}, 2}, {[]int32{71, 98}, 1}, {[]int32{17}, 1}} {
			for l := range layers {
				ids := make([]int32, len(w.window)*strataPoolRouted)
				for i := range ids {
					row := i / strataPoolRouted
					ids[i] = expert(position+row, l, i%strataPoolRouted)
					if row >= w.kept && i%strataPoolRouted == 0 {
						ids[i] = int32(strataDriftHot(0))
					}
				}
				out := make([]float32, len(ids)*strataPoolHidden)
				strataServe(t, pool, l, x, ids, out)
				outputs = append(outputs, out...)
			}
			tier.commit(w.window[:w.kept], pool.layers, routes)
			clear(w.window)
			position += w.kept
		}
		return outputs, tier.usage
	}
	off, counts := decode(nil)
	var record runrecord.StrataRoutes
	on, observed := decode(&record)
	bitEqual := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	if !slices.ContainsFunc(off, func(x float32) bool { return x != 0 }) || !slices.EqualFunc(on, off, bitEqual) || !slices.EqualFunc(observed, counts, bitEqual) {
		t.Fatal("recording changed expert products or adaptive route counts, or all products were zero")
	}
	want := []int32{71, 42, 71, 17}
	if !slices.Equal(record.TokenIDs, want) || record.Layers != layers || record.TopK != strataPoolRouted ||
		len(record.ExpertIDs) != len(want)*layers*strataPoolRouted {
		t.Fatalf("wrong committed inputs or route shape: %+v", record)
	}
	if bytes := binary.Size(record.TokenIDs) + binary.Size(record.ExpertIDs); bytes != len(want)*record.BytesPerToken {
		t.Fatalf("%d bytes of IDs for %d tokens, reported %d per token", bytes, len(want), record.BytesPerToken)
	}
	for token := range want {
		for l := range layers {
			for rank := range strataPoolRouted {
				got := record.ExpertIDs[(token*layers+l)*strataPoolRouted+rank]
				if id := expert(token, l, rank); int32(got) != id {
					t.Fatalf("token %d layer %d rank %d routed to %d, want %d", token, l, rank, got, id)
				}
			}
		}
	}
}
