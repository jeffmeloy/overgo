package inference

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/hostexpert"
	"overgo/internal/modeldevice"
)

// strataRoundPool is Strata's decode round's host pool (src/core/expert_source.cpp expert_pool_dispatch_multi, served
// through src/program/generate.cpp drive_pool_multi; Strata at 296b59d2, MIT) at the bench's configuration: the route
// tail skip off (STRATA_ROUTE_TAIL_SKIP=0), no peer or helper GPU, the PCIe share by the graph's copy kernel (pcie_mode
// 2). For each layer's doorbell it plans the window's entries - the card's experts (VRAM groups), of each token's misses
// the last pcieNum/256 (PCIe groups, their blobs read over the link), the rest computed here - publishes the plan
// before the CPU works, then computes the CPU's rows; the GPU zeroes the rows it computes itself.
//   - unlike Strata's, which takes the PCIe share of the window's misses together, a token's entries are planned as its
//     own one-token window plans them: where an expert is computed decides its products' bits (the card's against the
//     CPU's), and the draft policy cuts a request into windows by its measured round times, so a share of the
//     window's misses had made a greedy request's text depend on the machine's speed. For the same reason a token
//     finds an expert the adaptive tier is moving where that token's place in the request has it (strataTier.place)
type strataRoundPool struct {
	layers []strataPoolLayer
	cpu    *hostexpert.Pool
	// pcieNum is the PCIe share of a token's misses in 256ths (drive.d.pcie_num).
	pcieNum int
	// lexical gathers a window's n-gram embedding rows (ss.ple.table->gather_batch).
	lexical func(tokens []int32, rows []float32) error
	// Each layer's CPU formats, and the scratch a layer's CPU share reuses.
	formats     []hostexpert.Formats
	values      [][]float32
	activations [][]byte
	work        []hostexpert.Expert
	jobExperts  []int32
	// first and last are each expert's first and last entry of the kind being grouped, -1 between groups.
	first, last []int32
	parts       [][]byte
	// tier is the adaptive tier, which counts the committed tokens' routes (strataTier), nil where it is off.
	tier *strataTier
}

// strataPoolLayer is a routed layer's experts as the pool reads them (modeldevice.ExpertBlobLayer): their count, each
// expert's blob address and whether the card holds it, a host expert's pinned bytes by part, and the blob's layout.
type strataPoolLayer interface {
	Experts() int
	Blob(expert int) (driver.DevicePtr, bool)
	Host(expert int, parts [][]byte) [][]byte
	Parts() []modeldevice.ExpertBlobPart
}

// The pool's widths: Flash-Next's hidden and expert widths, its routed experts a token, and the window's entries the
// tables hold (kMaxWindowEntries).
const (
	strataPoolHidden       = 2560
	strataPoolIntermediate = 640
	strataPoolRouted       = 10
	strataPoolMaxEntries   = 128
	// strataPoolShareShift is the PCIe share's 256ths.
	strataPoolShareShift = 8
)

// strataRoundStagingBlobs is the most blobs a window's PCIe share reads: each of its tokens' share of their routed
// experts at the most share a round takes (strataRoundPCIeShare), so no window's share overflows the card's staging.
func strataRoundStagingBlobs() int {
	return strataRoundMaxTokens * (strataPoolRouted * strataRoundPCIeNum(strataRoundPCIeShare) >> strataPoolShareShift)
}

// The plan's counts (GpuPlanSink::counts): the VRAM groups, every GPU entry, the PCIe groups; a blob's parts; and the
// kinds of a window's entry (expert_pool_dispatch_multi's kind): the CPU's, the card's, the PCIe share's.
const (
	strataPlanGroups  = 0
	strataPlanEntries = 1
	strataPlanFetches = 2
	strataBlobGate    = 0
	strataBlobUp      = 1
	strataBlobDown    = 2
	strataKindCPU     = -1
	strataKindVRAM    = 0
	strataKindPCIe    = 1
)

func newStrataRoundPool[L strataPoolLayer](layers []L, cpu *hostexpert.Pool, pcieNum int,
	lexical func(tokens []int32, rows []float32) error) (*strataRoundPool, error) {
	if pcieNum > strataRoundPCIeNum(strataRoundPCIeShare) {
		return nil, fmt.Errorf("strata round: a PCIe share of %d/256 reads more blobs than the staging holds", pcieNum)
	}
	pool := &strataRoundPool{cpu: cpu, pcieNum: pcieNum, lexical: lexical, formats: make([]hostexpert.Formats, len(layers))}
	for index, layer := range layers {
		parts := layer.Parts()
		if len(parts) != len(expertBlobPartNames) {
			return nil, fmt.Errorf("strata round: layer %d's expert blob holds %d banks, want gate, up and down", index, len(parts))
		}
		formats := hostexpert.Formats{Gate: parts[strataBlobGate].Type, Up: parts[strataBlobUp].Type, Down: parts[strataBlobDown].Type}
		if !hostexpert.Supported(formats, strataPoolHidden, strataPoolIntermediate) {
			return nil, fmt.Errorf("strata round: layer %d's experts are in formats the host pool does not compute", index)
		}
		pool.formats[index] = formats
		pool.layers = append(pool.layers, layer)
	}
	return pool, nil
}

// expertBlobPartNames are the blob's parts the pool reads, in order.
var expertBlobPartNames = []string{"gate", "up", "down"}

// ServeLayer is expert_pool_dispatch_multi for one layer of a window, each token planned as its own window.
func (p *strataRoundPool) ServeLayer(layer int, x []float32, ids []int32, tokens int, plan *executor.StrataRoundPlan, out []float32) error {
	n := tokens * strataPoolRouted
	if n > strataPoolMaxEntries || int64(n) > plan.Cap || layer >= len(p.layers) {
		return errors.New("strata round: a verify window routes more entries than the expert pool's window tables hold")
	}
	blobs := p.layers[layer]
	experts := int32(blobs.Experts())
	if p.tier != nil {
		p.tier.route(layer, ids[:n])
	}
	// Each entry's kind and blob, a token at a time: its card experts the card's, the last m of its misses in routing
	// order the PCIe share's, the rest - and an id out of range, which the CPU share refuses - the CPU's.
	var kind [strataPoolMaxEntries]int
	var blobOf [strataPoolMaxEntries]uint64
	for t := range tokens {
		from, to := t*strataPoolRouted, (t+1)*strataPoolRouted
		nmiss := 0
		for i := from; i < to; i++ {
			kind[i] = strataKindCPU
			if e := ids[i]; e >= 0 && e < experts {
				blob, onCard := blobs.Blob(int(e))
				if p.tier != nil {
					blob, onCard = p.tier.place(layer, int(e), t, blob, onCard)
				}
				blobOf[i] = uint64(blob)
				if onCard {
					kind[i] = strataKindVRAM
				} else {
					nmiss++
				}
			}
		}
		m := (nmiss * p.pcieNum) >> strataPoolShareShift
		for i, rank := from, 0; i < to; i++ {
			if e := ids[i]; e >= 0 && e < experts && kind[i] == strataKindCPU {
				if rank >= nmiss-m {
					kind[i] = strataKindPCIe
				}
				rank++
			}
		}
	}
	if len(p.first) < int(experts) {
		p.first, p.last = make([]int32, experts), make([]int32, experts)
		for e := range p.first {
			p.first[e] = -1
		}
	}
	// A kind's groups: its distinct experts in routing order, each with its entries.
	entries := 0
	group := func(kd int, open func(g, i0 int)) int {
		var chain, heads [strataPoolMaxEntries]int
		groups := 0
		for i := range n {
			if kind[i] != kd {
				continue
			}
			chain[i] = -1
			if e := ids[i]; p.first[e] >= 0 {
				chain[p.last[e]] = i
				p.last[e] = int32(i)
				continue
			}
			p.first[ids[i]], p.last[ids[i]] = int32(i), int32(i)
			heads[groups] = i
			groups++
		}
		for g, i0 := range heads[:groups] {
			p.first[ids[i0]] = -1
			open(g, i0)
			for i := i0; i >= 0; i = chain[i] {
				plan.Dst[entries], plan.Tok[entries] = int32(i), int32(i/strataPoolRouted)
				entries++
			}
		}
		return groups
	}
	groups := group(strataKindVRAM, func(g, i0 int) { plan.Pointers[g], plan.Start[g] = blobOf[i0], int32(entries) })
	plan.Start[groups] = int32(entries)
	fetches := group(strataKindPCIe, func(q, i0 int) { plan.PCIe[q], plan.PCIeStart[q] = blobOf[i0], int32(entries) })
	plan.PCIeStart[fetches] = int32(entries)
	if int64(fetches) > plan.StagingCap {
		return fmt.Errorf("strata round: a window's PCIe share reads %d blobs, its staging holds %d", fetches, plan.StagingCap)
	}
	plan.Counts[strataPlanGroups], plan.Counts[strataPlanEntries], plan.Counts[strataPlanFetches] = int32(groups), int32(entries), int32(fetches)
	plan.Publish()
	// pcie_mode 2: no DMA, the graph's copy kernel reads the blobs; flag B rises now
	plan.Fetch(0)
	return p.cpuShare(layer, x, ids, tokens, kind[:n], out)
}

// cpuShare computes the rows the plan left to the CPU (kind -1), each distinct expert once over its tokens: the tokens'
// activations quantized, then the expert's gate, up, SwiGLU and down products into its entries' rows of out.
func (p *strataRoundPool) cpuShare(layer int, x []float32, ids []int32, tokens int, kind []int, out []float32) error {
	cpu := false
	for _, k := range kind {
		cpu = cpu || k == strataKindCPU
	}
	if !cpu {
		return nil
	}
	if len(p.values) < tokens {
		p.values, p.activations = make([][]float32, tokens), make([][]byte, tokens)
		for t := range tokens {
			p.activations[t] = make([]byte, hostexpert.Q8KBytes(strataPoolHidden))
		}
	}
	for t := range tokens {
		p.values[t] = x[t*strataPoolHidden : (t+1)*strataPoolHidden]
	}
	if err := p.cpu.QuantizeQ8K(p.values[:tokens], p.activations[:tokens]); err != nil {
		return err
	}
	blobs := p.layers[layer]
	// A job a distinct expert, its rows kept from layer to layer: a window's layer allocates nothing.
	p.work, p.jobExperts = p.work[:0], p.jobExperts[:0]
	for i, k := range kind {
		if k != strataKindCPU {
			continue
		}
		e := ids[i]
		job := slices.Index(p.jobExperts, e)
		if job < 0 {
			p.parts = blobs.Host(int(e), p.parts[:0])
			if len(p.parts) != len(expertBlobPartNames) {
				return fmt.Errorf("strata round: layer %d's expert %d has no host copy", layer, e)
			}
			job = len(p.work)
			if job == cap(p.work) {
				p.work = append(p.work, hostexpert.Expert{})
			}
			p.work = p.work[:job+1]
			p.work[job].Gate, p.work[job].Up, p.work[job].Down = p.parts[strataBlobGate], p.parts[strataBlobUp], p.parts[strataBlobDown]
			p.work[job].Activations, p.work[job].Out = p.work[job].Activations[:0], p.work[job].Out[:0]
			p.jobExperts = append(p.jobExperts, e)
		}
		t := i / strataPoolRouted
		p.work[job].Activations = append(p.work[job].Activations, p.activations[t])
		p.work[job].Out = append(p.work[job].Out, out[i*strataPoolHidden:(i+1)*strataPoolHidden])
	}
	return p.cpu.Layer(p.work, p.formats[layer], strataPoolHidden, strataPoolIntermediate, strataSiLUProduct)
}

// strataSiLUProduct is the experts' SwiGLU: gate's SiLU times up.
func strataSiLUProduct(gate, up float32) float32 {
	return float32(gate/float32(1+math.Exp(-float64(gate)))) * up
}

// Lexical gathers the window's n-gram embedding rows.
func (p *strataRoundPool) Lexical(tokens []int32, rows []float32) error {
	if p.lexical == nil {
		return errors.New("strata round: no n-gram embedding table")
	}
	return p.lexical(tokens, rows)
}
