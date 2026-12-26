package latentimage

import (
	"fmt"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// OpenSenseNova/SenseNova-Realita a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
// models/transformer.py StreamingAttentionProcessor. Cache the normalized key
// before RoPE and the projected value. Only current rows form queries.
type realitaAttention struct {
	prefix          []int
	rows            []uint32
	persist         bool
	inputs, outputs []*tensor.Tensor
}

func (a *realitaAttention) join(g *h3Graph, prefix string, k, v *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	b := g.b
	if a.persist {
		for _, h := range []*tensor.Tensor{k, v} {
			a.outputs = append(a.outputs, b.StoreCache(b.Reshape(h, h3Inner, g.sequence), dtype.BF16))
		}
		// A clean call ends with this block's KV. Its attention and MLP
		// have no consumer, so neither does its prefix.
		if len(a.outputs) == 2*h3Layers {
			return k, v
		}
	}
	if len(a.prefix) == 0 {
		return k, v
	}
	join := func(name string, h *tensor.Tensor) *tensor.Tensor {
		var table *tensor.Tensor
		for i, rows := range a.prefix {
			part := b.Input(fmt.Sprintf("%s%s.%d", prefix, name, i), dtype.BF16, tensor.MustShape(h3Inner, uint64(rows)))
			a.inputs = append(a.inputs, part)
			if table == nil {
				table = part
			} else {
				table = b.Concat(table, part, 1)
			}
		}
		// GetRows widens BF16 cache rows into the F32 rotary graph.
		heads := b.Reshape(b.GetRows(table, a.rows), h3HeadWidth, h3Heads, uint64(len(a.rows)))
		return b.Concat(heads, h, 2)
	}
	return join("key", k), join("value", v)
}

// A condition is either text (global or motion) or reference video.
// Each media chunk places video before both audio channels.
func compileRealita(p h3Layout, prefix []int, persist bool) (*h3Graph, error) {
	g := newH3Graph(len(p.mod), dtype.F32)
	g.convRot, g.mod = true, p.mod
	a := &realitaAttention{prefix: prefix, persist: persist}
	g.stream = a
	var count int
	for _, n := range prefix {
		count += n
	}
	a.rows = make([]uint32, count)
	for i := range a.rows {
		a.rows[i] = uint32(i)
	}
	b := g.b
	g.rope = b.Input("rotation", dtype.F32, tensor.MustShape(96, 1, uint64(count)+g.sequence))
	rotation := g.round(g.rope)
	g.sine, g.cosine = g.part(rotation, 0, 48), g.part(rotation, 48, 48)
	g.unit = b.Input("unit", dtype.F32, tensor.MustShape(1))
	var x *tensor.Tensor
	clocks := uint64(1)
	if p.text > 0 {
		g.text = b.Input("refined", dtype.F32, tensor.MustShape(h3Hidden, g.sequence))
		x = g.text
	} else {
		g.latent = b.Input("video", dtype.F32, tensor.MustShape(h3Features, uint64(p.target)))
		x = g.round(g.dense("video_patch_proj", g.round(g.latent), h3Hidden))
		if audio := g.sequence - uint64(p.target); audio > 0 {
			g.audio = b.Input("audio", dtype.F32, tensor.MustShape(h3AudioChannels, audio))
			x = b.Concat(x, g.round(g.dense("audio_patch_proj", g.round(g.audio), h3Hidden)), 1)
			clocks++
		}
	}
	g.time = b.Input("time", dtype.F32, tensor.MustShape(h3TimeWidth, clocks))
	for i := range h3Layers {
		x = g.block(fmt.Sprintf("blocks.%d.", i), x)
	}
	if !persist {
		g.avHeads(x, 0, uint64(p.target), 0)
		a.outputs = []*tensor.Tensor{g.output}
	}
	return g, b.Err()
}
