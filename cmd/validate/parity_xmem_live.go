package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"reflect"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/hfbpe"
	"overgo/internal/quant"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
)

// The original BackboneWrapper runs the released table and reader on the
// pinned base checkpoint, with the same suffix on all three forwards.
// The two numeric alternatives differ only in the final digit.
type memoryKeys struct{ Keys, Indices []uint64 }

type memoryRow struct {
	Name           string
	Inputs         []int
	Prompt         int
	Answers        [][]int
	Matched, Wrong memoryKeys
}

type memoryRecording struct {
	Inputs          map[string]string
	Dtype           string
	Site, Canonical int
	Rows            []memoryRow
}

type liveMemory struct {
	memoryRecording
	tensors map[string][]float32
}

func openMemory(path, sha string) (out liveMemory, err error) {
	src, err := safetensors.OpenFile(dataroot.ReadPath(path))
	if err != nil {
		return out, err
	}
	defer func() { err = errors.Join(err, src.Close()) }()
	sums, err := src.ShardDigests()
	if err != nil || len(sums) != 1 || fmt.Sprintf("%x", sums[0].Digest) != sha {
		return out, errors.Join(err, errors.New("xmemtransfer: live reference changed"))
	}
	if err = json.Unmarshal([]byte(src.Metadata[sums[0].Name]["record"]), &out.memoryRecording); err != nil {
		return out, err
	}
	out.tensors = map[string][]float32{}
	for name, t := range src.Tensors {
		data, err := safetensors.ReadF32(t)
		if err != nil || !checked.AllFinite32(data) {
			return out, errors.Join(err, fmt.Errorf("xmemtransfer: invalid live %s", name))
		}
		out.tensors[name] = data
	}
	return out, nil
}

// sequences rebuilds the input IDs and both continuations from the controls.
// Wrong keys advance every canonical ID by one, with no change to the prompt.
func (m liveMemory) sequences(roots dataroot.Roots, dir string, tokens []uint64, canonical int) (int, error) {
	if m.Canonical != canonical || m.Site != 10 || len(m.Rows) != 25 {
		return 0, errors.New("xmemtransfer: expected 25 released controls at layer 10")
	}
	root := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "control-study", "a6d3f3b506edc67c", "text")
	read := func(name string, doc any) error {
		raw, err := artifact.ReadContentFile(filepath.Join(root, name))
		if err != nil || artifact.SHA256Hex(raw) != m.Inputs[name] {
			return errors.Join(err, fmt.Errorf("xmemtransfer: changed panel %s", name))
		}
		return json.Unmarshal(raw, doc)
	}
	var prompts struct {
		Cases []struct{ Name, Prompt, Group string }
	}
	var mass struct {
		Cases []struct {
			Name, Prompt string
			Candidates   []string
		}
	}
	if err := read("memory-pair-43cac0dba175.json", &prompts); err != nil {
		return 0, err
	}
	if err := read("continuation.json", &mass); err != nil {
		return 0, err
	}
	if len(prompts.Cases) != len(m.Rows) || len(mass.Cases) != 15 {
		return 0, errors.New("xmemtransfer: wrong control counts")
	}
	tok, err := hfbpe.Load(dir)
	if err != nil {
		return 0, err
	}
	byName := map[string][]string{}
	for _, c := range mass.Cases {
		byName[c.Name] = c.Candidates
	}
	total := 0
	for i, c := range prompts.Cases {
		row := m.Rows[i]
		ids, err := tok.Encode(c.Prompt)
		options := byName[c.Group+"/original"]
		if err != nil || row.Name != c.Name || row.Prompt != len(ids) || row.Prompt <= 0 || row.Prompt > len(row.Inputs) || len(options) != 2 || len(row.Answers) != 2 || !slices.Equal(row.Inputs[:row.Prompt], ids) {
			return 0, errors.Join(err, fmt.Errorf("xmemtransfer: different prompt %d", i))
		}
		for k, answer := range options {
			full, err := tok.Encode(c.Prompt + answer)
			if err != nil || len(full) != len(row.Inputs)+1 || !slices.Equal(full[:len(row.Inputs)], row.Inputs) || !slices.Equal(full[row.Prompt:], row.Answers[k]) {
				return 0, errors.Join(err, fmt.Errorf("xmemtransfer: changed continuation %d/%d", i, k))
			}
		}
		for mask, keys := range []memoryKeys{row.Matched, row.Wrong} {
			if len(keys.Keys) != len(row.Inputs) {
				return 0, errors.New("xmemtransfer: missing canonical IDs")
			}
			for j, id := range row.Inputs {
				if id < 0 || id >= len(tokens) || keys.Keys[j] != (tokens[id]+uint64(mask))%uint64(canonical) {
					return 0, fmt.Errorf("xmemtransfer: different key %d/%d", i, j)
				}
			}
		}
		total += len(row.Inputs)
	}
	return total, nil
}

type liveProducts struct{ key, value []float64 }

func (r xmemRecord) products(table safetensors.Tensor, data map[string][]float32, m liveMemory, arm string, n int) (liveProducts, error) {
	r.Sequences, r.Indices = nil, nil
	for _, row := range m.Rows {
		keys := row.Matched
		if arm == "wrong" {
			keys = row.Wrong
		}
		r.Sequences = append(r.Sequences, keys.Keys)
		r.Indices = append(r.Indices, keys.Indices...)
	}
	memory, err := r.lookup(table, m.tensors[arm+".memory"])
	if err != nil {
		return liveProducts{}, err
	}
	width := len(data["hidden_norm"])
	features, err := checked.Rows(memory, n)
	if err != nil || checked.Length(data["key"], width, features) != nil {
		return liveProducts{}, errors.Join(err, errors.New("xmemtransfer: invalid live key shape"))
	}
	key, value := xmemProducts(memory, data, n, features, width)
	return liveProducts{key, value}, nil
}

func (r xmemRecord) apply(p liveProducts, data map[string][]float32, hidden []float32, offset int) ([]float32, []float32) {
	width := len(data["hidden_norm"])
	gate := make([]float32, len(hidden)/width)
	delta := make([]float32, len(hidden))
	for i := range gate {
		start := i * width
		at := offset*width + start
		g := xmemGate(hidden[start:start+width], data["hidden_norm"], data["key_norm"], p.key[at:at+width], float64(data["bias"][0]), r.Epsilon)
		gate[i] = float32(g)
		for j, v := range p.value[at : at+width] {
			delta[start+j] = float32(g * v)
		}
	}
	return gate, delta
}

func (r xmemRecord) live(out io.Writer, path string, table safetensors.Tensor, tokens []uint64, canonical int, data map[string][]float32) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	dir := roots.References("Qwen3.5-4B-Base-1001bb4d")
	m, err := openMemory(path, "14a8a72161d19ff8048a05784b2f9aef8b76bf14297d3562a5ccc7fb5ff53af1")
	if err != nil {
		return err
	}
	n, err := m.sequences(roots, dir, tokens, canonical)
	if err != nil {
		return err
	}
	addresses := 2 * n * len(r.Salts)
	fmt.Fprintf(out, "live panel %d sequences, %d positions, %d addresses, %d memory values across matched and shifted keys\n", len(m.Rows), n, addresses, len(m.tensors["matched.memory"])+len(m.tensors["wrong.memory"]))
	full, err := openMemory(filepath.Join(filepath.Dir(path), "live-1001bb4d-f32.safetensors"), "a29c9047bf0a02c25d1a9be5ee4ae4f932fdec2ee13234be1a5bc081de0f2c10")
	if err != nil {
		return err
	}
	if full.Dtype != "torch.float32" || full.Site != m.Site || full.Canonical != m.Canonical || !reflect.DeepEqual(full.Inputs, m.Inputs) || !reflect.DeepEqual(full.Rows, m.Rows) {
		return errors.New("xmemtransfer: precision controls have different inputs")
	}
	hidden := m.tensors["hidden"]
	if checked.Length(hidden, n, len(data["hidden_norm"])) != nil || m.Dtype != "torch.float16" {
		return errors.New("xmemtransfer: wrong live precision or shape")
	}
	products := map[string]liveProducts{}
	half := func(v float32) float32 { return quant.Float16ToFloat32(quant.Float32ToFloat16(v)) }
	for _, arm := range []string{"matched", "wrong"} {
		p, err := r.products(table, data, m, arm, n)
		if err != nil {
			return err
		}
		products[arm] = p
		gate, delta := r.apply(p, data, hidden, 0)
		for name, v := range map[string][]float32{"gate": gate, "delta": delta} {
			exact := m.tensors[arm+"."+name+"64"]
			fp := m.tensors[arm+"."+name]
			if len(exact) != len(v) || len(fp) != len(v) {
				return errors.New("xmemtransfer: incomplete upstream reader")
			}
			misses := 0
			for i, x := range v {
				if math.Float32bits(x) != math.Float32bits(exact[i]) {
					misses++
				}
			}
			fmt.Fprintf(out, "%s %s values %d mismatched %d max F64 difference %.9g upstream FP32 difference %.9g\n", arm, name, len(v), misses, worstAbs(v, exact), worstAbs(v, fp))
			if misses != 0 {
				return errors.New("xmemtransfer: reader differs at the injection point")
			}
		}
		after := m.tensors[arm+".after"]
		if len(after) != len(hidden) {
			return errors.New("xmemtransfer: incomplete residual")
		}
		for i, x := range m.tensors[arm+".delta"] {
			if half(hidden[i]+half(x)) != after[i] {
				return fmt.Errorf("xmemtransfer: wrong rounding at %s/%d", arm, i)
			}
		}
	}
	ctx := context.Background()
	return quietmachine.Run(ctx, "live XMemTransfer", out, func() error {
		// Keep resident weights and intermediate products separate. The native
		// default exceeds the precision control before the reader is applied.
		for _, policy := range []recipe.ResidencyPolicy{recipe.ResidencyDeviceNative, recipe.ResidencyDeviceF32} {
			read, err := r.probe(ctx, out, m, dir, data, products, policy)
			if err != nil {
				return err
			}
			if err := m.compare(out, full, read); err != nil {
				return err
			}
		}
		return nil
	})
}
