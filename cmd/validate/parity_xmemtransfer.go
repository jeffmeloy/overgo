package main

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"

	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/hostmath"
	"overgo/internal/safetensors"
)

// The reference binds OLAResearch/XMemTransfer 4e530863, the 0.8B source
// table acdbf444, the transferred 4B reader 3273bfd4 and the base vocabulary.
// Its inputs are canonical IDs and previously captured 4B final states.
// This checks the reader in isolation, not its effect at the injection layer.
const xmemReference = "04b345eb637137a8f5893b783618a2a5248f1fc68d2e853a3a737875285e6a1a"

type xmemRecord struct {
	Sequences   [][]uint64 `json:"sequences"`
	Multipliers []uint64   `json:"multipliers"`
	Salts       []uint64   `json:"salts"`
	Heads       int        `json:"heads_per_order"`
	Indices     []uint64   `json:"indices"`
	Epsilon     float64    `json:"epsilon"`
}

// lookup follows engram/hashing.py NgramHasher from oldest to newest,
// zero padding on the left within each sequence. These are vocabulary
// addresses, separate from the project's visible-word keys.
func (r xmemRecord) lookup(table safetensors.Tensor, expected []float32) ([]float64, error) {
	heads := len(r.Salts)
	if r.Heads <= 0 || heads == 0 || heads != (len(r.Multipliers)-1)*r.Heads ||
		table.DType != "F32" || len(table.Shape) != 3 || table.Shape[0] != uint64(heads) {
		return nil, errors.New("xmemtransfer: invalid hash configuration")
	}
	rows, width := table.Shape[1], int(table.Shape[2])
	if rows == 0 || len(r.Indices) == 0 || checked.Length(expected, len(r.Indices), width) != nil {
		return nil, errors.New("xmemtransfer: incomplete memory reference")
	}
	// Read only the requested rows from the eight embedding tables.
	buf := make([]byte, width*binaryschema.Uint32Bytes)
	memory := make([]float64, len(expected))
	at := 0
	for _, ids := range r.Sequences {
		if len(ids) == 0 {
			return nil, errors.New("xmemtransfer: empty sequence")
		}
		for pos := range ids {
			for head, salt := range r.Salts {
				order := 2 + head/r.Heads
				var mix uint64
				for j, m := range r.Multipliers[:order] {
					if i := pos + 1 - order + j; i >= 0 {
						mix ^= ids[i] * m
					}
				}
				index := (mix ^ salt) % rows
				if at >= len(r.Indices) || index != r.Indices[at] {
					return nil, fmt.Errorf("xmemtransfer: address %d differs at head %d", at, head)
				}
				offset := (uint64(head)*rows + index) * uint64(len(buf))
				if _, err := table.ReadAt(buf, int64(offset)); err != nil {
					return nil, err
				}
				for j := range width {
					v := binaryschema.LittleEndian.Float32(buf[j*binaryschema.Uint32Bytes:])
					i := at*width + j
					if math.Float32bits(v) != math.Float32bits(expected[i]) {
						return nil, fmt.Errorf("xmemtransfer: table %d row %d value %d differs", head, index, j)
					}
					memory[i] = float64(v)
				}
				at++
			}
		}
	}
	if at != len(r.Indices) {
		return nil, errors.New("xmemtransfer: unused reference rows")
	}
	return memory, nil
}

// xmemGate follows engram/adaptor.py EngramAdaptor. The two RMS norms
// have their own learned scales and the bias follows the scaled dot.
func xmemGate(hidden, hScale, kScale []float32, key []float64, bias, epsilon float64) float64 {
	var hh, kk, dot float64
	for i, k := range key {
		h := float64(hidden[i])
		hh += h * h
		kk += k * k
		dot += (h * float64(hScale[i])) * (k * float64(kScale[i]))
	}
	d := float64(len(key))
	logit := dot / (math.Sqrt(hh/d+epsilon) * math.Sqrt(kk/d+epsilon) * math.Sqrt(d))
	return 1 / (1 + math.Exp(-(logit + bias)))
}

func xmemParity(flags *flag.FlagSet, args []string) (err error) {
	path := flags.String("model", "", "pinned XMemTransfer table, reader and reference tensors")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *path == "" || flags.NArg() != 0 {
		return errors.New("xmemtransfer: provide -model <reader.safetensors> only")
	}
	src, err := safetensors.OpenFile(*path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, src.Close()) }()
	sums, err := src.ShardDigests()
	if err != nil || len(sums) != 1 || hex.EncodeToString(sums[0].Digest[:]) != xmemReference {
		return errors.Join(err, errors.New("xmemtransfer: changed weights, inputs or answers"))
	}
	var r xmemRecord
	if err := json.Unmarshal([]byte(src.Metadata[sums[0].Name]["record"]), &r); err != nil {
		return err
	}
	data := map[string][]float32{}
	for name, t := range src.Tensors {
		if name == "tables" {
			continue
		}
		v, err := safetensors.ReadF32(t)
		if err != nil || !checked.AllFinite32(v) {
			return errors.Join(err, fmt.Errorf("xmemtransfer: invalid %s", name))
		}
		data[name] = v
	}
	memory, err := r.lookup(src.Tensors["tables"], data["memory"])
	if err != nil {
		return err
	}
	n, width := len(data["gate"]), len(data["hidden_norm"])
	features, err := checked.Rows(memory, n)
	if err != nil || !checked.PositiveFinite64(r.Epsilon) || len(data["bias"]) != 1 || len(data["key_norm"]) != width ||
		checked.Length(data["hidden"], n, width) != nil || checked.Length(data["contribution"], n, width) != nil ||
		checked.Length(data["key"], width, features) != nil || checked.Length(data["value"], width, features) != nil {
		return errors.New("xmemtransfer: inconsistent reader shape")
	}
	// Compare every result bit to the upstream double reader rounded once
	// to F32. Report the original F32 kernel's rounding separately.
	key := hostmath.LinearFloat64(memory, data["key"], nil, n, features, width)
	value := hostmath.LinearFloat64(memory, data["value"], nil, n, features, width)
	for i := range n {
		start, end := i*width, (i+1)*width
		gate := xmemGate(data["hidden"][start:end], data["hidden_norm"], data["key_norm"], key[start:end], float64(data["bias"][0]), r.Epsilon)
		if math.Float32bits(float32(gate)) != math.Float32bits(data["gate"][i]) {
			return fmt.Errorf("xmemtransfer: gate %d differs", i)
		}
		for j := start; j < end; j++ {
			if math.Float32bits(float32(gate*value[j])) != math.Float32bits(data["contribution"][j]) {
				return fmt.Errorf("xmemtransfer: contribution %d differs", j)
			}
		}
	}
	gap := worstAbs(data["gate"], data["gate_f32"])
	delta := worstAbs(data["contribution"], data["contribution_f32"])
	if !checked.Finite64(gap) || !checked.Finite64(delta) {
		return errors.New("xmemtransfer: incomplete F32 comparison")
	}
	_, err = fmt.Fprintf(flags.Output(), "XMemTransfer reader only, %d sequences, %d positions, %d addresses, %d memory values, %d gates and %d contributions exact after F64 to F32 rounding. Upstream F32 maximum differences %.9g and %.9g.\n", len(r.Sequences), n, len(r.Indices), len(memory), n, len(value), gap, delta)
	return err
}
