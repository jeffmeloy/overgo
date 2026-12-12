package h3

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"overgo/internal/bookstudio/lowvram"
)

// SafetensorsReader provides streaming random-access tensor reads from a .safetensors file
// without loading the full multi-GB file into host RAM.
type SafetensorsReader struct {
	file       *os.File
	dataOffset int64
	entries    map[string]safetensorsEntry
	metadata   map[string]string
}

// OpenSafetensors opens path and parses only its JSON header.
func OpenSafetensors(path string) (*SafetensorsReader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	var headerLen uint64
	if err := binary.Read(f, binary.LittleEndian, &headerLen); err != nil {
		f.Close()
		return nil, fmt.Errorf("read header length: %w", err)
	}
	if headerLen == 0 || headerLen > 64<<20 {
		f.Close()
		return nil, fmt.Errorf("invalid header length %d", headerLen)
	}
	headerBytes := make([]byte, headerLen)
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		f.Close()
		return nil, fmt.Errorf("read header: %w", err)
	}
	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &rawMap); err != nil {
		f.Close()
		return nil, fmt.Errorf("parse header: %w", err)
	}
	entries := make(map[string]safetensorsEntry, len(rawMap))
	var meta map[string]string
	for k, v := range rawMap {
		if k == "__metadata__" {
			_ = json.Unmarshal(v, &meta)
			continue
		}
		var e safetensorsEntry
		if err := json.Unmarshal(v, &e); err == nil {
			entries[k] = e
		}
	}
	return &SafetensorsReader{
		file:       f,
		dataOffset: int64(8 + headerLen),
		entries:    entries,
		metadata:   meta,
	}, nil
}

// Close closes the underlying file descriptor.
func (r *SafetensorsReader) Close() error {
	if r == nil || r.file == nil {
		return nil
	}
	return r.file.Close()
}

// TensorNames returns all tensor keys in sorted order.
func (r *SafetensorsReader) TensorNames() []string {
	names := make([]string, 0, len(r.entries))
	for k := range r.entries {
		names = append(names, k)
	}
	sort.Strings(names)
	return names
}

// ReadFloat32 streams one tensor from disk and decodes F32, BF16, F16, F8_E4M3, or I8
// (with optional scale factor) into float32 along with its shape.
func (r *SafetensorsReader) ReadFloat32(name string, scale float32) ([]float32, []int64, error) {
	entry, ok := r.entries[name]
	if !ok {
		return nil, nil, fmt.Errorf("tensor %q not found", name)
	}
	size := entry.Offsets[1] - entry.Offsets[0]
	if size < 0 {
		return nil, nil, fmt.Errorf("invalid offsets for %q", name)
	}
	raw := make([]byte, size)
	if _, err := r.file.ReadAt(raw, r.dataOffset+entry.Offsets[0]); err != nil {
		return nil, nil, fmt.Errorf("read tensor %q: %w", name, err)
	}
	if scale == 0 {
		scale = 1.0
	}
	vals, err := DecodeTensorToFloat32(entry.DType, raw, scale)
	if err != nil {
		return nil, nil, fmt.Errorf("decode %q (%s): %w", name, entry.DType, err)
	}
	return vals, entry.Shape, nil
}

// DecodeTensorToFloat32 converts raw safetensors bytes of F32, BF16, F16, F8_E4M3, or I8 to float32.
func DecodeTensorToFloat32(dtype string, raw []byte, scale float32) ([]float32, error) {
	switch dtype {
	case "F32":
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("F32 byte length %d not multiple of 4", len(raw))
		}
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])) * scale
		}
		return out, nil

	case "BF16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("BF16 byte length %d not multiple of 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			bits := uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16
			out[i] = math.Float32frombits(bits) * scale
		}
		return out, nil

	case "F16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("F16 byte length %d not multiple of 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = float16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:])) * scale
		}
		return out, nil

	case "I8":
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = float32(int8(b)) * scale
		}
		return out, nil

	case "F8_E4M3":
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = float8E4M3ToFloat32(b) * scale
		}
		return out, nil

	default:
		return nil, fmt.Errorf("unsupported safetensors dtype %q", dtype)
	}
}

// LoadLoRAAdapters parses a real LoRA safetensors file (supporting both lora_a/lora_b and
// lora_down/lora_up naming conventions plus optional .alpha tensors) into lowvram.LowRankAdapters
// keyed by base layer prefix.
func LoadLoRAAdapters(path string, strength float64) (map[string]lowvram.LowRankAdapter, error) {
	r, err := OpenSafetensors(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()

	type pairKeys struct {
		aKey     string
		bKey     string
		alphaKey string
	}
	groups := map[string]*pairKeys{}
	for _, name := range r.TensorNames() {
		lower := strings.ToLower(name)
		var prefix, role string
		switch {
		case strings.HasSuffix(lower, ".lora_a.weight"):
			prefix = name[:len(name)-len(".lora_a.weight")]
			role = "a"
		case strings.HasSuffix(lower, ".lora_b.weight"):
			prefix = name[:len(name)-len(".lora_b.weight")]
			role = "b"
		case strings.HasSuffix(lower, ".lora_down.weight"):
			prefix = name[:len(name)-len(".lora_down.weight")]
			role = "a"
		case strings.HasSuffix(lower, ".lora_up.weight"):
			prefix = name[:len(name)-len(".lora_up.weight")]
			role = "b"
		case strings.HasSuffix(lower, ".alpha"):
			prefix = name[:len(name)-len(".alpha")]
			role = "alpha"
		default:
			continue
		}
		g := groups[prefix]
		if g == nil {
			g = &pairKeys{}
			groups[prefix] = g
		}
		switch role {
		case "a":
			g.aKey = name
		case "b":
			g.bKey = name
		case "alpha":
			g.alphaKey = name
		}
	}

	out := make(map[string]lowvram.LowRankAdapter, len(groups))
	for prefix, g := range groups {
		if g.aKey == "" || g.bKey == "" {
			continue
		}
		aVals, aShape, err := r.ReadFloat32(g.aKey, 1.0)
		if err != nil || len(aShape) != 2 {
			return nil, fmt.Errorf("read LoRA A %s: %v", g.aKey, err)
		}
		bVals, bShape, err := r.ReadFloat32(g.bKey, 1.0)
		if err != nil || len(bShape) != 2 {
			return nil, fmt.Errorf("read LoRA B %s: %v", g.bKey, err)
		}
		rank := int(aShape[0])
		inDim := int(aShape[1])
		outDim := int(bShape[0])
		if int(bShape[1]) != rank {
			return nil, fmt.Errorf("LoRA %s rank mismatch: A=%v B=%v", prefix, aShape, bShape)
		}
		alpha := float32(rank)
		if g.alphaKey != "" {
			if av, _, err := r.ReadFloat32(g.alphaKey, 1.0); err == nil && len(av) > 0 && av[0] > 0 {
				alpha = av[0]
			}
		}
		if strength <= 0 {
			strength = 1.0
		}
		out[prefix] = lowvram.LowRankAdapter{
			Name:   filepath.Base(path) + ":" + prefix,
			InDim:  inDim,
			OutDim: outDim,
			Rank:   rank,
			Scale:  float32(strength) * (alpha / float32(rank)),
			A:      aVals,
			B:      bVals,
		}
	}
	return out, nil
}

// DirectoryInventory summarizes all .safetensors checkpoints found under one or more directories.
type DirectoryInventory struct {
	ScannedDirs []string           `json:"scanned_dirs"`
	Reports     []CheckpointReport `json:"reports"`
	Present     map[string]bool    `json:"present"`
}

// ScanSafetensorsDirs walks dirs and header-inspects every .safetensors file in milliseconds.
func ScanSafetensorsDirs(dirs ...string) DirectoryInventory {
	inv := DirectoryInventory{
		Present: map[string]bool{},
	}
	seen := map[string]bool{}
	for _, dir := range dirs {
		dir = strings.TrimSpace(dir)
		if dir == "" || seen[dir] {
			continue
		}
		seen[dir] = true
		if st, err := os.Stat(dir); err != nil || !st.IsDir() {
			continue
		}
		inv.ScannedDirs = append(inv.ScannedDirs, dir)
		_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return nil
			}
			if !strings.EqualFold(filepath.Ext(d.Name()), ".safetensors") {
				return nil
			}
			if rep, err := InspectSafetensors(path); err == nil {
				inv.Reports = append(inv.Reports, rep)
				inv.Present[string(rep.Kind)] = true
			}
			return nil
		})
	}
	sort.Slice(inv.Reports, func(i, j int) bool {
		return inv.Reports[i].Path < inv.Reports[j].Path
	})
	return inv
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal
		f := float32(mant) * float32(math.Ldexp(1, -24))
		if sign != 0 {
			return -f
		}
		return f
	case 31:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return float32(math.NaN())
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

func float8E4M3ToFloat32(b byte) float32 {
	sign := float32(1.0)
	if b&0x80 != 0 {
		sign = -1.0
	}
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 0 {
		return sign * float32(mant) * float32(math.Ldexp(1, -9))
	}
	if exp == 15 && mant == 7 {
		return float32(math.NaN())
	}
	val := (1.0 + float64(mant)/8.0) * math.Ldexp(1, exp-7)
	return sign * float32(val)
}
