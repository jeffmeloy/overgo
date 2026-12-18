package main

// Device-neutral SenseNova oracle fixture schemas + sample decoders. Mirrors
// the adaptive_new CUDA harness structs (sensenova_edit_cuda_windows_test.go
// and the flowterminal generation oracle) so this CPU ladder reads the SAME
// JSON the device tests read. Every hidden/KV/boundary tensor is a SPARSE
// probe: strided int64 indices + f32 values (edit: base64; generation: plain
// arrays) plus a non_finite count.

import (
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"math"

	"overgo/internal/checked"
)

// intContract: an integer input vector recorded as element count + sha256 of
// its little-endian int64 encoding (ids/time/height/width).
type intContract struct {
	Elements    int    `json:"elements"`
	SHA256LEI64 string `json:"sha256_le_i64"`
}

// sampledTensor: a tensor recorded as a sparse probe. Edit oracle uses the
// base64 forms; the generation oracle uses plain JSON arrays.
type sampledTensor struct {
	Shape              []int     `json:"shape"`
	Elements           int       `json:"elements"`
	IndicesLEI64Base64 string    `json:"indices_le_i64_base64"`
	ValuesLEF32Base64  string    `json:"values_le_f32_base64"`
	Indices            []int64   `json:"indices"`
	Values             []float64 `json:"values"`
	NonFinite          int       `json:"non_finite"`
}

// samples checks the decoded probes before a host or device stage can
// count them, build a tensor or compare them with another set.
func (s sampledTensor) samples() (indices []int, values []float32, err error) {
	indices, values, err = s.decodeSamples()
	if err != nil {
		return nil, nil, err
	}
	if n, ok := checked.ProductInt(s.Shape...); !ok || len(s.Shape) == 0 || n != s.Elements || len(values) == 0 || s.NonFinite != 0 {
		return nil, nil, fmt.Errorf("invalid probes: shape %v, elements %d, samples %d, nonfinite %d", s.Shape, s.Elements, len(values), s.NonFinite)
	}
	for i, value := range values {
		if indices[i] < 0 || indices[i] >= s.Elements || !checked.Finite32(value) {
			return nil, nil, fmt.Errorf("invalid probe %d at %d of %d: %g", i, indices[i], s.Elements, value)
		}
	}
	return indices, values, nil
}

// decodeSamples reads the binary edit probes or plain generation probes.
func (s sampledTensor) decodeSamples() (indices []int, values []float32, err error) {
	if (s.ValuesLEF32Base64 != "") != (s.IndicesLEI64Base64 != "") || s.IndicesLEI64Base64 != "" && (len(s.Indices) != 0 || len(s.Values) != 0) {
		return nil, nil, fmt.Errorf("mixed or incomplete probe encoding")
	}
	if s.IndicesLEI64Base64 != "" {
		ib, e := base64.StdEncoding.DecodeString(s.IndicesLEI64Base64)
		if e != nil || len(ib)%8 != 0 {
			return nil, nil, fmt.Errorf("bad base64 int64 indices (%d bytes): %v", len(ib), e)
		}
		vb, e := base64.StdEncoding.DecodeString(s.ValuesLEF32Base64)
		if e != nil || len(vb)%4 != 0 {
			return nil, nil, fmt.Errorf("bad base64 f32 values (%d bytes): %v", len(vb), e)
		}
		n := len(ib) / 8
		if n != len(vb)/4 {
			return nil, nil, fmt.Errorf("index/value sample count mismatch %d/%d", n, len(vb)/4)
		}
		indices = make([]int, n)
		values = make([]float32, n)
		for i := range n {
			indices[i] = int(int64(binary.LittleEndian.Uint64(ib[i*8:])))
			values[i] = math.Float32frombits(binary.LittleEndian.Uint32(vb[i*4:]))
		}
		return indices, values, nil
	}
	if len(s.Indices) != len(s.Values) {
		return nil, nil, fmt.Errorf("plain index/value sample count mismatch %d/%d", len(s.Indices), len(s.Values))
	}
	indices = make([]int, len(s.Indices))
	values = make([]float32, len(s.Values))
	for i := range s.Indices {
		indices[i] = int(s.Indices[i])
		values[i] = float32(s.Values[i])
	}
	return indices, values, nil
}

// sampleCount counts only probes that a comparison could read.
func (s sampledTensor) sampleCount() (int, error) {
	_, values, err := s.samples()
	return len(values), err
}

// ---- edit oracle (adaptive_gpt.sensenova_edit_oracle/v1) -------------------

type editOracleInput struct {
	IDs    intContract `json:"ids"`
	Time   intContract `json:"time"`
	Height intContract `json:"height"`
	Width  intContract `json:"width"`
}

type editOracleKV struct {
	Keys   sampledTensor `json:"keys"`
	Values sampledTensor `json:"values"`
}

type editOracleStep struct {
	Timestep            float64       `json:"timestep"`
	NextTimestep        float64       `json:"next_timestep"`
	Z                   sampledTensor `json:"z"`
	ConditionalBoundary sampledTensor `json:"conditional_boundary"`
	SourceOnlyBoundary  sampledTensor `json:"source_only_boundary"`
	GuidedVelocity      sampledTensor `json:"guided_velocity"`
	NextZ               sampledTensor `json:"next_z"`
}

type editOracle struct {
	Schema  string `json:"schema"`
	Request struct {
		Prompt        string  `json:"prompt"`
		Width         int     `json:"width"`
		Height        int     `json:"height"`
		Steps         int     `json:"steps"`
		Seed          int64   `json:"seed"`
		CFGScale      float64 `json:"cfg_scale"`
		ImgCFGScale   float64 `json:"img_cfg_scale"`
		TimestepShift float64 `json:"timestep_shift"`
	} `json:"request"`
	SourceContract struct {
		GridHW     [][]int       `json:"grid_hw"`
		TokenCount int           `json:"token_count"`
		Pixels     sampledTensor `json:"pixels"`
		Embedding  sampledTensor `json:"embedding"`
	} `json:"source_contract"`
	TextInputs struct {
		Conditional editOracleInput `json:"conditional"`
		SourceOnly  editOracleInput `json:"source_only"`
	} `json:"text_inputs"`
	PrefixLayers map[string]struct {
		Conditional sampledTensor `json:"conditional"`
		SourceOnly  sampledTensor `json:"source_only"`
	} `json:"prefix_layers"`
	GenerationLayers map[string]struct {
		Conditional sampledTensor `json:"conditional"`
		SourceOnly  sampledTensor `json:"source_only"`
	} `json:"generation_layers"`
	PrefixKV map[string]struct {
		Conditional editOracleKV `json:"conditional"`
		SourceOnly  editOracleKV `json:"source_only"`
	} `json:"prefix_kv"`
	Steps []editOracleStep `json:"steps"`
}

// ---- generation oracle (adaptive_gpt.sensenova_generation_oracle/v1) -------

type genOracleStep struct {
	Timestep              float64       `json:"timestep"`
	NextTimestep          float64       `json:"next_timestep"`
	Z                     sampledTensor `json:"z"`
	ConditionalBoundary   sampledTensor `json:"conditional_boundary"`
	UnconditionalBoundary sampledTensor `json:"unconditional_boundary"`
	GuidedVelocity        sampledTensor `json:"guided_velocity"`
	NextZ                 sampledTensor `json:"next_z"`
}

type genOracle struct {
	Steps []genOracleStep `json:"steps"`
}
