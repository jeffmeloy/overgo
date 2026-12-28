package modelrecipe

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/hfrepo"
	"overgo/internal/jsonfile"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
)

// The pinned HiDolen card declares MIT and identifies the last estimate as
// vocals. Use one forward pass of at most the card's six-second context.
// No activation, auto_map imports or catalog registration.
//
//go:embed vocal_source.json
var vocalSource []byte

const (
	VocalRate   = 44100
	VocalWindow = 6 * VocalRate
)

// VocalProfile holds the geometry used by the pinned single-layer axial
// blocks and linear mask heads. Decode only these data fields.
type VocalProfile struct {
	Bands     []int   `json:"freqs_per_bands"`
	Window    int     `json:"stft_win_length"`
	FFT       int     `json:"stft_n_fft"`
	Hop       int     `json:"stft_hop_length"`
	Channels  int     `json:"num_input_channel"`
	Stems     int     `json:"num_stems"`
	Width     int     `json:"hidden_size"`
	Hidden    int     `json:"intermediate_size"`
	Depth     int     `json:"depth"`
	Registers int     `json:"register_token_num"`
	Heads     int     `json:"num_attention_heads"`
	KVHeads   int     `json:"num_key_value_heads"`
	Epsilon   float64 `json:"rms_norm_eps"`
}

// ReadVocalModel checks the acquisition receipt against the reviewed pin,
// then hashes the actual inputs, including the open shard used for inference.
func ReadVocalModel(ctx context.Context, dir string) (VocalProfile, map[string][]float32, error) {
	var pin, receipt hfrepo.SourceReceipt
	var p VocalProfile
	if err := strictjson.DecodeBytes(vocalSource, &pin); err != nil {
		return p, nil, err
	}
	if err := jsonfile.DecodeStrict(filepath.Clean(dir)+".source.json", &receipt); err != nil {
		return p, nil, err
	}
	if pin.Source != receipt.Source || pin.Revision != receipt.Revision || !slices.Equal(pin.Files, receipt.Files) {
		return p, nil, errors.New("vocal guide: expected the pinned source receipt")
	}
	const weights = "model.safetensors"
	for _, file := range pin.Files {
		name := file.Path
		if name == weights {
			continue
		}
		data, err := artifact.ReadContentFile(filepath.Join(dir, name))
		if err != nil {
			return p, nil, err
		}
		if file.Bytes != int64(len(data)) || file.SHA256 != artifact.SHA256Hex(data) {
			return p, nil, fmt.Errorf("vocal guide: %s differs from %s", name, pin.Revision)
		}
		if name == "config.json" {
			if err := json.Unmarshal(data, &p); err != nil {
				return p, nil, err
			}
		}
	}
	source, err := safetensors.OpenFile(filepath.Join(dir, weights))
	if err != nil {
		return p, nil, err
	}
	defer source.Close()
	shards, err := source.ShardDigests()
	if err != nil {
		return p, nil, err
	}
	s := shards[0]
	if !pin.Covers(hfrepo.SourceFile{Path: s.Name, SHA256: fmt.Sprintf("%x", s.Digest), Bytes: int64(s.Size)}) {
		return p, nil, fmt.Errorf("vocal guide: weights differ from %s", pin.Revision)
	}
	if err := ctx.Err(); err != nil {
		return p, nil, err
	}
	vocal := fmt.Sprintf("mask_estimators.%d.", p.Stems-1)
	catalog, err := source.MaterializeF32(safetensors.F32Selection{Keep: func(name string) bool {
		return strings.HasPrefix(name, "model.") || strings.HasPrefix(name, vocal)
	}})
	return p, catalog.Values, err
}
