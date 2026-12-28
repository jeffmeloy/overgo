package modelintake

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/hostmath"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
)

type compactConfig struct {
	ModelType      string   `json:"model_type"`
	Base           string   `json:"base_model"`
	Revision       string   `json:"base_revision"`
	Architecture   string   `json:"architecture"`
	Features       []uint32 `json:"feature_layers"`
	Normalization  string   `json:"feature_normalization"`
	Policy         string   `json:"policy"`
	Prefix         int      `json:"protected_prefix"`
	Suffix         int      `json:"protected_suffix"`
	MinimumBudget  int      `json:"minimum_budget"`
	MinimumContext int      `json:"minimum_context"`
	DefaultRatio   int      `json:"default_ratio"`
	Ratios         []int    `json:"ratios"`
	Weights        string   `json:"selector_sha256"`
}

// CacheSelector holds the frozen selector for one verified base and ratio.
// All temporary values are request-local.
type CacheSelector struct {
	config                   compactConfig
	ratio, width, hidden     int
	in, inBias, out, outBias []float32
}

// OpenCacheSelector reuses intake's base and release checks without publishing
// or activating anything. A sidecar alone never requests compaction.
func OpenCacheSelector(ctx context.Context, path string, expected artifact.ID, ratio int) (*CacheSelector, error) {
	base, err := PrepareInferenceCandidate(ctx, nil, path, SessionOverride{}, recipe.ResidencyHybridNative)
	if err != nil {
		return nil, err
	}
	if base.Inventory.Manifest.ID != expected {
		return nil, fmt.Errorf("selector base: %w", artifact.ErrContentMismatch)
	}
	candidates, err := prepareAdapters(ctx, base, adapterReleases)
	if err != nil {
		return nil, err
	}
	var selected *adapterCandidate
	for i, c := range candidates {
		if c.pin.Source != "" || c.pin.Files["model.safetensors"] == "" {
			continue
		}
		if selected != nil {
			return nil, errors.New("expected just one LPCompact selector")
		}
		selected = &candidates[i]
	}
	if selected == nil {
		return nil, errors.New("missing LPCompact selector in model .adapters.json")
	}
	return selected.openSelector(ratio)
}

func (a adapterCandidate) openSelector(ratio int) (*CacheSelector, error) {
	raw, err := artifact.ReadContentFile(filepath.Join(a.directory, "config.json"))
	if err != nil {
		return nil, err
	}
	if artifact.SHA256Hex(raw) != a.pin.Files["config.json"] {
		return nil, artifact.ErrContentMismatch
	}
	// Digest-bound release configs also carry backend-specific metadata.
	var c compactConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	base, revision, _ := strings.Cut(a.pin.Target, "@")
	if c.ModelType != "lpcompact_selector" || c.Base != base || c.Revision != "" && c.Revision != revision || c.Weights == "" || c.Weights != a.pin.Files["model.safetensors"] {
		return nil, errors.New("selector metadata disagrees with the pinned release")
	}
	if ratio == 0 {
		ratio = c.DefaultRatio
	}
	if ratio <= 1 || !slices.Contains(c.Ratios, ratio) {
		return nil, fmt.Errorf("unsupported selector ratio %d", ratio)
	}
	if c.Policy != "positive_spans_gap4_pad2_mean_descending" || c.Normalization != "x / sqrt(mean(x*x) + 1e-6)" || len(c.Features) == 0 || c.Prefix < 0 || c.Suffix < 0 || c.MinimumBudget < c.Prefix+c.Suffix || c.MinimumContext < c.MinimumBudget {
		return nil, fmt.Errorf("unsupported LPCompact configuration for %s", base)
	}
	src, err := safetensors.OpenFile(filepath.Join(a.directory, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	defer src.Close()
	id, err := artifact.ParseID("file:sha256:" + c.Weights)
	if err != nil {
		return nil, err
	}
	ok, err := (*safetensors.FileCheck)(nil).Matches(src, id.Digest())
	if err != nil || !ok {
		return nil, errors.Join(artifact.ErrContentMismatch, err)
	}
	tensors, err := src.MaterializeF32(safetensors.F32Selection{RetainShapes: true})
	if err != nil {
		return nil, err
	}
	shape := tensors.Shapes["0.weight"]
	if len(shape) != 2 || shape[0] <= 0 || shape[1] <= 0 || len(tensors.Shapes) != 4 {
		return nil, errors.New("invalid selector projection")
	}
	hidden, width := shape[0], shape[1]
	if c.Architecture != fmt.Sprintf("%d-%d-1-gelu", width, hidden) || !slices.Equal(tensors.Shapes["0.bias"], []int{hidden}) || !slices.Equal(tensors.Shapes["2.weight"], []int{1, hidden}) || !slices.Equal(tensors.Shapes["2.bias"], []int{1}) {
		return nil, errors.New("selector tensors disagree with architecture")
	}
	v := tensors.Values
	return &CacheSelector{config: c, ratio: ratio, width: width, hidden: hidden, in: v["0.weight"], inBias: v["0.bias"], out: v["2.weight"], outBias: v["2.bias"]}, nil
}

// SelectRows reads token-major values only from the configured attention
// layers. Keep scratch proportional to the projection, independent of context.
func (s *CacheSelector) SelectRows(ctx context.Context, tokens uint32, values func(layer, start, count uint32) ([]float32, error)) ([]uint32, string, error) {
	if err := ctx.Err(); err != nil {
		return nil, "", err
	}
	n, c := int(tokens), s.config
	if n < c.MinimumContext {
		return nil, fmt.Sprintf("%d cached positions below selector minimum %d", n, c.MinimumContext), nil
	}
	// LPCompact v0.1 rounds the retained budget down to complete 16-row groups.
	const group = 16
	budget := max(c.MinimumBudget, n/s.ratio/group*group)
	if budget >= n {
		return nil, "retention budget covers the whole cache", nil
	}
	rows := min(n, s.hidden)
	x, h, scores := make([]float32, rows*s.width), make([]float32, rows*s.hidden), make([]float32, n)
	for start := 0; start < n; start += rows {
		if err := ctx.Err(); err != nil {
			return nil, "", err
		}
		count := min(rows, n-start)
		offset := 0
		for _, layer := range c.Features {
			v, err := values(layer, uint32(start), uint32(count))
			if err != nil {
				return nil, "", err
			}
			width := len(v) / count
			if width == 0 || len(v)%count != 0 || offset+width > s.width {
				return nil, "", fmt.Errorf("invalid selector values at layer %d", layer)
			}
			for i := range count {
				copy(x[i*s.width+offset:], v[i*width:(i+1)*width])
			}
			offset += width
		}
		if offset != s.width {
			return nil, "", fmt.Errorf("selector has %d features, need %d", offset, s.width)
		}
		// The exact normalization expression was checked on open.
		hostmath.RMSNormInto(x, x, nil, count, s.width, 1e-6)
		hostmath.LinearBias(h[:count*s.hidden], x[:count*s.width], s.in, s.inBias, count, s.width, s.hidden)
		hostmath.GELUErfInPlace(h[:count*s.hidden])
		hostmath.LinearBias(scores[start:start+count], h[:count*s.hidden], s.out, s.outBias, count, s.hidden, 1)
	}
	keep, err := c.choose(scores, budget)
	if err != nil {
		return nil, "", err
	}
	return keep, fmt.Sprintf("retained %d of %d attention positions", len(keep), n), nil
}

// choose implements positive_spans_gap4_pad2_mean_descending. Two rows
// of padding at each end make spans touch across gaps of up to four.
// Take whole spans first, then fill by individual score. Later ties win.
func (c compactConfig) choose(scores []float32, budget int) ([]uint32, error) {
	const pad = 2
	type span struct {
		lo, hi int
		mean   float64
	}
	lo, hi := c.Prefix, len(scores)-c.Suffix
	kept := make([]bool, len(scores))
	var spans []span
	for i, score := range scores {
		if math.IsNaN(float64(score)) || math.IsInf(float64(score), 0) {
			return nil, errors.New("nonfinite selector score")
		}
		if i < lo || i >= hi {
			kept[i] = true
			continue
		}
		if score <= 0 {
			continue
		}
		start, end := max(lo, i-pad), min(hi, i+1+pad)
		if last := len(spans) - 1; last >= 0 && start <= spans[last].hi {
			spans[last].hi = end
		} else {
			spans = append(spans, span{lo: start, hi: end})
		}
	}
	for i, r := range spans {
		var sum float64
		for _, v := range scores[r.lo:r.hi] {
			sum += float64(v)
		}
		spans[i].mean = sum / float64(r.hi-r.lo)
	}
	slices.SortFunc(spans, func(a, b span) int { return cmp.Or(cmp.Compare(b.mean, a.mean), cmp.Compare(b.lo, a.lo)) })
	left := budget - c.Prefix - c.Suffix
	for _, r := range spans {
		if r.hi-r.lo > left {
			continue
		}
		for i := r.lo; i < r.hi; i++ {
			kept[i] = true
		}
		left -= r.hi - r.lo
	}
	if left > 0 {
		free := make([]int, 0, hi-lo)
		for i := lo; i < hi; i++ {
			if !kept[i] {
				free = append(free, i)
			}
		}
		slices.SortFunc(free, func(i, j int) int { return cmp.Or(cmp.Compare(scores[j], scores[i]), cmp.Compare(j, i)) })
		for _, i := range free[:left] {
			kept[i] = true
		}
	}
	out := make([]uint32, 0, budget)
	for i, k := range kept {
		if k {
			out = append(out, uint32(i))
		}
	}
	return out, nil
}
