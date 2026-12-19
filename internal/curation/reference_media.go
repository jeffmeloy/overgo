package curation

import (
	"bytes"
	"cmp"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/draw"
	_ "image/jpeg"
	_ "image/png"
	"maps"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataset"
	"overgo/internal/embedding"
)

// combine_sharegpt/media/near.py, FINGERPRINT_VERSION 1. The first hash is
// the complete picture. A crop can match a whole picture on either side.
type mediaPrint struct {
	width, height int
	hashes        []uint64
	colour        [3]float64
}

func mediaFingerprint(data []byte) (mediaPrint, error) {
	record := dataset.IdentifiedMedia(data)
	if record.Kind != "image" || record.Complete == nil || !*record.Complete {
		return mediaPrint{}, fmt.Errorf("incomplete or unsupported image %s", record.SHA256)
	}
	decoded, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return mediaPrint{}, err
	}
	w, h := decoded.Bounds().Dx(), decoded.Bounds().Dy()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(img, img.Bounds(), image.White, image.Point{}, draw.Src)
	draw.Draw(img, img.Bounds(), decoded, decoded.Bounds().Min, draw.Over)
	fp := mediaPrint{width: w, height: h}
	grey := make([]float64, w*h)
	for i := range grey {
		rgb := img.Pix[4*i:][:3]
		for k, c := range rgb {
			fp.colour[k] += float64(c)
		}
		grey[i] = float64(299*int(rgb[0])+587*int(rgb[1])+114*int(rgb[2])) / 1000
	}
	for i, c := range fp.colour {
		fp.colour[i] = math.RoundToEven(c/float64(w*h)/255*1e4) / 1e4
	}
	add := func(top, bottom, left, right int) {
		cut := func(n, m int) int { return (n*m + 50) / 100 }
		box := image.Rect(cut(w, left), cut(h, top), w-cut(w, right), h-cut(h, bottom))
		if box.Empty() {
			box = img.Bounds()
		}
		fp.hashes = append(fp.hashes, cropHash(grey, w, box))
	}
	for _, m := range []int{0, 3, 6, 9} {
		add(m, m, m, m)
	}
	for _, m := range []int{4, 8} {
		add(m, 0, 0, 0)
		add(0, m, 0, 0)
		add(0, 0, m, 0)
		add(0, 0, 0, m)
		add(m, 0, m, 0)
		add(m, 0, 0, m)
		add(0, m, m, 0)
		add(0, m, 0, m)
	}
	return fp, nil
}

// cropHash uses the low 8 by 8 orthonormal DCT coefficients of a 32 by
// 32 area reduction. Round before thresholding so a flat input stays flat.
func cropHash(grey []float64, stride int, box image.Rectangle) uint64 {
	const side = 32
	const low = 8
	var area [side][side]float64
	for y := range side {
		top := box.Min.Y + y*box.Dy()/side
		bottom := max(top+1, box.Min.Y+(y+1)*box.Dy()/side)
		for x := range side {
			left := box.Min.X + x*box.Dx()/side
			right := max(left+1, box.Min.X+(x+1)*box.Dx()/side)
			for j := top; j < bottom; j++ {
				for _, v := range grey[j*stride+left : j*stride+right] {
					area[y][x] += v
				}
			}
			area[y][x] /= float64((bottom - top) * (right - left))
		}
	}
	var basis, rows [low][side]float64
	for k := range low {
		scale := math.Sqrt(2.0 / side)
		if k == 0 {
			scale = math.Sqrt(1.0 / side)
		}
		for n := range side {
			basis[k][n] = scale * math.Cos(math.Pi*float64((2*n+1)*k)/(2*side))
			for x := range side {
				rows[k][x] += basis[k][n] * area[n][x]
			}
		}
	}
	var coeff [low * low]float64
	for y := range low {
		for x := range low {
			var sum float64
			for n := range side {
				sum += rows[y][n] * basis[x][n]
			}
			coeff[y*low+x] = math.RoundToEven(sum * 1e6)
		}
	}
	order := coeff
	slices.Sort(order[:])
	median := (order[len(order)/2] + order[len(order)/2-1]) / 2
	var hash uint64
	for _, value := range coeff {
		hash <<= 1
		if value > median {
			hash++
		}
	}
	return hash
}

// mediaDistance separates the vector shortlist from the three pixel checks.
func mediaDistance(a, b mediaPrint) (int, float64, float64) {
	distance := 64
	for i := range a.hashes {
		distance = min(distance, bits.OnesCount64(a.hashes[0]^b.hashes[i]), bits.OnesCount64(b.hashes[0]^a.hashes[i]))
	}
	ratio := func(p mediaPrint) float64 { return math.Log(float64(p.width) / float64(p.height)) }
	var total float64
	for i, v := range a.colour {
		d := v - b.colour[i]
		total += d * d
	}
	return distance, roundDecimals(math.Abs(ratio(a) - ratio(b))), roundDecimals(math.Sqrt(total))
}

const captionStage = "caption-alignment"

type captionPair struct {
	id, source, image, hash string
	turn                    int
}

// captionPairs selects the first assistant text after a sole user image in a shared vector space.
// Equal vector widths alone say nothing about whether a caption and image are comparable.
func (run *nearRun) captionPairs(space embedding.VectorSpace, images map[string][]float32) ([]captionPair, error) {
	shared, err := canonicalDigest(map[string]any{"model": run.identity.model, "dimension": run.identity.dimension})
	if err != nil {
		return nil, err
	}
	if !dataset.ValidName(space.Processor) || !dataset.ValidName(space.Numerics) || space.Modality != "image" || space.Template != shared || space.Model != run.identity.model || space.Dimensions != run.identity.dimension {
		return nil, errors.New("dataset: incompatible image and text spaces")
	}
	var pairs []captionPair
	for _, id := range run.keptIDs() {
		c := run.conversations[id]
		image := -1
		for i, turn := range c.turns {
			if turn.kind != "image" {
				continue
			}
			if image >= 0 || turn.role != dataset.RoleUser {
				image = -1
				break
			}
			image = i
		}
		if image < 0 {
			continue
		}
		var blob string
		if c.turns[image].payload == nil {
			return nil, errors.New("dataset: missing image identity")
		}
		if err := json.Unmarshal([]byte(*c.turns[image].payload), &blob); err != nil {
			return nil, err
		}
		for i := image + 1; i < len(c.turns); i++ {
			turn := c.turns[i]
			if turn.kind != dataset.TurnText || turn.role != dataset.RoleAssistant {
				continue
			}
			if images[blob] != nil && run.vectors[turn.textHash] != nil {
				pairs = append(pairs, captionPair{id, c.source, blob, turn.textHash, i})
			}
			break
		}
	}
	return pairs, nil
}

// shiftedCaptionScores moves captions only within a source, in the pinned hash order.
func (run *nearRun) shiftedCaptionScores(pairs []captionPair, images map[string][]float32) []float64 {
	bySource := map[string][]captionPair{}
	for _, p := range pairs {
		bySource[p.source] = append(bySource[p.source], p)
	}
	var scores []float64
	for source, group := range bySource {
		if len(group) < 2 {
			continue
		}
		key := captionStage + ":" + source
		slices.SortStableFunc(group, func(a, b captionPair) int {
			return cmp.Compare(artifact.HashUniform(key, a.id), artifact.HashUniform(key, b.id))
		})
		for i, p := range group {
			other := group[(i+1)%len(group)]
			scores = append(scores, dot(images[p.image], run.vectors[other.hash]))
		}
	}
	slices.Sort(scores)
	return scores
}

// PanelImages supplies one unit vector for each distinct image in the
// pinned sources. MaxPixels bounds each decode before allocating pixels.
type PanelImages struct {
	Space     embedding.VectorSpace `json:"space"`
	Vectors   map[string][]float32  `json:"vectors"`
	MaxPixels uint64                `json:"max_pixels"`
}

// MediaEvidence reports copy verification separately from caption quality.
// No individual held conversation, media or caption is returned.
type MediaEvidence struct {
	Binding    string `json:"binding"`
	Images     int    `json:"images"`
	Candidates int    `json:"candidates"`
	Verified   int    `json:"verified"`
	Captions   int    `json:"captions"`
	Moved      int    `json:"moved"`
	Flagged    int    `json:"flagged"`
	Threshold  string `json:"threshold"`
	Refusal    string `json:"refusal,omitempty"`
}

type mediaPair struct {
	a, b                       string
	similarity, aspect, colour float64
	distance                   int
	verified                   bool
}

// Only the uncalibrated media-near defaults in the pinned M2 dump
// apply across populations. The caption control is fitted afresh.
//
//go:embed testdata/combine_sharegpt_m2_threshold.jsonl
var m2Thresholds []byte

func mediaLimits() (map[string]float64, error) {
	limits := map[string]float64{}
	for line := range bytes.Lines(m2Thresholds) {
		var row struct{ Name, Status, Value string }
		if err := json.Unmarshal(line, &row); err != nil {
			return nil, err
		}
		name, media := strings.CutPrefix(row.Name, "media-near.")
		if !media {
			continue
		}
		value, err := strconv.ParseFloat(row.Value, 64)
		if _, duplicate := limits[name]; duplicate || row.Status != "uncalibrated" || err != nil || !checked.Finite64(value) || value < 0 {
			return nil, errors.Join(err, fmt.Errorf("dataset: invalid media default %q", row.Name))
		}
		limits[name] = value
	}
	for _, name := range []string{"min_similarity", "max_distance", "max_aspect", "max_colour"} {
		if _, ok := limits[name]; !ok {
			return nil, fmt.Errorf("dataset: missing media default %q", name)
		}
	}
	return limits, nil
}

func (images PanelImages) pairs(ctx context.Context, prints map[string]mediaPrint) ([]mediaPair, error) {
	ids := slices.Sorted(maps.Keys(prints))
	rows := make([][]float32, len(ids))
	for i, id := range ids {
		rows[i] = images.Vectors[id]
	}
	limits, err := mediaLimits()
	if err != nil {
		return nil, err
	}
	// The same ten neighbours as the text shortlist in SPEC section 15.
	found, err := nearestPairs(ctx, rows, ids, images.Space, referenceCandidates.neighbours, limits["min_similarity"])
	if err != nil {
		return nil, err
	}
	pairs := make([]mediaPair, 0, len(found))
	for _, positions := range slices.SortedFunc(maps.Keys(found), func(a, b [2]int) int { return slices.Compare(a[:], b[:]) }) {
		a, b := ids[positions[0]], ids[positions[1]]
		distance, aspect, colour := mediaDistance(prints[a], prints[b])
		verified := float64(distance) <= limits["max_distance"] && aspect <= limits["max_aspect"] && colour <= limits["max_colour"]
		pairs = append(pairs, mediaPair{a, b, found[positions], aspect, colour, distance, verified})
	}
	return pairs, nil
}

// imageFamilies joins exact bytes and verified copies before removing
// evaluation conversations. A caption change cannot free a held picture.
func (images *PanelImages) imageFamilies(ctx context.Context, all map[string]referenceConversation, space embedding.VectorSpace) (map[string]string, *MediaEvidence, error) {
	prints := map[string]mediaPrint{}
	owners := map[string][]string{}
	for _, id := range slices.Sorted(maps.Keys(all)) {
		conversation := all[id]
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		for _, turn := range conversation.cleaned {
			if turn.Kind != "image" {
				continue
			}
			if images == nil {
				return nil, nil, errors.New("dataset: missing recorded image evidence")
			}
			var blob string
			if err := json.Unmarshal(turn.Payload.Bytes(), &blob); err != nil {
				return nil, nil, err
			}
			owners[blob] = append(owners[blob], id)
			if _, ok := prints[blob]; ok {
				continue
			}
			vector := images.Vectors[blob]
			if len(vector) != space.Dimensions || len(vector) != images.Space.Dimensions || !checked.AllFinite32(vector) || roundDecimals(dot(vector, vector)) != 1 {
				return nil, nil, fmt.Errorf("dataset: missing or invalid image vector for %s", blob)
			}
			data, err := turn.MediaBytes()
			if err != nil {
				return nil, nil, err
			}
			if artifact.SHA256Hex(data) != blob {
				return nil, nil, errors.New("dataset: image bytes changed")
			}
			cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
			if err != nil {
				return nil, nil, err
			}
			if cfg.Width <= 0 || cfg.Height <= 0 || uint64(cfg.Height) > images.MaxPixels/uint64(cfg.Width) {
				return nil, nil, errors.New("dataset: image exceeds pixel budget")
			}
			fp, err := mediaFingerprint(data)
			if err != nil {
				return nil, nil, err
			}
			prints[blob] = fp
		}
	}
	if images == nil {
		return nil, nil, nil
	}
	if len(prints) == 0 || len(prints) != len(images.Vectors) {
		return nil, nil, errors.New("dataset: image recording does not match source media")
	}
	pairs, err := images.pairs(ctx, prints)
	if err != nil {
		return nil, nil, err
	}
	summary := &MediaEvidence{Images: len(prints), Candidates: len(pairs)}
	byID := map[string][]string{}
	for blob, ids := range owners {
		for _, id := range ids {
			byID[id] = append(byID[id], blob)
		}
	}
	for _, pair := range pairs {
		if pair.verified {
			summary.Verified++
			for _, id := range owners[pair.b] {
				byID[id] = append(byID[id], pair.a)
			}
		}
	}
	var rows []dataset.RelatedRecord
	for id, keys := range byID {
		rows = append(rows, dataset.RelatedRecord{ID: id, Keys: keys})
	}
	groups, err := dataset.GroupRelated(rows)
	if err != nil {
		return nil, nil, err
	}
	links := map[string]string{}
	for _, r := range groups {
		links[r.ID] = r.Group
	}
	return links, summary, nil
}

// The chance target and fallback follow CaptionAlignment.config_keys
// at 6dfb8ff6. The reducer sees only same-source mismatches.
const (
	captionMinimum  = 30
	captionFallback = "0.2"
	captionChance   = "0.01"
	captionLimit    = captionStage + ".max_similarity"
)

func (run *nearRun) captionThreshold(space embedding.VectorSpace, pairs []captionPair, moved []float64, minimum int, recorded ThresholdEvidence) (CalibrationBinding, error) {
	var members []any
	for _, p := range pairs {
		members = append(members, map[string]any{"conv_id": p.id, "source": p.source, "image": p.image, "caption_turn": p.turn, "caption_hash": p.hash})
	}
	vector, err := run.identity.vectorKey()
	if err != nil {
		return CalibrationBinding{}, err
	}
	inputs := map[string]any{"pairs": members, "space": []any{vector, space.Processor}}
	keys := map[string]any{"chance": captionChance, "min_sample": minimum, "default": captionFallback}
	bound, err := run.binding(captionStage, inputs, keys, nil)
	if err != nil {
		return CalibrationBinding{}, err
	}
	if len(moved) < minimum {
		recorded.Record(captionLimit, bound, RefusedFor(fmt.Sprintf("%d moved pairs, fewer than min_sample %d", len(moved), minimum)))
	} else {
		k := max(1, int(math.Ceil((1-fractionFloat(captionChance))*float64(len(moved)))))
		recorded.Record(captionLimit, bound, CalibratedTo(decimals(moved[k-1])))
	}
	return bound, nil
}

func (run *nearRun) captionEvidence(images PanelImages, summary *MediaEvidence) error {
	pairs, err := run.captionPairs(images.Space, images.Vectors)
	if err != nil {
		return err
	}
	moved := run.shiftedCaptionScores(pairs, images.Vectors)
	recorded := ThresholdEvidence{}
	binding, err := run.captionThreshold(images.Space, pairs, moved, captionMinimum, recorded)
	if err != nil {
		return err
	}
	active := recorded.Resolve(captionLimit, captionFallback, ProducerOn(binding))
	summary.Captions, summary.Moved = len(pairs), len(moved)
	summary.Threshold, summary.Refusal = active.Value, active.Reason
	summary.Binding = digestOf([]string{binding.Digest(), artifact.SHA256Hex(m2Thresholds), digestOf(images), digestOf(run.vectors), digestOf(run.imageGroups)})
	threshold := fractionFloat(active.Value)
	for _, p := range pairs {
		if roundDecimals(dot(images.Vectors[p.image], run.vectors[p.hash])) <= threshold {
			summary.Flagged++
		}
	}
	return nil
}
