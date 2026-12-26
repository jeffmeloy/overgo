package latentimage

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/torchrng"
)

const (
	h3Steps     = 20
	h3Bank      = 6
	h3TimeWidth = 8
	h3Augment   = 0.999
	h3Channels  = 24
	h3Patch     = 2
	h3Features  = h3Channels * h3Patch * h3Patch
	h3Stride    = 16
)

type h3Reference struct {
	latent        []float32
	width, height int
}

type h3Schedule struct {
	Steps int       `json:"pdd_steps"`
	Grid  []float32 `json:"pdd_sigmas"`
	table []float32
}

func readH3Schedule(source *safetensors.Source, path string) (h3Schedule, []float32, error) {
	var config struct {
		Transformer h3Schedule `json:"transformer"`
	}
	if err := json.Unmarshal([]byte(source.Metadata[filepath.Base(path)]["config"]), &config); err != nil {
		return h3Schedule{}, nil, fmt.Errorf("H3 transformer config: %w", err)
	}
	s := config.Transformer
	if s.Steps != h3Bank || len(s.Grid) != h3Bank+1 || s.Grid[0] != 1 || s.Grid[h3Bank] != 0 {
		return s, nil, errors.New("H3 requires six descending PDD intervals from one to zero")
	}
	for i := range s.Grid[:len(s.Grid)-1] {
		if !(s.Grid[i] > s.Grid[i+1]) {
			return s, nil, errors.New("H3 PDD grid is not decreasing")
		}
	}
	read := func(name string, shape ...uint64) ([]float32, error) {
		t := source.Tensors[name]
		if !slices.Equal(t.Shape, shape) || t.DType != "F32" {
			return nil, fmt.Errorf("H3: expected F32 %s %v, got %s %v", name, shape, t.DType, t.Shape)
		}
		return safetensors.ReadF32(t)
	}
	var err error
	s.table, err = read("adaln_t_table", 1025, h3TimeWidth)
	if err != nil {
		return s, nil, err
	}
	freq, err := read("rope.inv_freq", 16)
	return s, freq, err
}

// h3Lerp follows torch.lerp's choice of the nearer endpoint.
func h3Lerp(a, b, t float32) float32 {
	if t < 1-t {
		return a + t*(b-a)
	}
	return b - (1-t)*(b-a)
}

// sigmas samples the ascending training grid at simple's 1000, 950, ..., 50.
func (s h3Schedule) sigmas() []float32 {
	out := make([]float32, h3Steps+1)
	for step := range out[:len(out)-1] {
		pos := float32(h3Steps-step) / h3Steps * h3Bank
		i := min(int(pos), h3Bank-1)
		out[step] = h3Lerp(s.Grid[h3Bank-i], s.Grid[h3Bank-i-1], pos-float32(i))
	}
	return out
}

// conditioning interpolates the time basis and selects the output head offsets.
// Row zero is always the full head. Later rows are deltas weighted by the
// lengths of the grid intervals crossed between the nearest endpoints.
func (s h3Schedule) conditioning(sigma, next float32, refs bool) ([]float32, []float32) {
	times := []float32{float32(1 - float64(sigma*1000)/1000)}
	if refs {
		times = append(times, max(times[0], h3Augment))
	}
	embed := h3TimeRows(s.table, times...)
	nearest := func(x float64) int {
		best := 0
		for i, v := range s.Grid {
			if math.Abs(x-float64(v)) < math.Abs(x-float64(s.Grid[best])) {
				best = i
			}
		}
		return best
	}
	start := min(nearest(float64(sigma*1000)/1000), h3Bank-1)
	stop := max(nearest(float64(next)), start+1)
	weights := make([]float32, h3Bank)
	weights[0] = 1
	for i := max(1, start); i < stop; i++ {
		weights[i] = (s.Grid[i] - s.Grid[i+1]) / (s.Grid[start] - s.Grid[stop])
	}
	return embed, weights
}

// h3TimeRows interpolates the checkpoint's time curve at each time in [0, 1], one row of h3TimeWidth for each.
func h3TimeRows(table []float32, times ...float32) []float32 {
	embed := make([]float32, len(times)*h3TimeWidth)
	last := len(table)/h3TimeWidth - 1
	for row, t := range times {
		pos := t * float32(last)
		i := min(int(pos), last-1)
		a := table[i*h3TimeWidth:]
		for j := range h3TimeWidth {
			embed[row*h3TimeWidth+j] = h3Lerp(a[j], a[h3TimeWidth+j], pos-float32(i))
		}
	}
	return embed
}

type h3Layout struct {
	width, height int
	text, target  int
	mod           []uint32
	rope, refs    []float32
}

// AppendH3Position appends 16 pairs per axis for the split-half rotation
// of the first 96 channels. Keep angles in F32 until the graph casts them.
func AppendH3Position(dst []float32, freq *[16]float32, t, y, x float32) []float32 {
	var row [96]float32
	for axis, v := range [...]float32{t, y, x} {
		for k, f := range freq {
			s, c := math.Sincos(float64(v * f))
			j := axis*len(freq) + k
			row[j], row[j+len(row)/2] = float32(s), float32(c)
		}
	}
	return append(dst, row[:]...)
}

func packH3Layout(tags []int32, refs []h3Reference, width, height int, seed int64, freq []float32) (h3Layout, error) {
	const maxRows = math.MaxUint32 / (2 * h3Feed)
	p := h3Layout{text: len(tags), width: width / h3Stride, height: height / h3Stride}
	if p.text == 0 || p.text > maxRows || len(freq) != 16 {
		return p, errors.New("H3: invalid text or rotary dimensions")
	}
	for i, tag := range tags {
		if tag != 0 && tag != 1 {
			return p, fmt.Errorf("H3: invalid text tag %d", tag)
		}
		p.row(freq, uint32(tag), float32(i), 0, 0)
	}
	for i := 0; i <= len(refs); i++ {
		w, h := width, height
		mod := uint32(0)
		if i < len(refs) {
			w, h = refs[i].width, refs[i].height
			mod = 3 // reference timestep, visual modality
		}
		if w <= 0 || h <= 0 || w%(h3Stride*h3Patch) != 0 || h%(h3Stride*h3Patch) != 0 {
			return p, fmt.Errorf("H3: invalid pixel size %dx%d", w, h)
		}
		w, h = w/h3Stride, h/h3Stride
		gw, gh := w/h3Patch, h/h3Patch
		rows, ok := checked.MulInt(gw, gh)
		if !ok || rows > maxRows-len(p.mod) {
			return p, errors.New("H3: packed sequence exceeds CUDA geometry")
		}
		if i < len(refs) {
			r, _, _, err := media.PackPlanar(refs[i].latent, h3Channels, h, w, h3Patch, media.PatchChannelsFirst)
			if err != nil {
				return p, fmt.Errorf("H3 reference %d: %w", i, err)
			}
			// Every reference restarts the generator, after patchification.
			noise, err := torchrng.CPUNormal(seed, len(r))
			if err != nil {
				return p, err
			}
			PinH3(r, noise)
			p.refs = append(p.refs, r...)
		} else {
			p.target = rows
		}
		p.frame(freq, mod, float32(p.text+i), gh, gw)
	}
	return p, nil
}

// PinH3 mixes into clean values the little noise the transformer reads a pinned picture with.
func PinH3(clean, noise []float32) {
	for i := range clean {
		clean[i] = h3Augment*clean[i] + (1-h3Augment)*noise[i]
	}
}

func (p *h3Layout) row(freq []float32, mod uint32, t, y, x float32) {
	p.mod = append(p.mod, mod)
	p.rope = AppendH3Position(p.rope, (*[16]float32)(freq), t, y, x)
}

// h3Axis places patch v of n along an axis of a frame of area patches: the frame's axes share a span of 32 about its
// middle in proportion to its sides.
func h3Axis(v, n, area int) float32 {
	ratio := float64(n) / math.Sqrt(float64(area))
	return float32((float64(v)*(ratio/float64(n)) + (1-ratio)/2) * 32)
}

// frame appends the patch rows of one latent frame at time t.
func (p *h3Layout) frame(freq []float32, mod uint32, t float32, gh, gw int) {
	for y := range gh {
		for x := range gw {
			p.row(freq, mod, t, h3Axis(y, gh, gw*gh), h3Axis(x, gw, gw*gh))
		}
	}
}

func h3Denoise(ctx context.Context, path string, hidden []float32, tags []int32, refs []h3Reference, width, height int, seed int64) (out FlowDraw, err error) {
	if err = ctx.Err(); err != nil {
		return out, err
	}
	if seed < 0 || len(hidden) != len(tags)*h3TextWidth || !checked.AllFinite32(hidden) {
		return out, errors.New("H3: invalid text states or seed")
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return out, err
	}
	defer source.Close()
	schedule, freq, err := readH3Schedule(source, path)
	if err != nil {
		return out, err
	}
	layout, err := packH3Layout(tags, refs, width, height, seed, freq)
	if err != nil {
		return out, err
	}
	refiner, err := compileH3Refiner(layout.text)
	if err != nil {
		return out, err
	}
	dit, err := compileH3DiT(layout)
	if err != nil {
		return out, err
	}
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return out, err
	}
	defer func() { err = errors.Join(err, session.Close()) }()
	load := func(label string, g *h3Graph, static map[*tensor.Tensor][]float32) (*graphruntime.ResidentProgram, error) {
		return g.load(ctx, session, label, path, source, static, g.output)
	}
	text, err := load("H3 text refiner", refiner, map[*tensor.Tensor][]float32{refiner.text: hidden})
	if err != nil {
		return out, err
	}
	result, err := session.Execute(ctx, text, nil)
	if err != nil {
		return out, err
	}
	if err = session.Release(text); err != nil {
		return out, err
	}
	static := map[*tensor.Tensor][]float32{dit.text: result[refiner.output].Data, dit.rope: layout.rope}
	if dit.refs != nil {
		static[dit.refs] = layout.refs
	}
	program, err := load("H3 DiT", dit, static)
	if err != nil {
		return out, err
	}
	out.Hidden = hidden
	out.Sigmas = schedule.sigmas()
	out.Noise, err = torchrng.CPUNormal(seed, h3Channels*layout.width*layout.height)
	if err != nil {
		return out, err
	}
	out.Latent = slices.Clone(out.Noise)
	step := 0
	err = out.Integrate(ctx, func(ctx context.Context, _, latent []float32, sigma float32) ([]float32, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rows, _, _, err := media.PackPlanar(latent, h3Channels, layout.height, layout.width, h3Patch, media.PatchChannelsFirst)
		if err != nil {
			return nil, err
		}
		step++
		time, heads := schedule.conditioning(sigma, out.Sigmas[step], dit.refs != nil)
		values, err := session.Execute(ctx, program, map[*tensor.Tensor]reference.Value{
			dit.latent: {Shape: dit.latent.Shape, Data: rows},
			dit.time:   {Shape: dit.time.Shape, Data: time},
			dit.heads:  {Shape: dit.heads.Shape, Data: heads},
		})
		if err != nil {
			return nil, err
		}
		v := values[dit.output].Data
		if !checked.AllFinite32(v) {
			return nil, errors.New("H3: non-finite velocity")
		}
		return media.UnpackPlanar(v, h3Channels, layout.height/h3Patch, layout.width/h3Patch, h3Patch, media.PatchChannelsFirst)
	})
	return out, err
}

// load compiles the graph's outputs on session, binds its static inputs and reads its weights from the checkpoint.
func (g *h3Graph) load(ctx context.Context, session *graphruntime.ResidentSession, label, path string, source *safetensors.Source, static map[*tensor.Tensor][]float32, outputs ...*tensor.Tensor) (*graphruntime.ResidentProgram, error) {
	program, err := compileResidentStatic(ctx, session, label, static, nil, outputs...)
	if err != nil {
		return nil, err
	}
	return program, bindResident(ctx, session, program, label, path, source, g.weights, new(weightBuffer).payload)
}
