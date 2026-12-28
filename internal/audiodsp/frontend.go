package audiodsp

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/recipecontract"
	"overgo/internal/scratch"
)

// FrontendConfig declares numerical behavior, without model-family defaults.
// FrameSpan controls admission; WindowOffset places the window within both
// the source frame and the zero-padded Fourier input. Padding is zero or reflect.
// Window is periodic-hann, symmetric-hann, or rectangular. Output is frame-major.
type FrontendConfig struct {
	SampleRate   int                               `json:"sample_rate"`
	Geometry     recipecontract.AudioFrameGeometry `json:"geometry"`
	FFTLength    int                               `json:"fft_length"`
	FrameSpan    int                               `json:"frame_span"`
	WindowOffset int                               `json:"window_offset"`
	PadLeft      int                               `json:"pad_left"`
	PadRight     int                               `json:"pad_right"`
	Padding      string                            `json:"padding"`
	Window       string                            `json:"window"`
	WindowPower  *float64                          `json:"window_power,omitzero"`
	Condition    *FrameCondition                   `json:"condition,omitzero"`
	// WaveformPreemphasis applies x[t]-a*x[t-1] before padding and framing;
	// x[0] is unchanged. It is distinct from frame-local conditioning.
	WaveformPreemphasis *float64 `json:"waveform_preemphasis,omitzero"`
	// PreemphasisFloat32 rounds the coefficient, product and subtraction to
	// float32. The default retains the existing float64 waveform arithmetic.
	PreemphasisFloat32 bool `json:"preemphasis_float32,omitzero"`
	// MaskIncompleteHop zeros transformed frames whose absolute frame index is
	// at least floor(sample count / hop), including centered final padding.
	MaskIncompleteHop bool             `json:"mask_incomplete_hop,omitzero"`
	Mel               MelConfig        `json:"mel"`
	Log               LogConfig        `json:"log"`
	Normalize         *NormalizeConfig `json:"normalize,omitzero"`
	ResampleTaps      []float64        `json:"resample_taps,omitempty"`
}

// Clone returns an independently owned declaration, including optional values
// and fixed normalization statistics used by immutable execution profiles.
func (c FrontendConfig) Clone() FrontendConfig {
	c.ResampleTaps = slices.Clone(c.ResampleTaps)
	if c.WaveformPreemphasis != nil {
		value := *c.WaveformPreemphasis
		c.WaveformPreemphasis = &value
	}
	if c.WindowPower != nil {
		value := *c.WindowPower
		c.WindowPower = &value
	}
	if c.Condition != nil {
		value := *c.Condition
		c.Condition = &value
	}
	if c.Log.DynamicRange != nil {
		value := *c.Log.DynamicRange
		c.Log.DynamicRange = &value
	}
	if c.Normalize != nil {
		value := *c.Normalize
		value.Mean = slices.Clone(value.Mean)
		value.InverseStd = slices.Clone(value.InverseStd)
		c.Normalize = &value
	}
	return c
}

// FrameCondition scales samples, optionally removes their frame mean, and then
// applies x[t]-Preemphasis*x[t-1]. The first sample uses itself as predecessor;
// no preemphasis state crosses frame boundaries. Gain must be positive.
type FrameCondition struct {
	Gain        float64 `json:"gain"`
	RemoveMean  bool    `json:"remove_mean"`
	Preemphasis float64 `json:"preemphasis"`
}

// MelConfig selects HTK or Slaney frequency mapping and optional area scaling.
// Frequency bounds must be explicit; FFT-bin frequencies use sampleRate*k/N.
// LinearInMel makes triangle sides linear in mel rather than in hertz.
type MelConfig struct {
	Scale         string  `json:"scale"`
	MinFrequency  float64 `json:"min_frequency"`
	MaxFrequency  float64 `json:"max_frequency"`
	AreaNormalize bool    `json:"area_normalize"`
	LinearInMel   bool    `json:"linear_in_mel,omitzero"`
}

// LogConfig selects magnitude or power, a natural or base-ten logarithm, and
// an additive or clamped positive guard. DynamicRange is in logarithm units.
// Scale and Bias apply after optional maximum-relative clipping.
type LogConfig struct {
	Power        bool     `json:"power"`
	Base         string   `json:"base"`
	GuardMode    string   `json:"guard_mode"`
	Guard        float64  `json:"guard"`
	DynamicRange *float64 `json:"dynamic_range,omitzero"`
	Scale        float64  `json:"scale"`
	Bias         float64  `json:"bias"`
}

// NormalizeConfig declares per-feature, all-feature or fixed standardization.
// Correction is the variance degrees-of-freedom subtraction (zero or one).
// Epsilon is added to the standard deviation, not to variance.
// Fixed mode computes (x-Mean)*InverseStd per feature and requires zero
// Correction and Epsilon. Other modes must not declare fixed statistics.
type NormalizeConfig struct {
	// Float32 uses sequential float32 statistics and normalization arithmetic.
	// It does not change DFT or filterbank accumulation and is invalid in fixed mode.
	Float32    bool      `json:"float32,omitzero"`
	Mode       string    `json:"mode"`
	Correction int       `json:"correction"`
	Epsilon    float64   `json:"epsilon"`
	Mean       []float64 `json:"mean,omitempty"`
	InverseStd []float64 `json:"inverse_std,omitempty"`
}

// Frontend is immutable after construction and may be shared across callers.
// Audio.cpp 3497b7cc44753e2c141d8fe60ac42cec433e3281 supplies padding,
// window, filterbank and normalization semantics, rebuilt in overgo's own code.
type Frontend struct {
	config                       FrontendConfig
	window, filterbank           []float64
	melSupport                   []melSupport
	fourier                      fourierPlan
	bins, windowSize, hop, bands int
	memoryBytes, tableBytes      uint64
}

// Workspace owns mutable per-call storage. Its zero value is ready to use.
// Do not share it concurrently or between plans. Returned slices remain valid
// only until the next call with this workspace. Input chunks are never retained.
type Workspace struct {
	owner                              *Frontend
	fourier                            []complex128
	window, real, imaginary, magnitude []float64
	accum, envelope                    []float64
	features, waveform, resampled      []float32
	joined                             []float32
	resampledChunks                    [1][]float32
	mel                                []float64
	sequence, padding                  []float32
	groupedChunks                      [2][]float32
}

// ProcessOptions selects a leading frame count before global transformations
// and optionally observes borrowed intermediate values. Zero selects all frames.
// A positive FrameLimit must not exceed the available complete frames.
type ProcessOptions struct {
	FrameLimit int
	Observe    func(FrameTrace) error
}

// FrameTrace exposes one frame before clipping and normalization. Slices are
// read-only, valid only during Observe, and must not be retained without copying.
// Window contains the nonzero window span, excluding Fourier zero padding.
// Energy is power or magnitude as declared; LogMel precedes global transforms.
// Observers must not reenter the frontend using the same workspace.
type FrameTrace struct {
	Frame     int       `json:"frame"`
	Window    []float64 `json:"window"`
	Real      []float64 `json:"real"`
	Imaginary []float64 `json:"imaginary"`
	Energy    []float64 `json:"energy"`
	Mel       []float64 `json:"mel"`
	LogMel    []float32 `json:"log_mel"`
}

// NewFrontend validates declared behavior and the byte budget before building
// tables. The budget covers numeric plan/workspace backing arrays, excluding
// caller-owned inputs, slice headers and Go allocator overhead. Each workspace
// independently consumes that budget; callers own aggregate concurrency limits.
func NewFrontend(config FrontendConfig, memoryBytes uint64) (*Frontend, error) {
	if err := config.Geometry.Validate(); err != nil {
		return nil, err
	}
	windowSize, windowOK := checked.Int(config.Geometry.WindowSamples)
	hop, hopOK := checked.Int(config.Geometry.HopSamples)
	bands, bandsOK := checked.Int(uint64(config.Geometry.FeatureBins))
	if !windowOK || !hopOK || !bandsOK || bands > math.MaxInt-2 || !checked.PositiveInts(config.SampleRate, config.FFTLength, config.FrameSpan) ||
		config.FFTLength < 2 || config.Geometry.FeatureBins == 0 ||
		config.WindowOffset < 0 || config.PadLeft < 0 || config.PadRight < 0 ||
		windowSize > config.FFTLength || config.WindowOffset > config.FFTLength-windowSize ||
		windowSize > config.FrameSpan || config.WindowOffset > config.FrameSpan-windowSize {
		return nil, errors.New("audio frontend: invalid frame geometry")
	}
	if config.Padding != "zero" && config.Padding != "reflect" ||
		config.Window != "periodic-hann" && config.Window != "symmetric-hann" && config.Window != "rectangular" {
		return nil, errors.New("audio frontend: unsupported padding or window")
	}
	if config.Mel.Scale != "htk" && config.Mel.Scale != "slaney" ||
		!checked.NonNegativeFinite64(config.Mel.MinFrequency) || !checked.PositiveFinite64(config.Mel.MaxFrequency) ||
		config.Mel.MinFrequency >= config.Mel.MaxFrequency || config.Mel.MaxFrequency > float64(config.SampleRate)/2 {
		return nil, errors.New("audio frontend: invalid mel declaration")
	}
	log := config.Log
	if log.Base != "natural" && log.Base != "ten" || log.GuardMode != "add" && log.GuardMode != "clamp" ||
		!checked.PositiveFinite64(log.Guard) || !checked.Finite64(log.Scale) || !checked.Finite64(log.Bias) ||
		log.DynamicRange != nil && !checked.NonNegativeFinite64(*log.DynamicRange) {
		return nil, errors.New("audio frontend: invalid logarithm declaration")
	}
	if norm := config.Normalize; norm != nil {
		if err := norm.validate(bands); err != nil {
			return nil, err
		}
	}
	if config.WindowPower != nil {
		if config.Window == "rectangular" || !checked.PositiveFinite64(*config.WindowPower) {
			return nil, errors.New("audio frontend: invalid window power")
		}
	}
	if condition := config.Condition; condition != nil {
		if !checked.PositiveFinite64(condition.Gain) || !checked.UnitInterval64(condition.Preemphasis) {
			return nil, errors.New("audio frontend: invalid frame conditioning")
		}
	}
	if config.WaveformPreemphasis != nil && !checked.UnitInterval64(*config.WaveformPreemphasis) {
		return nil, errors.New("audio frontend: invalid waveform preemphasis")
	}
	if config.PreemphasisFloat32 && config.WaveformPreemphasis == nil {
		return nil, errors.New("audio frontend: preemphasis precision requires a coefficient")
	}
	if len(config.ResampleTaps) != 0 && len(config.ResampleTaps)%2 != 1 {
		return nil, errors.New("audio frontend: FIR taps must have odd length")
	}
	for _, tap := range config.ResampleTaps {
		if !checked.Finite64(tap) {
			return nil, errors.New("audio frontend: non-finite FIR tap")
		}
	}
	p := &Frontend{config: config, bins: config.FFTLength/2 + 1, windowSize: windowSize, hop: hop,
		bands: bands, memoryBytes: memoryBytes}
	fftSize, chirps, err := fourierExtent(config.FFTLength)
	if err != nil {
		return nil, err
	}
	kernelSize := 0
	if chirps != 0 {
		kernelSize = fftSize
	}
	// A bin belongs to at most two neighboring triangular mel bands.
	bank, bankOK := checked.MulInt(p.bins, melOverlap)
	supportWords, supportOK := checked.MulInt(p.bands+1, melSupportFields)
	if !bankOK || !supportOK {
		return nil, errors.New("audio frontend: table extent overflows")
	}
	statistics := 0
	if config.Normalize != nil {
		statistics = len(config.Normalize.Mean) + len(config.Normalize.InverseStd)
	}
	if err := p.reserve(0, []int{windowSize, bank, supportWords, p.bands + 2, len(config.ResampleTaps), statistics}, nil, fftSize/fourierRadix, chirps, kernelSize); err != nil {
		return nil, err
	}
	p.config = config.Clone()
	p.window = make([]float64, windowSize)
	for index := range p.window {
		p.window[index] = 1
		if config.Window != "rectangular" && windowSize > 1 {
			denominator := windowSize
			if config.Window == "symmetric-hann" {
				denominator--
			}
			p.window[index] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(index)/float64(denominator))
			if config.WindowPower != nil {
				p.window[index] = math.Pow(p.window[index], *config.WindowPower)
			}
		}
	}
	p.fourier = newFourierPlan(config.FFTLength, fftSize, chirps)
	p.filterbank, p.melSupport, err = p.melFilterbank(bank)
	if err != nil {
		return nil, err
	}
	p.tableBytes = uint64(fftSize/fourierRadix+chirps+kernelSize) * complex128Bytes
	for _, count := range []int{windowSize, bank, supportWords, len(config.ResampleTaps), statistics} {
		term := uint64(count) * uint64(float64Bytes)
		if p.tableBytes > math.MaxUint64-term {
			return nil, errors.New("audio frontend: table byte count overflows")
		}
		p.tableBytes += term
	}
	return p, nil
}

const (
	float64Bytes = 8
	float32Bytes = 4
	// complex128Bytes is Go's two float64 components for numeric budget accounting.
	// Reconsider only if the Fourier scalar type changes.
	complex128Bytes = 2 * float64Bytes
)

func (p *Frontend) reserve(base uint64, doubles, singles []int, complexes ...int) error {
	widths := [...]uint64{float64Bytes, float32Bytes, complex128Bytes}
	for group, counts := range [][]int{doubles, singles, complexes} {
		width := widths[group]
		for _, count := range counts {
			if count < 0 || uint64(count) > uint64(math.MaxInt)/width || base > p.memoryBytes || uint64(count) > (p.memoryBytes-base)/width {
				return errors.New("audio frontend: numeric storage exceeds byte budget or addressability")
			}
			base += uint64(count) * width
		}
	}
	return nil
}

func (p *Frontend) reserveWorkspace(w *Workspace, featureCount, sampleCount int, inverse bool, sequenceCount, paddingCount int) error {
	if w == nil || w.owner != nil && w.owner != p {
		return errors.New("audio frontend: missing or differently owned workspace")
	}
	featureBins := p.bins
	if inverse {
		// Editing and synthesis work directly in the Fourier buffer.
		featureBins = 0
	} else {
		sampleCount = 0
	}
	doubles := []int{max(cap(w.window), p.windowSize), max(cap(w.real), featureBins), max(cap(w.imaginary), featureBins), max(cap(w.magnitude), featureBins), max(cap(w.accum), sampleCount), max(cap(w.envelope), sampleCount), cap(w.mel)}
	singles := []int{max(cap(w.features), featureCount), max(cap(w.waveform), sampleCount), cap(w.joined), cap(w.resampled), max(cap(w.sequence), sequenceCount), max(cap(w.padding), paddingCount)}
	return p.reserve(p.tableBytes, doubles, singles, max(cap(w.fourier), p.fourier.size))
}

func (p *Frontend) workspace(w *Workspace, featureCount, sampleCount int, inverse bool) error {
	if err := p.reserveWorkspace(w, featureCount, sampleCount, inverse, 0, 0); err != nil {
		return err
	}
	w.owner = p
	w.fourier = scratch.Resize(w.fourier, p.fourier.size)
	w.window = scratch.Resize(w.window, p.windowSize)
	w.features = scratch.Resize(w.features, featureCount)
	if inverse {
		w.accum = scratch.Resize(w.accum, sampleCount)
		w.envelope = scratch.Resize(w.envelope, sampleCount)
		w.waveform = scratch.Resize(w.waveform, sampleCount)
		clear(w.accum)
		clear(w.envelope)
	} else {
		w.real = scratch.Resize(w.real, p.bins)
		w.imaginary = scratch.Resize(w.imaginary, p.bins)
		w.magnitude = scratch.Resize(w.magnitude, p.bins)
	}
	return nil
}

// SampleRate is the rate the frontend's input must have for ProcessGrouped, which
// does not resample.
func (p *Frontend) SampleRate() int { return p.config.SampleRate }

// Process computes frame-major log-mel features from a complete ordered set of
// mono chunks, without concatenating them unless explicit FIR resampling is
// required. This is offline chunk assembly, not a live streaming session.
// Frame count and values do not depend on input chunk boundaries. The result
// aliases w; errors return no result, but may overwrite scratch from a prior call.
func (p *Frontend) Process(ctx context.Context, chunks [][]float32, sampleRate int, w *Workspace, options ProcessOptions) ([]float32, int, error) {
	if options.FrameLimit < 0 {
		return nil, 0, errors.New("audio frontend: negative frame limit")
	}
	source, frames, err := p.prepare(ctx, chunks, sampleRate, w)
	if err != nil {
		return nil, 0, err
	}
	if options.FrameLimit > frames {
		return nil, 0, errors.New("audio frontend: requested frames exceed complete frames")
	}
	if options.FrameLimit != 0 {
		frames = options.FrameLimit
	}
	return p.processFrames(ctx, source, frames, source.count/p.hop, w, options)
}

func (p *Frontend) processFrames(ctx context.Context, source chunkSource, frames, validFrames int, w *Workspace, options ProcessOptions) ([]float32, int, error) {
	count, ok := checked.MulInt(frames, p.bands)
	if !ok {
		return nil, 0, errors.New("audio frontend: feature extent overflows")
	}
	if err := p.workspace(w, count, source.count, false); err != nil {
		return nil, 0, err
	}
	if options.Observe != nil {
		if err := p.reserve(p.tableBytes,
			[]int{cap(w.window), cap(w.real), cap(w.imaginary), cap(w.magnitude), cap(w.accum), cap(w.envelope), max(cap(w.mel), p.bands)},
			[]int{cap(w.features), cap(w.waveform), cap(w.joined), cap(w.resampled), cap(w.sequence), cap(w.padding)}, cap(w.fourier)); err != nil {
			return nil, 0, err
		}
		w.mel = scratch.Resize(w.mel, p.bands)
	}
	for frame := range frames {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		p.spectrum(&source, frame, w)
		for bin := range p.bins {
			power := w.real[bin]*w.real[bin] + w.imaginary[bin]*w.imaginary[bin]
			if !checked.Finite64(power) {
				return nil, 0, errors.New("audio frontend: non-finite spectrum energy")
			}
			if p.config.Log.Power {
				w.magnitude[bin] = power
			} else {
				w.magnitude[bin] = math.Sqrt(power)
			}
		}
		for band := range p.bands {
			var sum float64
			support := p.melSupport[band]
			for bin, weight := range p.filterbank[support.offset:p.melSupport[band+1].offset] {
				sum += w.magnitude[int(support.first)+bin] * weight
			}
			if options.Observe != nil {
				w.mel[band] = sum
			}
			if p.config.Log.GuardMode == "add" {
				sum += p.config.Log.Guard
			} else {
				sum = max(sum, p.config.Log.Guard)
			}
			value := math.Log(sum)
			if p.config.Log.Base == "ten" {
				value = math.Log10(sum)
			}
			w.features[frame*p.bands+band] = float32(value)
		}
		if options.Observe != nil {
			if err := options.Observe(FrameTrace{Frame: frame, Window: w.window, Real: w.real,
				Imaginary: w.imaginary, Energy: w.magnitude, Mel: w.mel,
				LogMel: w.features[frame*p.bands : (frame+1)*p.bands]}); err != nil {
				return nil, 0, err
			}
		}
	}
	if err := p.transform(ctx, w.features, frames); err != nil {
		return nil, 0, err
	}
	if p.config.MaskIncompleteHop {
		clear(w.features[min(frames, max(0, validFrames))*p.bands:])
	}
	return w.features, frames, nil
}

// Reconstruct applies the same STFT followed by its standard one-sided inverse
// and squared-window overlap normalization. It rejects uncovered samples rather
// than silently replacing their zero envelope. It does not undo mel/log features.
func (p *Frontend) Reconstruct(ctx context.Context, chunks [][]float32, sampleRate int, w *Workspace) ([]float32, error) {
	return p.ReconstructEdited(ctx, chunks, sampleRate, w, nil)
}

// ReconstructEdited calls edit on each mono frame's one-sided complex spectrum
// in frame order before overlap-add. A nil edit leaves every frame unchanged.
// Bins may be modified or replaced in place and are borrowed only during edit.
// DC and even-length Nyquist contribute only their real parts. Use a separate
// workspace per channel and do not reenter with the same workspace from edit.
// The output borrows w and spans exactly the unpadded, resampled input grid.
func (p *Frontend) ReconstructEdited(ctx context.Context, chunks [][]float32, sampleRate int, w *Workspace, edit func(frame int, bins []complex128) error) ([]float32, error) {
	if p != nil && (p.config.Condition != nil || p.config.WaveformPreemphasis != nil) {
		return nil, errors.New("audio frontend: reconstruction cannot undo conditioning")
	}
	source, frames, err := p.prepare(ctx, chunks, sampleRate, w)
	if err != nil {
		return nil, err
	}
	if err := p.workspace(w, 0, source.count, true); err != nil {
		return nil, err
	}
	for frame := range frames {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		bins := p.windowFFT(&source, frame, w)
		if edit != nil {
			if err := edit(frame, bins); err != nil {
				return nil, err
			}
		}
		for k, value := range bins {
			if !checked.Finite64(real(value)) || !checked.Finite64(imag(value)) {
				return nil, fmt.Errorf("audio frontend: non-finite inverse frame %d bin %d", frame, k)
			}
			mirror := p.config.FFTLength - k
			if k == 0 || k == mirror {
				bins[k] = complex(real(value), 0)
			} else {
				w.fourier[mirror] = complex(real(value), -imag(value))
			}
		}
		p.fourier.execute(w.fourier, true)
		for index, window := range p.window {
			sample := frame*p.hop - p.config.PadLeft + p.config.WindowOffset + index
			if sample < 0 || sample >= source.count {
				continue
			}
			w.accum[sample] += real(w.fourier[p.config.WindowOffset+index]) * window
			w.envelope[sample] += window * window
		}
	}
	for sample := range w.waveform {
		if w.envelope[sample] <= 0 {
			return nil, fmt.Errorf("audio frontend: inverse sample %d has no window coverage", sample)
		}
		value := float32(w.accum[sample] / w.envelope[sample])
		if !checked.Finite32(value) {
			return nil, errors.New("audio frontend: non-finite inverse output")
		}
		w.waveform[sample] = value
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return w.waveform, nil
}
