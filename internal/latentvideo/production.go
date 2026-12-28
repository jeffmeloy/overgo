package latentvideo

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/color/palette"
	"image/draw"
	"image/gif"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/strictjson"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/workflowruntime"
)

const (
	videoProfileVersion uint16 = 1
)

//go:embed profiles.json
var videoProfileCatalogJSON []byte

// PixelRange names the decoder output interval.
type PixelRange string

const (
	// SignedUnitPixels maps [-1,1] to bytes.
	SignedUnitPixels PixelRange = "signed_unit"
	// UnitPixels maps [0,1] to bytes.
	UnitPixels PixelRange = "unit"
)

// gifPaletteColors is how many colours a served clip's frame is drawn in:
// all a GIF frame can hold.
const gifPaletteColors = 256

var (
	videoProfileCodec = sync.OnceValue(func() artifact.DocumentCodec[Profile] {
		return artifact.JSONDocumentCodec(
			"video profile", artifact.KindProfile, "application/vnd.overgo.video-profile+json", "overgo/video-profile/v1",
			func(value *Profile) error { return value.validate() },
			func(value Profile) artifact.ID { return value.ID },
			func(value *Profile, id artifact.ID) { value.ID = id },
		)
	})
	encodedGIFContract = artifact.DocumentContract{
		Kind: artifact.KindOutput, MediaType: media.GIFMediaType, Schema: "overgo.encoded-video.gif.v1",
	}
	encodedWebMContract = artifact.DocumentContract{
		Kind: artifact.KindOutput, MediaType: media.WebMMediaType, Schema: "overgo.encoded-video.webm.v1",
	}
	encodedMP4Contract = artifact.DocumentContract{
		Kind: artifact.KindOutput, MediaType: media.MP4MediaType, Schema: "overgo.encoded-video.mp4.v1",
	}
)

// Profile owns Wan execution facts absent from checkpoint metadata.
type Profile struct {
	ID          artifact.ID      `json:"-"`
	Version     uint16           `json:"version"`
	Policy      DenoiserPolicy   `json:"denoiser"`
	LatentStats VAELatentStats   `json:"vae_latent_stats"`
	SampleFPS   int              `json:"sample_fps"`
	Precision   precisionPolicy  `json:"precision"`
	Generation  generationPolicy `json:"generation"`
}

type precisionPolicy struct {
	MatmulWeights         string `json:"matmul_weights"`
	RoundAttentionStorage bool   `json:"round_attention_storage"`
}

type generationPolicy struct {
	Frames     int               `json:"frames"`
	Width      int               `json:"width"`
	Height     int               `json:"height"`
	Steps      int               `json:"steps"`
	Shift      float64           `json:"shift"`
	GuideScale float64           `json:"guide_scale"`
	Sampler    string            `json:"sampler,omitzero"`
	Schedule   string            `json:"schedule,omitzero"`
	Guidance   sampling.Guidance `json:"guidance,omitzero"`
	Seed       uint64            `json:"seed"`
	// EightBitAttention computes the denoiser's attention in 8 bits (DenoiserPrecision.EightBitAttention), a speed
	// preset's whole recipe. A student is offered none: its chunks each read the ones before them, so 8-bit attention's
	// error compounds, and its clips fell below the frame bound Wan's held (eight-bit-attention/wan-speed).
	EightBitAttention bool `json:"eight_bit_attention,omitzero"`
}

// profileEntry is the catalog's Wan profile and its presets: the profile is the authors' recipe, which a recipe binds,
// and each preset another recipe of the same model named beside it, which a request may name. The presets are no part
// of the profile a recipe binds, so stating one moves no recipe. A few-step student of Wan, distilled to run unguided,
// has no presets: it honours a negative prompt by its normalized attention guidance (NAG, arXiv 2505.21179), on only
// where a person gives one (common-controls/negative), no part of a recipe's profile either.
type profileEntry struct {
	Profile
	Presets                 map[string]generationPolicy   `json:"presets,omitempty"`
	StudentNegativeGuidance *sampling.NormalizedAttention `json:"student_negative_guidance,omitempty"`
}

// declaredEntry is the supported Wan profile and its presets as the catalog declares them, before any artifact is read
// against them.
func declaredEntry() (profileEntry, error) {
	var catalog []profileEntry
	if err := strictjson.DecodeBytes(videoProfileCatalogJSON, &catalog); err != nil {
		return profileEntry{}, fmt.Errorf("latent video: decode profile catalog: %w", err)
	}
	entry, ok := checked.First(catalog)
	if !ok {
		return profileEntry{}, errors.New("latent video: profile catalog is empty")
	}
	return entry, nil
}

// declaredProfile is the supported Wan profile as the catalog declares it.
func declaredProfile() (Profile, error) {
	entry, err := declaredEntry()
	if err != nil {
		return Profile{}, err
	}
	return videoProfileCodec().New(entry.Profile)
}

func officialFunProfile(profile Profile, preset generationPolicy) (Profile, error) {
	if preset.Frames > 0 {
		profile.Generation.Frames = preset.Frames
	}
	if preset.Width > 0 {
		profile.Generation.Width = preset.Width
	}
	if preset.Height > 0 {
		profile.Generation.Height = preset.Height
	}
	if preset.Steps > 0 {
		profile.Generation.Steps = preset.Steps
	}
	if preset.Shift > 0 {
		profile.Generation.Shift = preset.Shift
	}
	if preset.GuideScale > 0 {
		profile.Generation.GuideScale = preset.GuideScale
	}
	if preset.Sampler != "" {
		profile.Generation.Sampler = preset.Sampler
	}
	if preset.Schedule != "" {
		profile.Generation.Schedule = preset.Schedule
	}
	if preset.Guidance != (sampling.Guidance{}) {
		profile.Generation.Guidance = preset.Guidance
	}
	return videoProfileCodec().New(profile)
}

// complete fills what a request leaves unset: from the preset it names, then from the profile's generation, the
// authors' recipe, and binds the validated sampler and schedule before execution.
func (p Profile) complete(request WanRequest) (WanRequest, error) {
	request, err := request.withPreset()
	if err != nil {
		return WanRequest{}, err
	}
	request = request.withGeneration(p.Generation)
	samplingCfg, err := resolveWanSampling(request.Sampler, request.Schedule)
	if err != nil {
		return WanRequest{}, err
	}
	request.Sampler, request.Schedule = samplingCfg.Sampler, samplingCfg.Schedule
	return request, nil
}

// PresetNames are the presets the model in directory may be asked for, in order, for a page to offer: the Wan
// profile's, and none for a student. Official conditioned presets (such as wan-fun-inp) are offered only where the
// directory holds their checkpoint and CLIP vision encoder.
func PresetNames(directory string) ([]string, error) {
	if IsWanStudent(directory) {
		return nil, nil
	}
	entry, err := declaredEntry()
	if err != nil {
		return nil, err
	}
	names := slices.Sorted(maps.Keys(entry.Presets))
	if !HasOfficialInP(directory) {
		names = slices.DeleteFunc(names, func(name string) bool { return name == OfficialPresetInP })
	}
	if !HasOfficialControl(directory) {
		names = slices.DeleteFunc(names, func(name string) bool { return name == OfficialPresetControl })
	}
	if !HasOfficialCamera(directory) {
		names = slices.DeleteFunc(names, func(name string) bool { return name == OfficialPresetCamera })
	}
	return names, nil
}

// PresetSettings are the settings each preset of the model in directory fills in a request that sets nothing, as a
// request states them (withPreset), each a JSON object of the fields it sets, so a page choosing a preset shows what
// it fills.
func PresetSettings(directory string) (map[string]json.RawMessage, error) {
	if IsWanStudent(directory) {
		return nil, nil
	}
	entry, err := declaredEntry()
	if err != nil {
		return nil, err
	}
	settings := make(map[string]json.RawMessage, len(entry.Presets))
	for name, policy := range entry.Presets {
		fields := map[string]any{}
		if policy.Frames != 0 {
			fields["frames"] = policy.Frames
		}
		if policy.Width != 0 {
			fields["width"] = policy.Width
		}
		if policy.Height != 0 {
			fields["height"] = policy.Height
		}
		if policy.Steps != 0 {
			fields["steps"] = policy.Steps
		}
		if policy.Shift != 0 {
			fields["shift"] = policy.Shift
		}
		if policy.GuideScale != 0 {
			fields["guide_scale"] = policy.GuideScale
		}
		if policy.Sampler != "" || policy.Schedule != "" {
			samplingCfg, err := resolveWanSampling(policy.Sampler, policy.Schedule)
			if err != nil {
				return nil, fmt.Errorf("latent video: preset %q: %w", name, err)
			}
			fields["sampler"] = samplingCfg.Sampler
			if samplingCfg.Schedule != "" {
				fields["schedule"] = samplingCfg.Schedule
			}
		}
		if policy.Guidance != (sampling.Guidance{}) {
			fields["guidance"] = policy.Guidance
		}
		if settings[name], err = json.Marshal(fields); err != nil {
			return nil, err
		}
	}
	return settings, nil
}

// withPreset fills what a request leaves unset from the preset it names, and clears the name, so a request naming a
// preset and one stating its values are one request. A request naming none is the authors' recipe, its profile's.
func (request WanRequest) withPreset() (WanRequest, error) {
	if request.Preset == "" {
		return request, nil
	}
	entry, err := declaredEntry()
	if err != nil {
		return WanRequest{}, err
	}
	preset, declared := entry.Presets[request.Preset]
	if !declared {
		return WanRequest{}, fmt.Errorf("latent video: the profile declares no preset %q", request.Preset)
	}
	request.Preset = ""
	return request.withGeneration(preset), nil
}

// ResolveProfile validates the artifact against the supported Wan profile.
func ResolveProfile(modelDirectory string) (Profile, error) {
	profile, err := declaredProfile()
	if err != nil {
		return Profile{}, err
	}
	// A student generates under its own policy from its base's configuration.
	if IsWanStudent(modelDirectory) {
		student, err := resolveWanStudent(modelDirectory)
		if err != nil {
			return Profile{}, err
		}
		if profile, err = studentProfile(profile, student.policy); err != nil {
			return Profile{}, err
		}
		modelDirectory = student.base
	} else if IsWanOfficial(modelDirectory) {
		if presetName := officialExclusivePreset(modelDirectory); presetName != "" {
			entry, entryErr := declaredEntry()
			if entryErr != nil {
				return Profile{}, entryErr
			}
			if preset, ok := entry.Presets[presetName]; ok {
				if profile, err = officialFunProfile(profile, preset); err != nil {
					return Profile{}, err
				}
			}
		}
		modelDirectory = officialDefaultDenoiser(modelDirectory)
	}
	config, err := LoadDenoiserConfig(modelDirectory, profile.Policy)
	if err != nil {
		return Profile{}, err
	}
	if !checked.Equal(config.OutDim, len(profile.LatentStats.Mean)) || !checked.Equal(config.OutDim, len(profile.LatentStats.Std)) {
		return Profile{}, errors.New("latent video: profile latent channels differ from artifact")
	}
	return profile, nil
}

func (p Profile) Content() (artifact.Content, error) { return videoProfileCodec().Content(p) }

func (p Profile) validate() error {
	if !checked.Equal(p.Version, videoProfileVersion) ||
		!checked.PositiveInts(
			p.SampleFPS, p.Policy.NumTrainTimesteps, p.Policy.SinusoidalPeriod,
			p.Generation.Frames, p.Generation.Width, p.Generation.Height, p.Generation.Steps,
		) || !checked.Equal(p.Precision.MatmulWeights, dtype.BF16.String()) ||
		!checked.PositiveFinite64(p.Policy.RotaryFrequencyBase) ||
		!checked.PositiveFinite64(p.Generation.Shift) ||
		!checked.PositiveFinite64(p.Generation.GuideScale) {
		return errors.New("latent video: incomplete profile")
	}
	if err := media.ValidateChannelMoments(p.LatentStats.Mean, p.LatentStats.Std, len(p.LatentStats.Mean)); err != nil {
		return fmt.Errorf("latent video: invalid latent statistics: %w", err)
	}
	return nil
}

// IsWan recognizes the production checkpoint boundary without loading weights.
func IsWan(path string) bool {
	for _, file := range []string{filepath.Join(path, "config.json"), filepath.Join(path, "diffusion_pytorch_model.safetensors"), AutoencoderWeights(path)} {
		if info, err := os.Stat(readnotes.Path(file)); err != nil || info.IsDir() {
			return false
		}
	}
	return true
}

// IsLiveEdit recognizes a LiveEdit checkpoint directory.
func IsLiveEdit(path string) bool {
	info, err := os.Stat(readnotes.Path(filepath.Join(path, "ar-forcing_002000.pt")))
	return err == nil && !info.IsDir()
}

// EncodedVideo owns a deterministic GIF, MP4 or WebM clip.
type EncodedVideo struct {
	Data      []byte `json:"data"`
	MediaType string `json:"media_type"`
	Frames    int    `json:"frames"`
	Channels  int    `json:"channels"`
	Height    int    `json:"height"`
	Width     int    `json:"width"`
	FPS       int    `json:"fps"`
	// ChangedPixels are the pixels whose bytes changed from the frame before, counted on the bytes the encoder was
	// handed: an MP4's rgb24 colour, or a finished clip's YUV luma, as Encoding's input -pix_fmt names.
	ChangedPixels int `json:"changed_pixels"`
	ResidentRun   int `json:"resident_run"`
	// Preset is what the generation that made the clip ran; a clip decoded from its bytes holds none.
	Preset media.Preset `json:"preset,omitzero"`
	// Encoding identifies FFmpeg and its arguments for a newly written MP4 or WebM.
	Encoding media.Encoding `json:"encoding,omitzero"`
	// SourceClip is the held source clip redrawn by depth control when one guided this run.
	SourceClip artifact.ID `json:"source_clip,omitzero"`
	// DepthReading records the depth estimator and frame count when a held clip's depth guided this run.
	DepthReading string `json:"depth_reading,omitzero"`
	// tail is the first-pass tail a reference shot saved for its next hop and drift a first hop's drift numbers
	// (Ref2VAClips), which its decode holds beside the clip.
	tail  []byte
	drift [][]float32
}

// SavedTail is the .h3latent tail a reference shot saved for its next hop and, for a first hop, its drift numbers as
// [[24 means],[24 deviations]]; nil where the shot saved none.
func (video EncodedVideo) SavedTail() (tail []byte, drift [][]float32) {
	return video.tail, video.drift
}

// RanPreset is the preset the clip was made at (media.PresetOf).
func (video EncodedVideo) RanPreset() media.Preset { return video.Preset }

// RanEncoding is the program that wrote the clip's bytes (media.EncodingOf).
func (video EncodedVideo) RanEncoding() media.Encoding { return video.Encoding }

// VideoContent is the artifact a clip is published as, under the contract of
// its media type.
//   - a GIF, MP4 or WebM of positive frames, size and rate, three colours a pixel
//   - an MP4 opens with its file type box, so bytes of another form labelled as one are refused.
func VideoContent(video EncodedVideo) (artifact.Content, error) {
	contract := encodedGIFContract
	if video.MediaType == media.WebMMediaType {
		contract = encodedWebMContract
		shape, err := media.DecodeWebMShape(video.Data)
		if err != nil || shape.Frames != video.Frames || shape.Width != video.Width || shape.Height != video.Height || shape.FPS != video.FPS {
			return artifact.Content{}, errors.Join(err, errors.New("latent video: WebM track differs from clip"))
		}
	}
	if video.MediaType == media.MP4MediaType {
		contract = encodedMP4Contract
		if !media.OpensAsMP4(video.Data) {
			return artifact.Content{}, errors.New("latent video: a clip labelled MP4 does not open with an MP4's file type box")
		}
	}
	if err := media.ValidateEncodedRGBVideo(video.Data, video.MediaType, contract.MediaType, video.Frames, video.Channels, video.Height, video.Width, video.FPS); err != nil {
		return artifact.Content{}, fmt.Errorf("latent video: invalid encoded clip of %q: %w", video.MediaType, err)
	}
	return contract.OwnedContentBytes(video.Data)
}

// ClipFormat is the form a served clip is written in.
//   - "mp4" = H.264 in an MP4 through FFmpeg, at full colour where a GIF frame holds 256, and in fewer bytes; the page's default (Default)
//   - "" or "gif" = a GIF, each frame cut to a palette of its own
//   - "gif" marshals as "", so a request that names GIF is the request that names none and keeps its run key: a request recorded before MP4 was the default meant GIF by naming none, so the default is filled where a request is taken in, never where one is decoded.
type ClipFormat string

const (
	gifClip  ClipFormat = "gif"
	mp4Clip  ClipFormat = "mp4"
	webmClip ClipFormat = "webm"
)

// IsZero reports whether the format is GIF, which a request names by naming none.
func (format ClipFormat) IsZero() bool { return format == "" || format == gifClip }

// Default is the format a request taken in that names none is given: an MP4, which keeps the colours a GIF's palette
// dithers away.
func (ClipFormat) Default() string { return string(mp4Clip) }

// Choices are the formats a page offers.
func (ClipFormat) Choices() []string { return []string{string(gifClip), string(mp4Clip)} }

// Validate refuses a format neither GIF nor MP4.
func (format ClipFormat) Validate() error {
	if !format.IsZero() && format != mp4Clip {
		return fmt.Errorf("latent video: clip format %q, want %q or %q", string(format), gifClip, mp4Clip)
	}
	return nil
}

// clipEncoder writes a served clip from the frames a generation hands it.
//   - Close releases what an unfinished clip holds and waits for its work, and is a no-op after Finish
type clipEncoder interface {
	add(ctx context.Context, index int, frame []float32, height, width int) error
	Finish() (EncodedVideo, error)
	Close() error
}

// newServedEncoder is the encoder a served clip of the format is written by.
//   - an MP4 is written by the FFmpeg media.FFmpeg resolves, and is refused where none resolves, the refusal naming the two ways on: nothing changes a clip's format by itself
func newServedEncoder(ctx context.Context, format ClipFormat, finish ClipFinish, fps int, pixels PixelRange) (clipEncoder, error) {
	if err := errors.Join(format.Validate(), finish.Validate()); err != nil {
		return nil, err
	}
	if finish.None() {
		encoder, _, err := newFormatEncoder(ctx, format, fps, pixels, false)
		return encoder, err
	}
	// A finished frame is in [0, 1] at its finished size, whatever the generator drew it in.
	next, encodedBy, err := newFormatEncoder(ctx, format, fps, UnitPixels, true)
	if err != nil {
		return nil, err
	}
	finishing, err := newFinishingEncoder(next, finish, pixels)
	if err != nil {
		return nil, errors.Join(err, next.Close())
	}
	finishing.encodedBy = encodedBy
	return finishing, nil
}

// newFormatEncoder is the encoder a clip of the format is written by: a finished MP4 on NVENC, by an FFmpeg the
// machine holds that lists it where one does, saying which encoder and, where not NVENC, why.
func newFormatEncoder(ctx context.Context, format ClipFormat, fps int, pixels PixelRange, finished bool) (clipEncoder, string, error) {
	if format.IsZero() {
		encoder, err := NewClipEncoder(fps, pixels)
		return encoder, "", err
	}
	var asked []string
	if finished {
		asked = []string{nvencEncoder}
	}
	ffmpeg, err := media.ResolveFFmpeg("", asked...)
	if err != nil {
		return nil, "", fmt.Errorf("latent video: an MP4 clip is written through FFmpeg, and none resolves: record one (%s), or ask for \"format\": \"gif\": %w", media.RecordClipRuntimesCommand, err)
	}
	if finished {
		return newFinishedMP4Encoder(ctx, ffmpeg, fps, pixels)
	}
	encoder, err := NewMP4Encoder(ctx, ffmpeg, fps, pixels)
	return encoder, "", err
}

// WriteClip writes the frames a generation hands it as a clip of the format, through the encoder a served clip of that
// format is written by, so a generator outside this package (the oscillator's video) writes its clips as Wan's are.
func WriteClip(ctx context.Context, format ClipFormat, finish ClipFinish, fps int, pixels PixelRange, generate func(VideoFrameSink) error) (EncodedVideo, error) {
	encoder, err := newServedEncoder(ctx, format, finish, fps, pixels)
	if err != nil {
		return EncodedVideo{}, err
	}
	return writeClip(ctx, encoder, generate)
}

// writeClip runs a generation that hands its frames to the encoder and
// returns the clip, or what the generation failed with and no clip.
//   - each frame taken and the clip's writing are timed as parts of the request the context carries a ledger for
//   - it returns only when the encoder holds no work, so a generation that fails or is cancelled leaves no worker or process behind it
func writeClip(ctx context.Context, encoder clipEncoder, generate func(VideoFrameSink) error) (video EncodedVideo, err error) {
	defer func() { err = errors.Join(err, encoder.Close()) }()
	if err := generate(func(index int, frame []float32, height, width int) error {
		defer processmeasure.Stage(ctx, "clip frame taken")()
		return encoder.add(ctx, index, frame, height, width)
	}); err != nil {
		return EncodedVideo{}, err
	}
	defer processmeasure.Stage(ctx, "clip written")()
	return encoder.Finish()
}

// gifEncoder streams borrowed planar frames into one encoded artifact.
type gifEncoder struct {
	fps    int
	pixels PixelRange
	// cut draws each frame in a palette cut from it; unset, every frame is
	// drawn in one fixed palette.
	cut bool
	// frames are the clip's frames in order and delays the time each is
	// shown. A frame is drawn by a worker of its own from the bytes Add took
	// of it: its palette and its dither read its own pixels and no other
	// frame's, so the frames are drawn as they arrive, beside the decoding of
	// the ones after them, where one worker drawing 21 of them in turn took
	// three seconds of a request. drawing is the workers still at it.
	frames  []*drawnFrame
	delays  []int
	drawing sync.WaitGroup
	// draw draws one frame, and slots bounds the frames being drawn at once,
	// each of which holds the bytes Add took of it: a frame waits in Add for
	// a worker to be free, which holds the decoding to the drawing's pace and
	// the copies kept to the workers'.
	draw    func(raw []uint8, height, width int, cut bool) *image.Paletted
	slots   chan struct{}
	prior   []uint8
	changed int
	height  int
	width   int
}

// drawnFrame is one frame of a clip, set by the worker that draws it.
type drawnFrame struct {
	picture *image.Paletted
}

// drawFrame draws a frame's bytes, three a pixel, in a palette: one cut from
// the frame, or the fixed one.
func drawFrame(raw []uint8, height, width int, cut bool) *image.Paletted {
	rgba := image.NewRGBA(image.Rectangle{Max: image.Pt(width, height)})
	for index := range height * width {
		base := index * media.RGBChannels
		rgba.SetRGBA(index%width, index/width, color.RGBA{
			R: raw[base+tensor.FirstOffset],
			G: raw[base+tensor.SingletonExtent],
			B: raw[base+tensor.PairedExtent],
			A: ^uint8(tensor.FirstOffset),
		})
	}
	colours := palette.Plan9
	if cut {
		colours = media.AdaptivePalette(rgba, gifPaletteColors)
	}
	paletted := image.NewPaletted(rgba.Bounds(), colours)
	draw.FloydSteinberg.Draw(paletted, rgba.Bounds(), rgba, image.Point{})
	return paletted
}

// NewGIFEncoder writes a clip whose every frame is drawn in one fixed
// palette. It is the encoder the retained clips were written with, and the
// one that rebuilds them byte for byte from their retained frames; a clip
// that is served is written by NewClipEncoder.
func NewGIFEncoder(fps int, pixels PixelRange) (*gifEncoder, error) {
	if !checked.PositiveInts(fps) || !pixels.valid() {
		return nil, errors.New("latent video: invalid GIF encoding policy")
	}
	encoder := &gifEncoder{fps: fps, pixels: pixels, draw: drawFrame, slots: make(chan struct{}, runtime.GOMAXPROCS(0))}
	if _, err := media.GIFFrameDelay(fps, len(encoder.frames)); err != nil {
		return nil, err
	}
	return encoder, nil
}

// NewClipEncoder writes each GIF frame with an adaptive palette from that frame.
// Quantization and dithering depend on the frame and do not promise a fixed reconstruction error.
func NewClipEncoder(fps int, pixels PixelRange) (*gifEncoder, error) {
	encoder, err := NewGIFEncoder(fps, pixels)
	if err != nil {
		return nil, err
	}
	encoder.cut = true
	return encoder, nil
}

// Add takes the next frame of the clip. It keeps the frame's bytes, counts
// the pixels that changed since the frame before, and hands the drawing to a
// worker; the frame it was given is the caller's again when it returns.
func (s *gifEncoder) Add(index int, frame []float32, height, width int) error {
	return s.add(context.Background(), index, frame, height, width)
}

// add is Add for a request: a frame that waits for a worker stops waiting
// when the request is cancelled, and is not taken.
func (s *gifEncoder) add(ctx context.Context, index int, frame []float32, height, width int) error {
	if index != len(s.frames) {
		return errors.New("latent video: frame index is out of order")
	}
	delay, err := media.GIFFrameDelay(s.fps, index)
	if err != nil {
		return err
	}
	if len(s.frames) > 0 && (!checked.Equal(height, s.height) || !checked.Equal(width, s.width)) {
		return errors.New("latent video: frame geometry changed")
	}
	select {
	case s.slots <- struct{}{}:
	case <-ctx.Done():
		return context.Cause(ctx)
	}
	raw := make([]uint8, len(frame))
	if err := media.EncodePlanarRGB8Into(raw, frame, height, width, func(value float32) uint8 {
		return encodeVideoByte(value, s.pixels)
	}); err != nil {
		<-s.slots
		return err
	}
	s.height, s.width = height, width
	if s.prior != nil {
		for base := 0; base < len(raw); base += media.RGBChannels {
			if !bytes.Equal(raw[base:base+media.RGBChannels], s.prior[base:base+media.RGBChannels]) {
				s.changed++
			}
		}
	}
	s.prior = raw
	drawn := &drawnFrame{}
	s.frames, s.delays = append(s.frames, drawn), append(s.delays, delay)
	cut := s.cut
	s.drawing.Go(func() {
		defer func() { <-s.slots }()
		drawn.picture = s.draw(raw, height, width, cut)
	})
	return nil
}

// Close waits for the frames still being drawn, so no worker outlives the
// clip.
func (s *gifEncoder) Close() error {
	s.drawing.Wait()
	return nil
}

func (p PixelRange) valid() bool { return p == SignedUnitPixels || p == UnitPixels }

func encodeVideoByte(value float32, pixels PixelRange) byte {
	if pixels == SignedUnitPixels {
		return media.SignedUnitF32ToU8(value)
	}
	return media.UnitF32ToU8(value)
}

// Finish waits for the frames still being drawn and writes the clip.
func (s *gifEncoder) Finish() (EncodedVideo, error) {
	s.drawing.Wait()
	if !checked.NonemptyAll(s.frames) {
		return EncodedVideo{}, errors.New("latent video: no frames emitted")
	}
	animation := gif.GIF{Delay: s.delays}
	for _, frame := range s.frames {
		animation.Image = append(animation.Image, frame.picture)
	}
	var encoded bytes.Buffer
	if err := gif.EncodeAll(&encoded, &animation); err != nil {
		return EncodedVideo{}, err
	}
	return EncodedVideo{
		Data: encoded.Bytes(), MediaType: media.GIFMediaType, Frames: len(s.frames), Channels: media.RGBChannels,
		Height: s.height, Width: s.width, FPS: s.fps, ChangedPixels: s.changed,
	}, nil
}

// WanRequest carries text conditioning and sampling state in one of two
// forms. The tensor form names compiled contexts and a noise plan; the
// prompt form names a prompt (and optionally a negative prompt and a seed)
// and leaves any generation parameter at zero for the profile's generation
// policy, so a page composes it from typed controls and the runtime
// resolves the rest through the model's own text pipeline.
type WanRequest struct {
	Frames     int     `json:"frames" role:"frames"`
	Width      int     `json:"width" role:"width"`
	Height     int     `json:"height" role:"height"`
	Steps      int     `json:"steps" role:"steps"`
	Shift      float64 `json:"shift"`
	GuideScale float64 `json:"guide_scale" role:"guidance"`
	// Sampler and Schedule select the validated flow sampler and sigma schedule
	// ("uni_pc" + "simple" for ComfyUI's official workflow; empty / "flow UniPC"
	// + "" for the authors' schedule).
	Sampler  string `json:"sampler,omitzero"`
	Schedule string `json:"schedule,omitzero"`
	// Conditioning carries optional visual conditioning slots (start/end pictures
	// or control clip) for conditioned Wan 2.1 Fun runs.
	Conditioning *WanConditioningRequest `json:"-"`
	// StartImage and EndImage name stored picture artifacts for picture-to-video
	// runs (Wan2.1-Fun-1.3B-InP) and optional start frame for Control/Camera; EndImage is optional.
	StartImage artifact.ID `json:"start_image,omitzero" label:"start picture" media:"image"`
	EndImage   artifact.ID `json:"end_image,omitzero" label:"end picture" media:"image"`
	// SourceClip names a held video clip whose frame-by-frame depth (Depth Anything V2 Small)
	// guides a Wan2.1-Fun-1.3B-Control redraw.
	SourceClip artifact.ID `json:"source_clip,omitzero" label:"source clip" media:"video"`
	// ControlClip names a held pre-computed control video passed directly to Wan2.1-Fun-1.3B-Control.
	ControlClip artifact.ID `json:"control_clip,omitzero" label:"control clip" media:"video"`
	// CameraMove names one of WanCameraMoves for Wan2.1-Fun-1.3B-Camera runs.
	CameraMove string `json:"camera_move,omitzero"`
	// CameraSpeed scales the camera trajectory speed (default 1.0) for Wan2.1-Fun-1.3B-Camera runs.
	CameraSpeed float64 `json:"camera_speed,omitzero"`
	// Guidance is how the guidance varies over the steps (sampling.Guidance); a preset may state it.
	Guidance       sampling.Guidance `json:"guidance,omitzero"`
	Prompt         string            `json:"prompt,omitzero" role:"prompt"`
	NegativePrompt string            `json:"negative_prompt,omitzero" role:"negative prompt"`
	Seed           uint64            `json:"seed,omitzero" role:"seed"`
	// Preset names a recipe of the profile's presets, its values filling what the request leaves unset.
	Preset string `json:"preset,omitzero" role:"preset"`
	// EightBitAttention is the speed a preset chose (generationPolicy.EightBitAttention). A request asks it only by
	// that preset, so a page offers it as the speed choice it is and no control beside it.
	EightBitAttention bool       `json:"-"`
	Format            ClipFormat `json:"format,omitzero" role:"format"`
	ClipFinish
	CondContext   []float32                 `json:"cond_context,omitempty"`
	UncondContext []float32                 `json:"uncond_context,omitempty"`
	InitialSample []float32                 `json:"initial_sample,omitempty"`
	Noise         sampling.CounterNoisePlan `json:"noise,omitzero"`
}

func validateWanRequest(request WanRequest) error {
	if !checked.PositiveInts(request.Frames, request.Width, request.Height, request.Steps) {
		return errors.New("latent video: incomplete Wan request")
	}
	if !checked.PositiveFinite64(request.Shift) || !checked.NonNegativeFinite64(request.GuideScale) {
		return errors.New("latent video: incomplete Wan request")
	}
	if _, err := resolveWanSampling(request.Sampler, request.Schedule); err != nil {
		return err
	}
	if err := request.Guidance.Validate(); err != nil {
		return fmt.Errorf("latent video: %w", err)
	}
	if _, ok := checked.First(request.CondContext); !ok {
		return errors.New("latent video: incomplete Wan request")
	}
	if _, ok := checked.First(request.UncondContext); !ok {
		return errors.New("latent video: incomplete Wan request")
	}
	return nil
}

// SessionKey identifies reusable resident state for the request; a
// prompt-form request that leaves its geometry to the profile keys the
// profile's default geometry under the zero extents it names, and one
// naming a preset resolves the preset's geometry first.
func (request WanRequest) SessionKey() (string, error) {
	variant := ""
	if mode := wanRequestMode(request); mode != "" {
		variant = string(mode) + ":"
	}
	filled, err := request.withPreset()
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("wan:%s%dx%dx%d", variant, filled.Frames, filled.Height, filled.Width), nil
}

type ReferenceEditCondition struct {
	TextContext     []float32 `json:"text_context"`
	InitialNoise    []float32 `json:"initial_noise"`
	FramesPerChunk  int       `json:"frames_per_chunk"`
	LocalAttention  int       `json:"local_attention_frames"`
	Timesteps       []int64   `json:"timesteps"`
	Sigmas          []float32 `json:"sigmas"`
	ContextTimestep int64     `json:"context_timestep"`
	// Warp has the network read each step's sigma of the training timesteps rather than the step's timestep
	// (sampling.EditFlowConfig).
	Warp bool  `json:"warp,omitempty"`
	Seed int64 `json:"seed"`
	// Format and the finish ride in the condition because the edit recipe reads only its condition and its source.
	Format ClipFormat `json:"format,omitzero"`
	ClipFinish
}

// SourceFitting records how a held source clip was cropped, scaled, or trimmed
// to fit the editor's trained geometry and chunk policy.
type SourceFitting struct {
	SourceWidth   int `json:"source_width"`
	SourceHeight  int `json:"source_height"`
	SourceFrames  int `json:"source_frames"`
	CropLeft      int `json:"crop_left,omitzero"`
	CropTop       int `json:"crop_top,omitzero"`
	CroppedWidth  int `json:"cropped_width,omitzero"`
	CroppedHeight int `json:"cropped_height,omitzero"`
	Width         int `json:"width"`
	Height        int `json:"height"`
	Frames        int `json:"frames"`
}

type SourceVideo struct {
	Pixels   []float32      `json:"pixels"`
	Channels int            `json:"channels"`
	Frames   int            `json:"frames"`
	Height   int            `json:"height"`
	Width    int            `json:"width"`
	Fitted   *SourceFitting `json:"fitted,omitzero"`
}

func (s SourceVideo) shape() SourceVideoShape {
	return SourceVideoShape{Channels: s.Channels, Frames: s.Frames, Height: s.Height, Width: s.Width}
}

// ReferenceEditRequest carries the reference edit in one of two forms: the
// compiled condition with decoded source pixels, or the clip form a page
// composes (a prompt, a seed and the source clip's artifact id), which the
// video capability resolves through the declared edit policy and the base
// model's text pipeline before the runtime sees it.
type ReferenceEditRequest struct {
	Condition      ReferenceEditCondition `json:"condition,omitzero"`
	Source         SourceVideo            `json:"source,omitzero"`
	Prompt         string                 `json:"prompt,omitzero" role:"prompt"`
	Seed           int64                  `json:"seed,omitzero" role:"seed"`
	SourceArtifact artifact.ID            `json:"source_artifact,omitzero" label:"source clip" media:"video" role:"source"`
	// Format and the finish are the clip form's, which resolving moves into the condition.
	Format ClipFormat `json:"format,omitzero" role:"format"`
	ClipFinish
}

func ValidateReferenceEditRequest(request ReferenceEditRequest) error {
	c, s := request.Condition, request.Source
	if !request.Format.IsZero() {
		return fmt.Errorf("latent video: a resolved LiveEdit request names format %q beside its condition, which is where it carries one", request.Format)
	}
	if !request.ClipFinish.None() {
		return errors.New("latent video: a resolved LiveEdit request names a finish beside its condition, which is where it carries one")
	}
	if err := errors.Join(c.Format.Validate(), c.ClipFinish.Validate()); err != nil {
		return err
	}
	if _, ok := checked.First(c.TextContext); !ok {
		return errors.New("latent video: incomplete LiveEdit request")
	}
	if !checked.PositiveInts(c.FramesPerChunk, c.LocalAttention) {
		return errors.New("latent video: incomplete LiveEdit request")
	}
	if _, ok := checked.First(c.Timesteps); !ok {
		return errors.New("latent video: incomplete LiveEdit request")
	}
	if !checked.Equal(len(c.Timesteps), len(c.Sigmas)) {
		return errors.New("latent video: incomplete LiveEdit request")
	}
	if !checked.Equal(s.Channels, media.RGBChannels) {
		return errors.New("latent video: incomplete LiveEdit request")
	}
	if err := media.ValidatePlanarVideo(s.Pixels, s.Channels, s.Frames, s.Height, s.Width); err != nil {
		return errors.New("latent video: incomplete LiveEdit request")
	}
	return nil
}

// SessionKey identifies reusable resident state for the request: the clip's
// shape and the edit's schedule, which a resident runtime is compiled for. The
// instruction's context and the seed are not in it. A request gives them to a
// resident runtime (referenceEditRuntime.Run), so an edit with another
// instruction or another seed loads nothing.
func (request ReferenceEditRequest) SessionKey() (string, error) {
	content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.liveedit-session-policy.v2"}, struct {
		Shape    [4]int    `json:"shape"`
		Chunk    [2]int    `json:"chunk"`
		Steps    []int64   `json:"steps"`
		Sigmas   []float32 `json:"sigmas"`
		Timestep int64     `json:"context_timestep"`
		Warp     bool      `json:"warp,omitempty"`
	}{
		Shape: [4]int{request.Source.Channels, request.Source.Frames, request.Source.Height, request.Source.Width},
		Chunk: [2]int{request.Condition.FramesPerChunk, request.Condition.LocalAttention}, Steps: request.Condition.Timesteps,
		Sigmas: request.Condition.Sigmas, Timestep: request.Condition.ContextTimestep, Warp: request.Condition.Warp,
	})
	if err != nil {
		return "", err
	}
	return "liveedit:" + content.Descriptor.ID.String(), nil
}

// editConditionRecord and sourceVideoRecord are what a run records of an
// edit's condition and of its source clip in place of their tensors: the
// settings whole, and each tensor as its length and the digest of its values'
// bytes.
type editConditionRecord struct {
	TextContext     tensorRecord `json:"text_context"`
	InitialNoise    tensorRecord `json:"initial_noise"`
	FramesPerChunk  int          `json:"frames_per_chunk"`
	LocalAttention  int          `json:"local_attention_frames"`
	Timesteps       []int64      `json:"timesteps"`
	Sigmas          []float32    `json:"sigmas"`
	ContextTimestep int64        `json:"context_timestep"`
	Warp            bool         `json:"warp,omitempty"`
	Seed            int64        `json:"seed"`
	Format          ClipFormat   `json:"format,omitzero"`
	ClipFinish
}

type sourceVideoRecord struct {
	Pixels   tensorRecord   `json:"pixels"`
	Channels int            `json:"channels"`
	Frames   int            `json:"frames"`
	Height   int            `json:"height"`
	Width    int            `json:"width"`
	Fitted   *SourceFitting `json:"fitted,omitzero"`
}

type tensorRecord struct {
	Elements int    `json:"elements"`
	SHA256   string `json:"sha256"`
}

func recordTensor(values []float32) tensorRecord {
	digest := sha256.Sum256(driver.Bytes(values))
	return tensorRecord{Elements: len(values), SHA256: hex.EncodeToString(digest[:])}
}

// Record names a condition exactly without holding its tensors. A clip's
// pixels at the size an editor is trained at are 25 million values, and a
// document of them took longer to write and read back than the edit took to
// denoise; a digest of their bytes names them as exactly in a tenth of a
// second.
func (c ReferenceEditCondition) Record() editConditionRecord {
	return editConditionRecord{
		TextContext: recordTensor(c.TextContext), InitialNoise: recordTensor(c.InitialNoise),
		FramesPerChunk: c.FramesPerChunk, LocalAttention: c.LocalAttention,
		Timesteps: c.Timesteps, Sigmas: c.Sigmas, ContextTimestep: c.ContextTimestep, Warp: c.Warp, Seed: c.Seed, Format: c.Format,
		ClipFinish: c.ClipFinish,
	}
}

// Record names a source clip exactly without holding its pixels.
func (s SourceVideo) Record() sourceVideoRecord {
	return sourceVideoRecord{Pixels: recordTensor(s.Pixels), Channels: s.Channels, Frames: s.Frames, Height: s.Height, Width: s.Width, Fitted: s.Fitted}
}

const (
	editConditionPort recipe.PortName = "condition"
	editSourcePort    recipe.PortName = "source"
)

// Inputs lends the resolved tensors to the edit stage. Only their settings
// and byte digests belong in the workflow record.
func (r ReferenceEditRequest) Inputs() (map[recipe.PortName]capabilityruntime.MappedInput, error) {
	condition, err := capabilityruntime.InputContent("overgo.liveedit-conditioning-record.v1", r.Condition.Record())
	if err != nil {
		return nil, err
	}
	source, err := capabilityruntime.InputContent("overgo.source-video-record.v1", r.Source.Record())
	if err != nil {
		return nil, err
	}
	return map[recipe.PortName]capabilityruntime.MappedInput{
		editConditionPort: {Value: r.Condition, Content: condition},
		editSourcePort:    {Value: r.Source, Content: source},
	}, nil
}

type wanPlan struct{ request WanRequest }
type wanFeatures struct{ video EncodedVideo }
type referenceEditPlan struct{ request ReferenceEditRequest }
type referenceEditFeatures struct{ video EncodedVideo }

func registerWanRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, generate func(context.Context, WanRequest) (EncodedVideo, error)) error {
	if err := workflowruntime.RegisterScalarStage(runtime, modelrecipe.ModuleLatentVideoPrepare, modelID,
		func(request WanRequest) (wanPlan, error) {
			return wanPlan{request: request}, ValidateWanRequestForm(request)
		}, nil); err != nil {
		return err
	}
	if err := workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleLatentVideoIntegrate, modelID,
		func(ctx context.Context, plan wanPlan) (wanFeatures, error) {
			video, err := generate(ctx, plan.request)
			return wanFeatures{video: video}, err
		}, nil); err != nil {
		return err
	}
	return workflowruntime.RegisterScalarStage(runtime, modelrecipe.ModuleLatentVideoDecode, modelID,
		func(features wanFeatures) (EncodedVideo, error) { return features.video, nil }, VideoContent)
}

func registerReferenceEditRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, generate func(context.Context, ReferenceEditRequest) (EncodedVideo, error)) error {
	if err := workflowruntime.RegisterResolvedStage(runtime, modelrecipe.ModuleReferenceVideoPrepare, modelID,
		func(ctx context.Context, step workflowruntime.StepRequest) (referenceEditPlan, error) {
			defer processmeasure.Stage(ctx, "request read by its stage")()
			condition, err := workflowruntime.ScalarInput[ReferenceEditCondition](step, editConditionPort)
			if err != nil {
				return referenceEditPlan{}, err
			}
			source, err := workflowruntime.ScalarInput[SourceVideo](step, editSourcePort)
			request := ReferenceEditRequest{Condition: condition, Source: source}
			return referenceEditPlan{request: request}, errors.Join(err, ValidateReferenceEditRequest(request))
		}, nil); err != nil {
		return err
	}
	if err := workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleReferenceVideoIntegrate, modelID,
		func(ctx context.Context, plan referenceEditPlan) (referenceEditFeatures, error) {
			video, err := generate(ctx, plan.request)
			return referenceEditFeatures{video: video}, err
		}, nil); err != nil {
		return err
	}
	return workflowruntime.RegisterScalarStage(runtime, modelrecipe.ModuleReferenceVideoDecode, modelID,
		func(features referenceEditFeatures) (EncodedVideo, error) { return features.video, nil }, VideoContent)
}
