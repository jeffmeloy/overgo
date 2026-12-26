package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/torchrng"
)

// The audio-video model is the H3 image stack with an audio stream beside the video one. ComfyUI 892d255e7,
// comfy/ldm/minimax/model.py and the MiniMaxH3 entry of comfy/supported_models.py: the packed sequence is
// [text | guide video | guide audio | pictures | (sound, video) references | sounds | location video | location audio |
// audio | video]. An audio tick is 32 channels on each of two stereo rows. The video stream samples at flow shift 12
// and the audio stream at 3. A latent frame spans 5/3 of an audio tick for each of its 1, 4, 4, 4, 4 pixel frames.
// Reference audio is pinned clean at time 1 where a reference picture is pinned at h3Augment.
const (
	h3AudioChannels = 32
	h3AudioStreams  = 2
	H3VideoShift    = 12
	H3AudioShift    = 3
	h3FrameRescale  = 5.0 / 3
	h3SoundTime     = 1
)

// BookStudio v14's sparse attention, ComfyUI 892d255e7's BlockSparseAttention node as its recipe sets it
// (overgo-bookstudio 2109cd5ac, internal/bookstudio/h3/recipe.go): where the packed sequence holds h3RoutedRows rows
// or more, the transformer attends through routed key blocks (tensor.RoutedAttention) at h3RoutedTau spreads once
// the sampler has passed h3RoutedFrom of the model's schedule, every row ahead of the clip's video read exactly by
// every query and the clip's audio rows reading every key. The node's 256 extra tokens are not taken: over the routed
// steps of a 90-frame clip they bring ComfyUI's draw from 0.164 of the dense one to 0.155 and make it differ from
// itself by 0.052 from one run to the next, where its routing without them repeats exactly (ref2va-v14's golden.log).
const (
	h3RoutedRows = 12288
	h3RoutedTau  = 1.3
	h3RoutedFrom = 0.2
)

// A clip's latent grid, ComfyUI's MiniMaxH3 temporal shape (comfy_extras/nodes_minimax_h3.py): its first 5 pixel
// frames are 2 latent frames, and each 17 pixel frames after them are 5 more.
const (
	h3HeadFrames, h3HeadLatents = 5, 2
	h3RunFrames, h3RunLatents   = 17, 5
)

// A row's modulation is its clock's row of three modalities: video 0, text 1, audio 2. The clocks are the video
// stream's, the audio stream's, the pinned pictures' and the pinned audio's, in that order.
const (
	h3VideoClock = iota
	h3AudioClock
	h3PictureClock
	h3SoundClock
	h3AVClocks
	h3AudioModality = 2
)

// H3AVReference is one reference picture's latent, planar [24,1,Height,Width] in latent cells.
type H3AVReference struct {
	Latent        []float32
	Width, Height int
}

// H3AVVideoReference holds planar [24,Frames,Height,Width] latent cells and [32,2,ticks] stereo audio.
// A prompt video can omit its audio.
type H3AVVideoReference struct {
	Latent, Audio         []float32
	Width, Height, Frames int
}

// H3AVRequest is what one sampling run of the audio-video transformer is conditioned on and the grid it draws.
type H3AVRequest struct {
	// Hidden holds one Qwen3-VL row for each token and Tags its modality: 0 on a picture's rows, 1 on text.
	Hidden []float32
	Tags   []int32
	// References pack in prompt order within each group, each sound planar [32,2,ticks].
	Pictures []H3AVReference
	Videos   []H3AVVideoReference
	Sounds   [][]float32
	// Location appends a standalone video followed by standalone stereo audio after all prompt references.
	// Both are required when Location is set.
	Location *H3AVVideoReference
	// DrivingAudio is the clean soundtrack on the clip grid, independent of prompt references.
	DrivingAudio []float32
	// Width and Height are latent cells, Frames latent frames and Ticks audio ticks of the clip being drawn.
	Width, Height, Frames, Ticks int
	// Seed is the sampler's, which restarts the noise mixed into each pinned picture or video.
	Seed int64
	// Guide, where set, is a previous clip's end the clip continues from.
	Guide *H3AVTail
	// Held is how many of the clip's first latent frames are given and not drawn: their rows run on the pinned
	// pictures' clock, and the sampler hands them to Velocity mixed as PinH3 mixes a pinned picture.
	Held int
	// OpeningAudio holds the previous shot’s final stereo ticks at the start of a continued shot.
	OpeningAudio H3AudioOpening
}

// H3AVTail is a previous clip's end, whose last Context pixel frames a clip repeats as condition rows ahead of its
// references, at its own first positions (ComfyUI's minimax_keyframes at frame 0): Frames latent frames of video,
// planar [24,Frames,Height,Width] on the clip's grid, their audio planar [32,2,ticks], and Overhang, the ticks that
// audio ran past its pixel frames.
type H3AVTail struct {
	Video    []float32
	Frames   int
	Audio    []float32
	Overhang float64
	Context  int
}

// Opening is what SGUN's MiniMaxH3LatentContinuationGuide (ComfyUI-H3-Latent-Guide-SGUN b4330fd) makes of the tail for
// the clip r draws: the video of its last Context pixel frames, pinned as a reference picture is, and as much of its
// audio as ends where that video ends on the clip's 40 Hz grid, pinned clean as a reference sound is. A context the
// tail cannot give whole, and audio that would start after the clip's first frame, are refused where SGUN would
// shorten the context or move the audio.
func (t H3AVTail) Opening(r H3AVRequest) (video, audio []float32, frames int, err error) {
	cells, ticks := r.Height*r.Width, len(t.Audio)/(h3AudioChannels*h3AudioStreams)
	held := (t.Frames-h3HeadLatents)/h3RunLatents*h3RunFrames + h3HeadFrames
	if t.Frames < h3HeadLatents || (t.Frames-h3HeadLatents)%h3RunLatents != 0 || len(t.Video) != h3Channels*t.Frames*cells ||
		ticks != int(math.RoundToEven(float64(held)*h3FrameRescale)) || len(t.Audio) != ticks*h3AudioChannels*h3AudioStreams || !(math.Abs(t.Overhang) < float64(ticks)) {
		return nil, nil, 0, errors.New("H3 AV guide: the tail is not a clip's video [24,5k+2,height,width] on the clip's grid, its audio [32,2,ticks] and an overhang within them")
	}
	frames = (t.Context-h3HeadFrames)/h3RunFrames*h3RunLatents + h3HeadLatents
	if t.Context < h3HeadFrames || (t.Context-h3HeadFrames)%h3RunFrames != 0 || t.Context > held || frames >= r.Frames {
		return nil, nil, 0, fmt.Errorf("H3 AV guide: %d frames of context are not whole latent frames of a %d-frame tail short of the clip's %d latent frames", t.Context, held, r.Frames)
	}
	for c := range h3Channels {
		video = append(video, t.Video[((c+1)*t.Frames-frames)*cells:(c+1)*t.Frames*cells]...)
	}
	// Python rounds half to even, and SGUN anchors the audio (end-n)/(5/3) frames into the clip.
	span := float64(t.Context) * h3FrameRescale
	end := max(1, int(math.RoundToEven(span+t.Overhang)))
	n := min(ticks, end, int(math.RoundToEven(span)))
	if n != end {
		return nil, nil, 0, fmt.Errorf("H3 AV guide: the tail's audio would start %d ticks into the clip", end-n)
	}
	for row := range h3AudioChannels * h3AudioStreams {
		audio = append(audio, t.Audio[(row+1)*ticks-n:(row+1)*ticks]...)
	}
	return video, audio, frames, nil
}

type h3AVLayout struct {
	h3Layout
	sounds       []float32
	audio, video int
	driving      []float32
	opening      H3AudioOpening
	gridH, gridW int
	// guideVideo and guideAudio are a guide's rows at the head of refs and sounds.
	guideVideo, guideAudio int
}

// h3AVRun is a run of one stream's rows in the packed sequence.
type h3AVRun struct {
	audio       bool
	start, rows int
}

// runs takes each reference's rows from the next offset of its projected stream. Adjacent references
// of the same modality share one slice, even where their positions restart.
func (p h3AVLayout) runs() []h3AVRun {
	video, audio := p.guideVideo, p.guideAudio
	runs := []h3AVRun{{false, 0, video}, {true, 0, audio}}
	refs := p.mod[p.text+video+audio : len(p.mod)-p.audio-p.video]
	for len(refs) > 0 {
		n := 1
		for n < len(refs) && refs[n] == refs[0] {
			n++
		}
		if refs[0]%3 == h3AudioModality {
			runs = append(runs, h3AVRun{true, audio, n})
			audio += n
		} else {
			runs = append(runs, h3AVRun{false, video, n})
			video += n
		}
		refs = refs[n:]
	}
	return append(runs, h3AVRun{true, audio, p.audio}, h3AVRun{false, video, p.video})
}

func h3FrameSpan(i int) float64 {
	if i%h3RunLatents == 0 {
		return h3FrameRescale
	}
	return 4 * h3FrameRescale
}

func packH3AV(r H3AVRequest, freq []float32) (h3AVLayout, error) {
	const maxRows = math.MaxUint32 / (2 * h3Feed)
	var p h3AVLayout
	p.text, p.gridH, p.gridW = len(r.Tags), r.Height/h3Patch, r.Width/h3Patch
	if p.text == 0 || len(r.Hidden) != p.text*h3TextWidth || len(freq) != 16 || r.Seed < 0 || !checked.PositiveInts(r.Width, r.Height, r.Frames, r.Ticks) || r.Held < 0 || r.Held >= r.Frames || r.Width%h3Patch != 0 || r.Height%h3Patch != 0 {
		return p, errors.New("H3 AV: invalid text, seed, rotary or clip dimensions")
	}
	area, ok := checked.MulInt(p.gridH, p.gridW)
	if !ok || p.text > maxRows || r.Ticks > maxRows/h3AudioStreams || r.Frames > maxRows/area {
		return p, errors.New("H3 AV: clip exceeds CUDA geometry")
	}
	p.audio, p.video = h3AudioStreams*r.Ticks, r.Frames*area
	remaining := maxRows - p.text - p.audio - p.video
	if remaining < 0 {
		return p, errors.New("H3 AV: packed sequence exceeds CUDA geometry")
	}
	for i, tag := range r.Tags {
		if tag != 0 && tag != 1 {
			return p, fmt.Errorf("H3 AV: invalid text tag %d", tag)
		}
		p.row(freq, uint32(tag), float32(i), 0, 0)
	}
	// A guide packs first but starts after all reference spans. A prompt video's audio and pictures
	// share a start, and the next block waits for the longer of the two.
	origin := float64(p.text + len(r.Pictures))
	starts := make([]float64, len(r.Videos))
	maxFrames := remaining // Each latent frame needs at least one patch row.
	videoSpan := func(frames int) (float64, error) {
		if frames <= 0 || frames > maxFrames {
			return 0, fmt.Errorf("invalid frame count %d", frames)
		}
		maxFrames -= frames
		var span float64
		for frame := range frames {
			span += h3FrameSpan(frame)
		}
		return span, nil
	}
	for i, v := range r.Videos {
		span, err := videoSpan(v.Frames)
		if err != nil {
			return p, fmt.Errorf("H3 AV video %d: %w", i+1, err)
		}
		ticks := len(v.Audio) / (h3AudioChannels * h3AudioStreams)
		starts[i] = origin
		origin += max(span, float64(ticks))
	}
	audioStart := origin
	for _, sound := range r.Sounds {
		origin += float64(len(sound) / (h3AudioChannels * h3AudioStreams))
	}
	// RefMod appends separate video and audio blocks. Both spans advance the target clock.
	var locationAudioStart float64
	if v := r.Location; v != nil {
		span, err := videoSpan(v.Frames)
		if err != nil {
			return p, fmt.Errorf("H3 AV location video: %w", err)
		}
		locationAudioStart = origin + span
		origin = locationAudioStart + float64(len(v.Audio)/(h3AudioChannels*h3AudioStreams))
	}
	// Paired sound uses its video's edges. All other sound uses the clip's.
	stereo := func(start float64, ticks, clean, gh, gw int) {
		for _, edge := range [h3AudioStreams]int{0, gw - 1} {
			for i := range ticks {
				clock := h3AudioClock
				if i < clean {
					clock = h3SoundClock
				}
				p.row(freq, uint32(clock*3+h3AudioModality), float32(start+float64(i)), 0, h3Axis(edge, gw, gh*gw))
			}
		}
	}
	// Each video restarts the 1, 4, 4, 4, 4 pixel frame cadence.
	clip := func(start float64, pinned, frames, gh, gw int) {
		var elapsed float64
		for i := range frames {
			mod := uint32(h3VideoClock * 3)
			if i < pinned {
				mod = h3PictureClock * 3
			}
			p.frame(freq, mod, float32(start+elapsed), gh, gw)
			elapsed += h3FrameSpan(i)
		}
	}
	// Each pinned visual restarts the generator once, after patchifying all its frames.
	pin := func(latent []float32, frames, height, width int) error {
		n, ok := checked.ProductInt(frames, height/h3Patch, width/h3Patch)
		if !ok || n == 0 || n > remaining || height%h3Patch != 0 || width%h3Patch != 0 ||
			len(latent) != n*h3Features || !checked.AllFinite32(latent) {
			return errors.New("expected finite [24,frames,height,width] with whole patches within CUDA geometry")
		}
		remaining -= n
		rows, _, _, err := media.PackPlanar(latent, h3Channels, frames*height, width, h3Patch, media.PatchChannelsFirst)
		if err != nil {
			return err
		}
		noise, err := torchrng.CPUNormal(r.Seed, len(rows))
		if err != nil {
			return err
		}
		PinH3(rows, noise)
		p.refs = append(p.refs, rows...)
		return nil
	}
	sound := func(planar []float32, start float64, gh, gw int) (int, error) {
		ticks := len(planar) / (h3AudioChannels * h3AudioStreams)
		if ticks == 0 || len(planar) != ticks*h3AudioChannels*h3AudioStreams || ticks > remaining/h3AudioStreams || !checked.AllFinite32(planar) {
			return 0, errors.New("expected finite [32,2,ticks] within CUDA geometry")
		}
		remaining -= ticks * h3AudioStreams
		p.sounds = append(p.sounds, packH3Audio(planar)...)
		stereo(start, ticks, ticks, gh, gw)
		return ticks, nil
	}
	// A guide's rows come first, at the clip's own first positions on the pinned pictures' and sounds' clocks.
	if r.Guide != nil {
		video, audio, frames, err := r.Guide.Opening(r)
		if err != nil {
			return p, err
		}
		if r.Held == frames && r.DrivingAudio == nil {
			r.OpeningAudio = audio
		}
		if err := pin(video, frames, r.Height, r.Width); err != nil {
			return p, fmt.Errorf("H3 AV guide: %w", err)
		}
		clip(origin, frames, frames, p.gridH, p.gridW)
		ticks, err := sound(audio, origin, p.gridH, p.gridW)
		if err != nil {
			return p, fmt.Errorf("H3 AV guide audio: %w", err)
		}
		p.guideVideo, p.guideAudio = frames*area, h3AudioStreams*ticks
	}
	cursor := float64(p.text)
	for i, pic := range r.Pictures {
		if err := pin(pic.Latent, 1, pic.Height, pic.Width); err != nil {
			return p, fmt.Errorf("H3 AV picture %d: %w", i+1, err)
		}
		p.frame(freq, h3PictureClock*3, float32(cursor), pic.Height/h3Patch, pic.Width/h3Patch)
		cursor++
	}
	for i, v := range r.Videos {
		if err := pin(v.Latent, v.Frames, v.Height, v.Width); err != nil {
			return p, fmt.Errorf("H3 AV video %d: %w", i+1, err)
		}
		gh, gw := v.Height/h3Patch, v.Width/h3Patch
		if v.Audio != nil {
			if _, err := sound(v.Audio, starts[i], gh, gw); err != nil {
				return p, fmt.Errorf("H3 AV video %d audio: %w", i+1, err)
			}
		}
		clip(starts[i], v.Frames, v.Frames, gh, gw)
	}
	cursor = audioStart
	for i, audio := range r.Sounds {
		ticks, err := sound(audio, cursor, p.gridH, p.gridW)
		if err != nil {
			return p, fmt.Errorf("H3 AV reference audio %d: %w", i+1, err)
		}
		cursor += float64(ticks)
	}
	if v := r.Location; v != nil {
		if err := pin(v.Latent, v.Frames, v.Height, v.Width); err != nil {
			return p, fmt.Errorf("H3 AV location video: %w", err)
		}
		clip(cursor, v.Frames, v.Frames, v.Height/h3Patch, v.Width/h3Patch)
		if _, err := sound(v.Audio, locationAudioStart, p.gridH, p.gridW); err != nil {
			return p, fmt.Errorf("H3 AV location audio: %w", err)
		}
	}
	clean := len(r.OpeningAudio) / (h3AudioChannels * h3AudioStreams)
	if r.OpeningAudio != nil {
		if r.Held == 0 || r.DrivingAudio != nil || clean == 0 || clean >= r.Ticks || len(r.OpeningAudio) != clean*h3AudioChannels*h3AudioStreams || !checked.AllFinite32(r.OpeningAudio) {
			return p, errors.New("H3 AV: held sound needs a held picture and a partial stereo grid")
		}
		p.opening = r.OpeningAudio
	}
	if r.DrivingAudio != nil {
		if len(r.DrivingAudio) != p.audio*h3AudioChannels || !checked.AllFinite32(r.DrivingAudio) {
			return p, errors.New("H3 AV: driving audio must cover the clip's stereo tick grid")
		}
		clean = r.Ticks
		p.driving = packH3Audio(r.DrivingAudio)
	}
	stereo(origin, r.Ticks, clean, p.gridH, p.gridW)
	clip(origin, r.Held, r.Frames, p.gridH, p.gridW)
	return p, nil
}

// H3AudioOpening is the clean start of both channels of every planar stereo latent.
type H3AudioOpening []float32

// Hold restores the same ticks in the network's own units or on the sampler's scaled schedule.
func (a H3AudioOpening) Hold(audio []float32, scale float32) {
	if len(a) == 0 {
		return
	}
	const rows = h3AudioChannels * h3AudioStreams
	ticks, held := len(audio)/rows, len(a)/rows
	for row := range rows {
		for i, x := range a[row*held : (row+1)*held] {
			audio[row*ticks+i] = scale * x
		}
	}
}

// packH3Audio turns planar [32,2,ticks] into one row of 32 channels for each tick of each stereo row.
func packH3Audio(planar []float32) []float32 {
	ticks := len(planar) / (h3AudioChannels * h3AudioStreams)
	rows := make([]float32, len(planar))
	for c := range h3AudioChannels {
		for i := range h3AudioStreams * ticks {
			rows[i*h3AudioChannels+c] = planar[c*h3AudioStreams*ticks+i]
		}
	}
	return rows
}

// unpackH3Audio is packH3Audio's inverse.
func unpackH3Audio(rows []float32) []float32 {
	ticks := len(rows) / (h3AudioChannels * h3AudioStreams)
	planar := make([]float32, len(rows))
	for c := range h3AudioChannels {
		for i := range h3AudioStreams * ticks {
			planar[c*h3AudioStreams*ticks+i] = rows[i*h3AudioChannels+c]
		}
	}
	return planar
}

// compileH3AV builds the audio-video transformer over a packed layout, its attention routed where routed says so: the
// key blocks ahead of the clip's video are sinks, and the query blocks from the clip's audio up to them read every key.
// Both forms attend in comfy_kitchen's int8, as v14's ModelAttentionBackend node sets the transformer to.
func compileH3AV(p h3AVLayout, routed bool) (*h3Graph, error) {
	g := newH3Graph(len(p.mod), dtype.F32)
	g.convRot, g.attend8 = true, true
	if routed {
		ahead := len(p.mod) - p.video
		sinks := uint32((ahead + tensor.RoutedAttentionBlock - 1) / tensor.RoutedAttentionBlock)
		g.routed = tensor.RoutedAttention{Tau: h3RoutedTau, SinkKeyBlocks: sinks,
			SinkQueryBlocks: [2]uint32{uint32((ahead - p.audio) / tensor.RoutedAttentionBlock), sinks}}
	}
	b := g.b
	g.mod = p.mod
	g.text = b.Input("refined", dtype.F32, tensor.MustShape(h3Hidden, uint64(p.text)))
	g.latent = b.Input("video", dtype.F32, tensor.MustShape(h3Features, uint64(p.video)))
	g.audio = b.Input("audio", dtype.F32, tensor.MustShape(h3AudioChannels, uint64(p.audio)))
	// BaseModel casts the sampler's streams to BF16 and leaves the pinned references in F32.
	video, audio := g.round(g.latent), g.round(g.audio)
	pictures, sounds := uint64(len(p.refs)/h3Features), uint64(len(p.sounds)/h3AudioChannels)
	if pictures > 0 {
		g.refs = b.Input("pictures", dtype.F32, tensor.MustShape(h3Features, pictures))
		video = b.Concat(g.refs, video, 1)
	}
	if sounds > 0 {
		g.sounds = b.Input("sounds", dtype.F32, tensor.MustShape(h3AudioChannels, sounds))
		audio = b.Concat(g.sounds, audio, 1)
	}
	g.time = b.Input("time", dtype.F32, tensor.MustShape(h3TimeWidth, h3AVClocks))
	g.unit = b.Input("unit", dtype.F32, tensor.MustShape(1))
	g.rope = b.Input("rotation", dtype.F32, tensor.MustShape(96, 1, g.sequence))
	rotation := g.round(g.rope)
	g.sine, g.cosine = g.part(rotation, 0, 48), g.part(rotation, 48, 48)
	dense := g.dense
	video = g.round(dense("video_patch_proj", video, h3Hidden))
	audio = g.round(dense("audio_patch_proj", audio, h3Hidden))
	x := g.text
	for _, run := range p.runs() {
		// A shot without a guide, a reference picture or a sound has no rows of it, and a slice has no zero dimension.
		if run.rows > 0 {
			stream := video
			if run.audio {
				stream = audio
			}
			x = b.Concat(x, b.FlatSlice(stream, uint64(run.start)*h3Hidden, h3Hidden, uint64(run.rows)), 1)
		}
	}
	for i := range h3Layers {
		x = g.block(fmt.Sprintf("blocks.%d.", i), x)
	}
	audioRows := uint64(p.audio)
	if p.driving != nil {
		audioRows = 0
	}
	g.avHeads(x, g.sequence-uint64(p.video), uint64(p.video), audioRows)
	return g, b.Err()
}

// Each target stream takes its own clock's shift and scale and its own head, all in F32.
func (g *h3Graph) avHeads(x *tensor.Tensor, videoStart, videoRows, audioRows uint64) {
	b, dense := g.b, g.dense
	m := dense("final_layer.adaln_proj.linear", g.time, 2*h3Hidden)
	weight := g.round(g.bind.Input("final_layer.norm.weight", h3Hidden))
	head := func(name string, start, rows, clock, out uint64) *tensor.Tensor {
		h := g.weighted(b.FlatSlice(x, start*h3Hidden, h3Hidden, rows), weight)
		shift, scale := b.FlatSlice(m, clock*2*h3Hidden, h3Hidden), b.FlatSlice(m, (clock*2+1)*h3Hidden, h3Hidden)
		h = b.Add(b.Multiply(h, b.Add(scale, g.unit)), shift)
		return b.Scale(g.round(dense("final_layer."+name, h, out)), -1)
	}
	if audioRows > 0 {
		g.audioOut = head("audio_out", videoStart-audioRows, audioRows, h3AudioClock, h3AudioChannels)
	}
	g.output = head("video_out", videoStart, videoRows, h3VideoClock, h3Features)
}

// H3AV is the audio-video transformer of an int8 ConvRot checkpoint, resident on the card for one sampling run.
type H3AV struct {
	session *graphruntime.ResidentSession
	// dense attends to every key; routed, where the request asks for it and the clip is long enough, is the same
	// transformer over the same weights attending through routed key blocks.
	dense, routed h3AVProgram
	layout        h3AVLayout
	table         []float32
}

// h3AVProgram is one compiled form of the audio-video transformer.
type h3AVProgram struct {
	program *graphruntime.ResidentProgram
	graph   *h3Graph
}

func h3AVTables(source *safetensors.Source) ([]float32, []float32, error) {
	curve := source.Tensors["adaln_t_table"]
	if curve.DType != "F32" || len(curve.Shape) != 2 || curve.Shape[0] < 2 || curve.Shape[1] != h3TimeWidth || !slices.Equal(source.Tensors["rope.inv_freq"].Shape, []uint64{16}) {
		return nil, nil, errors.New("H3 AV: the checkpoint holds no time curve or rotary frequencies")
	}
	table, err := safetensors.ReadF32(curve)
	if err != nil {
		return nil, nil, err
	}
	freq, err := safetensors.ReadF32(source.Tensors["rope.inv_freq"])
	return table, freq, err
}

// OpenH3AV refines the request's text once and places the transformer with its references bound.
func OpenH3AV(ctx context.Context, path string, r H3AVRequest) (d *H3AV, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	if !checked.AllFinite32(r.Hidden) {
		return nil, errors.New("H3 AV: nonfinite text states")
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	table, freq, err := h3AVTables(source)
	if err != nil {
		return nil, err
	}
	layout, err := packH3AV(r, freq)
	if err != nil {
		return nil, err
	}
	refiner := newH3Graph(layout.text, dtype.F32)
	refiner.convRot = true
	if _, err = refiner.refiner(); err != nil {
		return nil, err
	}
	forms := []*h3Graph{nil}
	if len(layout.mod) >= h3RoutedRows {
		forms = append(forms, nil)
	}
	for i := range forms {
		if forms[i], err = compileH3AV(layout, i > 0); err != nil {
			return nil, err
		}
	}
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, session.Close())
		}
	}()
	text, err := refiner.load(ctx, session, "H3 AV text refiner", path, source, map[*tensor.Tensor][]float32{refiner.text: r.Hidden}, refiner.output)
	if err != nil {
		return nil, err
	}
	refined, err := session.Execute(ctx, text, nil)
	if err != nil {
		return nil, err
	}
	if err = session.Release(text); err != nil {
		return nil, err
	}
	d = &H3AV{session: session, layout: layout, table: table}
	// The forms load under one label from one file, so the session holds their weights and references once.
	for i, g := range forms {
		static := map[*tensor.Tensor][]float32{g.text: refined[refiner.output].Data, g.rope: layout.rope, g.unit: {1}}
		if g.refs != nil {
			static[g.refs] = layout.refs
		}
		if g.sounds != nil {
			static[g.sounds] = layout.sounds
		}
		outputs := []*tensor.Tensor{g.output}
		if layout.driving != nil {
			static[g.audio] = layout.driving
		} else {
			outputs = append(outputs, g.audioOut)
		}
		program, err := g.load(ctx, session, "H3 AV transformer", path, source, static, outputs...)
		if err != nil {
			return nil, err
		}
		if form := (h3AVProgram{program: program, graph: g}); i == 0 {
			d.dense = form
		} else {
			d.routed = form
		}
	}
	return d, nil
}

// Close releases the transformer and its session.
func (d *H3AV) Close() error {
	return d.session.Close()
}

// Do runs operation on the transformer's card, between its velocities: a sampler draws its noise there.
func (d *H3AV) Do(ctx context.Context, operation func(*device.State) error) error {
	return d.session.Do(ctx, operation)
}

// audioSigma is the audio stream's noise level at the video stream's: the level taken back to the unshifted grid
// and bent again by the audio shift, each operation rounded to float32 as torch rounds it.
func audioSigma(sigma float32) float32 {
	base := sigma / float32(H3VideoShift+float32(sigma*(1-H3VideoShift)))
	return float32(H3AudioShift*base) / float32(1+float32((H3AudioShift-1)*base))
}

// HoldSound restores the opening on the sampler’s audio schedule after each prediction.
func (d *H3AV) HoldSound(audio []float32) {
	d.layout.opening.Hold(audio, float32(H3VideoShift)/H3AudioShift)
}

// Velocity predicts both streams' velocities at the sampler's sigma. video is planar [24,frames,height,width]. audio
// is planar [32,2,ticks] as the sampler carries it, scaled by H3VideoShift/H3AudioShift onto the video schedule, and
// its velocity is that carried value's. With DrivingAudio the waveform stays bound and both audio slices are empty.
func (d *H3AV) Velocity(ctx context.Context, video, audio []float32, sigma float32) ([]float32, []float32, error) {
	if d.layout.driving != nil && len(audio) == 0 && sigma > 0 && sigma <= 1 {
		return d.streams(ctx, video, nil, sigma)
	}
	if d.layout.driving != nil || !(sigma > 0 && sigma <= 1) || len(audio) != d.layout.audio*h3AudioChannels || !checked.AllFinite32(audio) {
		return nil, nil, errors.New("H3 AV: invalid audio latent or noise level")
	}
	// The model reads sigma back from the sampler's timestep, and undoes the carried scale in BF16.
	const millis = 1000
	sv := max(float32(sigma*millis)/millis, 1e-6)
	sa := audioSigma(sv)
	carry := dtype.RoundBF16(sa / sv)
	own := make([]float32, len(audio))
	for i, v := range audio {
		own[i] = dtype.RoundBF16(dtype.RoundBF16(v) * carry)
	}
	d.layout.opening.Hold(own, 1)
	dv, da, err := d.streams(ctx, video, own, sv)
	if err != nil {
		return nil, nil, err
	}
	// d(carried)/d(sigma) from the stream's own velocity, each product and the sum rounded to BF16.
	const scale = float32(H3VideoShift) / H3AudioShift
	gain := dtype.RoundBF16(1 + float32((scale-1)*sa))
	for i, v := range da {
		da[i] = dtype.RoundBF16(dtype.RoundBF16((1-scale)*own[i]) + dtype.RoundBF16(gain*v))
	}
	return dv, da, nil
}

// streams is the network itself: each stream's own latent in, its own velocity out, at the video stream's sigma.
func (d *H3AV) streams(ctx context.Context, video, audio []float32, sigma float32) ([]float32, []float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	form, p := d.dense, d.layout
	// The node attends densely above its start's noise level on the video stream's schedule.
	if d.routed.program != nil && float64(sigma) <= sampling.PercentToFlowSigma(H3VideoShift, h3RoutedFrom) {
		form = d.routed
	}
	g := form.graph
	if len(video) != p.video*h3Features || !checked.AllFinite32(video) {
		return nil, nil, errors.New("H3 AV: invalid video latent")
	}
	// Frames share the height axis: their boundaries fall on whole patches.
	rows, gh, gw, err := media.PackPlanar(video, h3Channels, p.video/p.gridW*h3Patch, p.gridW*h3Patch, h3Patch, media.PatchChannelsFirst)
	if err != nil {
		return nil, nil, err
	}
	tv, ta := 1-sigma, 1-audioSigma(sigma)
	inputs := map[*tensor.Tensor]reference.Value{
		g.latent: {Shape: g.latent.Shape, Data: rows},
		g.time:   {Shape: g.time.Shape, Data: h3TimeRows(d.table, tv, ta, max(tv, h3Augment), max(ta, h3SoundTime))},
	}
	if p.driving == nil {
		inputs[g.audio] = reference.Value{Shape: g.audio.Shape, Data: packH3Audio(audio)}
	}
	out, err := d.session.Execute(ctx, form.program, inputs)
	if err != nil {
		return nil, nil, err
	}
	dv, da := out[g.output].Data, out[g.audioOut].Data
	if !checked.AllFinite32(dv) || !checked.AllFinite32(da) {
		return nil, nil, errors.New("H3 AV: nonfinite velocity")
	}
	planar, err := media.UnpackPlanar(slices.Clone(dv), h3Channels, gh, gw, h3Patch, media.PatchChannelsFirst)
	return planar, unpackH3Audio(da), err
}
