package server

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strconv"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/runrecord"
)

type avatarSessions struct {
	mu     sync.Mutex
	active map[string]*avatarSession
}

// Each session has one writer. Replacing a waiting request releases it
// immediately, even if the previous renderer is still cleaning up.
type avatarSession struct {
	cancel context.CancelFunc
	writer chan struct{}
	users  int
}

func (s *avatarSessions) begin(parent context.Context, session string, limit int) (context.Context, func()) {
	s.mu.Lock()
	slot := s.active[session]
	if slot == nil {
		if len(s.active) >= limit {
			s.mu.Unlock()
			return nil, nil
		}
		if s.active == nil {
			s.active = make(map[string]*avatarSession)
		}
		slot = &avatarSession{writer: make(chan struct{}, 1)}
		s.active[session] = slot
	} else {
		slot.cancel()
	}
	ctx, cancel := context.WithCancel(parent)
	slot.cancel = cancel
	slot.users++
	s.mu.Unlock()
	held := false
	select {
	case slot.writer <- struct{}{}:
		held = true
	case <-ctx.Done():
	}
	return ctx, func() {
		cancel()
		if held {
			<-slot.writer
		}
		s.mu.Lock()
		slot.users--
		if slot.users == 0 {
			delete(s.active, session)
		}
		s.mu.Unlock()
	}
}

type avatarInput struct {
	Speech     *avatarSpeechInput `json:"speech"`
	live       *avatarSpeech
	Session    string      `json:"session_id"`
	Record     bool        `json:"record"`
	Portrait   artifact.ID `json:"reference_1"`
	Audio      artifact.ID `json:"driving_audio"`
	Microphone []byte      `json:"microphone_wav"`
	Prompt     string      `json:"prompt"`
	Motion     string      `json:"motion"`
	Width      int         `json:"width"`
	Height     int         `json:"height"`
	Seed       int64       `json:"seed"`
}

type avatarEncoder interface {
	EncodeAvatar(ctx context.Context, fps, height, width int, stream func(func(media.AvatarFrame) error) error) ([]byte, error)
}

type avatarTurn struct {
	live    *avatarSpeech
	record  bool
	request media.AvatarRequest
	plan    media.AvatarClock
	sources []artifact.ID
	stream  *sseEmitter
}

func (in avatarInput) prepare(ctx context.Context, store artifact.Reader, renderer media.AvatarRenderer) (*avatarTurn, error) {
	picture, err := artifact.RequireTypedContent(ctx, store, in.Portrait)
	if err != nil {
		return nil, fmt.Errorf("reference_1: %w", err)
	}
	images, err := decodeMultimodalImages([][]byte{picture.Data})
	if err != nil {
		return nil, fmt.Errorf("reference_1: %w", err)
	}
	sources := []artifact.ID{in.Portrait}
	data := in.Microphone
	if in.Audio.Valid() {
		line, err := artifact.RequireTypedContent(ctx, store, in.Audio)
		if err != nil {
			return nil, fmt.Errorf("driving_audio: %w", err)
		}
		data = line.Data
		sources = append(sources, in.Audio)
	}
	if len(data) > maxMediaBytes {
		return nil, errors.New("driving_audio exceeds the media limit")
	}
	var audio media.DecodedAudio
	if in.live != nil {
		audio, err = in.live.read(ctx)
	} else {
		audio, _, err = media.DecodeAudio(ctx, data, 4*uint64(len(data)))
	}
	if err != nil {
		return nil, fmt.Errorf("driving_audio: %w", err)
	}
	request := media.AvatarRequest{Portrait: images[0], DrivingAudio: audio, Prompt: in.Prompt, Motion: in.Motion, Width: in.Width, Height: in.Height, Seed: in.Seed}
	if in.live != nil {
		request.NextSpeech = func(ctx context.Context) ([]float32, error) {
			block, err := in.live.read(ctx)
			return block.Samples, err
		}
	}
	plan, err := renderer.Plan(request)
	if err != nil {
		return nil, err
	}
	return &avatarTurn{live: in.live, record: in.Record, request: request, plan: plan, sources: sources}, nil
}

// The created event declares the clock. Each frame carries a single RGB24
// picture and its interleaved PCM. sample_start is the presentation timestamp
// in samples per channel. sample_end is exclusive, including on a short tail.
type avatarTimeline struct {
	Turn       artifact.ID `json:"turn_id"`
	Width      int         `json:"width"`
	Height     int         `json:"height"`
	FPS        int         `json:"fps"`
	Frames     int         `json:"frames"`
	SampleRate int         `json:"sample_rate"`
	Channels   int         `json:"channels"`
	Samples    int         `json:"samples"`
}

func (t *avatarTurn) serve(ctx context.Context, w http.ResponseWriter, id artifact.ID, store artifact.Repository, c WorkflowCapability) (operation.Completion, error) {
	if err := ctx.Err(); err != nil {
		return operation.Completion{}, err
	}
	defer interruptResponseWrite(ctx, w)()
	w.Header().Set("X-Overgo-Operation", id.String())
	flusher, ok := beginSSE(w)
	if !ok {
		return operation.Completion{}, errors.New("live video requires a streaming response")
	}
	t.stream = newSSEEmitter(ctx, w, flusher)
	r, p := t.request, t.plan
	clock := avatarTimeline{id, r.Width, r.Height, p.FPS, p.VisibleFrames, p.SampleRate, int(r.DrivingAudio.Format.Channels), p.Samples}
	if t.live != nil {
		t.stream.named("pending", clock)
	} else {
		t.stream.named("created", clock)
	}
	if err := t.stream.stopped(); err != nil {
		return operation.Completion{}, err
	}
	frames := newAvatarFrames(t, clock)
	err := frames.render(ctx, c, clock)
	if err == nil {
		err = ctx.Err()
	}
	if err == nil && t.live != nil {
		err = errors.New("live video ended before speech completion")
	}
	p = t.plan
	clock.Samples, clock.Frames = p.Samples, p.VisibleFrames
	if err == nil && frames.next != p.VisibleFrames {
		err = fmt.Errorf("live video ended after %d of %d frames", frames.next, p.VisibleFrames)
	}
	if err != nil {
		return failWorkflow(ctx, store, c.Recipe, t.sources, "avatar_stream_failed", err)
	}
	// Keep only the delivery receipt. Recording a take is a client decision.
	receipt, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.avatar-stream.v1"}, clock)
	if err != nil {
		return operation.Completion{}, err
	}
	run, err := runrecord.NewRun(c.Recipe, runrecord.OutcomeSucceeded, t.sources, []artifact.ID{receipt.Descriptor.ID}, "")
	if err != nil {
		return operation.Completion{}, err
	}
	batch, err := run.Batch("workflow/run/" + run.ID.String())
	if err != nil {
		return operation.Completion{}, err
	}
	batch.Contents = append(batch.Contents, receipt)
	if _, err = artifact.Publish(ctx, store, batch); err != nil {
		return operation.Completion{}, err
	}
	return operation.Completion{Run: run.ID, Outputs: run.Outputs}, nil
}

// Reuse one conversion buffer and one event. The synchronous HTTP write
// and flush finish before the renderer may reclaim the borrowed RGB.
type avatarFrames struct {
	turn           *avatarTurn
	channels, next int
	raw, event     []byte
	prefix         int
}

func newAvatarFrames(t *avatarTurn, clock avatarTimeline) *avatarFrames {
	pixels := clock.Width * clock.Height * media.RGBChannels
	audio := ((clock.SampleRate + clock.FPS - 1) / clock.FPS) * clock.Channels * 4
	prefix := `event: frame` + "\n" + `data: {"turn_id":"` + clock.Turn.String() + `","index":`
	event := make([]byte, 0, len(prefix)+len(`,"sample_start":,"sample_end":,"rgb24":"","pcm_f32le":""}`)+3*20+2+base64.StdEncoding.EncodedLen(pixels)+base64.StdEncoding.EncodedLen(audio))
	return &avatarFrames{turn: t, channels: clock.Channels, raw: make([]byte, max(pixels, audio)), event: append(event, prefix...), prefix: len(prefix)}
}

func (f *avatarFrames) send(frame media.AvatarFrame) error {
	t := f.turn
	if err := t.stream.stopped(); err != nil {
		return err
	}
	if t.live != nil {
		if len(frame.Speech)%f.channels != 0 || len(frame.Speech) < len(t.request.DrivingAudio.Samples) || len(frame.Speech)/f.channels > t.plan.Samples {
			return errors.New("live video: invalid speech prefix")
		}
		t.request.DrivingAudio.Samples = frame.Speech
		if frame.Final {
			// Check the actual handoff, including the last partial block, before
			// crediting the stored waveform as the source of the finished turn.
			select {
			case <-t.live.done:
				if t.live.err != nil {
					return t.live.err
				}
				if !slices.Equal(frame.Speech, t.live.recording) {
					return errors.New("live video: wrong final speech")
				}
			default:
				return errors.New("live video: premature speech completion")
			}
			t.sources = append(t.sources, t.live.sound)
			t.live = nil
			t.plan.Samples = len(frame.Speech) / f.channels
			t.plan.VisibleFrames = (t.plan.Samples*t.plan.FPS + t.plan.SampleRate - 1) / t.plan.SampleRate
			t.stream.named("duration", struct {
				Samples int `json:"samples"`
				Frames  int `json:"frames"`
			}{t.plan.Samples, t.plan.VisibleFrames})
		}
	}
	if frame.SampleEnd > len(t.request.DrivingAudio.Samples)/f.channels {
		return errors.New("live video: frame exceeded speech prefix")
	}
	if frame.Index != f.next || f.next >= t.plan.VisibleFrames || frame.SampleStart != t.plan.SampleAt(f.next) || frame.SampleEnd != t.plan.SampleAt(f.next+1) {
		return fmt.Errorf("live video: invalid frame %d at samples [%d,%d), expected frame %d at [%d,%d)", frame.Index, frame.SampleStart, frame.SampleEnd, f.next, t.plan.SampleAt(f.next), t.plan.SampleAt(f.next+1))
	}
	r := t.request
	rgb := f.raw[:r.Width*r.Height*media.RGBChannels]
	if err := media.EncodePlanarRGB8Into(rgb, frame.RGB, r.Height, r.Width, media.SignedUnitF32ToU8); err != nil {
		return err
	}
	data := strconv.AppendInt(f.event[:f.prefix], int64(frame.Index), 10)
	data = append(data, `,"sample_start":`...)
	data = strconv.AppendInt(data, int64(frame.SampleStart), 10)
	data = append(data, `,"sample_end":`...)
	data = strconv.AppendInt(data, int64(frame.SampleEnd), 10)
	data = append(data, `,"rgb24":"`...)
	data = base64.StdEncoding.AppendEncode(data, rgb)
	data = append(data, `","pcm_f32le":"`...)
	pcm := f.raw[:0]
	for _, v := range r.DrivingAudio.Samples[frame.SampleStart*f.channels : frame.SampleEnd*f.channels] {
		pcm = binary.LittleEndian.AppendUint32(pcm, math.Float32bits(v))
	}
	data = base64.StdEncoding.AppendEncode(data, pcm)
	f.event = append(data, "\"}\n\n"...)
	if err := t.stream.stopped(); err != nil {
		return err
	}
	t.stream.send(f.event)
	if err := t.stream.stopped(); err != nil {
		return err
	}
	f.next++
	return nil
}

// Only an armed rehearsal encodes pictures. Return the temporary silent
// clip to the caller, who can discard it or insert it alongside the
// original speech. No second draw, microphone mix or wall-clock recapture.
func (f *avatarFrames) render(ctx context.Context, c WorkflowCapability, clock avatarTimeline) error {
	r := f.turn.request
	if !f.turn.record {
		return c.avatar.Stream(ctx, c.directory, r, f.send)
	}
	if c.encoder == nil {
		return errors.New("the video recipe cannot record a rehearsal")
	}
	clip, err := c.encoder.EncodeAvatar(ctx, clock.FPS, r.Height, r.Width, func(encode func(media.AvatarFrame) error) error {
		return c.avatar.Stream(ctx, c.directory, r, func(frame media.AvatarFrame) error {
			if err := f.send(frame); err != nil {
				return err
			}
			return encode(frame)
		})
	})
	if err != nil {
		return err
	}
	if f.next == clock.Frames && ctx.Err() == nil {
		f.turn.stream.named("take", struct {
			Turn artifact.ID `json:"turn_id"`
			MP4  []byte      `json:"mp4"`
		}{clock.Turn, clip})
	}
	return f.turn.stream.stopped()
}
