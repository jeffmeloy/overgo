package latentmusic

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/workflowruntime"
)

// Schedule exposes only the measured eight-step shift-three grid.
type Schedule string

const Turbo Schedule = "turbo-8-shift-3"

func (Schedule) Choices() []string { return []string{string(Turbo)} }

func (Schedule) Default() string { return string(Turbo) }

// Request is the single generation input stored for replay and editing.
type Request struct {
	Caption       string   `json:"caption" role:"prompt"`
	Lyrics        string   `json:"lyrics,omitempty"`
	Instrumental  bool     `json:"instrumental,omitempty"`
	Language      string   `json:"vocal_language,omitempty"`
	Duration      int      `json:"duration"`
	Seed          int64    `json:"seed" role:"seed"`
	Schedule      Schedule `json:"schedule,omitempty"`
	BPM           int      `json:"bpm,omitempty"`
	KeyScale      string   `json:"keyscale,omitempty"`
	TimeSignature int      `json:"timesignature,omitempty"`
}

// Fantasi offers songs through three minutes. The reference capture
// covers 30 seconds and the Oobleck decoder produces 48 kHz stereo.
const (
	MaxDuration = 180
	// DefaultDuration is the duration of both pinned reference cases.
	DefaultDuration = 30
	sampleRate      = 48000
	channels        = 2
)

func (r Request) blueprint() (Blueprint, error) {
	if r.Duration < 1 || r.Duration > MaxDuration {
		return Blueprint{}, fmt.Errorf("duration must be 1 to %d seconds", MaxDuration)
	}
	if r.Schedule != "" && r.Schedule != Turbo {
		return Blueprint{}, fmt.Errorf("music schedule must be %s", Turbo)
	}
	if r.Instrumental {
		if strings.TrimSpace(r.Lyrics) != "" || r.Language != "" {
			return Blueprint{}, errors.New("instrumental music cannot specify lyrics or a vocal language")
		}
		r.Lyrics, r.Language = "[Instrumental]", "unknown"
	} else if r.Language == "unknown" || strings.TrimSpace(r.Lyrics) == "[Instrumental]" {
		return Blueprint{}, errors.New("use instrumental for a track without vocals")
	} else if r.Language == "" {
		r.Language = "en"
	}
	// The fixed-metadata planner needs a complete musical brief, even
	// when the caller leaves tempo, key and meter at their neutral defaults.
	if r.BPM == 0 {
		r.BPM = 120
	}
	if r.TimeSignature == 0 {
		r.TimeSignature = 4
	}
	if r.KeyScale == "" {
		r.KeyScale = "C major"
	}
	p := Blueprint{Caption: r.Caption, Lyrics: r.Lyrics, Language: r.Language, Duration: r.Duration, BPM: r.BPM, TimeSignature: r.TimeSignature, KeyScale: r.KeyScale}
	return p, p.validate()
}

func (r Request) Validate() error { _, err := r.blueprint(); return err }

func (Request) SessionKey() (string, error) { return string(Turbo), nil }

// Audio retains the encoded stereo output so replay publishes identical bytes.
type Audio struct{ wav artifact.Content }

func (a Audio) Content() (artifact.Content, error) {
	return a.wav, media.WAVContract.ValidateContent(a.wav, a.wav.Descriptor.ID)
}

func (a *Audio) DecodeContent(c artifact.Content) error {
	if err := media.WAVContract.ValidateContent(c, c.Descriptor.ID); err != nil {
		return err
	}
	decoded, _, err := media.DecodeAudio(context.Background(), c.Data, MaxDuration*channels*sampleRate)
	if err != nil {
		return err
	}
	if decoded.Format.Channels != channels || decoded.Format.SampleRate != sampleRate || len(decoded.Samples) == 0 || len(decoded.Samples)%(channels*sampleRate) != 0 {
		return errors.New("music replay requires whole seconds of 48 kHz stereo")
	}
	a.wav = c
	return nil
}

// Generator shares the device session across four recipe stages. Each
// stage releases its weights before the next stage starts.
type Generator struct {
	root    string
	session *graphruntime.ResidentSession
}

func Open(root string) (*Generator, error) {
	s, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	return &Generator{root, s}, nil
}

func (g *Generator) Close() error { return g.session.Close() }

func (g *Generator) plan(ctx context.Context, r Request) (musicPlan, error) {
	p, err := r.blueprint()
	if err != nil {
		return musicPlan{}, err
	}
	// The instrumental source is silence. No semantic codes are consumed.
	if r.Instrumental {
		return musicPlan{blueprint: p, seed: r.Seed, instrumental: true}, ctx.Err()
	}
	return planTurbo(ctx, g.session, g.root, p, r.Seed, false)
}

func (g *Generator) encode(ctx context.Context, p musicPlan) (turboInput, error) {
	return p.encode(ctx, g.session, g.root)
}

func (g *Generator) denoise(ctx context.Context, in turboInput) ([]float32, error) {
	return in.denoise(ctx, g.session, filepath.Join(g.root, "acestep-v15-turbo"), nil)
}

func (g *Generator) decode(ctx context.Context, latent []float32) (Audio, error) {
	pcm, err := turboStereo(ctx, g.session, g.root, latent)
	if err != nil {
		return Audio{}, err
	}
	data, err := media.EncodePlanarWAVPCM16(pcm, sampleRate, channels)
	if err != nil {
		return Audio{}, err
	}
	wav, err := media.WAVContract.OwnedContentBytes(data)
	return Audio{wav}, err
}

func RegisterRuntime(rt *workflowruntime.Runtime, id artifact.ID, g *Generator) error {
	if g == nil || g.session == nil {
		return errors.New("music session unavailable")
	}
	if err := workflowruntime.RegisterContextStage(rt, modelrecipe.ModuleACEStepPlan, id, g.plan, nil); err != nil {
		return err
	}
	return workflowruntime.RegisterContextPipeline(rt, id, modelrecipe.ModuleACEStepEncode, g.encode, modelrecipe.ModuleACEStepDenoise, g.denoise, modelrecipe.ModuleACEStepDecode, g.decode, Audio.Content)
}
