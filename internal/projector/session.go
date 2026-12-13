package projector

import (
	"context"
	"errors"
	"fmt"
	"image"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
)

// Prompt callbacks: compiled once per session.
type imagesPromptFunc func(context.Context, modelapi.ImageTokenizer, []image.Image, []string, modelapi.PromptOptions) (modelapi.MultimodalPrompt, error)
type videoPromptFunc func(context.Context, modelapi.ImageTokenizer, []image.Image, string, string, float64, bool) (modelapi.MultimodalPrompt, error)
type audioPromptFunc func(context.Context, modelapi.ImageTokenizer, []float32, string, string) (modelapi.MultimodalPrompt, error)
type mediaHistoryPromptFunc func(context.Context, modelapi.ImageTokenizer, []modelapi.MediaInput, []string) (modelapi.MultimodalPrompt, error)

type promptDispatch struct {
	images          imagesPromptFunc
	video           videoPromptFunc
	audio           audioPromptFunc
	audioSampleRate func() (int, error)
	media           mediaHistoryPromptFunc
}

type compiledSession struct {
	source       Projector
	prompt       promptDispatch
	capabilities modelapi.ProjectorCapabilities
}

// NewSession compiles prompt dispatch: a kind of prompt its source compiled no builder for is refused when asked for,
// and its capabilities say so.
func NewSession(source Projector) (modelapi.ProjectorSession, error) {
	if source == nil {
		return nil, errors.New("projector: session source is nil")
	}
	prompt := source.compiledPrompt()
	session := &compiledSession{source: source, prompt: prompt, capabilities: modelapi.ProjectorCapabilities{
		Image: prompt.images != nil, MultiImage: prompt.images != nil,
		Video: prompt.video != nil, Audio: prompt.audio != nil, MediaHistory: prompt.media != nil,
	}}
	if prompt.images == nil {
		session.prompt.images = func(context.Context, modelapi.ImageTokenizer, []image.Image, []string, modelapi.PromptOptions) (modelapi.MultimodalPrompt, error) {
			return modelapi.MultimodalPrompt{}, unbuilt("image")
		}
	}
	if prompt.video == nil {
		session.prompt.video = func(context.Context, modelapi.ImageTokenizer, []image.Image, string, string, float64, bool) (modelapi.MultimodalPrompt, error) {
			return modelapi.MultimodalPrompt{}, unbuilt("video")
		}
	}
	if prompt.audio == nil {
		session.prompt.audio = func(context.Context, modelapi.ImageTokenizer, []float32, string, string) (modelapi.MultimodalPrompt, error) {
			return modelapi.MultimodalPrompt{}, unbuilt("audio")
		}
	}
	if prompt.audioSampleRate == nil {
		session.prompt.audioSampleRate = func() (int, error) { return 0, unbuilt("audio") }
	}
	if prompt.media == nil {
		session.prompt.media = func(context.Context, modelapi.ImageTokenizer, []modelapi.MediaInput, []string) (modelapi.MultimodalPrompt, error) {
			return modelapi.MultimodalPrompt{}, unbuilt("media history")
		}
	}
	return session, nil
}

// unbuilt refuses a prompt of a kind a session compiled no builder for.
func unbuilt(kind string) error {
	return fmt.Errorf("projector: session does not build %s prompts", kind)
}

// OpenSession: open a projector artifact and compile its prompt session.
func OpenSession(ctx context.Context, path string, options OpenOptions) (modelapi.ProjectorSession, error) {
	opened, err := OpenAs[Projector](ctx, path, options)
	if err != nil {
		return nil, err
	}
	return NewSession(opened)
}

// OpenActiveSession: OpenActiveAs admission followed by session compilation.
func OpenActiveSession(
	ctx context.Context,
	store artifact.Reader,
	modelID artifact.ID,
	path string,
	options OpenOptions,
) (modelapi.ProjectorSession, error) {
	opened, err := openActiveAs[Projector](ctx, store, modelID, path, options)
	if err != nil {
		return nil, err
	}
	return NewSession(opened)
}

func (s *compiledSession) Capabilities() modelapi.ProjectorCapabilities { return s.capabilities }

func (s *compiledSession) Close() error { return s.source.Close() }

// DeviceMemoryStats observes the session's own allocations. With resetPeak,
// the returned observation ends the preceding window and a new window starts
// at the current live bytes. Host-only and closed sessions return an error.
func (s *compiledSession) DeviceMemoryStats(ctx context.Context, resetPeak bool) (devicestats.MemoryStats, error) {
	if s == nil {
		return devicestats.MemoryStats{}, errors.New("projector: session allocation accounting is unavailable")
	}
	owner, ok := s.source.(interface {
		deviceMemoryStats(context.Context, bool) (devicestats.MemoryStats, error)
	})
	if !ok {
		return devicestats.MemoryStats{}, errors.New("projector: source allocation accounting is unavailable")
	}
	return owner.deviceMemoryStats(ctx, resetPeak)
}

func (s *compiledSession) BuildImagePrompt(
	ctx context.Context,
	tokenizer modelapi.ImageTokenizer,
	source image.Image,
	beforeImage, afterImage string,
	thinking bool,
) (modelapi.MultimodalPrompt, error) {
	return s.prompt.images(
		ctx, tokenizer, []image.Image{source},
		[]string{beforeImage, afterImage}, modelapi.PromptOptions{Thinking: thinking},
	)
}

func (s *compiledSession) BuildImagesPrompt(
	ctx context.Context,
	tokenizer modelapi.ImageTokenizer,
	sources []image.Image,
	text []string,
	options modelapi.PromptOptions,
) (modelapi.MultimodalPrompt, error) {
	return s.prompt.images(ctx, tokenizer, sources, text, options)
}

func (s *compiledSession) BuildVideoPrompt(
	ctx context.Context,
	tokenizer modelapi.ImageTokenizer,
	frames []image.Image,
	beforeVideo, afterVideo string,
	fps float64,
	thinking bool,
) (modelapi.MultimodalPrompt, error) {
	return s.prompt.video(ctx, tokenizer, frames, beforeVideo, afterVideo, fps, thinking)
}

func (s *compiledSession) BuildAudioPrompt(
	ctx context.Context,
	tokenizer modelapi.ImageTokenizer,
	samples []float32,
	beforeAudio, afterAudio string,
) (modelapi.MultimodalPrompt, error) {
	return s.prompt.audio(ctx, tokenizer, samples, beforeAudio, afterAudio)
}

func (s *compiledSession) audioInputSampleRate() (int, error) {
	return s.prompt.audioSampleRate()
}

// AudioSampleRate returns the artifact-declared rate for a compiled session.
func AudioSampleRate(session modelapi.ProjectorSession) (int, error) {
	provider, ok := session.(interface{ audioInputSampleRate() (int, error) })
	if !ok {
		return 0, errors.New("projector: session has no audio sample-rate contract")
	}
	return provider.audioInputSampleRate()
}

func (s *compiledSession) BuildMediaHistoryPrompt(
	ctx context.Context,
	tokenizer modelapi.ImageTokenizer,
	media []modelapi.MediaInput,
	text []string,
) (modelapi.MultimodalPrompt, error) {
	return s.prompt.media(ctx, tokenizer, media, text)
}
