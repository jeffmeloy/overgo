package modelapi

import (
	"context"
	"fmt"
	"image"

	"overgo/internal/devicestats"
	"overgo/internal/tensor"
	"overgo/internal/tokenizer"
)

// ImageTokenizer tokenizes the text of a media prompt.
type ImageTokenizer interface {
	TokenizeText(string, bool, bool) ([]tokenizer.TokenID, error)
}

// MultimodalPrompt is a projector's prompt: its tokens, the embeddings that replace its media tokens, its deepstack
// streams, positions and attention blocks.
type MultimodalPrompt struct {
	TokenIDs              []tokenizer.TokenID
	Embeddings            []float32
	DeepstackEmbeddings   [][]float32
	EmbeddingWidth        int
	EmbeddingStart        int
	EmbeddingTokenIndices []uint32
	MultiAxisPositions    [tensor.MaxDimensions][]uint32
	AttentionBlocks       []AttentionBlock
	VisualBlocks          []AttentionBlock
}

// PromptOptions are a media prompt's thinking and history switches.
type PromptOptions struct {
	Thinking bool
	History  bool
}

// MediaKind is the kind of a media input.
type MediaKind uint8

const (
	// MediaImage is a picture.
	MediaImage MediaKind = iota + tensor.SingletonExtent
	// MediaAudio is a sound.
	MediaAudio
)

// MediaInput is one media input of a prompt's history: a picture or a sound.
type MediaInput struct {
	Kind  MediaKind
	Image image.Image
	Audio []float32
}

// NewImageMediaInput is a picture's media input.
func NewImageMediaInput(source image.Image) MediaInput {
	return MediaInput{Kind: MediaImage, Image: source}
}

// NewAudioMediaInput is a sound's media input.
func NewAudioMediaInput(samples []float32) MediaInput {
	return MediaInput{Kind: MediaAudio, Audio: samples}
}

// Validate refuses an input whose kind and content disagree: an image without its image or with audio, audio without
// samples or with an image, or a kind no projector reads.
func (input MediaInput) Validate(family string, index int) error {
	switch input.Kind {
	case MediaImage:
		if input.Image == nil {
			return fmt.Errorf("projector: %s image %d is nil", family, index)
		}
		if len(input.Audio) != tensor.FirstOffset {
			return fmt.Errorf("projector: %s image %d contains audio", family, index)
		}
	case MediaAudio:
		if len(input.Audio) == tensor.FirstOffset {
			return fmt.Errorf("projector: %s audio %d is empty", family, index)
		}
		if input.Image != nil {
			return fmt.Errorf("projector: %s audio %d contains an image", family, index)
		}
	default:
		return fmt.Errorf("projector: unsupported %s media kind %d", family, input.Kind)
	}
	return nil
}

// ProjectorCapabilities are the prompts a projector session compiled: pictures, several of them, clips, sound and media
// history.
type ProjectorCapabilities struct {
	Image        bool
	MultiImage   bool
	Video        bool
	Audio        bool
	MediaHistory bool
}

// ProjectorSession is a projector's compiled prompt authority: it builds each media prompt it serves.
type ProjectorSession interface {
	BuildImagePrompt(context.Context, ImageTokenizer, image.Image, string, string, bool) (MultimodalPrompt, error)
	BuildImagesPrompt(context.Context, ImageTokenizer, []image.Image, []string, PromptOptions) (MultimodalPrompt, error)
	BuildVideoPrompt(context.Context, ImageTokenizer, []image.Image, string, string, float64, bool) (MultimodalPrompt, error)
	BuildAudioPrompt(context.Context, ImageTokenizer, []float32, string, string) (MultimodalPrompt, error)
	BuildMediaHistoryPrompt(context.Context, ImageTokenizer, []MediaInput, []string) (MultimodalPrompt, error)
	Capabilities() ProjectorCapabilities
	DeviceMemoryStats(context.Context, bool) (devicestats.MemoryStats, error)
	Close() error
}
