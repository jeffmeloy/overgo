package vitencoder

import (
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/workflowruntime"
)

var embeddingContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.image-embedding-output.v1"}

// Embedding is the pooled image vector, distinct from a forecast with the same JSON shape.
type Embedding []float32

// Content publishes the same artifact from the recipe stage and the generation workspace.
func (e Embedding) Content() (artifact.Content, error) {
	return artifact.JSONContent(embeddingContract, e)
}

// EmbeddingRequest is one encoded image, PNG or JPEG.
type EmbeddingRequest struct {
	Image []byte `json:"image"`
}

// ValidateEmbeddingRequest refuses a request without an image before any
// model is loaded.
func ValidateEmbeddingRequest(request EmbeddingRequest) error {
	if len(request.Image) == 0 {
		return errors.New("vitencoder: embedding requires an encoded image")
	}
	return nil
}

// RegisterRuntime binds one loaded encoder to its embedding stage.
func RegisterRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, encoder *Encoder) error {
	if encoder == nil {
		return errors.New("vitencoder: incomplete runtime binding")
	}
	return workflowruntime.RegisterScalarStage(
		runtime, modelrecipe.ModuleEmbedImage, modelID,
		func(request EmbeddingRequest) (Embedding, error) {
			if err := ValidateEmbeddingRequest(request); err != nil {
				return nil, err
			}
			return encoder.Embed(request.Image)
		}, Embedding.Content,
	)
}
