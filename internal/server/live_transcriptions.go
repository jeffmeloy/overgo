package server

import (
	"context"
	"errors"
	"net/http"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechrecognition"
	"overgo/internal/workflowruntime"
)

// liveTranscriptionRequest is one chunk of sound a page recorded, sent as it was recorded: the transcription
// model, the chunk, which names its stored sound, and from the second chunk on the stream's source and the
// checkpoint the chunk before answered with.
type liveTranscriptionRequest struct {
	Model  string                           `json:"model"`
	Source *recipecontract.AudioReference   `json:"source,omitzero"`
	Resume artifact.ID                      `json:"resume,omitzero"`
	Chunk  workflowruntime.AudioStreamChunk `json:"chunk"`
}

// liveTranscriptionAnswer is the words the chunk added, and what the next chunk's request carries: the stream's
// source and the checkpoint to resume from.
type liveTranscriptionAnswer struct {
	Text       string                        `json:"text"`
	Final      bool                          `json:"final"`
	Source     recipecontract.AudioReference `json:"source"`
	Checkpoint artifact.ID                   `json:"checkpoint"`
}

// errNoLiveStream says a model's stream could not be opened for a chunk: the recipe has no stream of its own, or
// its model cannot be leased now. The route answers it as an operation the server does not support, and a page
// then transcribes the whole recording once it ends, as it did before.
var errNoLiveStream = errors.New("live transcription: the model's stream is unavailable")

// liveTranscription answers POST /v1/audio/transcriptions/live. The streaming route beside it holds one stream
// open over a connection that carries sound one way and words the other, which a page cannot hold, and takes a
// source and a policy only a caller that writes to the store can make. Each of that route's answers carries a
// checkpoint a later stream resumes from, and this route is that resumption a chunk at a time: the first chunk's
// request has the server make the stream's source and policy, and each later one names the source and the
// checkpoint before it. Every request opens the stream, gives it the one chunk and closes it, so nothing of a
// page that went away stays held.
func (h *Handler) liveTranscription(response http.ResponseWriter, request *http.Request) {
	if h.config.Workflows == nil || h.repository == nil {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "transcription workspace is unavailable")
		return
	}
	var input liveTranscriptionRequest
	if !h.decodeBoundedJSON(response, request, &input) {
		return
	}
	capabilities, err := h.config.Workflows.WorkflowCapabilities(request.Context(), workflowGeneration)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	capability, err := h.selectNativeWorkflowCapability(capabilities, recipe.TaskTranscription, input.Model)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	if capability.liveTranscription == nil {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "selected recipe has no native audio stream")
		return
	}
	answer, err := capability.liveTranscription(request.Context(), input)
	switch {
	case errors.Is(err, errNoLiveStream):
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, err.Error())
	case err != nil:
		writeInvalidRequest(response, err)
	default:
		writeJSON(response, http.StatusOK, answer)
	}
}

// liveChunk transcribes one chunk of a page's live stream. A request that names no source starts a stream: its
// source is the chunk's own stored sound, which names the stream and is read as that chunk only, and its policy is
// the model's decoded format with the workspace's bound on a recording as the bound on a chunk. The policy's
// content is the same for every stream of the model, so publishing it again changes nothing.
func (workspace *TranscriptionWorkspace) liveChunk(ctx context.Context, input liveTranscriptionRequest) (liveTranscriptionAnswer, error) {
	var answer liveTranscriptionAnswer
	source := input.Source
	if source == nil {
		if !input.Chunk.Audio.Valid() || input.Resume.Valid() {
			return answer, errors.New("live transcription: a stream starts with a chunk of stored sound and no checkpoint")
		}
		policy := workflowruntime.AudioStreamPolicy{Model: workspace.program.Definition().Model, Format: workspace.audio.Format, MaxChunkSamples: workspace.audio.MaximumSamples}
		batch, err := policy.Batch("transcription-live/policy/" + policy.Model.String())
		if err != nil {
			return answer, err
		}
		if _, err := artifact.Publish(ctx, workspace.store, batch); err != nil {
			return answer, err
		}
		source = &recipecontract.AudioReference{Audio: input.Chunk.Audio, Profile: batch.Contents[0].Descriptor.ID}
	}
	// A source or a checkpoint the store does not hold as the request names it is the request's fault, and is told
	// apart here from a stream that cannot be opened, which opening alone would not say.
	if _, err := workflowruntime.LoadAudioStream(ctx, workspace.store, *source, input.Resume); err != nil {
		return answer, err
	}
	stream, err := workspace.openTranscriptionStream(ctx, speechrecognition.StreamRequest{Source: *source, Resume: input.Resume})
	if err != nil {
		return answer, errors.Join(errNoLiveStream, err)
	}
	event, err := stream.process(ctx, input.Chunk)
	if err = errors.Join(err, stream.session.Close(context.WithoutCancel(ctx))); err != nil {
		return answer, err
	}
	return liveTranscriptionAnswer{Text: event.Transcript.Text, Final: event.Transcript.Final, Source: *source, Checkpoint: event.Checkpoint}, nil
}
