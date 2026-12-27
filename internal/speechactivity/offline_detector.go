package speechactivity

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipecontract"
	"overgo/internal/strictjson"
	"overgo/internal/workflowruntime"
)

// segmentsContract names what a detection request produces: the active spans
// of the recording it carried, as sample intervals with their mean
// probability. The stored-recipe detector publishes the same spans bound to
// source artifacts; a request carries its recording inline, so it has none.
var segmentsContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/activity-segments/v1"}

// DetectionRequest is one whole recording and the bounds it runs within.
// Policy replaces the reviewed boundary policy field by field: a field the
// request names overrides the default, and every other field stays as the
// model's own tools ship it.
type DetectionRequest struct {
	Audio          []byte          `json:"audio"`
	MaximumSamples uint64          `json:"maximum_samples"`
	MemoryBytes    uint64          `json:"memory_bytes"`
	Policy         json.RawMessage `json:"policy,omitzero"`
}

// ValidateDetectionRequest refuses a request that carries no recording or no
// bound, before any model is loaded.
func ValidateDetectionRequest(request DetectionRequest) error {
	if len(request.Audio) == 0 || request.MaximumSamples == 0 || request.MemoryBytes == 0 {
		return errors.New("speech activity: detection requires encoded audio, a sample bound and a host memory ceiling")
	}
	return nil
}

// RecordingRequest is the page form of a detection request (page-voice/hears-stop). It names a stored recording, as
// a question about a picture names a stored picture, and carries no bound: the bounds a page's request runs within
// are the server's (PageMemoryBytes, PageSamples).
type RecordingRequest struct {
	Recording artifact.ID `json:"recording" label:"recording" media:"audio"`
}

const (
	// PageMemoryBytes is the host memory a page's request is detected within, and the most bytes its recording's
	// file may be.
	PageMemoryBytes = 64 << 20
	// PageSamples is the longest recording that fits PageMemoryBytes: the frontend reads at most a quarter as many
	// samples as its ceiling has bytes (frontendReads), sixteen million here, over a quarter of an hour of the sound
	// it reads.
	PageSamples = PageMemoryBytes / 4
)

// CarriedRequest is the request the detector decodes for raw. A page's request, which names a stored recording, is
// given that recording's bytes and the server's bounds. Any other is returned as it came, to be decoded, and refused
// if it is no request, by the detector's own reader.
func CarriedRequest(ctx context.Context, reader artifact.Reader, raw string) (string, error) {
	named, isPage := pageRequest(raw)
	if !isPage {
		return raw, nil
	}
	content, found, err := artifact.ReadContent(ctx, reader, named.Recording)
	if err != nil {
		return "", err
	}
	if !found {
		return "", fmt.Errorf("speech activity: recording %s is absent from the store", named.Recording)
	}
	if !strings.HasPrefix(content.Descriptor.MediaType, "audio/") {
		return "", fmt.Errorf("speech activity: recording %s is %s, not sound", named.Recording, content.Descriptor.MediaType)
	}
	carried, err := json.Marshal(pageDetection(content.Data))
	return string(carried), err
}

func pageDetection(audio []byte) DetectionRequest {
	return DetectionRequest{Audio: audio, MaximumSamples: PageSamples, MemoryBytes: PageMemoryBytes}
}

// pageRequest is the stored recording a page's request names, and whether raw is such a request.
func pageRequest(raw string) (RecordingRequest, bool) {
	var named RecordingRequest
	err := strictjson.DecodeBytes([]byte(raw), &named)
	return named, err == nil && named.Recording.Valid()
}

// OfflineDetector runs whole recordings through a classifier loaded from a
// checkpoint and its reviewed declarations, under a default boundary policy
// that each request may override. It holds no store: the recording arrives
// with the request and the spans leave with the response.
type OfflineDetector struct {
	network     *Network
	frontend    *audiodsp.Frontend
	config      audiodsp.FrontendConfig
	policy      OfflineConfig
	events      EventPolicy
	memoryBytes uint64
}

// NewOfflineDetector binds a checkpoint to its declaration, frontend and
// default policy, and refuses a default that is not a usable operating point
// before any recording arrives.
func NewOfflineDetector(ctx context.Context, checkpoint string, declaration Declaration, frontend audiodsp.FrontendConfig, policy OfflineConfig, events EventPolicy, memoryBytes uint64) (*OfflineDetector, error) {
	if err := events.validate(); err != nil {
		return nil, err
	}
	network, err := loadClassifier(ctx, checkpoint, declaration, frontend, max(1, len(events.Classes)), memoryBytes)
	if err != nil {
		return nil, err
	}
	processor, err := audiodsp.NewFrontend(frontend, memoryBytes)
	if err != nil {
		return nil, err
	}
	if _, err := OfflineDecisions(ctx, nil, policy, memoryBytes); err != nil {
		return nil, err
	}
	return &OfflineDetector{network: network, frontend: processor, config: frontend, policy: policy, events: events, memoryBytes: memoryBytes}, nil
}

// Detect decodes the request's recording and returns its active spans under
// the default policy with the request's overrides applied.
func (d *OfflineDetector) Detect(ctx context.Context, request DetectionRequest) ([]recipecontract.ActivitySegment, error) {
	if err := ValidateDetectionRequest(request); err != nil {
		return nil, err
	}
	policy := d.policy
	if len(request.Policy) != 0 {
		if err := strictjson.DecodeBytes(request.Policy, &policy); err != nil {
			return nil, fmt.Errorf("speech activity: policy override: %w", err)
		}
	}
	if len(d.events.Classes) != 0 {
		return nil, errors.New("speech activity: event probabilities require independent decisions")
	}
	samples, err := d.decode(ctx, request)
	if err != nil {
		return nil, err
	}
	var w DetectionWorkspace
	return offlineSegments(ctx, d.network, d.frontend, d.config, samples, policy, d.memoryBytes, &w)
}

func (d *OfflineDetector) decode(ctx context.Context, request DetectionRequest) ([]float32, error) {
	audio, _, err := media.DecodeAudio(ctx, request.Audio, request.MaximumSamples)
	if err != nil {
		return nil, err
	}
	if !frontendReads(audio, d.config, d.memoryBytes) {
		return nil, fmt.Errorf("speech activity: the recording is %d channels of %s at %d Hz; the frontend reads one channel of float samples at %d Hz within its memory ceiling",
			audio.Format.Channels, audio.Format.Encoding, audio.Format.SampleRate, d.config.SampleRate)
	}
	return audio.Samples, nil
}

// RegisterRuntime binds a loaded detector to the activity stage of one
// model's program, so a capability execution reaches it by the module the
// audio contract declares and by nothing else.
func RegisterRuntime(runtime *workflowruntime.Runtime, modelID artifact.ID, detector *OfflineDetector) error {
	if detector == nil {
		return errors.New("speech activity: incomplete runtime binding")
	}
	return workflowruntime.RegisterContextStage(runtime, modelrecipe.ModuleDetectActivity, modelID,
		func(ctx context.Context, request DetectionRequest) (Detection, error) {
			if err := context.Cause(ctx); err != nil {
				return Detection{}, err
			}
			if len(detector.events.Classes) != 0 {
				events, _, err := detector.DetectEvents(ctx, request)
				return Detection{Events: events}, err
			}
			spans, err := detector.Detect(ctx, request)
			return Detection{Speech: spans}, err
		}, Detection.Content)
}

// SegmentsContent is the spans a detection found as the store holds them, under the detector's own contract. The
// stage stores it, and a run record that cites the stage's output publishes this same artifact.
func SegmentsContent(segments []recipecontract.ActivitySegment) (artifact.Content, error) {
	return artifact.JSONContent(segmentsContract, segments)
}

// loadClassifier binds a checkpoint to its declaration and refuses one whose
// input is not the feature the frontend produces.
func loadClassifier(ctx context.Context, checkpoint string, declaration Declaration, frontend audiodsp.FrontendConfig, outputs int, memoryBytes uint64) (*Network, error) {
	network, err := LoadNetwork(ctx, checkpoint, declaration, outputs, memoryBytes)
	if err != nil {
		return nil, err
	}
	if uint64(network.InputWidth()) != uint64(frontend.Geometry.FeatureBins) {
		return nil, errors.New("speech activity: frontend and classifier widths differ")
	}
	return network, nil
}

// offlineSegments runs a whole recording through the frontend, the
// classifier and the offline policy, and reads the chosen frames back as
// sample spans whose confidence is the mean raw probability across each span.
func offlineSegments(ctx context.Context, network *Network, frontend *audiodsp.Frontend, config audiodsp.FrontendConfig, samples []float32, policy OfflineConfig, memoryBytes uint64, w *DetectionWorkspace) ([]recipecontract.ActivitySegment, error) {
	features, frames, err := frontend.Process(ctx, [][]float32{samples}, config.SampleRate, &w.frontend, audiodsp.ProcessOptions{})
	if err != nil {
		return nil, err
	}
	probabilities, _, err := network.Evaluate(ctx, features, frames, nil, &w.network, nil)
	if err != nil {
		return nil, err
	}
	return probabilitySegments(ctx, probabilities, policy, config, len(samples), memoryBytes)
}

func probabilitySegments(ctx context.Context, probabilities []float32, policy OfflineConfig, config audiodsp.FrontendConfig, samples int, memoryBytes uint64) ([]recipecontract.ActivitySegment, error) {
	decisions, err := OfflineDecisions(ctx, probabilities, policy, memoryBytes)
	if err != nil {
		return nil, err
	}
	var segments []recipecontract.ActivitySegment
	hop := config.Geometry.HopSamples
	for start := 0; start < len(decisions); {
		if !decisions[start] {
			start++
			continue
		}
		end := start
		var sum float64
		for end < len(decisions) && decisions[end] {
			sum += float64(probabilities[end])
			end++
		}
		endSample := uint64(end) * hop
		if end == len(decisions) {
			// Native offline finalization includes the analysis window and clips
			// to the actual signal. No synthetic samples or frames are generated.
			endSample = min(uint64(samples), endSample+config.Geometry.WindowSamples)
		}
		segments = append(segments, recipecontract.ActivitySegment{Span: recipecontract.SampleSpan{Start: uint64(start) * hop, End: endSample}, Confidence: sum / float64(end-start)})
		start = end
	}
	return segments, nil
}
