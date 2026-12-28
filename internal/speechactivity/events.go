package speechactivity

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/recipecontract"
	"overgo/internal/strictjson"
)

// EventPolicy binds independent sigmoid columns in checkpoint order. The
// reviewed offline timing policy is shared, with one threshold per column.
type EventPolicy struct {
	ChunkFrames int          `json:"chunk_frames"`
	Classes     []EventClass `json:"classes"`
}

type EventClass struct {
	Name      string  `json:"name"`
	Threshold float64 `json:"threshold"`
}

func (p EventPolicy) validate() error {
	if len(p.Classes) == 0 && p.ChunkFrames == 0 {
		return nil
	}
	if len(p.Classes) < 2 || p.ChunkFrames <= 0 {
		return errors.New("speech activity: missing event classes or chunk size")
	}
	seen := map[string]bool{}
	for _, class := range p.Classes {
		if class.Name == "" || seen[class.Name] || !checked.UnitInterval64(class.Threshold) {
			return errors.New("speech activity: invalid or duplicate event class")
		}
		seen[class.Name] = true
	}
	return nil
}

// EventSegments keeps each class on the original sample clock. Silence in
// one class places no restriction on any other class.
type EventSegments map[string][]recipecontract.ActivitySegment

var eventsContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-events/v1"}

func (e EventSegments) Content() (artifact.Content, error) {
	return artifact.JSONContent(eventsContract, e)
}

// Detection keeps the binary detector's existing stored and replayed format.
type Detection struct {
	Speech []recipecontract.ActivitySegment
	Events EventSegments
}

func (d Detection) Content() (artifact.Content, error) {
	if d.Events != nil {
		return d.Events.Content()
	}
	return SegmentsContent(d.Speech)
}

func (d *Detection) DecodeContent(content artifact.Content) error {
	*d = Detection{}
	switch content.Descriptor.Schema {
	case segmentsContract.Schema:
		return strictjson.DecodeBytes(content.Data, &d.Speech)
	case eventsContract.Schema:
		return strictjson.DecodeBytes(content.Data, &d.Events)
	default:
		return errors.New("speech activity: unknown detection contract")
	}
}

// ValidateSpans checks ordering within each class. Different classes
// may overlap on the same recording.
func (d Detection) ValidateSpans() error {
	if err := ValidateTimeline(d.Speech); err != nil {
		return err
	}
	for name, events := range d.Events {
		if name == "" {
			return errors.New("speech activity: unnamed event class")
		}
		if err := ValidateTimeline(events); err != nil {
			return err
		}
	}
	return nil
}

// ValidateTimeline checks sample spans and confidence within one class.
func ValidateTimeline(events []recipecontract.ActivitySegment) error {
	var end uint64
	for _, event := range events {
		if event.Span.Validate() != nil || event.Span.Start < end || !checked.UnitInterval64(event.Confidence) {
			return errors.New("speech activity: invalid event timeline")
		}
		end = event.Span.End
	}
	return nil
}

// DetectEvents returns independent sample spans and the raw probability
// timeline for each event, so consumers can choose cut points within a span.
func (d *OfflineDetector) DetectEvents(ctx context.Context, request DetectionRequest) (EventSegments, map[string][]float32, error) {
	if len(d.events.Classes) == 0 {
		return nil, nil, errors.New("speech activity: this checkpoint only detects speech")
	}
	if err := ValidateDetectionRequest(request); err != nil {
		return nil, nil, err
	}
	if len(request.Policy) != 0 {
		if err := strictjson.DecodeBytes(request.Policy, &struct{}{}); err != nil {
			return nil, nil, fmt.Errorf("speech activity: cannot apply binary policy to event classes: %w", err)
		}
	}
	samples, err := d.decode(ctx, request)
	if err != nil {
		return nil, nil, err
	}
	if uint64(len(samples)) < d.config.Geometry.WindowSamples {
		return d.eventSegments(ctx, nil, 0, len(samples), &Workspace{})
	}
	var w DetectionWorkspace
	features, frames, err := d.frontend.Process(ctx, [][]float32{samples}, d.config.SampleRate, &w.frontend, audiodsp.ProcessOptions{})
	if err != nil {
		return nil, nil, err
	}
	return d.eventSegments(ctx, features, frames, len(samples), &w.network)
}

// Chunk only the network, as in the source detector. Hysteresis and splits
// run once per complete timeline, including across chunk boundaries.
func (d *OfflineDetector) eventSegments(ctx context.Context, features []float32, frames, samples int, w *Workspace) (EventSegments, map[string][]float32, error) {
	classes := d.events.Classes
	count, ok := checked.MulInt(frames, len(classes))
	if !ok || uint64(count) > d.memoryBytes/binaryschema.Uint32Bytes {
		return nil, nil, errors.New("speech activity: event probabilities exceed numeric budget")
	}
	columns := make([]float32, count)
	width := d.network.InputWidth()
	for start := 0; start < frames; {
		end := start + min(d.events.ChunkFrames, frames-start)
		probs, _, err := d.network.Evaluate(ctx, features[start*width:end*width], end-start, nil, w, nil)
		if err != nil {
			return nil, nil, err
		}
		for i, value := range probs {
			columns[(i%len(classes))*frames+start+i/len(classes)] = value
		}
		start = end
	}
	events := make(EventSegments, len(classes))
	timelines := make(map[string][]float32, len(classes))
	for i, class := range classes {
		policy := d.policy
		policy.Threshold = class.Threshold
		timelines[class.Name] = columns[i*frames : (i+1)*frames : (i+1)*frames]
		spans, err := probabilitySegments(ctx, timelines[class.Name], policy, d.config, samples, d.memoryBytes)
		if err != nil {
			return nil, nil, err
		}
		events[class.Name] = spans
	}
	return events, timelines, nil
}
