package audioparity

import (
	_ "embed"
	"fmt"

	"overgo/internal/audiodsp"
	"overgo/internal/speechactivity"
	"overgo/internal/strictjson"
)

var (
	//go:embed recipes/firered_vad_policy.json
	activityPolicyJSON []byte
	//go:embed recipes/firered_vad_execution.json
	activityExecutionJSON []byte
	//go:embed recipes/vad_frontend.json
	activityFrontendJSON []byte
)

// reviewedActivityPolicy is the boundary policy a detector applies to the
// probability its network produces per frame, and where that policy comes
// from. The numbers are the operating point the model's own command-line
// tools ship, not a property of its weights, so the document names the
// sources and their digests and this type keeps them together with the
// values they justify.
type reviewedActivityPolicy struct {
	Doc    string `json:"doc"`
	Source struct {
		Offline         string `json:"offline"`
		OfflineSHA256   string `json:"offline_sha256"`
		Streaming       string `json:"streaming"`
		StreamingSHA256 string `json:"streaming_sha256"`
		EventSource     string `json:"events"`
		EventSHA256     string `json:"events_sha256"`
		EventWeights    string `json:"events_weights_sha256"`
		CMVN            string `json:"cmvn_sha256"`
		OfflineWeights  string `json:"offline_weights_sha256"`
	} `json:"source"`
	Events    speechactivity.EventPolicy   `json:"events"`
	Offline   speechactivity.OfflineConfig `json:"offline"`
	Streaming struct {
		Smoothing  int     `json:"smoothing"`
		Threshold  float64 `json:"threshold"`
		PadStart   uint64  `json:"pad_start"`
		MinSpeech  uint64  `json:"min_speech"`
		MaxSpeech  uint64  `json:"max_speech"`
		MinSilence uint64  `json:"min_silence"`
	} `json:"streaming"`
}

// ReviewedActivityDetector is what a whole-recording detector needs beside
// its weights, none of which the checkpoint carries: how its classifier's
// tensors are bound, how a waveform becomes the features it reads, and the
// boundary policy its own tools apply by default.
type ReviewedActivityDetector struct {
	Network  speechactivity.Declaration
	Frontend audiodsp.FrontendConfig
	Policy   speechactivity.OfflineConfig
	Events   speechactivity.EventPolicy
}

// ActivityDetectorFor resolves the reviewed declarations for a checkpoint by
// the digest of its weights, since the checkpoint names no type of its own;
// known is false for weights no reviewed declaration answers for.
func ActivityDetectorFor(weightsSHA256, cmvnSHA256 string) (ReviewedActivityDetector, bool, error) {
	policy, err := activityPolicy()
	if err != nil || cmvnSHA256 != policy.Source.CMVN || (weightsSHA256 != policy.Source.OfflineWeights && weightsSHA256 != policy.Source.EventWeights) {
		return ReviewedActivityDetector{}, false, err
	}
	reviewed := ReviewedActivityDetector{Policy: policy.Offline}
	if weightsSHA256 == policy.Source.EventWeights {
		reviewed.Events = policy.Events
	}
	if err := strictjson.DecodeBytes(activityExecutionJSON, &reviewed.Network); err != nil {
		return ReviewedActivityDetector{}, false, fmt.Errorf("audio parity: activity declaration: %w", err)
	}
	if reviewed.Frontend, err = ActivityFrontend(); err != nil {
		return ReviewedActivityDetector{}, false, err
	}
	return reviewed, true, nil
}

// ActivityFrontend is the reviewed frontend an activity detector reads its sound through, which names the rate of
// sound a recording must have. It is one document for every checkpoint the declarations answer for, so what lists a
// detector for a page reads it without hashing a checkpoint.
func ActivityFrontend() (audiodsp.FrontendConfig, error) {
	var frontend audiodsp.FrontendConfig
	if err := strictjson.DecodeBytes(activityFrontendJSON, &frontend); err != nil {
		return audiodsp.FrontendConfig{}, fmt.Errorf("audio parity: activity frontend: %w", err)
	}
	return frontend, nil
}

// activityPolicy decodes the reviewed document and refuses one whose values
// do not describe a usable operating point.
func activityPolicy() (reviewedActivityPolicy, error) {
	var policy reviewedActivityPolicy
	if err := strictjson.DecodeBytes(activityPolicyJSON, &policy); err != nil {
		return reviewedActivityPolicy{}, fmt.Errorf("audio parity: activity policy: %w", err)
	}
	if policy.Offline.Threshold <= 0 || policy.Offline.Threshold >= 1 ||
		policy.Streaming.Threshold <= 0 || policy.Streaming.Threshold >= 1 ||
		policy.Offline.Smoothing <= 0 || policy.Streaming.Smoothing <= 0 ||
		policy.Offline.MaxSpeech <= policy.Offline.MinSpeech ||
		policy.Streaming.MaxSpeech <= policy.Streaming.MinSpeech {
		return reviewedActivityPolicy{}, fmt.Errorf("audio parity: activity policy is not a usable operating point")
	}
	return policy, nil
}
