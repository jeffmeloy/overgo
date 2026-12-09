//go:build models

package evaluation

import (
	"overgo/internal/artifact"
)

const (
	// mossTrainingRecord is the retained reading of a MOSS adapter run, and
	// mossTrainingClaim the claim docs/TRAINING_COMPATIBILITY.md publishes from it.
	mossTrainingRecord = "docs/verification/moss-image-training-run.json"
	mossTrainingClaim  = "docs/verification/moss-image-training.json"
	// mossHeldoutRounding is how closely a recorded mean restates its own values.
	mossHeldoutRounding = 1e-9
	// mossParityRecordPath and mossResourceRecordPath hold the retained comparisons
	// with the pinned upstream source.
	mossParityRecordPath   = "docs/verification/moss-image-parity.json"
	mossResourceRecordPath = "docs/verification/moss-image-resources.json"
	// mossParityPasses is the generations each case compares, the second holding
	// the first to repeatability.
	mossParityPasses = 2
	// mossPage is the page that states all of it for a person.
	mossPage = "docs/MOSS_IMAGE.md"
)

// mossManifest pins one picture manifest under the data root's datasets.
type mossManifest struct {
	Path     string `json:"path"`
	SHA256   string `json:"sha256"`
	Pictures int    `json:"pictures"`
}

// mossSample pins the same request drawn by the base and by the trained model.
type mossSample struct {
	Prompt  string `json:"prompt"`
	Size    int    `json:"size"`
	Seed    int    `json:"seed"`
	Base    string `json:"base_sha256"`
	Trained string `json:"trained_sha256"`
}

// mossTrainingReading is one run: what ran, on what, and what held-out pictures said.
type mossTrainingReading struct {
	Model       artifact.ID `json:"model"`
	Commit      string      `json:"commit"`
	Recipe      artifact.ID `json:"recipe"`
	Checkpoint  artifact.ID `json:"checkpoint"`
	Observation artifact.ID `json:"session_observation"`
	Run         struct {
		Size         int     `json:"size"`
		Rank         int     `json:"rank"`
		Alpha        float64 `json:"alpha"`
		Batch        int     `json:"batch"`
		Steps        uint64  `json:"steps"`
		LearningRate float64 `json:"learning_rate"`
	} `json:"run"`
	Train   mossManifest `json:"train"`
	Heldout mossManifest `json:"heldout"`
	Reading struct {
		Pictures []string  `json:"pictures"`
		Paths    int       `json:"paths_per_picture"`
		Base     []float64 `json:"base"`
		Trained  []float64 `json:"trained"`
	} `json:"reading"`
	BaseMean    float64      `json:"base_mean"`
	TrainedMean float64      `json:"trained_mean"`
	Improved    int          `json:"improved"`
	Worse       int          `json:"worse"`
	BeatsBase   bool         `json:"beats_base"`
	SampleRoot  string       `json:"sample_root"`
	Samples     []mossSample `json:"samples"`
	Judgement   string       `json:"judgement"`
}

// mossParityCase pins one oracle and the native run compared with it.
type mossParityCase struct {
	Name       string      `json:"name"`
	Report     string      `json:"report"`
	Prompt     string      `json:"prompt"`
	Negative   string      `json:"negative_prompt"`
	Width      int         `json:"width"`
	Height     int         `json:"height"`
	Seed       int64       `json:"seed"`
	Oracle     artifact.ID `json:"oracle"`
	Boundaries int         `json:"boundaries"`
	WorstAbs   float64     `json:"worst_abs"`
	Image      artifact.ID `json:"image"`
}

// mossParityRecord is every full generation compared with the pinned upstream source.
type mossParityRecord struct {
	Model      artifact.ID      `json:"model"`
	Commit     string           `json:"commit"`
	Contract   string           `json:"oracle_contract_sha256"`
	ReportRoot string           `json:"report_root"`
	Oracles    string           `json:"oracle_root"`
	Cases      []mossParityCase `json:"cases"`
	Scope      string           `json:"scope"`
}

// mossResourceRun is one request measured natively and upstream.
type mossResourceRun struct {
	Label           string             `json:"label"`
	Prompt          string             `json:"prompt"`
	Height          int                `json:"height"`
	Width           int                `json:"width"`
	Seed            int64              `json:"seed"`
	WallSeconds     float64            `json:"wall_seconds"`
	Phases          map[string]float64 `json:"phases_seconds"`
	PeakDeviceBytes uint64             `json:"peak_device_bytes"`
	PeakHostBytes   uint64             `json:"peak_host_bytes"`
}

// mossResourceRecord compares native and upstream on one protocol and one device.
type mossResourceRecord struct {
	Commit   string `json:"commit"`
	Device   string `json:"device"`
	Protocol string `json:"protocol"`
	Upstream struct {
		Settings    string            `json:"settings"`
		Packages    map[string]string `json:"packages"`
		LoadSeconds float64           `json:"load_seconds"`
		Requests    []mossResourceRun `json:"requests"`
	} `json:"upstream"`
	Native struct {
		LoadSeconds float64           `json:"load_seconds"`
		Requests    []mossResourceRun `json:"requests"`
		Largest     mossResourceRun   `json:"largest"`
	} `json:"native"`
	Scope string `json:"scope"`
}
