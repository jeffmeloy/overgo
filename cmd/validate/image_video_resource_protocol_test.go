package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/jsonfile"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

type imageVideoResourceProtocol struct {
	Version               uint16                     `json:"version"`
	QualityProtocolSHA256 string                     `json:"quality_protocol_sha256"`
	Admission             []string                   `json:"admission"`
	Measurement           []string                   `json:"measurement"`
	CommonMetrics         []runrecord.ResourceMetric `json:"required_common_metrics"`
	DriverCounters        []string                   `json:"required_driver_counters"`
	MemoryScopes          []string                   `json:"required_memory_scopes"`
	AcceptanceOwners      []string                   `json:"acceptance_owners"`
	KnownGaps             []string                   `json:"known_gaps"`
}

// TestImageVideoResourceProtocolNamesItsOwners holds the resource protocol to the owners it names: the quality
// protocol it binds, the common metrics runrecord measures and the counters devicestats.ExecutionStats carries. It reads
// only documents and types, so it runs where the gate does, and a renamed counter fails at landing.
func TestImageVideoResourceProtocolNamesItsOwners(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	var protocol imageVideoResourceProtocol
	protocolPath := filepath.Join(root, "docs/image_video_resources.json")
	data := testcheck.Must(os.ReadFile(protocolPath))(t)
	testcheck.NoError(t, jsonfile.DecodeStrict(protocolPath, &protocol))
	if protocol.Version != artifact.InitialDocumentVersion || protocol.QualityProtocolSHA256 != imageVideoProtocolSHA256 {
		t.Fatal("resource and quality protocol binding differs")
	}
	want := []runrecord.ResourceMetric{runrecord.ResourceWallNS, runrecord.ResourcePeakHostBytes, runrecord.ResourcePeakDeviceBytes, runrecord.ResourceHostToDeviceBytes, runrecord.ResourceDeviceToHostBytes}
	if !slices.Equal(protocol.CommonMetrics, want) {
		t.Fatal("required comparison metrics differ")
	}
	for _, metric := range protocol.CommonMetrics {
		if !metric.Valid() {
			t.Fatalf("unsupported common metric %s", metric)
		}
	}
	encoded := testcheck.Must(json.Marshal(devicestats.ExecutionStats{}))(t)
	var counters map[string]uint64
	testcheck.NoError(t, json.Unmarshal(encoded, &counters))
	for _, name := range protocol.DriverCounters {
		if _, found := counters[name]; !found {
			t.Fatalf("counter %s absent from driver owner", name)
		}
	}
	if len(protocol.DriverCounters) == 0 || len(protocol.MemoryScopes) == 0 || len(protocol.Admission) == 0 || len(protocol.Measurement) == 0 || len(protocol.KnownGaps) == 0 {
		t.Fatal("resource protocol omits measurement scopes or requirements")
	}
	for _, field := range []string{"required_common_metrics", "required_driver_counters", "required_memory_scopes", "admission", "measurement"} {
		t.Run("omitted "+field, func(t *testing.T) {
			var changed map[string]any
			testcheck.NoError(t, json.Unmarshal(data, &changed))
			delete(changed, field)
			encoded := testcheck.Must(json.Marshal(changed))(t)
			if checkMediaProtocolIdentity(encoded, imageVideoResourceProtocolSHA256) == nil {
				t.Fatal("incomplete resource protocol accepted")
			}
		})
	}
}
