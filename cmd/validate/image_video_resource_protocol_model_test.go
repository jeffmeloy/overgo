//go:build modeltest

package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// The resource criteria remain fixed while later steps collect measurements.
const imageVideoResourceProtocolSHA256 = "d75233237231070ff172cdb447ace65b22c62276eb38aeaf9f05a87f96c144d4"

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

func TestImageVideoResourceProtocolAcceptance(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	var protocol imageVideoResourceProtocol
	protocolPath := filepath.Join(root, "docs/image_video_resources.json")
	data := testcheck.Must(os.ReadFile(protocolPath))(t)
	testcheck.NoError(t, checkMediaProtocolIdentity(data, imageVideoResourceProtocolSHA256))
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

	// Query metadata only. Discovery holds no device reservation and does not
	// imply that any model's live ranges fit the values observed here.
	roots := testcheck.Must(dataroot.Resolve())(t)
	if runtime.NumCPU() <= 0 || roots.Store == "" {
		t.Fatal("incomplete host capacity metadata")
	}
	var stdout, stderr bytes.Buffer
	receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{Path: "nvidia-smi", Args: []string{"--query-gpu=uuid,driver_version,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"}, Stdout: &stdout, Stderr: &stderr})
	if err != nil || receipt.ExitCode != 0 {
		t.Fatalf("UNAVAILABLE: GPU capacity discovery: %v: %s", err, stderr.String())
	}
	rows, err := csv.NewReader(strings.NewReader(stdout.String())).ReadAll()
	if err != nil || len(rows) == 0 {
		t.Fatalf("UNAVAILABLE: GPU records: %v", err)
	}
	for _, row := range rows {
		if len(row) != 5 || !strings.HasPrefix(strings.TrimSpace(row[0]), "GPU-") || strings.TrimSpace(row[1]) == "" {
			t.Fatalf("UNAVAILABLE: incomplete GPU record %v", row)
		}
		total, e1 := strconv.ParseUint(strings.TrimSpace(row[2]), 10, 64)
		free, e2 := strconv.ParseUint(strings.TrimSpace(row[3]), 10, 64)
		if e1 != nil || e2 != nil || total == 0 || free > total {
			t.Fatalf("UNAVAILABLE: invalid GPU capacity %v", row)
		}
		t.Logf("current GPU metadata=%v; memory unit=MiB; no allocation reservation", row)
	}

	// The resource metric owner keeps an observed zero apart from an absent measure.
	// The tests of processcontrol hold admission, exclusion and process death.
	id := func(kind artifact.Kind, label string) artifact.ID {
		return testutil.ArtifactID(t, kind, "media resources "+label)
	}
	fitness := testcheck.Must(runrecord.NewResourceFitness(runrecord.ResourceFitness{Scope: runrecord.ResourceScope{Surface: runrecord.SurfaceEvaluation, Workload: id(artifact.KindProfile, "workload"), Attempt: id(artifact.KindRun, "attempt")}, Measures: []runrecord.ResourceMeasure{{Metric: runrecord.ResourceWallNS, Value: 1}, {Metric: runrecord.ResourceHostToDeviceBytes, Value: 0}}}))(t)
	if value, known := fitness.Measure(runrecord.ResourceHostToDeviceBytes); !known || value != 0 {
		t.Fatal("observed zero transfer lost")
	}
	if _, known := fitness.Measure(runrecord.ResourcePeakHostBytes); known {
		t.Fatal("missing host peak became an observation")
	}
	// The exploration grant's replay round trip is the plan package's own
	// contract and is held there; naming the plan here would bind the plan
	// document into this package's inputs.
	peak, err := processmeasure.SelfPeakWorkingSet()
	if err != nil || peak == 0 {
		t.Fatalf("process peak unavailable: %d %v", peak, err)
	}
	t.Logf("acceptance process lifetime peak working set=%d bytes; no generation or optimization acceptance", peak)
}
