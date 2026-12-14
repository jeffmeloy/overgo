//go:build modeltest

package main

import (
	"bytes"
	"encoding/csv"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/processcontrol"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestImageVideoResourceProtocolAcceptance holds the machine scopes the resource protocol measures: host and GPU
// capacity metadata, an observed zero kept apart from an absent measure, and the process lifetime peak. The protocol's
// document and the owners it names are held by TestImageVideoResourceProtocolNamesItsOwners.
func TestImageVideoResourceProtocolAcceptance(t *testing.T) {
	t.Parallel()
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
