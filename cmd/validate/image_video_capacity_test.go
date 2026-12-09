package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

const imageVideoCapacitySHA256 = "517a6f7db31f78634eae6a71ca61ff00daa48f1c62b1cac285cc47509b42f27f"

type mediaCapacityCheck struct {
	Name     string      `json:"name"`
	Evidence artifact.ID `json:"evidence"`
	Command  string      `json:"command"`
	Required []string    `json:"required_tests"`
	Scope    string      `json:"scope"`
}

type mediaCapacityBundle struct {
	Version      uint16                 `json:"version"`
	Source       string                 `json:"source_base"`
	Protocol     artifact.ID            `json:"protocol"`
	ProtocolSHA  string                 `json:"protocol_sha256"`
	Environment  artifact.ID            `json:"environment"`
	Prior        map[string]string      `json:"prior_bundles"`
	Checks       []mediaCapacityCheck   `json:"checks"`
	Harnesses    map[string]artifact.ID `json:"test_sources"`
	Loaders      map[string]artifact.ID `json:"loader_observations"`
	Processing   []artifact.ID          `json:"processing_observations"`
	Native       artifact.ID            `json:"native_observations"`
	Host         artifact.ID            `json:"host_observations"`
	NativeOracle string                 `json:"native_oracle_png"`
	Limitations  []string               `json:"limitations"`
	Failed       []artifact.ID          `json:"failed_attempts"`
	Acquisition  artifact.ID            `json:"native_acquisition_protocol"`
	SourceFiles  map[string]struct {
		Evidence artifact.ID `json:"evidence"`
		SHA256   string      `json:"sha256"`
	} `json:"source_files"`
}

type mediaCapacityEnvironment struct {
	Source    string  `json:"source"`
	Available uint64  `json:"host_available_bytes"`
	Total     uint64  `json:"host_total_bytes"`
	CPUs      float64 `json:"cpu_logical_processors"`
	GPU       string  `json:"gpu"`
}

type mediaCapacityNativeObservation struct {
	Case      string          `json:"case"`
	Request   json.RawMessage `json:"request"`
	PNG       string          `json:"png_sha256"`
	Wall      uint64          `json:"wall_ns"`
	Allocated uint64          `json:"allocated_bytes"`
	Idle      uint64          `json:"idle_device_bytes"`
	Peak      uint64          `json:"library_peak_device_bytes"`
}

type mediaCapacityHostObservation struct {
	Threads   int             `json:"gomaxprocs"`
	CPUs      int             `json:"logical_cpus"`
	Request   json.RawMessage `json:"request"`
	GIF       string          `json:"gif_sha256"`
	Wall      uint64          `json:"wall_ns"`
	Allocated uint64          `json:"allocated_bytes"`
}

// Go's JSON stream may split a long log line across several output events.
// Reassemble output before extracting its structured measurement lines.
func mediaCapacityMeasurements(t testing.TB, raw []byte) []json.RawMessage {
	t.Helper()
	var output strings.Builder
	for line := range strings.SplitSeq(string(raw), "\n") {
		var event struct{ Output string }
		if json.Unmarshal([]byte(line), &event) == nil {
			output.WriteString(event.Output)
		}
	}
	var rows []json.RawMessage
	for line := range strings.SplitSeq(output.String(), "\n") {
		_, value, found := strings.Cut(line, "MEDIA_CAPACITY ")
		if !found {
			continue
		}
		var row any
		if err := json.Unmarshal([]byte(value), &row); err != nil {
			t.Fatal("incomplete resource measurement", err)
		}
		encoded := testcheck.Must(json.Marshal(row))(t)
		rows = append(rows, encoded)
	}
	return rows
}

func TestImageVideoCapacityEvidenceRejectsAlteration(t *testing.T) {
	t.Parallel()
	raw := testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "docs/image_video_capacity.json")))(t)
	for _, field := range []string{"native_observations", "checks", "prior_bundles", "failed_attempts"} {
		var changed map[string]any
		testcheck.NoError(t, json.Unmarshal(raw, &changed))
		delete(changed, field)
		candidate := testcheck.Must(json.Marshal(changed))(t)
		if checkMediaProtocolIdentity(candidate, imageVideoCapacitySHA256) == nil {
			t.Fatal("altered capacity evidence accepted", field)
		}
	}
}

func TestImageVideoCapacityMeasurementsReassembleOutput(t *testing.T) {
	t.Parallel()
	var stream bytes.Buffer
	encoder := json.NewEncoder(&stream)
	for _, part := range []string{"test.go:1: MEDIA_CAP", "ACITY {\"case\":\"changed\",", "\"wall_ns\":1}\n"} {
		testcheck.NoError(t, encoder.Encode(struct{ Output string }{part}))
	}
	rows := mediaCapacityMeasurements(t, stream.Bytes())
	if len(rows) != 1 || string(rows[0]) != `{"case":"changed","wall_ns":1}` {
		t.Fatal("split measurement lost or changed", rows)
	}
}

// capacityHistory names, sorted, each of sources (a path under root, and the SHA-256 of its bytes with CRLF line ends
// normalized when the capacity record was measured) whose bytes have changed since or that is gone: the record no longer
// describes it (capacity-record-history). An overlay under tmp/ lives in the evidence store, outside the checkout, and
// is not read.
func capacityHistory(root string, sources map[string]string) []string {
	var changed []string
	for path, digest := range sources {
		if strings.HasPrefix(path, "tmp/") {
			continue
		}
		current, err := os.ReadFile(filepath.Join(root, path))
		if err != nil || fmt.Sprintf("%x", sha256.Sum256(bytes.ReplaceAll(current, []byte("\r\n"), []byte("\n")))) != digest {
			changed = append(changed, path)
		}
	}
	slices.Sort(changed)
	return changed
}

// TestACapacitySourceChangedIsNamedAsHistory holds capacity-record-history: a source the capacity record was measured
// with that has changed since, or is gone, is named as one the record no longer describes, and one unchanged (CRLF line
// ends normalized) or an overlay under tmp/ is not. The acceptance had refused any change to those sources, and the
// record cannot be measured again (its checks ran cmd/compatibility and overlays now gone), so no harness it names could
// change: Un-0's resource harness could not hold its picture by its pixels for one PNG writer (one-png-writer).
func TestACapacitySourceChangedIsNamedAsHistory(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	digest := func(text string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(text))) }
	for path, text := range map[string]string{"kept_test.go": "package kept\r\n", "changed_test.go": "package changed // edited\n"} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, path), []byte(text), 0o600))
	}
	named := capacityHistory(root, map[string]string{
		"kept_test.go":                digest("package kept\n"),
		"changed_test.go":             digest("package changed\n"),
		"gone_test.go":                digest("package gone\n"),
		"tmp/overlay/overlay_test.go": digest("package overlay\n"),
	})
	if !slices.Equal(named, []string{"changed_test.go", "gone_test.go"}) {
		t.Fatalf("named %q as no longer described; want the changed source and the gone one", named)
	}
}

// evidenceReader reads the content store holds under id, failing the test on missing what when it holds none.
func evidenceReader(t *testing.T, store artifact.Reader, what string) func(id artifact.ID) []byte {
	return func(id artifact.ID) []byte {
		t.Helper()
		content, found, err := artifact.ReadContent(t.Context(), store, id)
		if err != nil || !found {
			t.Fatal("missing "+what, id, err)
		}
		return content.Data
	}
}
