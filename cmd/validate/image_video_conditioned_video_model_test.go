package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"image/gif"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/testcheck"
)

const imageVideoConditionedSHA256 = "35dfb03e6fc433e4c3b04ddbedcc85cfe46e4513d21f4e0e1dc74e81c3086589"

type mediaConditionedCase struct {
	mediaRoutedCase
	RawFrames   []artifact.ID `json:"raw_frames"`
	BaselineRun artifact.ID   `json:"baseline_run,omitzero"`
}
type mediaConditionedBundle struct {
	Version         uint16                 `json:"version"`
	Source          string                 `json:"source_base"`
	Protocol        artifact.ID            `json:"protocol"`
	Cases           []mediaConditionedCase `json:"cases"`
	Numerical       []mediaSharedCheck     `json:"numerical"`
	Instrumentation map[string]artifact.ID `json:"instrumentation"`
	Inputs          artifact.ID            `json:"input_identities"`
	Inspection      []artifact.ID          `json:"inspection"`
	Scope           string                 `json:"scope"`
	Correction      struct {
		Source         string      `json:"source_base"`
		Path           string      `json:"path"`
		Before         string      `json:"before_git_sha256"`
		After          string      `json:"after_git_sha256"`
		Protocol       artifact.ID `json:"protocol"`
		Baseline       artifact.ID `json:"baseline_acquisition"`
		BaselineTest   artifact.ID `json:"baseline_test"`
		NativeFrameSHA string      `json:"native_frame_aggregate_sha256"`
		Scope          string      `json:"scope"`
	} `json:"pixel_range_correction"`
}

// TestImageVideoConditionedVideoAcceptance holds the conditioned-video bundle (docs/image_video_conditioned_videos.json)
// to its identity, to a case for each source-conditioned video case the image/video protocol declares, and to the
// pixel-range correction the lifecycle patch's first state of the file keeps. Over the corrected cases' decoder frames
// (fixtures/validate/conditioned_video.json), the frames, GIFs and frame digest the bundle and protocol name, the GIF
// encoder reading the frames as signed-unit pixels writes the clip the corrected acquisition published, and reading
// them as unit pixels, as before the correction, writes the clip the protocol recorded but for its frame delays.
func TestImageVideoConditionedVideoAcceptance(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	var bundle mediaConditionedBundle
	path := filepath.Join(root, "docs/image_video_conditioned_videos.json")
	testcheck.NoError(t, jsonfile.DecodeStrict(path, &bundle))
	raw := testcheck.Must(os.ReadFile(path))(t)
	testcheck.NoError(t, checkMediaProtocolIdentity(raw, imageVideoConditionedSHA256))
	if bundle.Version != artifact.InitialDocumentVersion || bundle.Source == "" || bundle.Scope == "" || len(bundle.Cases) != 4 || len(bundle.Numerical) != 3 || len(bundle.Inspection) == 0 {
		t.Fatal("incomplete conditioned video bundle")
	}
	fix := bundle.Correction
	if fix.Source != bundle.Source || fix.Path != "internal/latentvideo/production_cuda_windows.go" || fix.Scope == "" || fix.NativeFrameSHA == "" {
		t.Fatal("missing encoding correction scope")
	}
	// The recorded correction is the lifecycle patch's first state of the file.
	lifecycle, err := readMediaLifecycleBundle(root)
	if err != nil || lifecycle.Changes[fix.Path].Before != fix.After {
		t.Fatal("lifecycle patch does not preserve the recorded pixel-range correction", err)
	}
	raw = testcheck.Must(os.ReadFile(filepath.Join(root, "docs/image_video_protocol.json")))(t)
	testcheck.NoError(t, checkImageVideoProtocolIdentity(raw))
	var protocol imageVideoProtocol
	testcheck.NoError(t, json.Unmarshal(raw, &protocol))
	var fixture struct {
		validateFixture
		Cases      []string `json:"cases"`
		Frames     [][]byte `json:"frames"`
		Current    []byte   `json:"current"`
		Historical []byte   `json:"historical"`
	}
	readValidateFixture(t, "fixtures/validate/conditioned_video.json", "overgo/conditioned-video/v1", &fixture)
	expected, corrected, seen := 0, 0, map[string]bool{}
	for _, c := range protocol.Cases {
		if !strings.Contains(c.ID, "/video-gen/") || strings.HasPrefix(c.ID, "Wan") {
			continue
		}
		expected++
		index := slices.IndexFunc(bundle.Cases, func(v mediaConditionedCase) bool { return v.Case == c.ID })
		if index < 0 || seen[c.ID] {
			t.Fatal("missing conditioned case")
		}
		seen[c.ID] = true
		entry := bundle.Cases[index]
		switch entry.Mode {
		case "acquired-host":
		case "acquired-cuda-corrected":
			corrected++
			if !slices.Contains(fixture.Cases, c.ID) {
				t.Fatalf("the fixture keeps no frames for %s", c.ID)
			}
			checkCorrectedVideoEncoding(t, entry, c, fix.NativeFrameSHA, fixture.Frames, fixture.Current, fixture.Historical)
		default:
			t.Fatal("unknown conditioned acquisition mode")
		}
	}
	if expected != len(bundle.Cases) || len(seen) != expected || corrected != len(fixture.Cases) {
		t.Fatal("conditioned video coverage differs")
	}
}

// checkCorrectedVideoEncoding holds a corrected case's decoder frames, its published GIF and the GIF its protocol case
// recorded to the identities the bundle and protocol name and to the frame digest the correction names, and the GIF
// encoder to writing the published clip from the frames as signed-unit pixels and the recorded one, but for its frame
// delays, as unit pixels.
func checkCorrectedVideoEncoding(t *testing.T, entry mediaConditionedCase, declared imageVideoCase, frameDigest string, frames [][]byte, current, historical []byte) {
	t.Helper()
	observation := declared.Observations[0]
	identify := func(kind artifact.Kind, data []byte) artifact.ID {
		return testcheck.Must(artifact.IdentifyBytes(kind, data))(t)
	}
	if len(frames) != observation.Frames || len(entry.RawFrames) != len(frames) || identify(artifact.KindOutput, current) != entry.Output || identify(artifact.KindOutput, historical) != declared.Outputs[0] {
		t.Fatalf("%s: the fixture's frames and clips are not those the bundle and protocol name", declared.ID)
	}
	oldEncoder := testcheck.Must(latentvideo.NewGIFEncoder(observation.FPS, latentvideo.UnitPixels))(t)
	fixedEncoder := testcheck.Must(latentvideo.NewGIFEncoder(observation.FPS, latentvideo.SignedUnitPixels))(t)
	aggregate := sha256.New()
	for i, frame := range frames {
		if len(frame) != 3*observation.Width*observation.Height*4 || identify(artifact.KindEvidence, frame) != entry.RawFrames[i] {
			t.Fatal("raw frame geometry or identity differs")
		}
		values := make([]float32, len(frame)/4)
		for j := range values {
			values[j] = math.Float32frombits(binary.LittleEndian.Uint32(frame[j*4:]))
			if math.IsNaN(float64(values[j])) || math.IsInf(float64(values[j]), 0) {
				t.Fatal("nonfinite raw frame")
			}
		}
		digest := sha256.Sum256(frame)
		aggregate.Write(digest[:])
		testcheck.NoError(t, oldEncoder.Add(i, values, observation.Height, observation.Width))
		testcheck.NoError(t, fixedEncoder.Add(i, values, observation.Height, observation.Width))
	}
	if hex.EncodeToString(aggregate.Sum(nil)) != frameDigest {
		t.Fatal("native float frame sequence changed")
	}
	oldEncoded := testcheck.Must(oldEncoder.Finish())(t)
	fixedEncoded := testcheck.Must(fixedEncoder.Finish())(t)
	testcheck.NoError(t, checkMediaWanGIF(oldEncoded.Data, historical, observation))
	if !bytes.Equal(fixedEncoded.Data, current) || bytes.Equal(oldEncoded.Data, current) {
		t.Fatal("corrected encoding does not follow signed float range")
	}
	testcheck.NoError(t, checkMediaWanGIF(current, current, observation))
	oldGIF := testcheck.Must(gif.DecodeAll(bytes.NewReader(oldEncoded.Data)))(t)
	newGIF := testcheck.Must(gif.DecodeAll(bytes.NewReader(current)))(t)
	if reflect.DeepEqual(oldGIF, newGIF) {
		t.Fatal("encoding defect not corrected")
	}
}
