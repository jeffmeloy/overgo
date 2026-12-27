package latentimage

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/devicelibraries"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestMOSSRefinementVerificationRejectsChangedContract(t *testing.T) {
	for _, name := range []string{"checkpoint.json", "oracle-contract.json"} {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			for _, file := range []string{"checkpoint.json", "oracle-contract.json"} {
				data := testcheck.Must(os.ReadFile(filepath.Join("..", "..", "fixtures", "moss", file)))(t)
				if file == name {
					data = append(data, ' ')
				}
				testcheck.NoError(t, os.WriteFile(filepath.Join(root, file), data, 0600))
			}
			err := VerifyMOSSTransformer(t.Context(), "absent-checkpoint", "absent-reference", root, "refinement", io.Discard)
			if err == nil || !strings.Contains(err.Error(), "identity differs") || !strings.Contains(err.Error(), name) {
				t.Fatalf("changed %s reached model/device execution: %v", name, err)
			}
		})
	}
}

// TestMOSSVerifierFailsExactBoundaries holds the generation verifier to its references: each boundary to the tolerance
// upstream's contract declares for its dtype (fixtures/moss/oracle-contract.json: torch.testing.assert_close's defaults)
// and to the golden of the numeric environment it runs on.
//   - an exact boundary fails on any bit, either signed zero against the other included, though the distance is zero
//     and both passes repeat it; equal bits pass, and a boundary that did not repeat fails
//   - the pixels, the one boundary held to a tolerance, take the contract's F32 one: a value at its bound passes and the
//     next float32 above it fails
//   - the regression a hand-raised bound passed on 2026-12-05, MOSS's feed-down product at relative L2 1.53e-4 of
//     ComfyUI's, and the 5e-4 that bound was raised to, fail at every boundary
//   - a golden recorded on another numeric environment, or from other upstream code than the pinned pipeline, fails
//     before any output is compared with it, where the golden of the environment's own run resolves
func TestMOSSVerifierFailsExactBoundaries(t *testing.T) {
	t.Parallel()
	var contract struct {
		Comparison struct {
			Tolerances map[string]mossStageTolerance `json:"dtype_tolerances"`
		}
	}
	testcheck.NoError(t, readJSON(filepath.Join("..", "..", "fixtures", "moss", "oracle-contract.json"), &contract))
	tolerance, declared := contract.Comparison.Tolerances["F32"]
	if !declared || !(tolerance.Absolute > 0) || !(tolerance.Relative > 0) {
		t.Fatalf("the contract declares the F32 tolerance %+v; want a positive atol and rtol", tolerance)
	}
	judge := func(boundary string, actual, want []float32) bool {
		applied := tolerance
		if mossExactBoundary(boundary) {
			applied = mossStageTolerance{}
		}
		failed, unequal, _ := compareMOSSValues(actual, want, applied)
		return mossBoundaryAccepted(boundary, failed, unequal, true)
	}
	negative := float32(math.Copysign(0, -1))
	bound := tolerance.Absolute + tolerance.Relative
	atBound := float32(1 + bound)
	if float64(atBound)-1 > bound {
		atBound = math.Nextafter32(atBound, 0)
	}
	beyond := math.Nextafter32(atBound, float32(math.Inf(1)))
	for _, test := range []struct {
		boundary     string
		actual, want float32
		accepted     bool
	}{
		{"initial_latents", negative, 0, false},
		{"schedule.sigmas", 0, negative, false},
		{"conditioning.0.hidden", negative, 0, false},
		{"latents.3", negative, 0, false},
		{"prediction.0", atBound, 1, false},
		{"initial_latents", 1, 1, true},
		{"latents.3", 1, 1, true},
		{"pixels", negative, 0, true},
		{"pixels", atBound, 1, true},
		{"pixels", beyond, 1, false},
	} {
		if got := judge(test.boundary, []float32{test.actual}, []float32{test.want}); got != test.accepted {
			t.Errorf("%s %v against %v accepted %v, want %v", test.boundary, test.actual, test.want, got, test.accepted)
		}
	}
	if mossBoundaryAccepted("latents.3", 0, 0, false) {
		t.Error("a boundary that did not repeat was accepted")
	}

	// The two draws must observe the same set exactly once, even where
	// either value alone would meet the pixel tolerance.
	data := binary.LittleEndian.AppendUint32(nil, math.Float32bits(1))
	reader := bytes.NewReader(data)
	pixels := testcheck.Must(safetensors.NewTensor("shot.pixels", "F32", []uint64{1}, reader, 0, int64(len(data))))(t)
	var report bytes.Buffer
	check := mossGenerationCheck{
		name: "shot", prefix: "shot.", tolerances: contract.Comparison.Tolerances,
		id:     testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, data))(t),
		source: &safetensors.Source{Tensors: map[string]safetensors.Tensor{"shot.pixels": pixels, "other.latents.0": {}}},
		report: json.NewEncoder(&report), first: make(map[string]mossComparison),
	}
	draw := func(value float32) error { return check.observe("pixels", []float32{value}) }
	if check.complete() == nil {
		t.Fatal("accepted a missing first observation")
	}
	testcheck.NoError(t, draw(atBound))
	if draw(atBound) == nil {
		t.Fatal("accepted duplicate first observation")
	}
	testcheck.NoError(t, check.complete())
	check.pass = 1
	if check.complete() == nil {
		t.Fatal("accepted a missing repeat")
	}
	if draw(1) == nil {
		t.Fatal("accepted a changed repeat within pixel tolerance")
	}
	reader.Reset(nil) // an exact repeat must need no second reference read
	report.Reset()
	testcheck.NoError(t, draw(atBound))
	testcheck.NoError(t, check.complete())
	if draw(atBound) == nil {
		t.Fatal("accepted duplicate repeat")
	}
	var repeated struct {
		Unequal int
		Worst   float64 `json:"max_abs"`
		Equal   bool    `json:"repeat_equal"`
	}
	testcheck.NoError(t, json.Unmarshal(report.Bytes(), &repeated))
	if !repeated.Equal || repeated.Unequal != 1 || repeated.Worst != float64(atBound)-1 {
		t.Fatalf("repeat lost the original comparison: %s", report.Bytes())
	}

	// Values of magnitude 1/8 to 1, so that a relative change lies above the contract's atol in each.
	const eighths = 8
	want := make([]float32, eighths*eighths)
	for index := range want {
		want[index] = float32(index%eighths+1) / eighths
	}
	for _, relative := range []float64{1.53e-4, 5e-4} {
		actual := make([]float32, len(want))
		var difference, reference float64
		for index, value := range want {
			actual[index] = float32(float64(value) * (1 + relative))
			difference += math.Pow(float64(actual[index])-float64(value), 2)
			reference += math.Pow(float64(value), 2)
		}
		measured := math.Sqrt(difference / reference)
		for _, boundary := range []string{"initial_latents", "conditioning.0.hidden", "prediction.0", "latents.3", "pixels"} {
			if judge(boundary, actual, want) {
				t.Errorf("%s passed a regression at relative L2 %.3g", boundary, measured)
			}
		}
	}

	environment := devicelibraries.NumericEnvironment{CuBLASLtVersion: 130800, GPUArch: "sm_89", SMCount: 114}
	other := devicelibraries.NumericEnvironment{CuBLASLtVersion: 120901, GPUArch: "sm_89", SMCount: 114}
	entry, registered := mossEnvironmentGoldens[environment.Key()]
	if !registered {
		t.Fatalf("MOSS has no golden registered for %s", environment.Key())
	}
	for _, row := range []struct {
		rule        string
		recordedOn  devicelibraries.NumericEnvironment
		pipeline    string
		wantResolve bool
	}{
		{"the golden of the environment's own run", environment, mossReferenceSource, true},
		{"a golden recorded on another cuBLASLt build", other, mossReferenceSource, false},
		{"a golden recorded from other upstream code", environment, strings.Repeat("0", len(mossReferenceSource)), false},
	} {
		base := filepath.Join(t.TempDir(), "goldens-797fa8e678b4f")
		directory := filepath.Join(filepath.Dir(base), entry.Directory)
		testcheck.NoError(t, os.MkdirAll(directory, 0o700))
		provenance := MOSSGoldenProvenance{EnvironmentKey: row.recordedOn.Key(), CuBLASLtVersion: row.recordedOn.CuBLASLtVersion,
			GPUArch: row.recordedOn.GPUArch, SMCount: row.recordedOn.SMCount, TorchVersion: "2.14.1+cu130", LibraryBinding: "libcublasLt",
			PipelineSHA256: row.pipeline, ScriptCommit: "recorded"}
		provenance.Cases = map[string]struct {
			Path   string `json:"path"`
			SHA256 string `json:"sha256"`
		}{}
		for name, digest := range entry.Cases {
			provenance.Cases[name] = struct {
				Path   string `json:"path"`
				SHA256 string `json:"sha256"`
			}{Path: name, SHA256: digest}
		}
		data := testcheck.Must(json.Marshal(provenance))(t)
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "provenance.json"), data, 0o600))
		_, _, err := resolveMOSSReference(base, environment)
		if resolved := err == nil; resolved != row.wantResolve {
			t.Errorf("%s resolved %v (%v); want %v", row.rule, resolved, err, row.wantResolve)
		}
	}
}
