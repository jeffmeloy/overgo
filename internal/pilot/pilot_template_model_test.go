//go:build modeltest

package pilot

import (
	"bytes"
	"encoding/hex"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

func calibrationRows(t *testing.T, dir string, width int, panel []float32) (QualifiedRelease, pilotData) {
	t.Helper()
	read := func(name, digest string, out any) {
		t.Helper()
		raw := testcheck.Must(os.ReadFile(filepath.Join(dir, name+".json")))(t)
		if artifact.SHA256Hex(raw) != digest {
			t.Fatal("changed frozen input", name)
		}
		testcheck.NoError(t, strictjson.DecodeBytes(raw, out))
	}
	var req pilotRequests
	var y captureRows
	read("requests", "f0d6abfac7777852fdc2002f54f1e500b1469586158cbb242f498d02d1b5f7e1", &req)
	read("native", "388059990b8d183a05335c69962236185ea3d676e609bae0cd44c0b2c82613bb", &y)
	if len(req.Fit) != 20 || len(req.Development) != 10 || len(y.Matrices) != 31 || y.Cost.Width != 4096 {
		t.Fatal("changed native control")
	}
	x := captureRows{Cost: PilotCapture{Width: width}, Matrices: make([][]byte, len(y.Matrices))}
	q := QualifiedRelease{donorWidth: x.Cost.Width, nativeWidth: y.Cost.Width}
	for i, p := range slices.Concat([]pilotPair{req.Negative}, req.Fit, req.Development) {
		n := q.donorWidth * len(p.Donor.IDs)
		if n > len(panel) {
			t.Fatal("short donor panel")
		}
		x.Matrices[i] = binaryschema.LittleEndian.Float32s(panel[:n])
		panel = panel[n:]
		if i > 0 {
			view := composition.FitView
			if i > len(req.Fit) {
				view = composition.DevelopmentView
			}
			q.slice.Declaration.Families = append(q.slice.Declaration.Families, SliceFamily{Family: p.Case.String(), View: view.View(), Cases: []artifact.ID{p.Case}})
		}
	}
	if len(panel) > 0 {
		t.Fatal("extra donor panel rows")
	}

	return q, pilotData{requests: req, donor: x, native: y}
}

func openCalibrationReference(t *testing.T, name, digest string) *safetensors.Source {
	t.Helper()
	s := testcheck.Must(safetensors.OpenFile(name))(t)
	t.Cleanup(func() { testcheck.NoError(t, s.Close()) })
	sums := testcheck.Must(s.ShardDigests())(t)
	if len(sums) != 1 || hex.EncodeToString(sums[0].Digest[:]) != digest {
		t.Fatal("changed weights or oracle", name)
	}
	return s
}

// Allow one FP32 epsilon for centering, multiplication, each balanced
// reduction level and the output bias, as in the published key check.
func calibrationPrecision(width int) float64 {
	return roundoff.F32Epsilon * float64(bits.Len(uint(width-1))+3)
}

func compareConditioning(t *testing.T, name string, got, want []float32, width int) {
	t.Helper()
	if len(got) != len(want) || len(got) != 232*4096 {
		t.Fatal(name, len(got), len(want))
	}
	var worst, err2, energy float64
	for i := 0; i < len(got); i += 4096 {
		var d, n float64
		for j, x := range got[i : i+4096] {
			w := float64(want[i+j])
			delta := float64(x) - w
			d += delta * delta
			n += w * w
		}
		worst = max(worst, math.Sqrt(d/n))
		err2 += d
		energy += n
	}
	t.Logf("%s 232 rows total rel L2 %.9g worst row %.9g", name, math.Sqrt(err2/energy), worst)
	if !(worst <= calibrationPrecision(width)) {
		t.Error("outside tolerance", name, worst, calibrationPrecision(width))
	}
}

// TestMOSSCalibrationMatchesUpstreamAndCachesOnlyFixedRows compares five
// pinned ComfyUI-PlatoKeys 0749065b CPU controls, the released 2B key and
// the independent cached control on identical open prompts.
func TestMOSSCalibrationMatchesUpstreamAndCachesOnlyFixedRows(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := roots.References("platokeys-0749065b")
	ref := openCalibrationReference(t, filepath.Join(dir, "calibration-oracle.safetensors"), "4a86338d3f55190ceb247babde9959f7dd674685c2a8bfebf17ae496fa2b1215")
	corrected := openCalibrationReference(t, filepath.Join(dir, "donor-panel.safetensors"), "98049d830c8e8ef582383ec4fb12c63e7df8e89c3ead0a96e7191f8964e1e8cd")
	panel := testcheck.Must(safetensors.ReadF32(corrected.Tensors["math"]))(t)

	q, data := calibrationRows(t, dir, 2560, panel)
	req, x, y := data.requests, data.donor, data.native
	if bytes := data.nativeCacheBytes(); bytes != 212992 {
		t.Fatal("cache footprint", bytes)
	}
	published := openCalibrationReference(t, filepath.Join(dir, "published-cuda-math.safetensors"), "977436d92eebba4535ef129f4e64858b454aba65d4467284c9222d2d714d434c")
	key := testcheck.Must(publishedRidge(roots))(t)
	small := captureRows{Cost: PilotCapture{Width: 2048}}

	var released []float32
	for i := range 11 {
		state := testcheck.Must(safetensors.ReadF32(published.Tensors[strconv.Itoa(i)+".final_norm"]))(t)
		small.Matrices = append(small.Matrices, binaryschema.LittleEndian.Float32s(state))
		released = append(released, testcheck.Must(safetensors.ReadF32(published.Tensors[strconv.Itoa(i)+".ridge"]))(t)...)
	}

	var names []string
	var exported, cached [][]byte
	emit := func(name string, matrices [][]byte) error {
		t.Helper()
		var got []float32
		for _, matrix := range matrices {
			got = append(got, capturedValues[float32](matrix, len(matrix)/4, 0)...)
		}
		if name == "published-format" {
			exported = matrices
		}
		switch name {
		case "cached-native":
			cached = matrices
		case "published-2b":
			compareConditioning(t, name, got, released, small.Cost.Width)
		default:
			compareConditioning(t, name, got, testcheck.Must(safetensors.ReadF32(ref.Tensors[name]))(t), x.Cost.Width)
		}
		measure := testcheck.Must(data.residuals(matrices))(t)
		if measure.Content.Rows != 122 || measure.Prefix.Rows != 30 || measure.Suffix.Rows != 70 || measure.Template.Rows != 100 || measure.Negative.Rows != 10 || measure.All.Rows != 232 {
			t.Fatal("wrong denominator", measure)
		}
		t.Log(name, measure)
		names = append(names, name)
		return nil
	}
	result := testcheck.Must(q.calibrationArms(data, small, key, emit))(t)
	if result.Content != 256 || result.All != 456 || result.Prefix != 6 || len(result.Trials) != 12 || result.Trials[result.Best].Alpha != 0.3 ||
		!slices.Equal(names, []string{"content", "all", "weighted", "selected", "published-format", "published-2b", "cached-native"}) {
		t.Fatal("calibration changed", result, names)
	}
	// The new arm is downstream of both reference controls, with the same 4B key.
	baseline := testcheck.Must(data.residuals(exported))(t)

	got := testcheck.Must(data.residuals(cached))(t)
	// The independent cache oracle used these same 232 positions.
	if got.Negative.Relative != 0 || got.Prefix.Relative != 0 || got.Suffix != baseline.Suffix || got.Content != baseline.Content || math.Abs(got.All.Relative-0.21265381828408203) > calibrationPrecision(x.Cost.Width) || math.Abs(got.Template.Relative-0.190330397926009) > calibrationPrecision(x.Cost.Width) || !bytes.Equal(cached[0], y.Matrices[0]) {
		t.Fatal("changed cache, caption or control", baseline, got)
	}

	const row = 4096 * 4
	if bytes.Equal(y.Matrices[0][:3*row], y.Matrices[1][:3*row]) {
		t.Fatal("empty and positive prefixes collapsed")
	}
	for i := range req.Development {
		if !bytes.Equal(cached[i+1][:3*row], y.Matrices[1][:3*row]) || !bytes.Equal(cached[i+1][3*row:], exported[i+1][3*row:]) {
			t.Fatal("cache rewrote a caption or suffix or used the empty prefix", i)
		}
	}
	for back := 1; back <= 7; back++ {
		distinct := make(map[string]bool)
		for _, matrix := range y.Matrices[1:] {
			offset := len(matrix) - row*back
			distinct[string(matrix[offset:offset+row])] = true
		}
		if len(distinct) != 30 {
			t.Fatal("suffix variation", back, len(distinct))
		}
	}
	cached[0][0] ^= 1
	cached[1][0] ^= 1
	cached[1][row*3] ^= 1
	if baseline != testcheck.Must(data.residuals(exported))(t) || !bytes.Equal(y.Matrices[1][:row*3], y.Matrices[2][:row*3]) || cached[0][0] == y.Matrices[0][0] {
		t.Fatal("cached arm changed control inputs")
	}
	witness := y.Matrices[len(y.Matrices)-1]
	witness[2*row+1] ^= 1
	if _, err := data.cachedNative(exported); err == nil {
		t.Fatal("a differing development prefix was cached")
	}
	witness[2*row+1] ^= 1
	req.Development[0].Content[2] = true
	if _, err := data.cachedNative(exported); err == nil {
		t.Fatal("copied a content token")
	}
	req.Development[0].Content[2] = false
}

// TestMatchedDonorFitsReplayTheSameOpenCaptions checks the published 2B
// key and two local exports against the upstream CPU implementation on the
// same rows. The original small control omitted all fit captions.
func TestMatchedDonorFitsReplayTheSameOpenCaptions(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := roots.References("platokeys-0749065b")

	reference := openCalibrationReference(t, filepath.Join(dir, "matched-donors.safetensors"), "51b7b44fd59a5a1d8ab6bf37aa7d8e5119ad925f7274e8a7deec384c8a65c1f6")
	for _, d := range []struct {
		name    string
		width   int
		product string
	}{
		{"2b", 2048, "7d438ef737b1ab84a42e6c18f41526d2b6f61c10e25d2098c13559d7bc9a4b09"},
		{"4b", 2560, "3dcaa705e0e8310f3ae8fe44ba9dd6d49cc1cd22dd40352949e5d5bc746a439b"},
	} {
		panel := testcheck.Must(safetensors.ReadF32(reference.Tensors[d.name+".hidden"]))(t)
		q, data := calibrationRows(t, dir, d.width, panel)
		compare := func(key string, matrices [][]byte) {
			t.Helper()
			var got []float32
			for _, matrix := range matrices {
				got = append(got, capturedValues[float32](matrix, len(matrix)/4, 0)...)
			}
			want := testcheck.Must(safetensors.ReadF32(reference.Tensors[key]))(t)
			compareConditioning(t, key, got, want, d.width)
			metric := testcheck.Must(data.residuals(matrices))(t)
			if metric.Content.Rows != 122 || metric.Template.Rows != 100 || metric.Negative.Rows != 10 || metric.All.Rows != 232 {
				t.Fatal("changed open requests", metric)
			}
			t.Log(key, metric)
		}
		if d.name == "2b" {
			key := testcheck.Must(publishedRidge(roots))(t)
			compare("published", testcheck.Must(data.requests.projectKey(data.donor, key))(t))
		}
		var exports int
		result := testcheck.Must(q.calibrateRidge(data, func(name string, values [][]byte) error {
			if name == "published-format" {
				exports++
				compare(d.name+".local", values)
				// Independent CPU product from the upstream exported weights.
				// Subtract in FP32, multiply and add the bias in FP64, then
				// round once. The original FP32 product is checked separately.
				if got := artifact.SHA256Hex(bytes.Join(values, nil)); got != d.product {
					t.Error("different double product", d.name, got)
				}
			}
			return nil
		}))(t)
		if exports != 1 || result.All != 456 || result.Content != 256 || result.Prefix != 6 || len(result.Trials) != 12 || result.Best < 0 || result.Best >= len(result.Trials) || result.Trials[result.Best].Alpha != 0.3 {
			t.Fatal("changed shared calibration", d.name, result)
		}
	}
}

// TestMatchedDonorControlsShareTheSameProjection exercises the actual three-arm
// panel against the original implementation on byte-identical hidden states.
func TestMatchedDonorControlsShareTheSameProjection(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := roots.References("platokeys-0749065b")
	ref := openCalibrationReference(t, filepath.Join(dir, "matched-donors.safetensors"), "51b7b44fd59a5a1d8ab6bf37aa7d8e5119ad925f7274e8a7deec384c8a65c1f6")
	read := func(name string) []float32 { return testcheck.Must(safetensors.ReadF32(ref.Tensors[name]))(t) }
	q, data := calibrationRows(t, dir, 2560, read("4b.hidden"))
	_, small := calibrationRows(t, dir, 2048, read("2b.hidden"))
	key := testcheck.Must(publishedRidge(roots))(t)
	var names []string
	a, b, err := q.matchedDonors(data, small.donor, key, func(name string, values [][]byte) error {
		i := len(names)
		names = append(names, name)
		if i >= 3 || len(values) != 11 {
			t.Fatal("unexpected output", name, len(values))
		}
		want := [3]string{"published", "2b.local", "4b.local"}[i]
		width := [3]int{2048, 2048, 2560}[i]
		raw := bytes.Join(values, nil)
		compareConditioning(t, name, capturedValues[float32](raw, len(raw)/4, 0), read(want), width)
		if got := artifact.SHA256Hex(raw); got != [3]string{
			"46c5b7d0b6358fa1bfed7a687d4f3e7ea37cb752bf39172c6ca9290202ce5153",
			"7d438ef737b1ab84a42e6c18f41526d2b6f61c10e25d2098c13559d7bc9a4b09",
			"3dcaa705e0e8310f3ae8fe44ba9dd6d49cc1cd22dd40352949e5d5bc746a439b",
		}[i] {
			t.Error("different product", name, got)
		}
		return nil
	})
	testcheck.NoError(t, err)
	if !slices.Equal(names, []string{"published-2b", "matched-2b", "matched-4b"}) || !a.matched() || !b.matched() || a.Trials[a.Best].Alpha != 0.3 || b.Trials[b.Best].Alpha != 0.3 {
		t.Fatal("changed panel or calibration", names, a, b)
	}
}
