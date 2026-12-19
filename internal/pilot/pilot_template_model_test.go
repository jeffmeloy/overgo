//go:build modeltest

package pilot

import (
	"bytes"
	"encoding/hex"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/roundoff"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/tensor/dtype"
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

// TestMatchedDonorCapturesMatchUpstream replays the actual CUDA states.
// The upstream FP32 path is tolerance checked. The separately evaluated
// double product of each original exported key fixes every output bit.
func TestMatchedDonorCapturesMatchUpstream(t *testing.T) {
	t.Parallel()
	const prefix = "matched-donors/"
	prep := studyReading[TemplateCalibration](t, prefix+"prepared", prefix+"prepared-replay")
	if prep.Receipt.DigestHex() != "cdc277b13dd8606781473fa6494c9f7287b0c0871d1fd12e34cf86208e538d41" {
		t.Fatal("different CUDA capture panel", prep.Receipt)
	}
	rows := testcheck.Must(prep.rows())(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	reference := openCalibrationReference(t, filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "control-study", "a6d3f3b506edc67c", prefix, "upstream.safetensors"), "4f6ac0babbd5934ba3d626c1d80033a02e6a6c2fee9a0f202d1b489d1ed32201")
	small := readDonorCapture(t, prep, prefix+"2b-", prep.Captures[0])
	large := readDonorCapture(t, prep, prefix+"4b-", prep.Captures[1])
	raw := bytes.Join(large.Matrices, nil)
	q, data := calibrationRows(t, roots.References("platokeys-0749065b"), large.Cost.Width, capturedValues[float32](raw, len(raw)/4, 0))
	ids, _ := data.requests.sequences(true)
	for _, x := range []captureRows{small, large} {
		testcheck.NoError(t, x.check(x.Operation, ids, x.Cost, false))
	}
	key := testcheck.Must(publishedRidge(roots))(t)
	at := 0
	a, b, err := q.matchedDonors(data, small, key, func(name string, matrices [][]byte) error {
		i := at
		at++
		if i >= len(rows) || prep.Arms[i].Name != name || testcheck.Must(artifact.JSONID(artifact.KindOutput, matrices))(t) != rows[i] || testcheck.Must(data.residuals(matrices))(t) != prep.Arms[i].Errors {
			t.Fatal("rendered conditioning changed", name)
		}
		raw := bytes.Join(matrices, nil)
		if got := artifact.SHA256Hex(raw); got != [3]string{
			"cc64fc017646f55420c611bd64221e4abcd3972386b339708069dba5541e06f5",
			"10e8d96f4f778b556b5ff578fd52038b325c2bb57b6500a37b3e9ee005bd79a6",
			"f3d282908c6e59cd3af29b654a59654ef4b4dc0e617acd1b75d6a8a19000cb68",
		}[i] {
			t.Fatal("different double product", name, got)
		}
		got := capturedValues[float32](raw, len(raw)/4, 0)
		want := testcheck.Must(safetensors.ReadF32(reference.Tensors[name]))(t)
		compareConditioning(t, name, got, want, [3]int{2048, 2048, 2560}[i])
		var changed int
		for j, v := range got {
			if dtype.RoundBF16(v) != dtype.RoundBF16(want[j]) {
				changed++
			}
		}
		if changed != [3]int{246, 128, 90}[i] {
			t.Fatal("different BF16 comparison", name, changed)
		}
		return nil
	})
	testcheck.NoError(t, err)
	if at != 3 || !reflect.DeepEqual(a, *prep.SmallFit) || !reflect.DeepEqual(b, prep.Fit) {
		t.Fatal("changed matched fits or output count", at)
	}
}

func readDonorCapture(t *testing.T, prep TemplateCalibration, prefix string, c PilotCapture) captureRows {
	t.Helper()
	stage := testcheck.Must(runrecord.ParseStageReceipt(studyBytes(t, prefix+"stage")))(t)
	source := studyReading[captureSource](t, prefix+"source")
	x := studyReading[captureRows](t, prefix+"capture")
	if stage.ID != c.Stage || stage.State != runrecord.StageCompleted || stage.Attempt != c.Attempts || stage.Node != conditioningNode ||
		stage.Operation != testcheck.Must(artifact.JSONID(artifact.KindEvidence, source))(t) || stage.Operation != x.Operation ||
		source.Recipe != stage.Recipe || prep.Bridge != nil && source.Recipe != prep.Bridge.Encoder || source.Requests != prep.Requests || source.Environment != prep.Environment || source.Build != prep.Build || source.Width != c.Width || source.Comparison ||
		len(stage.Outputs) != 1 || !slices.Equal(stage.Outputs[0].Artifacts, []artifact.ID{testcheck.Must(artifact.JSONID(artifact.KindOutput, x))(t)}) {
		t.Fatal("unbound capture", prefix)
	}
	c.Stage = artifact.ID{}
	if c != x.Cost || len(x.Matrices) != 31 {
		t.Fatal("changed costs or rows", prefix)
	}
	return x
}

// TestQwen4CalibrationMatchesPublishedSolve holds the published calibration
// code at 0749065b and our solve to identical rows of the open panel. The
// final comparison also covers the empty and fixed positive prefix cache.
func TestQwen4CalibrationMatchesPublishedSolve(t *testing.T) {
	t.Parallel()
	const prefix = "qwen4/"
	prep := studyReading[TemplateCalibration](t, prefix+"prepared", prefix+"prepared-replay")
	receipt := prep.Receipt
	prep.Receipt = artifact.ID{}
	if receipt.DigestHex() != "1aa3a2a21171881c3380f820ef66ed2d74841316d13d382de6acafc7abdbb26c" || receipt != testcheck.Must(artifact.JSONID(artifact.KindEvidence, prep))(t) || prep.Bridge == nil || prep.Bridge.Layer != 40 || prep.Parent.String() != MatchedDonorResult {
		t.Fatal("changed Qwen4 panel", receipt)
	}
	rows := testcheck.Must(prep.rows())(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	ref := openCalibrationReference(t, filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "control-study", "a6d3f3b506edc67c", prefix, "upstream.safetensors"), "e8eb11eecfaae931bb3e329b1d8e29ae6ffdc1ac9a9d39a0b5fd9fb2ea8cfd9d")
	x := readDonorCapture(t, prep, prefix, prep.Captures[0])
	raw := bytes.Join(x.Matrices, nil)
	q, data := calibrationRows(t, roots.References("platokeys-0749065b"), x.Cost.Width, capturedValues[float32](raw, len(raw)/4, 0))
	ids, _ := data.requests.sequences(true)
	testcheck.NoError(t, x.check(x.Operation, ids, x.Cost, false))
	if prep.Captures[0].Positions != 688 || data.nativeCacheBytes() != prep.CacheBytes || len(rows) != 5 {
		t.Fatal("changed request count or cache", prep.Captures)
	}
	var exported [][]byte
	index := 3
	compare := func(name string, matrices [][]byte) error {
		t.Helper()
		arm := prep.Arms[index]
		index++
		if name != arm.Name || len(matrices) != 11 || testcheck.Must(data.residuals(matrices))(t) != arm.Errors ||
			arm.Rows.Valid() && arm.Rows != testcheck.Must(artifact.JSONID(artifact.KindOutput, matrices))(t) {
			t.Fatal("changed rendered or diagnostic arm", name)
		}
		buf := bytes.Join(matrices, nil)
		got := capturedValues[float32](buf, len(buf)/4, 0)
		want := testcheck.Must(safetensors.ReadF32(ref.Tensors[name]))(t)
		compareConditioning(t, name, got, want, x.Cost.Width)
		if name == "published-format" {
			exported = matrices
			if artifact.SHA256Hex(buf) != "08305f9c6fa09aca80aae71e51f2929ecb0ad0e989f0d9fabde6186414b2ce1e" {
				t.Fatal("changed double product")
			}
		}
		return nil
	}
	fit := testcheck.Must(q.calibrateRidge(data, compare))(t)
	if !reflect.DeepEqual(fit, prep.Fit) || fit.Trials[fit.Best].Alpha != 0.3 {
		t.Fatal("changed regularization", fit)
	}
	testcheck.NoError(t, compare("cached-native", testcheck.Must(data.cachedNative(exported))(t)))
	if index != len(prep.Arms) {
		t.Fatal("incomplete fit", index)
	}
}
