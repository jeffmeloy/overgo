package gguf

import (
	"bytes"
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/binaryschema"
	"overgo/internal/quant"
	"overgo/internal/testcheck"
)

func TestQuantizeToConvertsMatricesAndPreservesOtherTensors(t *testing.T) {
	matrixValues := quantizeFixtureValues(64)
	vectorValues := quantizeFixtureValues(32)
	matrixData := float32Bytes(matrixValues)
	vectorData := float32Bytes(vectorValues)
	alreadyQuantized, err := quant.Quantize(DTypeQ4_0, vectorValues)
	testcheck.NoError(t, err)
	var sourceData bytes.Buffer
	err = Write(
		&sourceData,
		[]Metadata{
			{
				Key:   "general.file_type",
				Value: Value{Type: ValueTypeUint32, Data: uint32(0)},
			},
			{
				Key:   "split.no",
				Value: Value{Type: ValueTypeUint16, Data: uint16(0)},
			},
		},
		[]TensorData{
			{
				Name:  "matrix.weight",
				Shape: []uint64{32, 2},
				Type:  DTypeF32,
				Data:  bytes.NewReader(matrixData),
			},
			{
				Name:  "matrix.bias",
				Shape: []uint64{32},
				Type:  DTypeF32,
				Data:  bytes.NewReader(vectorData),
			},
			{
				Name:  "already.weight",
				Shape: []uint64{32, 1},
				Type:  DTypeQ4_0,
				Data:  bytes.NewReader(alreadyQuantized),
			},
		},
		WriteOptions{},
	)
	testcheck.NoError(t, err)
	source := testcheck.Must(Parse(
		bytes.NewReader(sourceData.Bytes()),
		uint64(sourceData.Len()),
		DefaultOptions(),
	))(t)

	var outputData bytes.Buffer
	report := testcheck.Must(source.QuantizeTo(
		&outputData,
		DTypeQ4_0,
		QuantizeOptions{},
	))(t)
	if report.Converted != 1 || report.Preserved != 2 ||
		report.InputBytes != 402 || report.OutputBytes != 182 {
		t.Fatalf("report = %#v", report)
	}
	output := testcheck.Must(Parse(
		bytes.NewReader(outputData.Bytes()),
		uint64(outputData.Len()),
		DefaultOptions(),
	))(t)
	fileType, ok := output.MetadataValue("general.file_type")
	if !ok || fileType.Type != ValueTypeUint32 || fileType.Data != uint32(2) {
		t.Fatalf("general.file_type = %#v, present=%v", fileType, ok)
	}
	version, ok := output.MetadataValue("general.quantization_version")
	if !ok || version.Data != uint32(quantizationVersion) {
		t.Fatalf("general.quantization_version = %#v, present=%v", version, ok)
	}
	if _, ok := output.MetadataValue("split.no"); ok {
		t.Fatal("split metadata was retained")
	}

	wantMatrix := testcheck.Must(quant.Quantize(DTypeQ4_0, matrixValues))(t)
	assertTensorData(t, output, "matrix.weight", DTypeQ4_0, wantMatrix)
	assertTensorData(t, output, "matrix.bias", DTypeF32, vectorData)
	assertTensorData(t, output, "already.weight", DTypeQ4_0, alreadyQuantized)
}

func TestQuantizeSelectsLoopedBlockTensorsByItsRule(t *testing.T) {
	// All tensors have two blocks' worth of elements. Only the first two
	// have both the rank and the row width needed for conversion.
	values := make([]float32, 64)
	for i := range values {
		values[i] = float32(i - 32)
	}
	bf16 := testcheck.Must(quant.Quantize(DTypeBF16, values))(t)
	q8 := testcheck.Must(quant.Quantize(DTypeQ8_0, values))(t)
	f32 := float32Bytes(values)
	var source, result bytes.Buffer
	loops := Metadata{Key: "dory2.num_loops", Value: Value{Type: ValueTypeUint32, Data: uint32(2)}}
	testcheck.NoError(t, Write(&source, []Metadata{loops}, []TensorData{
		{Name: "blk.14.loop_adapter_down.weight", Shape: []uint64{32, 2}, Type: DTypeBF16, Data: bytes.NewReader(bf16)},
		{Name: "loop_cond_up.weight", Shape: []uint64{32, 1, 2}, Type: DTypeF32, Data: bytes.NewReader(f32)},
		{Name: "blk.14.ssm_conv1d.weight", Shape: []uint64{4, 16}, Type: DTypeF32, Data: bytes.NewReader(f32)},
		{Name: "blk.14.loop_gate.bias", Shape: []uint64{64}, Type: DTypeF32, Data: bytes.NewReader(f32)},
		{Name: "state_update.weight", Shape: []uint64{32, 2}, Type: DTypeQ8_0, Data: bytes.NewReader(q8)},
	}, WriteOptions{}))
	parse := func(b *bytes.Buffer) *File {
		return testcheck.Must(Parse(bytes.NewReader(b.Bytes()), uint64(b.Len()), DefaultOptions()))(t)
	}
	input := parse(&source)
	report := testcheck.Must(input.QuantizeTo(&result, DTypeQ8_0, QuantizeOptions{}))(t)
	output := parse(&result)
	got := testcheck.Must(input.CheckQuantization(output, DTypeQ8_0))(t)
	if report.Converted != 2 || report.Preserved != 3 ||
		!slices.Equal(got.Converted["bf16"], []string{"blk.14.loop_adapter_down.weight"}) ||
		!slices.Equal(got.Converted["f32"], []string{"loop_cond_up.weight"}) ||
		!slices.Equal(got.Preserved["f32"], []string{"blk.14.ssm_conv1d.weight", "blk.14.loop_gate.bias"}) ||
		!slices.Equal(got.Preserved["q8_0"], []string{"state_update.weight"}) {
		t.Fatalf("report %+v, inventory %+v", report, got)
	}
	if v, ok := output.MetadataValue(loops.Key); !ok || v != loops.Value {
		t.Fatalf("lost loop count: %+v", v)
	}
	assertTensorData(t, output, "blk.14.loop_adapter_down.weight", DTypeQ8_0, q8)
	assertTensorData(t, output, "loop_cond_up.weight", DTypeQ8_0, q8)
	assertTensorData(t, output, "blk.14.ssm_conv1d.weight", DTypeF32, f32)
	assertTensorData(t, output, "blk.14.loop_gate.bias", DTypeF32, f32)
	assertTensorData(t, output, "state_update.weight", DTypeQ8_0, q8)
	output.Tensors[0].Type = DTypeBF16
	if _, err := input.CheckQuantization(output, DTypeQ8_0); err == nil || !strings.Contains(err.Error(), output.Tensors[0].Name) {
		t.Fatalf("missed unconverted adapter: %v", err)
	}
}

func TestQuantizeToStreamsRequantization(t *testing.T) {
	const elements = 256 * 2049
	values := quantizeFixtureValues(elements)
	sourceTensor := testcheck.Must(quant.Quantize(DTypeQ8_0, values))(t)
	var sourceData bytes.Buffer
	testcheck.NoError(t, Write(
		&sourceData,
		nil,
		[]TensorData{{
			Name:  "large.weight",
			Shape: []uint64{256, 2049},
			Type:  DTypeQ8_0,
			Data:  bytes.NewReader(sourceTensor),
		}},
		WriteOptions{},
	))
	source := testcheck.Must(Parse(
		bytes.NewReader(sourceData.Bytes()),
		uint64(sourceData.Len()),
		DefaultOptions(),
	))(t)

	var outputData bytes.Buffer
	report := testcheck.Must(source.QuantizeTo(
		&outputData,
		DTypeQ5_1,
		QuantizeOptions{},
	))(t)
	if report.Converted != 1 {
		t.Fatalf("report = %#v", report)
	}
	output := testcheck.Must(Parse(
		bytes.NewReader(outputData.Bytes()),
		uint64(outputData.Len()),
		DefaultOptions(),
	))(t)
	dequantized := testcheck.Must(quant.Dequantize(
		DTypeQ8_0,
		sourceTensor,
		elements,
	))(t)
	want := testcheck.Must(quant.Quantize(DTypeQ5_1, dequantized))(t)
	assertTensorData(t, output, "large.weight", DTypeQ5_1, want)
}

func TestQuantizeToMapsExpertImportanceAndWritesProvenance(t *testing.T) {
	const name = "blk.0.ffn_up_exps.weight"
	values := quantizeFixtureValues(256 * 2 * 2)
	importance := make([]float32, 256*2)
	for index := range importance {
		importance[index] = 0.25 + float32((index*17)%29)/9
	}
	var encoded bytes.Buffer
	testcheck.NoError(t, Write(
		&encoded,
		[]Metadata{{
			Key:   "quantize.imatrix.file",
			Value: Value{Type: ValueTypeString, Data: "stale.dat"},
		}},
		[]TensorData{{
			Name:  name,
			Shape: []uint64{256, 2, 2},
			Type:  DTypeF32,
			Data:  bytes.NewReader(float32Bytes(values)),
		}},
		WriteOptions{},
	))
	source := testcheck.Must(Parse(bytes.NewReader(encoded.Bytes()), uint64(encoded.Len()), DefaultOptions()))(t)
	var outputData bytes.Buffer
	report := testcheck.Must(source.QuantizeTo(&outputData, DTypeIQ2XXS, QuantizeOptions{
		Importance:           map[string][]float32{name: importance},
		ImportanceFile:       "fixture-imatrix.gguf",
		ImportanceDatasets:   []string{"fixture", "ignored"},
		ImportanceChunkCount: 7,
	}))(t)
	if report.Converted != 1 || report.Preserved != 0 {
		t.Fatalf("report = %#v", report)
	}
	output := testcheck.Must(Parse(bytes.NewReader(outputData.Bytes()), uint64(outputData.Len()), DefaultOptions()))(t)
	expanded := make([]float32, len(values))
	for row := range 4 {
		expert := row / 2
		copy(expanded[row*256:(row+1)*256], importance[expert*256:(expert+1)*256])
	}
	want := testcheck.Must(quant.QuantizeWeighted(DTypeIQ2XXS, values, expanded))(t)
	assertTensorData(t, output, name, DTypeIQ2XXS, want)
	for key, expected := range map[string]any{
		"quantize.imatrix.file":          "fixture-imatrix.gguf",
		"quantize.imatrix.dataset":       "fixture",
		"quantize.imatrix.entries_count": int64(1),
		"quantize.imatrix.chunks_count":  int64(7),
	} {
		value, ok := output.MetadataValue(key)
		if !ok || value.Data != expected {
			t.Fatalf("%s = %#v, present=%v", key, value, ok)
		}
	}
}

func TestQuantizeToRequiresImportanceExceptOptionalWeights(t *testing.T) {
	for _, name := range []string{"blk.0.attn_q.weight", "token_embd.weight", "output.weight"} {
		t.Run(name, func(t *testing.T) {
			values := quantizeFixtureValues(256)
			var encoded bytes.Buffer
			testcheck.NoError(t, Write(&encoded, nil, []TensorData{{
				Name: name, Shape: []uint64{256, 1}, Type: DTypeF32,
				Data: bytes.NewReader(float32Bytes(values)),
			}}, WriteOptions{}))
			source := testcheck.Must(Parse(bytes.NewReader(encoded.Bytes()), uint64(encoded.Len()), DefaultOptions()))(t)
			var output bytes.Buffer
			report, err := source.QuantizeTo(&output, DTypeIQ1S, QuantizeOptions{})
			optional := optionalImportanceTensor(name)
			if !optional {
				if err == nil || !strings.Contains(err.Error(), "requires importance") {
					t.Fatalf("error = %v", err)
				}
				return
			}
			testcheck.NoError(t, err)
			if report.Converted != 0 || report.Preserved != 1 {
				t.Fatalf("report = %#v", report)
			}
		})
	}
}

func TestQuantizeToRejectsForcedMisalignedTarget(t *testing.T) {
	values := quantizeFixtureValues(62)
	var encoded bytes.Buffer
	testcheck.NoError(t, Write(
		&encoded,
		nil,
		[]TensorData{{
			Name:  "odd.weight",
			Shape: []uint64{31, 2},
			Type:  DTypeF32,
			Data:  bytes.NewReader(float32Bytes(values)),
		}},
		WriteOptions{},
	))
	source := testcheck.Must(Parse(
		bytes.NewReader(encoded.Bytes()),
		uint64(encoded.Len()),
		DefaultOptions(),
	))(t)
	if _, err := source.QuantizeTo(
		&bytes.Buffer{},
		DTypeQ4_0,
		QuantizeOptions{
			ShouldQuantize: func(TensorInfo) bool { return true },
		},
	); err == nil || !strings.Contains(err.Error(), "row size") {
		t.Fatalf("misaligned target error = %v", err)
	}
}

func quantizeFixtureValues(count int) []float32 {
	values := make([]float32, count)
	for index := range values {
		values[index] = float32(math.Sin(float64(index)*0.071)*4.5) +
			float32((index%11)-5)*0.015625
	}
	return values
}

func float32Bytes(values []float32) []byte {
	return binaryschema.LittleEndian.Float32s(values)
}

func assertTensorData(
	t *testing.T,
	file *File,
	name string,
	dataType DType,
	want []byte,
) {
	t.Helper()
	tensor, ok := file.Tensor(name)
	if !ok {
		t.Fatalf("tensor %q is missing", name)
	}
	if tensor.Type != dataType {
		t.Fatalf("tensor %q type = %s, want %s", name, tensor.Type, dataType)
	}
	got := make([]byte, tensor.Size)
	testcheck.NoError(t, file.ReadTensorData(tensor, got))
	if !bytes.Equal(got, want) {
		t.Fatalf("tensor %q data mismatch", name)
	}
}
