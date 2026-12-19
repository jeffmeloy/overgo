package modelartifact

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/quant"
	"overgo/internal/tensorstats"
)

func MeasureGGUF(
	inventory TensorInventoryDocument,
	file *gguf.File,
	policy MeasurementPolicy,
) (TensorMeasurementDocument, error) {
	if file == nil || inventory.Format != TensorFormatGGUF || len(file.Tensors) != len(inventory.Tensors) {
		return TensorMeasurementDocument{}, errors.New("model artifact: incompatible GGUF measurement source")
	}
	if err := inventory.ValidateIdentity(); err != nil {
		return TensorMeasurementDocument{}, err
	}
	measurements := make([]TensorMeasurement, 0, len(file.Tensors))
	// Every tensor is sampled first; the spectra then spend what the budget has left.
	var spectra []func() error
	meter := readMeter{limit: policy.MaxReadBytes, format: "GGUF"}
	for _, tensor := range file.Tensors {
		fact, ok := inventory.Tensor(tensor.Name)
		if !ok || fact.Storage != strings.ToLower(tensor.Type.String()) || fact.Bytes != tensor.Size ||
			!slices.Equal(fact.Shape, tensor.Shape[:tensor.Dimensions]) {
			return TensorMeasurementDocument{}, fmt.Errorf("model artifact: tensor %q differs from inventory", tensor.Name)
		}
		samples, elements, err := sampleGGUFTensorValues(file, tensor, policy.MaxSamplesPerTensor, meter.charge)
		if err != nil {
			return TensorMeasurementDocument{}, err
		}
		measurement, err := measurementFromSamples(tensor.Name, elements, samples)
		if err != nil {
			return TensorMeasurementDocument{}, err
		}
		index, dims := len(measurements), tensor.Shape[:tensor.Dimensions]
		spectra = append(spectra, func() error {
			return collectMatrixSpectrum(&measurements[index], &meter, dims, policy.SpectralMaxDim,
				tensor.Size, func() ([]float64, error) { return fullGGUFTensorValues(file, tensor) })
		})
		measurements = append(measurements, measurement)
	}
	for _, spectrum := range spectra {
		if err := spectrum(); err != nil {
			return TensorMeasurementDocument{}, err
		}
	}
	return newTensorMeasurementDocument(inventory.ID, policy, meter.used, measurements)
}

// readMeter is the single owner of a measurement run's read budget: every
// byte that leaves storage -- sampled or spectral, any format -- is charged
// before it is read, so recorded ReadBytes can never understate the reads.
type readMeter struct {
	used   uint64
	limit  uint64
	format string
}

func (m *readMeter) fits(bytes uint64) bool { return m.used <= m.limit && bytes <= m.limit-m.used }

func (m *readMeter) charge(bytes uint64) error {
	if m.used > m.limit || bytes > m.limit-m.used {
		return fmt.Errorf("model artifact: %s measurement exceeds read budget", m.format)
	}
	m.used += bytes
	return nil
}

// collectMatrixSpectrum: budgeted normalized spectrum measurement.
func collectMatrixSpectrum(
	measurement *TensorMeasurement,
	meter *readMeter,
	extents []uint64,
	maxExtent uint64,
	fullBytes uint64,
	read func() ([]float64, error),
) error {
	if !checked.Nonzero(maxExtent) {
		return nil // spectral not attempted: status stays empty by contract
	}
	if !tensorstats.IsMatrix(extents) {
		measurement.SpectralStatus = SpectralNotApplicable
		return nil
	}
	// A matrix too large for the extent, or whose full read the remaining
	// budget cannot cover, is deferred: the pass still measures every tensor.
	if extents[0] > maxExtent || extents[1] > maxExtent || !meter.fits(fullBytes) {
		measurement.SpectralStatus = SpectralDeferred
		return nil
	}
	if err := meter.charge(fullBytes); err != nil {
		return err
	}
	data, err := read()
	if err != nil {
		return err
	}
	value, ok := tensorstats.EffectiveRankOf(data, int(extents[1]), int(extents[0]))
	if !ok {
		measurement.SpectralStatus = SpectralNotApplicable
		return nil
	}
	measurement.EffectiveRank = value
	measurement.SpectralStatus = SpectralComputed
	return nil
}

// fullGGUFTensorValues reads and dequantizes every element of a GGUF tensor in
// storage order. It is sampleGGUFTensorValues at full coverage: with the sample
// count equal to the block count, evenlySpacedIndex is the identity, so the read
// is sequential. Callers must bound the tensor size (see SpectralMaxDim) and charge
// its read, as collectMatrixSpectrum does before it calls.
func fullGGUFTensorValues(file *gguf.File, tensor gguf.TensorInfo) ([]float64, error) {
	values, _, err := sampleGGUFTensorValues(file, tensor, math.MaxUint64, nil)
	return values, err
}

// sampleGGUFTensorValues evenly samples up to maxSamples stored values from one
// GGUF tensor, dequantizing each sampled block to float64, and returns the
// samples and the tensor's total element count. charge, where set, is charged the
// bytes the samples read at their checked geometry, before anything is allocated or
// read for them. The sampling is deterministic (evenly spaced blocks) so repeated
// reads agree.
func sampleGGUFTensorValues(file *gguf.File, tensor gguf.TensorInfo, maxSamples uint64, charge func(uint64) error) ([]float64, uint64, error) {
	traits, ok := tensor.Type.Traits()
	if !ok {
		return nil, 0, fmt.Errorf("model artifact: tensor %q has unsupported storage", tensor.Name)
	}
	elements, err := tensor.ElementCount()
	blocks, aligned := traits.BlockCount(elements)
	if err != nil || !aligned {
		return nil, 0, errors.Join(err, fmt.Errorf("model artifact: tensor %q has invalid block geometry", tensor.Name))
	}
	blockSamples := min(blocks, maxSamples/traits.BlockSize)
	sampleElements, elementOK := checked.Mul64(blockSamples, traits.BlockSize)
	capacity, capacityOK := checked.Int(sampleElements)
	bytesRead, bytesOK := checked.Bytes(blockSamples, traits.TypeSize)
	if !checked.Nonzero(blockSamples) || !elementOK || !capacityOK || !bytesOK {
		return nil, 0, errors.New("model artifact: invalid GGUF measurement policy")
	}
	if charge != nil {
		if err := charge(bytesRead); err != nil {
			return nil, 0, err
		}
	}
	samples := make([]float64, 0, capacity)
	storage := make([]byte, traits.TypeSize)
	values := make([]float32, traits.BlockSize)
	for sample := range blockSamples {
		block := evenlySpacedIndex(sample, blockSamples, blocks)
		if err := file.ReadTensorRange(tensor, block*traits.TypeSize, storage); err != nil {
			return nil, 0, err
		}
		if err := quant.DequantizeInto(tensor.Type, storage, values); err != nil {
			return nil, 0, err
		}
		for _, value := range values {
			samples = append(samples, float64(value))
		}
	}
	return samples, elements, nil
}

func evenlySpacedIndex(sample, sampleCount, population uint64) uint64 {
	quotient, remainder := population/sampleCount, population%sampleCount
	return sample*quotient + sample*remainder/sampleCount
}
