package latentvideo

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
)

// UpscaleReadingPath is where the checkout keeps the reading of RTX Video Super Resolution's levels the level an
// upscale runs at, where a request names none, is read from (UpscaleReading): written by go run ./cmd/evaluate
// -read-upscale-levels, and built into the program.
const UpscaleReadingPath = "internal/latentvideo/upscale_reading.json"

// upscaleReadingData is the reading at UpscaleReadingPath.
//
//go:embed upscale_reading.json
var upscaleReadingData []byte

// UpscaleReading is a reading of the effect's upscaling levels and its repairs on source clips with a ground truth:
// each clip shrunk by a factor and upscaled back by a level, or degraded and repaired at a strength, scored against its
// original by VMAF (FFmpeg's libvmaf) and PSNR. The level an upscale runs at where a request names none is the one
// this reading scores highest (Default), so the default moves only when a reading taken again on another runtime,
// other clips or other code says it does.
type UpscaleReading struct {
	// Read is the day the reading was taken, and Source how: the command and what it read on.
	Read   string `json:"read"`
	Source string `json:"source"`
	// Clips are the source clips read, by name; none where the reading names them only by count (LevelReading.Clips).
	Clips   []string        `json:"clips,omitempty"`
	Levels  []LevelReading  `json:"levels"`
	Repairs []RepairReading `json:"repairs,omitempty"`
}

// LevelReading is one upscaling level's reading at one factor: the mean over its clips of each clip's VMAF and PSNR
// against its original, the clip shrunk by the factor by averaging each block and upscaled back by the level.
type LevelReading struct {
	Level  UpscaleLevel `json:"level"`
	Factor int          `json:"factor"`
	Clips  int          `json:"clips"`
	VMAF   float64      `json:"vmaf"`
	// PSNR is in dB; zero where the reading kept none.
	PSNR float64 `json:"psnr,omitzero"`
}

// RepairReading is one repair's reading at one strength, a denoise or a deblur: the mean over its clips of each clip's
// VMAF and PSNR against the clean original, the clip degraded the way the repair undoes and repaired at the strength;
// strength 0 is the degraded clip unrepaired.
type RepairReading struct {
	Repair   string  `json:"repair"`
	Strength int     `json:"strength"`
	Clips    int     `json:"clips"`
	VMAF     float64 `json:"vmaf"`
	PSNR     float64 `json:"psnr"`
}

// Default is the level the reading scores highest: of the levels it read at every factor it read any at, the one whose
// mean VMAF summed over those factors is highest. A reading that names a level the effect has not, or reads none at
// every factor, names no default.
func (reading UpscaleReading) Default() (UpscaleLevel, error) {
	var factors []int
	for _, level := range reading.Levels {
		if _, named := upscaleLevels[level.Level]; !named {
			return "", fmt.Errorf("latent video: the upscale reading reads level %q, which the effect has not", level.Level)
		}
		if !slices.Contains(factors, level.Factor) {
			factors = append(factors, level.Factor)
		}
	}
	totals, read := map[UpscaleLevel]float64{}, map[UpscaleLevel]int{}
	for _, level := range reading.Levels {
		totals[level.Level] += level.VMAF
		read[level.Level]++
	}
	best, bestTotal := UpscaleLevel(""), 0.0
	for _, level := range reading.Levels {
		if read[level.Level] == len(factors) && (best == "" || totals[level.Level] > bestTotal) {
			best, bestTotal = level.Level, totals[level.Level]
		}
	}
	if best == "" {
		return "", errors.New("latent video: the upscale reading reads no level at every factor it reads, so it names no default level")
	}
	return best, nil
}

// upscaleDefault is the level the built-in reading names as the default (UpscaleReading.Default), or why it names none,
// read once.
var upscaleDefault = sync.OnceValues(func() (UpscaleLevel, error) {
	decoder := json.NewDecoder(bytes.NewReader(upscaleReadingData))
	decoder.DisallowUnknownFields()
	var reading UpscaleReading
	if err := decoder.Decode(&reading); err != nil {
		return "", fmt.Errorf("latent video: the upscale reading %s: %w", UpscaleReadingPath, err)
	}
	return reading.Default()
})
