package latentvideo

import (
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"slices"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
)

// upscaleReadingFile is the reading's name in the data root, beside its record of the runtime the reading reads
// (media.ClipRuntimes).
const upscaleReadingFile = "upscale-reading.json"

// ReadUpscaleLevelsCommand is the command that reads the levels into the data root (UpscaleReadingPath), which a
// refusal for a data root that keeps no reading names.
const ReadUpscaleLevelsCommand = "go run ./cmd/evaluate -read-upscale-levels"

// upscaleReadingMode is the permission the reading is written with, as the runtime's record beside it is.
const upscaleReadingMode fs.FileMode = 0o644

// UpscaleReadingPath is where the data root roots keeps the reading of RTX Video Super Resolution's levels the level an
// upscale runs at, where a request names none, is read from (UpscaleReading): beside the record of the runtime it is
// read on, since a reading is of the machine's runtime, card and clips and of no checkout. ReadUpscaleLevelsCommand
// writes it; cmd/validate's upscale-reading cell runs that when the code it runs, the runtime or the machine changes.
func UpscaleReadingPath(roots dataroot.Roots) string {
	return filepath.Join(filepath.Dir(roots.Store), upscaleReadingFile)
}

// UpscaleReading is a reading of the effect's upscaling levels and its repairs on source clips with a ground truth:
// each clip shrunk by a factor and upscaled back by a level, or degraded and repaired at a strength, scored against its
// original by VMAF (FFmpeg's libvmaf) and PSNR. The level an upscale runs at where a request names none is the one
// the data root's reading scores highest (Default), so the default moves only when a reading taken again on another
// runtime, other clips or other code says it does.
type UpscaleReading struct {
	// Read is the day the reading was taken, and Source how: the command and what it read on.
	Read   string `json:"read"`
	Source string `json:"source"`
	// Runtime and Machine are what the reading was read on: NVIDIA's Video Effects runtime (nvvfx.Identity) and the
	// machine (plan.MachineIdentity). One that names none, or not the runtime and machine there are now, is read again.
	Runtime string `json:"runtime,omitzero"`
	Machine string `json:"machine,omitzero"`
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

// ReadUpscaleReading reads the reading the data root roots keeps, and whether it keeps one; one that cannot be read, or
// names a field the reading has not, is an error.
func ReadUpscaleReading(roots dataroot.Roots) (UpscaleReading, bool, error) {
	var reading UpscaleReading
	switch err := jsonfile.DecodeStrict(UpscaleReadingPath(roots), &reading); {
	case errors.Is(err, fs.ErrNotExist):
		return UpscaleReading{}, false, nil
	case err != nil:
		return UpscaleReading{}, false, fmt.Errorf("latent video: the upscale reading %s: %w", UpscaleReadingPath(roots), err)
	}
	return reading, true, nil
}

// WriteUpscaleReading writes reading as the one the data root roots keeps, once it names a default level, and says
// which.
func WriteUpscaleReading(roots dataroot.Roots, reading UpscaleReading) (UpscaleLevel, error) {
	level, err := reading.Default()
	if err != nil {
		return "", err
	}
	return level, jsonfile.Write(UpscaleReadingPath(roots), reading, upscaleReadingMode)
}

// upscaleDefault is the level the current data root's reading names as the default (UpscaleReading.Default), or why it
// names none: a data root that keeps no reading names none. It is read each time it is asked for, so the level follows
// the reading the data root keeps, read again, without the program being built or started again.
func upscaleDefault() (UpscaleLevel, error) {
	roots, err := dataroot.Resolve()
	if err != nil {
		return "", fmt.Errorf("latent video: the upscale reading: %w", err)
	}
	reading, kept, err := ReadUpscaleReading(roots)
	switch {
	case err != nil:
		return "", err
	case !kept:
		return "", fmt.Errorf("latent video: the data root keeps no reading of the upscale levels (%s), so an upscale naming no level has none to run at: read them once (%s)",
			UpscaleReadingPath(roots), ReadUpscaleLevelsCommand)
	}
	return reading.Default()
}
