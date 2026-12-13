package discovery

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/pathidentity"
)

// ExecutionDirectory names the directory a model's capability runs from:
// the most specific of its live recorded directories. A composite whose
// inventory roots at a parent it shares with a sibling repository (LiveEdit
// beside the Wan base it conditions on) records its own directory inside
// that parent too, and resolves only from it; any other model runs from the
// first live directory, as artifact.AvailablePath reads it, a recorded file
// standing for the directory that holds it.
func ExecutionDirectory(ctx context.Context, reader artifact.Reader, model artifact.ID) (string, error) {
	locations, err := reader.Locations(ctx, model)
	if err != nil {
		return "", err
	}
	directory := ""
	for _, fallback := range []bool{false, true} {
		if fallback && directory != "" {
			break
		}
		for _, location := range locations {
			if fallback {
				if location.Kind != artifact.LocationFile {
					continue
				}
			} else if location.Kind != artifact.LocationDirectory {
				continue
			}
			candidate := location.Value
			if location.Kind == artifact.LocationFile {
				candidate = filepath.Dir(candidate)
			}
			live, err := artifact.CanonicalLocalLocation(model, artifact.LocationDirectory, candidate)
			if errors.Is(err, fs.ErrNotExist) {
				// A recorded directory no longer on disk is no live one.
				continue
			}
			if err != nil {
				return "", err
			}
			if directory == "" {
				directory = live.Value
				continue
			}
			nested, err := pathidentity.Contains(directory, live.Value)
			if err != nil {
				return "", err
			}
			if nested {
				directory = live.Value
			}
		}
	}
	if directory == "" {
		return "", fmt.Errorf("discovery: %s has no live recorded directory: %w", model, ErrNoBytesOnDisk)
	}
	return directory, nil
}
