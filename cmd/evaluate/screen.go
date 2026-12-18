package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/vitencoder"
)

// pictureExtensions are the files a render writes a picture to; any other output is a clip, embedded by its frames.
var pictureExtensions = []string{".png", ".jpg", ".jpeg"}

// imageEmbedder gives a picture's pooled embedding: the vision encoder on the card.
type imageEmbedder interface {
	Embed(ctx context.Context, image []byte) ([]float32, error)
}

// screenRequest is what the screen reads of a draw's request.
type screenRequest struct {
	Prompt string      `json:"prompt"`
	Seed   json.Number `json:"seed"`
}

// screenArm is a render's arm in a screen (evaluation.MatchArms): each draw by its prompt and, where bySeed, its seed,
// and its draws' requests by key.
func screenArm(drawn renderManifest, bySeed bool) (evaluation.PresetArm, map[string]screenRequest, error) {
	arm, requests := evaluation.PresetArm{Format: drawn.clipFormat()}, map[string]screenRequest{}
	for _, key := range slices.Sorted(maps.Keys(drawn.Draws)) {
		media := drawn.Draws[key]
		var request screenRequest
		if err := json.Unmarshal(media.Request, &request); err != nil || request.Prompt == "" || request.Seed == "" {
			return arm, nil, fmt.Errorf("evaluate: draw %s names no prompt and seed (%v)", key, err)
		}
		asked := strconv.Quote(request.Prompt)
		if bySeed {
			asked += " at seed " + request.Seed.String()
		}
		arm.Draws = append(arm.Draws, evaluation.MatchedDraw{Request: asked, Key: key, Environment: media.Environment})
		requests[key] = request
	}
	return arm, requests, nil
}

// screenPaths screens the candidate render directory against the reference's: each reference output is matched to the
// candidate's at its prompt and seed, and to the reseeded directory's at its prompt and another seed, which the
// reference path drew with its model, recipe and settings (evaluation.MatchArms).
func screenPaths(ctx context.Context, encoder imageEmbedder, candidate, reference, reseeded string) (evaluation.Screen, error) {
	var drawn [3]renderManifest
	for at, directory := range []string{reference, candidate, reseeded} {
		var err error
		if drawn[at], err = readRender(directory); err != nil {
			return evaluation.Screen{}, fmt.Errorf("evaluate: read the render manifest of %s: %w", directory, err)
		}
	}
	referenceManifest, candidateManifest, reseededManifest := drawn[0], drawn[1], drawn[2]
	asked, requests, err := screenArm(referenceManifest, true)
	if err != nil {
		return evaluation.Screen{}, err
	}
	answered, _, err := screenArm(candidateManifest, true)
	if err != nil {
		return evaluation.Screen{}, err
	}
	// A GIF beside an MP4 lies apart by its palette as well as its model, so the arms agree in format first.
	same, err := evaluation.MatchArms(asked, answered)
	if err != nil {
		return evaluation.Screen{}, fmt.Errorf("evaluate: the candidate %s beside the reference %s: %w", candidate, reference, err)
	}
	if reseededManifest.Model != referenceManifest.Model || reseededManifest.Recipe != referenceManifest.Recipe || !maps.Equal(reseededManifest.Settings, referenceManifest.Settings) {
		return evaluation.Screen{}, fmt.Errorf("evaluate: %s was drawn by %s under %s with %v, not by the reference path, %s under %s with %v",
			reseeded, reseededManifest.Model, reseededManifest.Recipe, reseededManifest.Settings, referenceManifest.Model, referenceManifest.Recipe, referenceManifest.Settings)
	}
	byPrompt, _, err := screenArm(referenceManifest, false)
	if err != nil {
		return evaluation.Screen{}, err
	}
	again, reseededRequests, err := screenArm(reseededManifest, false)
	if err != nil {
		return evaluation.Screen{}, err
	}
	another, err := evaluation.MatchArms(byPrompt, again)
	if err != nil {
		return evaluation.Screen{}, fmt.Errorf("evaluate: the reseeded %s beside the reference %s: %w", reseeded, reference, err)
	}
	cases := make([]evaluation.ScreenCase, 0, len(same))
	for _, key := range slices.Sorted(maps.Keys(same)) {
		if seed := requests[key].Seed; reseededRequests[another[key]].Seed == seed {
			return evaluation.Screen{}, fmt.Errorf("evaluate: the reseeded directory drew %q at the reference's own seed %s, not another", requests[key].Prompt, seed)
		}
		var embedded [3][]float32
		for at, file := range []string{filepath.Join(reference, referenceManifest.Draws[key].File), filepath.Join(candidate, candidateManifest.Draws[same[key]].File),
			filepath.Join(reseeded, reseededManifest.Draws[another[key]].File)} {
			if embedded[at], err = embedOutput(ctx, encoder, file); err != nil {
				return evaluation.Screen{}, err
			}
		}
		cases = append(cases, evaluation.ScreenCase{
			Name:      referenceManifest.Draws[key].File,
			Candidate: cosineDistance(embedded[0], embedded[1]),
			Reseeded:  cosineDistance(embedded[0], embedded[2]),
		})
	}
	return evaluation.ScreenCandidate(cases)
}

// embedOutput is a rendered output's embedding: a picture's own, or the mean of a clip's sampled frames' unit
// embeddings.
func embedOutput(ctx context.Context, encoder imageEmbedder, path string) ([]float32, error) {
	if slices.Contains(pictureExtensions, strings.ToLower(filepath.Ext(path))) {
		picture, err := os.ReadFile(dataroot.ReadPath(path))
		if err != nil {
			return nil, err
		}
		return encoder.Embed(ctx, picture)
	}
	frames, err := media.DecodeVideoFile(ctx, path, "", frameSampleFPS, frameSampleCount)
	if err != nil || len(frames) == 0 {
		return nil, fmt.Errorf("evaluate: decode the frames of %s: %d frames, %v", path, len(frames), err)
	}
	var mean []float32
	for _, frame := range frames {
		var encoded bytes.Buffer
		if err := png.Encode(&encoded, frame); err != nil {
			return nil, err
		}
		vector, err := encoder.Embed(ctx, encoded.Bytes())
		if err != nil {
			return nil, err
		}
		if mean == nil {
			mean = make([]float32, len(vector))
		}
		var squares float64
		for _, value := range vector {
			squares += float64(value) * float64(value)
		}
		norm := math.Sqrt(squares)
		if len(vector) != len(mean) || norm == 0 {
			return nil, fmt.Errorf("evaluate: a frame of %s embeds to an empty vector or another width", path)
		}
		for index, value := range vector {
			mean[index] += float32(float64(value) / norm / float64(len(frames)))
		}
	}
	return mean, nil
}

// cosineDistance is one minus the cosine of two embeddings; NaN where either is empty, which the screen refuses.
func cosineDistance(a, b []float32) float64 {
	return 1 - evaluation.Cosine(a, b)
}

// runScreen opens the image encoder at encoderPath on the card of device and screens the candidate render directory.
func runScreen(ctx context.Context, encoderPath string, device int, candidate, reference, reseeded string) error {
	encoder, err := vitencoder.Load(encoderPath)
	if err != nil {
		return err
	}
	card, err := encoder.OpenCard(ctx, device)
	if err != nil {
		return err
	}
	screen, err := screenPaths(ctx, card, candidate, reference, reseeded)
	if err != nil {
		return errors.Join(err, card.Close())
	}
	printScreen(screen)
	return card.Close()
}

// printScreen prints each case where the candidate lies farther from the reference than another seed, and the
// screen's counts: a diagnostic, which refuses no candidate.
func printScreen(screen evaluation.Screen) {
	for _, screened := range screen.Cases {
		if screened.Farther() {
			fmt.Printf("screen: %s lies %.4f from the reference, another seed %.4f\n", screened.Name, screened.Candidate, screened.Reseeded)
		}
	}
	fmt.Println("screen: " + screen.Says())
}
