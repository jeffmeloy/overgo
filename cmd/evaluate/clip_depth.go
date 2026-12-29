package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/vitencoder"
)

// The 25 selected v14 takes from the look exchange. Use the first 81
// frames at native cadence and a square crop at StereoGraft's resolution.
// Scaling 1344 x 768 to height 512 gives 896 columns before cropping.
const (
	depthProject = "4588d7f30e550f985c7dde467093e17c105cc020954fab7b8ddb722e9f6844a3"
	depthTakes   = "b2d0f888250e864d8c3a6c26e058c86f78967b47a5d552e49ef38575b9b28e5d"
	depthSide    = 512
	depthWide    = 896
	depthFrames  = 81
)

type depthSeries struct {
	// Raw stores the minimum, median and maximum per frame. Changes
	// counts the shifted cells that changed over each consecutive pair.
	Raw     [][3]float32
	Cells   int
	Changes []int
}

type depthTake struct {
	Shot, File, SHA256 string
	Series             depthSeries
}

type depthRecord struct {
	Project         string
	Model, Decoder  artifact.ID
	Cell, Disparity int
	Takes           []depthTake
	Slide           depthSeries
}

func (r *depthRecord) pin(root string) error {
	data, err := artifact.ReadContentFile(filepath.Join(root, "full", "project.json"))
	if err != nil {
		return err
	}
	r.Project = artifact.SHA256Hex(data)
	if r.Project != depthProject {
		return errors.New("expected the pinned v14 look exchange project")
	}
	var p bookProject
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	for _, ch := range p.Chapters {
		for _, scene := range ch.Scenes {
			for _, shot := range scene.Shots {
				for _, a := range shot.Attempts {
					if a.ID != shot.Selected {
						continue
					}
					file := filepath.Join("master_rebuild_2", p.ID, a.Path)
					id, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, file))
					if err != nil {
						return err
					}
					r.Takes = append(r.Takes, depthTake{Shot: shot.ID, File: filepath.ToSlash(file), SHA256: id.DigestHex()})
				}
			}
		}
	}
	if !r.pinned() {
		return errors.New("the 25 selected v14 takes have changed")
	}
	return nil
}

func (r depthRecord) pinned() bool {
	var pins strings.Builder
	for _, t := range r.Takes {
		_, path, ok := strings.Cut(t.File, "/video/")
		if !ok {
			return false
		}
		fmt.Fprintf(&pins, "%s  video/%s\n", t.SHA256, path)
	}
	return len(r.Takes) == 25 && artifact.SHA256Hex([]byte(pins.String())) == depthTakes
}

func measureClipDepth(ctx context.Context, root string) (r depthRecord, err error) {
	if err = r.pin(root); err != nil {
		return r, err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return r, err
	}
	profile, err := latentvideo.ResolveProfile(roots.ResolveModelPath("Wan2.1-T2V-1.3B"))
	if err != nil {
		return r, err
	}
	r.Cell, r.Disparity = profile.Policy.VAEStride[2], media.StereoDisparity
	if r.Cell != profile.Policy.VAEStride[1] || depthSide%r.Cell != 0 || (depthWide-depthSide)%r.Cell != 0 {
		return r, errors.New("Wan latent cells do not divide the crop")
	}
	ffmpeg, err := media.FFmpeg()
	if err != nil {
		return r, err
	}
	if r.Decoder, err = artifact.IdentifyFile(artifact.KindFile, ffmpeg); err != nil {
		return r, err
	}
	path, err := vitencoder.DepthAnythingPath()
	if err != nil {
		return r, err
	}
	if r.Model, err = artifact.IdentifyFile(artifact.KindFile, path); err != nil {
		return r, err
	}
	read, release, err := vitencoder.OpenClipDepth(ctx, path, r.Model)
	if err != nil {
		return r, err
	}
	defer func() { err = errors.Join(err, release()) }()
	for i, t := range r.Takes {
		frames, err := media.DecodeVideoFileAt(ctx, filepath.Join(root, t.File), ffmpeg, 24, depthFrames, depthWide, depthSide)
		if err != nil || len(frames) != depthFrames {
			return r, errors.Join(err, fmt.Errorf("%s decoded %d frames", t.Shot, len(frames)))
		}
		if i == 0 {
			r.Slide, err = r.series(frames[:1], read, true)
			if err != nil {
				return r, err
			}
		}
		r.Takes[i].Series, err = r.series(frames, read, false)
		if err != nil {
			return r, err
		}
		fmt.Fprintln(os.Stderr, "measured", t.Shot)
	}
	return r, nil
}

func (r *depthRecord) series(frames []image.Image, read vitencoder.ClipDepth, slide bool) (s depthSeries, err error) {
	n, start, step := len(frames), (depthWide-depthSide)/2, 0
	if slide {
		n, start, step = (depthWide-depthSide)/r.Cell+1, 0, 1
	}
	grid := depthSide / r.Cell
	s.Cells = grid * (grid - step)
	var planes [][]float32
	var low, high float32
	for i := range n {
		x := start + i*step*r.Cell
		src, ok := frames[min(i, len(frames)-1)].(interface {
			SubImage(image.Rectangle) image.Image
		})
		if !ok {
			return s, errors.New("decoded frame does not support cropping")
		}
		pixels, err := media.ScaleBilinearLikeComfyUI(src.SubImage(image.Rect(x, 0, x+depthSide, depthSide)), depthSide, depthSide)
		if err != nil {
			return s, err
		}
		z, err := read(pixels, depthSide, depthSide)
		if err != nil {
			return s, err
		}
		plane, err := media.BilinearLikeComfyUI(z, depthSide, depthSide, 1, grid, grid)
		if err != nil {
			return s, err
		}
		planes = append(planes, plane)
		slices.Sort(z)
		mid := len(z) / 2
		s.Raw = append(s.Raw, [3]float32{z[0], z[mid-1]/2 + z[mid]/2, z[len(z)-1]})
		if i == 0 {
			low, high = z[0], z[len(z)-1]
		}
		low, high = min(low, z[0]), max(high, z[len(z)-1])
	}
	// A move right by one cell puts last frame's column x+1 at x.
	// Exclude the newly revealed border in every row.
	e := media.ClipEnhancement{Disparity: r.Disparity}
	prev := make([]int, grid*grid)
	for i, plane := range planes {
		changed := 0
		for k, z := range plane {
			d := e.StereoShift(z, low, high, r.Cell)
			if i > 0 && k%grid < grid-step && prev[k+step] != d {
				changed++
			}
			prev[k] = d
		}
		if i > 0 {
			s.Changes = append(s.Changes, changed)
		}
	}
	return s, nil
}
