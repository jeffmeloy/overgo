package bookstudio

import (
	"context"
	"errors"
	"image"
	"math"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

type shotBoundary struct {
	At   int    `json:"at"`
	Kind string `json:"kind"`
}

// Work on the selected occurrence's picture clock. A cutaway replaces
// the picture, never the dialogue. Match the renderer's hold at its end.
func (st *Studio) boundaries(ctx context.Context, s *State, req cueRequest) ([]shotBoundary, error) {
	if s.Revision != req.Revision {
		return nil, ErrChanged
	}
	screen := find(s.Screens, func(r *Screen) bool { return r.Shot == req.Shot })
	if s.SequenceError != "" || s.Production.Mode != movie || screen == nil || !screen.Clip.Valid() {
		return nil, errors.New("choose a movie shot with a picture")
	}
	now := limitsNow()
	fps, step := now.FramesPerSecond.count(), frameSamples()
	count := screen.Samples / step
	if count <= 0 || screen.Samples%step != 0 || count > now.LongestClipFrames.count() {
		return nil, errors.New("choose a shot within the movie frame limit")
	}
	files := []artifact.ID{screen.Clip}
	for _, c := range screen.Pictures {
		files = append(files, c.Picture)
	}
	var found []shotBoundary
	err := st.stored(ctx, files, func(folder string) error {
		read := func(file artifact.ID, first, n int) ([]image.Image, error) {
			return media.DecodeVideoRangeAt(ctx, filepath.Join(folder, file.DigestHex()), float64(fps), first, n, now.WatchedWidth.count(), now.WatchedHeight.count())
		}
		frames, err := read(screen.Clip, screen.Offset/step, count)
		if err != nil || len(frames) != count {
			return errors.Join(err, errors.New("incomplete movie shot"))
		}
		for _, c := range screen.Pictures {
			start, end := framesCovering(c.From, mixRate, fps), framesCovering(c.To, mixRate, fps)
			if start < 0 || end > count {
				return errors.New("picture outside shot")
			}
			if end <= start {
				continue
			}
			first := c.Offset / step
			if first > 0 {
				desc, ok, err := st.Store.Artifact(ctx, c.Picture)
				if err != nil || !ok {
					return errors.Join(err, errors.New("missing picture insert"))
				}
				if desc.MediaType != media.MP4MediaType {
					first = 0
				} else {
					shape, err := media.MP4FileShape(filepath.Join(folder, c.Picture.DigestHex()))
					if err != nil || shape.Frames <= 0 || shape.FPS <= 0 {
						return errors.Join(err, errors.New("cannot locate the last insert frame"))
					}
					first = min(first, framesCovering(shape.Frames, shape.FPS, fps)-1)
				}
			}
			insert, err := read(c.Picture, first, end-start)
			if err != nil || len(insert) == 0 {
				return errors.Join(err, errors.New("no frames at the selected insert offset"))
			}
			for i := start; i < end; i++ {
				frames[i] = insert[min(i-start, len(insert)-1)]
			}
		}
		found = shotBoundaries(frames)
		return nil
	})
	return found, err
}

// Reuse the calibrated local jump detector for hard cuts. For a gradual
// transition, propose the middle only when its endpoints differ by a
// full cut, it fits a dissolve and there is no hard cut within it.
func shotBoundaries(frames []image.Image) []shotBoundary {
	now := limitsNow()
	span := int(math.Round(now.DissolveSeconds.Value * now.FramesPerSecond.Value))
	changes := shifts(frames)
	out := []shotBoundary{}
	moving := func(s shift) bool {
		return s.picture*float64(span) > now.JumpPicture.Value || s.light*float64(span) > now.JumpLight.Value
	}
	for i := 1; i < len(changes); {
		if changeAt(changes, i).jump() {
			out = append(out, shotBoundary{i * frameSamples(), "Cut"})
			i++
			continue
		}
		if !moving(changes[i]) {
			i++
			continue
		}
		start := i
		for i < len(changes) && moving(changes[i]) && !changeAt(changes, i).jump() {
			i++
		}
		if i-start < 2 || i-start > span {
			continue
		}
		total := shifts([]image.Image{frames[start-1], frames[i-1]})
		if changeAt(total, 1).jump() {
			out = append(out, shotBoundary{((start + i - 1) / 2) * frameSamples(), "Possible dissolve"})
		}
	}
	return out
}
