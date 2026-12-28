package bookstudio

import (
	"context"
	"errors"
	"image"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// Frame is zero-based in the retained shot. A boundary is always frame zero.
type frameChange struct {
	Frame       int     `json:"frame"`
	Picture     float64 `json:"picture"`
	Light       float64 `json:"light"`
	PictureJump bool    `json:"picture_jump"`
	LightJump   bool    `json:"light_jump"`
}

func (c frameChange) jump() bool { return c.PictureJump || c.LightJump }

// ShotPictures keeps raw changes across deliberate cuts apart from
// continuation joins and within-shot warnings. No still has a fault label.
type ShotPictures struct {
	SHA256         string        `json:"video_sha256"`
	ScriptLighting string        `json:"script_lighting,omitempty"`
	Frames         int           `json:"frames"`
	Join           *frameChange  `json:"join,omitempty"`
	Cut            *frameChange  `json:"cut,omitempty"`
	Jumps          []frameChange `json:"within_shot_jumps,omitempty"`
	Still          int           `json:"still_frames"`
	StillShare     float64       `json:"still_share"`
	ReviewStill    bool          `json:"review_still"`
}

// right[0] measures the incoming edge when a predecessor is available.
// Only that edge sees movement on both sides. Even a very large deliberate
// cut must not raise the local threshold for the next few frames.
func readPictures(left, right []shift, transition string) ShotPictures {
	now := limitsNow()
	r := ShotPictures{Frames: len(right)}
	if len(left) > 0 && (transition == "continuation" || transition == "cut") {
		edge := now.JumpAround.count() + 1
		tail := left[max(0, len(left)-edge):]
		step := changeAt(slices.Concat(tail, right[:min(len(right), edge)]), len(tail))
		step.Frame = 0
		if transition == "cut" {
			r.Cut = &step
		} else {
			r.Join = &step
		}
	}
	for i := 1; i < len(right); i++ {
		if step := changeAt(right, i); step.jump() {
			r.Jumps = append(r.Jumps, step)
		}
		if right[i].picture < now.StillPicture.Value {
			r.Still++
		}
	}
	if r.Frames > 0 {
		r.StillShare = float64(r.Still) / float64(r.Frames)
	}
	r.ReviewStill = float64(r.Still) > now.StillShare.Value*float64(r.Frames)
	return r
}

// ChapterPictures reads consecutive selected shots, retaining one picture
// and its local motion for the next labelled boundary. Reset at a gap.
type ChapterPictures struct {
	last image.Image
	tail []shift
}

func (c *ChapterPictures) ReadShot(ctx context.Context, data []byte, trimIn, trimOut int, transition string) (*ShotPictures, error) {
	now := limitsNow()
	grid, err := media.MP4FrameGrid(data)
	if err != nil || grid.FPS != now.FramesPerSecond.count() || grid.Frames > now.LongestClipFrames.count() || trimIn < 0 || trimOut < 0 || trimIn >= grid.Frames-trimOut {
		return nil, errors.Join(err, errors.New("invalid BookStudio shot clock or trim"))
	}
	frames, err := media.DecodeEncodedVideoAt(ctx, data, "", now.FramesPerSecond.Value, grid.Frames+1, now.WatchedWidth.count(), now.WatchedHeight.count())
	if err != nil || len(frames) != grid.Frames {
		return nil, errors.Join(err, errors.New("incomplete BookStudio shot"))
	}
	frames = frames[trimIn : grid.Frames-trimOut]
	var changes []shift
	if c.last != nil {
		changes = shifts(slices.Concat([]image.Image{c.last}, frames))[1:]
	} else {
		changes = shifts(frames)
	}
	report := readPictures(c.tail, changes, transition)
	report.SHA256 = artifact.SHA256Hex(data)
	c.last = frames[len(frames)-1]
	c.tail = changes[max(0, len(changes)-now.JumpAround.count()-1):]
	return &report, nil
}
