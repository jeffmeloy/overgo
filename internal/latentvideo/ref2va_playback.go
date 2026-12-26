package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strconv"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/recipecontract"
)

// Retain one encoded picture track and its generated sound in the exclusive
// session. Never keep the decoded driving recording or an entire RGB movie.
type ref2vaPlayback struct {
	picture struct {
		latent          string
		size, preview   image.Point
		frames, visible int
		tool            artifact.ID
	}
	sound struct {
		latent string
		frames int
		phase  int
		format recipecontract.AudioFormat
	}
	generated media.DecodedAudio
	clip      EncodedVideo
}

func (p *ref2vaPlayback) play(ctx context.Context, o FL2VAOutput, tracks fl2vaTracks, driving *media.DecodedAudio, phase int) (EncodedVideo, error) {
	if p == nil {
		return o.mux(ctx, tracks)
	}
	if err := context.Cause(ctx); err != nil {
		return EncodedVideo{}, err
	}
	var next ref2vaPlayback
	v := tracks.clip.Video
	next.picture.size, next.picture.preview = image.Pt(v.Width, v.Height), tracks.preview
	next.picture.frames, next.picture.visible = v.Frames, v.Frames
	if tracks.visible > 0 {
		next.picture.visible = tracks.visible
	}
	next.picture.latent = artifact.SHA256Hex(driver.Bytes(tracks.clip.VideoLatent))
	next.sound.frames = v.Frames
	next.sound.phase = phase
	if driving != nil {
		next.sound.format = driving.Format
		next.sound.latent = artifact.SHA256Hex(driver.Bytes(driving.Samples))
	} else {
		next.sound.latent = artifact.SHA256Hex(driver.Bytes(tracks.clip.AudioLatent))
		if next.sound == p.sound {
			if err := boundFiles(map[string]string{o.audioPath: o.audioID.DigestHex()}); err != nil {
				return EncodedVideo{}, err
			}
			next.generated = p.generated
		}
		decode := tracks.audio
		tracks.audio = func(ctx context.Context) (media.DecodedAudio, error) {
			if next.generated.Samples == nil {
				var err error
				next.generated, err = decode(ctx)
				if err != nil {
					return media.DecodedAudio{}, err
				}
			}
			return next.generated, nil
		}
	}
	var err error
	next.picture.tool = p.picture.tool
	if p.picture == next.picture {
		if err := boundFiles(map[string]string{o.videoPath: o.videoID.DigestHex()}); err != nil {
			return EncodedVideo{}, err
		}
		ffmpeg, err := media.ResolveFFmpeg("", "libx264", "aac")
		if err != nil {
			return EncodedVideo{}, err
		}
		if next.picture.tool, err = artifact.IdentifyFile(artifact.KindFile, ffmpeg); err != nil {
			return EncodedVideo{}, err
		}
		if p.picture == next.picture {
			if next.sound == p.sound {
				return p.copyClip(), context.Cause(ctx)
			}
			next.clip, err = replaceRef2VASound(ctx, ffmpeg, p.clip, tracks)
			if err != nil {
				return EncodedVideo{}, err
			}
		}
	}
	if next.clip.Data == nil {
		next.clip, err = o.mux(ctx, tracks)
		if err != nil {
			return EncodedVideo{}, err
		}
		next.picture.tool = next.clip.Encoding.Tool
	}
	if err := context.Cause(ctx); err != nil {
		return EncodedVideo{}, err
	}
	*p = next
	return p.copyClip(), nil
}

func (p *ref2vaPlayback) copyClip() EncodedVideo {
	out := p.clip
	out.Data = slices.Clone(out.Data)
	out.Encoding.Args = slices.Clone(out.Encoding.Args)
	return out
}

// With identical refined pictures and a new first-pass sound, keep the
// original H.264 packets. Allow FFmpeg to write a fresh AAC edit list.
func replaceRef2VASound(ctx context.Context, ffmpeg string, clip EncodedVideo, tracks fl2vaTracks) (out EncodedVideo, err error) {
	dir, err := os.MkdirTemp("", "overgo-mux-*")
	if err != nil {
		return out, err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
	encoder := mp4Encoder{muxDir: dir}
	if err = encoder.prepareAudio(ctx, tracks.audio); err != nil {
		return out, err
	}
	format := encoder.audio.Format
	args := []string{"-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ar", strconv.FormatUint(format.SampleRate, 10), "-ac", strconv.Itoa(int(format.Channels)), "-i", "audio.f32", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", "-f", "mp4", "clip.mp4"}
	if _, err = processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: ffmpeg, Dir: dir, Args: args, Stdin: bytes.NewReader(clip.Data)}); err != nil {
		return out, err
	}
	out = clip
	out.Encoding.Args = args
	out.Data, err = os.ReadFile(filepath.Join(dir, "clip.mp4"))
	return out, err
}
