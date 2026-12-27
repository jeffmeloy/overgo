package latentvideo

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

// FinishStoredClip streams a saved MP4 through the same device effects and
// encoder as newly drawn frames. A preview is a half-open frame interval
// played alongside the original. Only a full export copies the source tracks.
func (finish ClipFinish) FinishStoredClip(ctx context.Context, data []byte, from, to int) (out EncodedVideo, err error) {
	return finish.renderStored(ctx, data, from, to, nil)
}

func (finish ClipFinish) renderStored(ctx context.Context, data []byte, from, to int, sr *storedVSR) (out EncodedVideo, err error) {
	if err := ctx.Err(); err != nil {
		return out, err
	}
	if err := finish.Validate(); err != nil {
		return out, err
	}
	if !media.OpensAsMP4(data) {
		return out, errors.New("choose an MP4 video to finish")
	}
	if sr == nil && finish.None() && from == 0 && to == 0 {
		err = out.DecodeContent(artifact.Content{Data: data, Descriptor: artifact.Descriptor{MediaType: media.MP4MediaType}})
		return out, err
	}
	shape, err := media.MP4FrameGrid(data)
	if err != nil {
		return out, err
	}
	full := from == 0 && to == 0
	if full {
		to = shape.Frames
	}
	if sr == nil && finish.None() || from < 0 || from >= to || to > shape.Frames {
		return out, errors.New("choose effects and an interval within the saved clip")
	}
	scale := max(1, finish.Upscale)
	width, height := shape.Width*scale, shape.Height*scale
	if sr != nil {
		layout, err := sr.layout(shape)
		if err != nil {
			return out, err
		}
		width, height = layout.output.X, layout.output.Y
	}
	if width > artifact.MaxContentBytes/float32Bytes/height || width%chromaSubsampling != 0 || height%chromaSubsampling != 0 {
		return out, errors.New("the finished frame must fit a decoded image with even sides")
	}
	dir, err := os.MkdirTemp("", "overgo-finish-*")
	if err != nil {
		return out, err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
	if err := os.WriteFile(filepath.Join(dir, "source.mp4"), data, 0600); err != nil {
		return out, err
	}
	if err := checkStoredClip(ctx, dir, shape); err != nil {
		return out, err
	}
	encoder, codec, err := storedEncoder(ctx, shape.FPS, !full)
	if err != nil {
		return out, err
	}
	encoder.muxDir, encoder.storedSource, encoder.copyTracks = dir, true, full
	if sr != nil {
		encoder.encoding.Finish = sr.record(codec)
		out, err = writeClip(ctx, encoder, func(sink VideoFrameSink) error {
			return sr.stream(ctx, encoder.ffmpeg, dir, shape, from, to, sink)
		})
	} else {
		f, setupErr := newFinishingEncoder(encoder, finish, UnitPixels)
		if setupErr != nil {
			return out, errors.Join(setupErr, encoder.Close())
		}
		f.encodedBy = codec
		out, err = writeClip(ctx, f, func(sink VideoFrameSink) error {
			plane := shape.Width * shape.Height
			pixels := make([]float32, media.RGBChannels*plane)
			return streamStoredClip(ctx, encoder.ffmpeg, dir, shape, from, to, func(i int, raw []byte) error {
				for j := range plane {
					for c := range media.RGBChannels {
						pixels[c*plane+j] = float32(raw[j*media.RGBChannels+c]) / 255
					}
				}
				return sink(i, pixels, shape.Height, shape.Width)
			})
		})
	}
	if err != nil {
		return EncodedVideo{}, err
	}
	decoded, err := media.MP4FrameGrid(out.Data)
	if err != nil || decoded.Frames != to-from || decoded.FPS != shape.FPS || decoded.Width != width || decoded.Height != height {
		return EncodedVideo{}, errors.Join(err, errors.New("finished clip changed frame count, dimensions or timing"))
	}
	out.SourceClip, err = artifact.IdentifyBytes(artifact.KindFile, data)
	return out, errors.Join(err, ctx.Err())
}

// Use AVC for comparisons even on machines with NVENC. Some browsers
// playing the original AVC take have no HEVC decoder.
func storedEncoder(ctx context.Context, fps int, preview bool) (*mp4Encoder, string, error) {
	if preview {
		ffmpeg, err := media.FFmpeg()
		if err != nil {
			return nil, "", err
		}
		encoder, err := NewMP4Encoder(ctx, ffmpeg, fps, UnitPixels)
		return encoder, "libx264: browser preview", err
	}
	ffmpeg, err := media.ResolveFFmpeg("", nvencEncoder)
	if err != nil {
		return nil, "", err
	}
	return newFinishedMP4Encoder(ctx, ffmpeg, fps, UnitPixels)
}

// PrepareStoredClip identifies the runtime and encoder before looking for a
// reusable export. No frame, device or encoder process is opened here.
func (finish ClipFinish) PrepareStoredClip(ctx context.Context, e media.ClipEnhancement, fps int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
	if err := finish.Validate(); err != nil {
		return media.Encoding{}, nil, err
	}
	var sr *storedVSR
	if e.VideoSR != 0 {
		if !finish.None() {
			return media.Encoding{}, nil, errors.New("choose either Kandinsky VSR or RTX effects")
		}
		var err error
		sr, err = newStoredVSR(ctx, e, fps)
		if err != nil {
			return media.Encoding{}, nil, err
		}
	} else if finish.None() || e.Cuts != "" {
		return media.Encoding{}, nil, errors.New("choose a video effect and use cut frames only with Kandinsky VSR")
	}
	encoder, codec, err := storedEncoder(ctx, fps, e.To != 0)
	if err != nil {
		return media.Encoding{}, nil, err
	}
	identity := encoder.encoding
	render := finish.FinishStoredClip
	if sr != nil {
		identity.Finish = sr.record(codec)
		render = func(ctx context.Context, data []byte, from, to int) (EncodedVideo, error) {
			return finish.renderStored(ctx, data, from, to, sr)
		}
	} else {
		identity.Finish, err = finish.record(codec)
		if err != nil {
			return media.Encoding{}, nil, err
		}
	}
	return identity, func(data []byte) ([]byte, media.Encoding, error) {
		video, err := render(ctx, data, e.From, e.To)
		return video.Data, video.Encoding, err
	}, nil
}

// The output encoder writes square pixels and SDR BT.709. Reject sources
// that require a different transfer function, orientation or start time.
func checkStoredClip(ctx context.Context, dir string, shape media.MP4Shape) error {
	raw, err := processcontrol.Output(ctx, processcontrol.Command{Path: "ffprobe", Dir: dir, Args: []string{"-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-select_streams", "v:0", "-show_entries", "format=start_time:stream=width,height,sample_aspect_ratio,start_time,color_transfer,color_primaries,color_space:stream_side_data=rotation", "-of", "json", "source.mp4"}})
	if err != nil {
		return fmt.Errorf("read the saved video stream: %w", err)
	}
	var probe struct {
		Format struct {
			Start string `json:"start_time"`
		}
		Streams []struct {
			Space         string `json:"color_space"`
			Width, Height int
			Aspect        string                   `json:"sample_aspect_ratio"`
			Start         string                   `json:"start_time"`
			Transfer      string                   `json:"color_transfer"`
			Primaries     string                   `json:"color_primaries"`
			SideData      []struct{ Rotation int } `json:"side_data_list"`
		}
	}
	if err := json.Unmarshal(raw, &probe); err != nil || len(probe.Streams) != 1 {
		return errors.Join(err, errors.New("expected one video stream"))
	}
	s := probe.Streams[0]
	for _, side := range s.SideData {
		if side.Rotation != 0 {
			return errors.New("rotate the source pixels before finishing")
		}
	}
	if s.Width != shape.Width || s.Height != shape.Height || s.Aspect != "" && s.Aspect != "1:1" || s.Transfer != "" && s.Transfer != "bt709" || s.Primaries != "" && s.Primaries != "bt709" || s.Space != "" && s.Space != "bt709" {
		return errors.New("choose square pixels and standard BT.709 color for video finishing")
	}
	// FFmpeg subtracts the container origin on input. A fragmented silent
	// clip can have a nonzero origin because of reordered frames.
	if s.Start != probe.Format.Start {
		return errors.New("choose a clip whose first frame starts with the media timeline")
	}
	return nil
}

// Backpressure from the encoder bounds decoded storage to one RGB frame.
// Closing the read side also unblocks the supervisor on cancellation.
func streamStoredClip(ctx context.Context, ffmpeg, dir string, shape media.MP4Shape, from, to int, sink func(int, []byte) error) error {
	ctx, cancel := context.WithCancel(ctx)
	reader, writer := io.Pipe()
	done := make(chan struct{})
	go func() {
		defer close(done)
		var log processcontrol.TailWriter
		// MP4FrameGrid checks sample durations. Also require every decoded
		// presentation timestamp to land on the grid. A dropped frame here
		// makes the exact-length read below fail before anything is saved.
		filter := fmt.Sprintf("trim=start_frame=%d:end_frame=%d,select='eq(pts,round((n+%d)/(%d*TB)))'", from, to, from, shape.FPS)
		args := []string{"-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file", "-f", "mov", "-i", "source.mp4", "-map", "0:v:0", "-vf", filter, "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"}
		r, err := processcontrol.Run(ctx, processcontrol.Command{Dir: dir, Path: ffmpeg, Args: args, Stdout: writer, Stderr: &log})
		if err != nil || r.ExitCode != 0 {
			err = errors.Join(err, fmt.Errorf("decode saved video: exit %d: %s", r.ExitCode, log.Tail()))
		}
		_ = writer.CloseWithError(err)
	}()
	defer func() { cancel(); _ = reader.Close(); <-done }()
	plane := shape.Width * shape.Height
	raw := make([]byte, media.RGBChannels*plane)
	for i := range to - from {
		if err := ctx.Err(); err != nil {
			return err
		}
		if _, err := io.ReadFull(reader, raw); err != nil {
			return fmt.Errorf("read frame %d on the %d fps grid: %w", from+i, shape.FPS, err)
		}
		if err := sink(i, raw); err != nil {
			return err
		}
	}
	n, err := io.Copy(io.Discard, reader)
	if err != nil || n != 0 {
		return errors.Join(err, fmt.Errorf("saved video has %d unexpected bytes", n))
	}
	return nil
}
