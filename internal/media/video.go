package media

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/processcontrol"
	"overgo/internal/tensor"
)

const (
	// GIFMediaType identifies Graphics Interchange Format video content.
	GIFMediaType = "image/gif"
	// MP4MediaType identifies MPEG-4 video content.
	MP4MediaType = "video/mp4"
	// PNGFramesMediaType identifies a clip carried as its frames, each a PNG,
	// one after another: every pixel as it was, where a GIF keeps 256 colours
	// a frame. It is what FFmpeg writes when it pipes a clip's frames.
	PNGFramesMediaType = "application/vnd.overgo.png-frames"
	// PDFMediaType identifies a PDF document a file part carries.
	PDFMediaType = "application/pdf"
)

// centisecondsPerSecond is the GIF delay field's unit, from the GIF89a format.
const centisecondsPerSecond = 100

// GIFFrameDelay quantizes consecutive frame boundaries to GIF centiseconds.
// Rounding each boundary bounds total duration error to half a centisecond.
func GIFFrameDelay(framesPerSecond, frameIndex int) (int, error) {
	if framesPerSecond <= 0 || framesPerSecond > centisecondsPerSecond || frameIndex < 0 {
		return 0, errors.New("media: frame rate or index cannot be represented by positive GIF delays")
	}
	// Whole seconds cancel between boundaries. Reduce the index first to
	// avoid multiplying an unbounded frame count by the format timebase.
	withinSecond := frameIndex % framesPerSecond
	boundary := func(frame int) int {
		return (frame*centisecondsPerSecond + framesPerSecond/2) / framesPerSecond
	}
	return boundary(withinSecond+1) - boundary(withinSecond), nil
}

// ValidateEncodedRGBVideo validates a typed encoded-video publication.
func ValidateEncodedRGBVideo(data []byte, mediaType, expectedMediaType string, frames, channels, height, width, fps int) error {
	if len(data) == 0 || mediaType != expectedMediaType || !checked.PositiveInts(frames, height, width, fps) || channels != RGBChannels {
		return errors.New("media: invalid encoded RGB video")
	}
	return nil
}

// ValidatePlanarVideo validates flat channel-major video storage.
func ValidatePlanarVideo[T any](pixels []T, channels, frames, height, width int) error {
	if !checked.PositiveInts(channels, frames, height, width) {
		return errors.New("media: invalid planar video geometry")
	}
	if err := checked.Length(pixels, channels, frames, height, width); err != nil {
		return fmt.Errorf("media: planar video: %w", err)
	}
	return nil
}

// CopyPlanarFrames copies a contiguous temporal span between channel-major
// planar video tensors.
func CopyPlanarFrames[T any](destination []T, destinationFrames, destinationStart int, source []T, sourceFrames, sourceStart, channels, frames, spatial int) error {
	if !checked.PositiveInts(destinationFrames, sourceFrames, channels, spatial) || !checked.NonNegativeInts(destinationStart, sourceStart, frames) {
		return errors.New("media: invalid planar frame copy")
	}
	destinationEnd, ok := checked.AddInt(destinationStart, frames)
	if !ok || destinationEnd > destinationFrames {
		return errors.New("media: destination frame copy is out of range")
	}
	sourceEnd, ok := checked.AddInt(sourceStart, frames)
	if !ok || sourceEnd > sourceFrames {
		return errors.New("media: source frame copy is out of range")
	}
	destinationElements := channels * destinationFrames * spatial
	sourceElements := channels * sourceFrames * spatial
	if len(destination) < destinationElements || len(source) < sourceElements {
		return errors.New("media: planar frame storage is too short")
	}
	for channel := range channels {
		destinationOffset := (channel*destinationFrames + destinationStart) * spatial
		sourceOffset := (channel*sourceFrames + sourceStart) * spatial
		copy(destination[destinationOffset:destinationOffset+frames*spatial], source[sourceOffset:sourceOffset+frames*spatial])
	}
	return nil
}

func DecodeGIF(reader io.Reader, maximum int) ([]image.Image, error) {
	if reader == nil || !checked.PositiveInts(maximum) {
		return nil, errors.New("media: GIF reader or frame limit is invalid")
	}
	decoded, err := gif.DecodeAll(reader)
	if err != nil {
		return nil, err
	}
	return composeGIF(decoded, maximum, -1)
}

func composeGIF(decoded *gif.GIF, maximum, selected int) ([]image.Image, error) {
	if len(decoded.Image) == tensor.FirstOffset || !checked.PositiveInts(decoded.Config.Width, decoded.Config.Height) {
		return nil, errors.New("media: GIF has no frames")
	}
	bounds := image.Rect(tensor.FirstOffset, tensor.FirstOffset, decoded.Config.Width, decoded.Config.Height)
	background := color.Color(color.Transparent)
	if palette, ok := decoded.Config.ColorModel.(color.Palette); ok && int(decoded.BackgroundIndex) < len(palette) {
		background = palette[decoded.BackgroundIndex]
	}
	canvas := image.NewRGBA(bounds)
	draw.Draw(canvas, bounds, image.NewUniform(background), image.Point{}, draw.Src)
	frames := make([]image.Image, tensor.FirstOffset, len(decoded.Image))
	for index, frame := range decoded.Image {
		if frame == nil || !frame.Bounds().In(bounds) {
			return nil, errors.New("media: GIF frame geometry is invalid")
		}
		disposal := byte(gif.DisposalNone)
		if index < len(decoded.Disposal) {
			disposal = decoded.Disposal[index]
		}
		var before *image.RGBA
		if disposal == gif.DisposalPrevious {
			before = CloneRGBA(canvas)
		}
		draw.Draw(canvas, frame.Bounds(), frame, frame.Bounds().Min, draw.Over)
		if index == selected {
			return []image.Image{canvas}, nil
		}
		if selected < 0 {
			frames = append(frames, CloneRGBA(canvas))
		}
		switch disposal {
		case gif.DisposalBackground:
			draw.Draw(canvas, frame.Bounds(), image.NewUniform(background), image.Point{}, draw.Src)
		case gif.DisposalPrevious:
			canvas = before
		}
	}
	return sampleFrames(frames, maximum), nil
}

// DecodeSampledFrame reads one display instant on a zero-based fps grid.
// Use the actual GIF delays, including variable frame durations. Only a
// checked MP4 enters the video decoder, forced to its local demuxer.
func DecodeSampledFrame(ctx context.Context, data []byte, kind string, fps, index int) (image.Image, error) {
	invalid := errors.New("media: missing or invalid sampled frame")
	if fps <= 0 || index < 0 {
		return nil, invalid
	}
	// Bound a decoded RGBA canvas by the inline media limit.
	fits := func(w, h int) bool { return w > 0 && h > 0 && w <= artifact.MaxContentBytes/4/h }
	switch kind {
	case PNGMediaType, "image/jpeg", GIFMediaType:
		config, format, err := image.DecodeConfig(bytes.NewReader(data))
		if err != nil || "image/"+format != kind || !fits(config.Width, config.Height) {
			return nil, errors.Join(invalid, err)
		}
		if kind != GIFMediaType {
			if index != 0 {
				return nil, invalid
			}
			if kind == PNGMediaType {
				return png.Decode(bytes.NewReader(data))
			}
			return jpeg.Decode(bytes.NewReader(data))
		}
		decoded, err := gif.DecodeAll(bytes.NewReader(data))
		if err != nil {
			return nil, err
		}
		var end int
		for i, delay := range decoded.Delay {
			end += delay
			if index == 0 || float64(index)/float64(fps) < float64(end)/centisecondsPerSecond {
				frames, err := composeGIF(decoded, 1, i)
				if err != nil {
					return nil, err
				}
				return frames[0], nil
			}
		}
	case MP4MediaType:
		shape, err := DecodeMP4Shape(data)
		if err != nil || !OpensAsMP4(data) || !fits(shape.Width, shape.Height) {
			return nil, errors.Join(invalid, err)
		}
		ffmpeg, err := ResolveFFmpeg("")
		if err != nil {
			return nil, err
		}
		frames, err := decodeEncodedFile(data, func(path string) ([]image.Image, error) {
			return decodeFFmpegFrames(ctx, ffmpeg, path, float64(fps), 1, ":round=up,trim=start_frame="+strconv.Itoa(index), "-protocol_whitelist", "file", "-f", "mov")
		})
		if err != nil {
			return nil, err
		}
		return frames[0], nil
	}
	return nil, invalid
}

func sampleFrames(frames []image.Image, maximum int) []image.Image {
	if len(frames) <= maximum {
		return frames
	}
	result := make([]image.Image, maximum)
	if maximum == tensor.SingletonExtent {
		result[tensor.FirstOffset] = frames[tensor.FirstOffset]
		return result
	}
	for index := range result {
		source := index * (len(frames) - tensor.SingletonExtent) / (maximum - tensor.SingletonExtent)
		result[index] = frames[source]
	}
	return result
}

func DecodeEncodedVideo(ctx context.Context, data []byte, configuredFFmpeg string, fps float64, maximum int) ([]image.Image, error) {
	if len(data) == tensor.FirstOffset {
		return nil, errors.New("media: encoded video is empty")
	}
	if err := validateVideoDecode(fps, maximum); err != nil {
		return nil, err
	}
	if bytes.HasPrefix(data, []byte("GIF87a")) || bytes.HasPrefix(data, []byte("GIF89a")) {
		return DecodeGIF(bytes.NewReader(data), maximum)
	}
	ffmpeg, err := ResolveFFmpeg(configuredFFmpeg)
	if err != nil {
		return nil, err
	}
	return decodeEncodedFile(data, func(path string) ([]image.Image, error) {
		return decodeFFmpegFrames(ctx, ffmpeg, path, fps, maximum, "")
	})
}

func DecodeVideoFile(ctx context.Context, path, configuredFFmpeg string, fps float64, maximum int) ([]image.Image, error) {
	if err := validateVideoDecode(fps, maximum); err != nil {
		return nil, err
	}
	absolutePath, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	if strings.EqualFold(filepath.Ext(path), ".gif") {
		file, err := os.Open(dataroot.ReadPath(absolutePath))
		if err != nil {
			return nil, err
		}
		frames, decodeErr := DecodeGIF(file, maximum)
		return frames, errors.Join(decodeErr, file.Close())
	}
	ffmpeg, err := ResolveFFmpeg(configuredFFmpeg)
	if err != nil {
		return nil, err
	}
	return decodeFFmpegFrames(ctx, ffmpeg, absolutePath, fps, maximum, "")
}

func validateVideoDecode(fps float64, maximum int) error {
	if !checked.PositiveInts(maximum) || !checked.PositiveFinite64(fps) {
		return errors.New("media: video FPS or frame limit is invalid")
	}
	return nil
}

// DecodeVideoFileAt decodes a clip's first frames like DecodeVideoFile, each
// scaled to width by height as FFmpeg decodes it, by averaging the pixels a
// smaller one covers: a clip cut for a model to edit is given at the size the
// model works at.
func DecodeVideoFileAt(ctx context.Context, path, configuredFFmpeg string, fps float64, maximum, width, height int) ([]image.Image, error) {
	return decodeVideoFileSized(ctx, path, configuredFFmpeg, fps, 0, maximum, width, height, ":flags=area")
}

// DecodeEncodedVideoAt applies DecodeVideoFileAt to the bytes whose digest was checked.
func DecodeEncodedVideoAt(ctx context.Context, data []byte, configuredFFmpeg string, fps float64, maximum, width, height int) ([]image.Image, error) {
	return decodeEncodedFile(data, func(path string) ([]image.Image, error) {
		return DecodeVideoFileAt(ctx, path, configuredFFmpeg, fps, maximum, width, height)
	})
}

// DecodeVideoRangeAt samples on the same frame grid as DecodeVideoFileAt
// and discards the prefix before scaling or retaining any output frames.
func DecodeVideoRangeAt(ctx context.Context, path string, fps float64, first, maximum, width, height int) ([]image.Image, error) {
	return decodeVideoFileSized(ctx, path, "", fps, first, maximum, width, height, ":flags=area")
}

// DecodeVideoFileCovering decodes a clip's first frames like
// DecodeVideoFileAt, but keeps each frame's proportions: the frame is scaled
// until it covers width by height and its middle is taken. A clip cut to a
// square, for a model that works at one, is not squashed into it.
func DecodeVideoFileCovering(ctx context.Context, path, configuredFFmpeg string, fps float64, maximum, width, height int) ([]image.Image, error) {
	size := strconv.Itoa(width) + ":" + strconv.Itoa(height)
	return decodeVideoFileSized(ctx, path, configuredFFmpeg, fps, 0, maximum, width, height, ":force_original_aspect_ratio=increase:flags=area,crop="+size)
}

// DecodeEncodedVideoCovering decodes an encoded clip's first frames as
// DecodeVideoFileCovering decodes a file's.
//   - the bytes are read from a file of their own, removed after
//   - a file because an MP4 whose index box follows its media cannot be read from a pipe past FFmpeg's read buffer (FFmpeg refuses it as a "partial file").
func DecodeEncodedVideoCovering(ctx context.Context, data []byte, configuredFFmpeg string, fps float64, maximum, width, height int) ([]image.Image, error) {
	return decodeEncodedFile(data, func(path string) ([]image.Image, error) {
		return DecodeVideoFileCovering(ctx, path, configuredFFmpeg, fps, maximum, width, height)
	})
}

// decodeEncodedFile provides a seekable snapshot for formats whose index follows their payload.
func decodeEncodedFile(data []byte, decode func(string) ([]image.Image, error)) ([]image.Image, error) {
	file, err := os.CreateTemp("", "overgo-clip-*")
	if err != nil {
		return nil, err
	}
	defer os.Remove(file.Name())
	if _, err := file.Write(data); err != nil {
		return nil, errors.Join(err, file.Close())
	}
	if err := file.Close(); err != nil {
		return nil, err
	}
	return decode(file.Name())
}

// ResizeSiting ends the options of every FFmpeg scale that resizes a clip's frames. It says where the clip's colour
// samples sit, at the centre, as every reference and reading of a resized frame was made. FFmpeg 9.0 took the centre
// whatever the clip's own tag said and 9.1 takes the tag, so a system upgrade moved the colours of a resized frame by up
// to 21 levels of 255 and no line of ours had changed (campaign-closeout/colour-siting). A frame decoded at its own size
// is the same under both.
const ResizeSiting = ":in_chroma_loc=center"

// decodeVideoFileSized decodes a clip's first frames through the frame-rate
// filter and a scale to width by height that ends in fit, the scale's
// options and any filter after it.
func decodeVideoFileSized(ctx context.Context, path, configuredFFmpeg string, fps float64, first, maximum, width, height int, fit string) ([]image.Image, error) {
	if err := validateVideoDecode(fps, maximum); err != nil {
		return nil, err
	}
	if !checked.PositiveInts(width, height) {
		return nil, errors.New("media: video frame size is invalid")
	}
	absolutePath, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	ffmpeg, err := ResolveFFmpeg(configuredFFmpeg)
	if err != nil {
		return nil, err
	}
	scale := ",scale=" + strconv.Itoa(width) + ":" + strconv.Itoa(height) + ResizeSiting + fit
	if first < 0 {
		return nil, errors.New("media: negative first video frame")
	}
	if first > 0 {
		scale = ",trim=start_frame=" + strconv.Itoa(first) + ",setpts=PTS-STARTPTS" + scale
	}
	return decodeFFmpegFrames(ctx, ffmpeg, absolutePath, fps, maximum, scale)
}

func decodeFFmpegFrames(ctx context.Context, ffmpeg, input string, fps float64, maximum int, scale string, inputOptions ...string) ([]image.Image, error) {
	filter := "fps=" + strconv.FormatFloat(fps, 'g', -tensor.SingletonExtent, float64Bits) + scale
	framePipe, frameSink := io.Pipe()
	var stderr processcontrol.TailWriter
	supervised, err := processcontrol.Start(ctx, processcontrol.Command{
		Path: ffmpeg,
		Args: slices.Concat([]string{
			"-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
		}, inputOptions, []string{
			"-i", dataroot.ReadPath(input), "-vf", filter, "-frames:v", strconv.Itoa(maximum),
			// Keep PNG's pixel formats and frame boundaries. The local reader
			// consumes each frame immediately, so skip prediction and compression.
			"-f", "image2pipe", "-vcodec", "png", "-pred", "none", "-compression_level", "0", "pipe:1",
		}),
		Stdout: frameSink,
		Stderr: &stderr,
	})
	if err != nil {
		return nil, errors.Join(err, frameSink.Close())
	}
	done := make(chan error, 1)
	go func() {
		receipt, err := supervised.Wait(ctx)
		if err != nil || receipt.ExitCode != 0 && !receipt.TreeTerminated {
			err = errors.Join(err, fmt.Errorf("media: FFmpeg exit %d: %s", receipt.ExitCode, strings.TrimSpace(stderr.Tail())))
		}
		done <- errors.Join(err, frameSink.Close())
	}()
	frames, err := DecodePNGFrames(framePipe, maximum)
	if err != nil {
		// Wait joins the stdout copier. Release a blocked write before
		// waiting even if the child has already exited.
		return nil, errors.Join(err, framePipe.Close(), supervised.Terminate(), <-done)
	}
	_, drainErr := io.Copy(io.Discard, framePipe)
	if err := errors.Join(drainErr, <-done); err != nil {
		return nil, err
	}
	if len(frames) == 0 {
		return nil, errors.New("media: FFmpeg produced no video frames")
	}
	return frames, nil
}

// DecodePNGFrames reads up to maximum consecutive pictures. Only EOF
// between pictures ends a clip. png.Decode reports unexpected EOF even
// when no part of another picture was available.
func DecodePNGFrames(src io.Reader, maximum int) ([]image.Image, error) {
	reader := bufio.NewReader(src)
	var frames []image.Image
	for len(frames) < maximum {
		if _, err := reader.Peek(1); err == io.EOF {
			break
		} else if err != nil {
			return nil, err
		}
		frame, err := png.Decode(reader)
		if err != nil {
			return nil, fmt.Errorf("media: source frame %d: %w", len(frames), err)
		}
		frames = append(frames, frame)
	}
	return frames, nil
}

// FFmpeg is the FFmpeg a served clip is written and read with, and an upload
// of one is accepted for (ResolveFFmpeg with none named).
//   - one resolution for the clip runtime and the server's intake, so an MP4 is accepted exactly when one can be written and read.
func FFmpeg() (string, error) {
	return ResolveFFmpeg("")
}

// ResolveFFmpeg is the FFmpeg configured names, else the first the machine holds that lists every encoder asked for,
// else the first it holds (ffmpegCandidates): one resolution for a clip's writer and its reader, so the judge reads a
// render with the FFmpeg that wrote it (cycle-lanes/ffmpeg-setting), and no session names one (clip-runtimes/do). The
// choice is noted (readnotes.Runtime), so what a run kept is held by the FFmpeg it ran.
func ResolveFFmpeg(configured string, encoders ...string) (string, error) {
	if configured = strings.TrimSpace(configured); configured != "" {
		if _, err := os.Stat(configured); err != nil {
			return "", fmt.Errorf("media: FFmpeg executable: %w", err)
		}
		return readnotes.Runtime(configured), nil
	}
	recorded, record, err := ReadClipRuntimes()
	if err != nil {
		return "", err
	}
	candidates, err := ffmpegCandidates(recorded, record)
	if err != nil {
		return "", err
	}
	chosen, err := chooseFFmpeg(candidates, encoders)
	return readnotes.Runtime(chosen), err
}

// The box an MP4 opens with (ISO/IEC 14496-12 section 4.3): its type follows
// the box's 32-bit size, so it ends at byte 8. The format fixes both, so
// neither is reconsidered.
const (
	mp4FileType    = "ftyp"
	mp4FileTypeEnd = 8
)

// OpensAsMP4 says the bytes open with an MP4's file type box, so bytes of another form labelled as one are told apart
// before they are published or exported.
func OpensAsMP4(data []byte) bool {
	return len(data) >= mp4FileTypeEnd && string(data[mp4FileTypeEnd-len(mp4FileType):mp4FileTypeEnd]) == mp4FileType
}

// MP4Dimensions reads the first video track's coded display width and height
// from an ISO-BMFF MP4 payload (moov -> trak -> tkhd) without launching FFmpeg.
func MP4Dimensions(data []byte) (width, height int, ok bool) {
	if !OpensAsMP4(data) {
		return 0, 0, false
	}
	var walk func(buf []byte) (int, int, bool)
	walk = func(buf []byte) (int, int, bool) {
		for len(buf) >= 8 {
			size := uint64(binary.BigEndian.Uint32(buf[:4]))
			kind := string(buf[4:8])
			header := uint64(8)
			switch size {
			case 0:
				size = uint64(len(buf))
			case 1:
				if len(buf) < 16 {
					return 0, 0, false
				}
				size = binary.BigEndian.Uint64(buf[8:16])
				header = 16
			}
			if size < header || size > uint64(len(buf)) {
				return 0, 0, false
			}
			payload := buf[header:size]
			switch kind {
			case "moov", "trak":
				if w, h, found := walk(payload); found {
					return w, h, true
				}
			case "tkhd":
				if len(payload) >= 84 {
					offset := 76
					if payload[0] == 1 {
						offset = 88
					}
					if len(payload) >= offset+8 {
						w := int(binary.BigEndian.Uint32(payload[offset:offset+4]) >> 16)
						h := int(binary.BigEndian.Uint32(payload[offset+4:offset+8]) >> 16)
						if w > 0 && h > 0 {
							return w, h, true
						}
					}
				}
			}
			buf = buf[size:]
		}
		return 0, 0, false
	}
	return walk(data)
}

// Encoding is the program a clip's bytes were written by, so the clip names what would write it again: the
// executable's identity and the arguments it was given. A clip overgo writes itself (a GIF), and one decoded from its
// bytes, holds none.
type Encoding struct {
	Tool artifact.ID `json:"tool"`
	Args []string    `json:"args"`
	// Finish is how the clip's frames were finished on the card before they were encoded; none where they were not.
	Finish *Finish `json:"finish,omitempty"`
}

// Finish records RTX levels and libraries or a video SR recipe and
// model manifest, together with the scale and encoder.
type Finish struct {
	Method  string        `json:"method,omitzero"`
	Levels  []uint32      `json:"levels"`
	Scale   float64       `json:"scale"`
	Runtime []artifact.ID `json:"runtime"`
	// Encoder is the encoder the finished clip was written by (hevc_nvenc), and why where it is not NVENC.
	Encoder string `json:"encoder,omitzero"`
}

// IsZero says the clip names no program.
func (e Encoding) IsZero() bool { return !e.Tool.Valid() && len(e.Args) == 0 && e.Finish == nil }

// EncodingOf is the encoding a generation's output says wrote it; an output that names none says none.
func EncodingOf(output any) Encoding {
	if encoded, ok := output.(interface{ RanEncoding() Encoding }); ok {
		return encoded.RanEncoding()
	}
	return Encoding{}
}
