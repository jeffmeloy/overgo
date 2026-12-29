package latentvideo

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/corepool"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

// chromaSubsampling is how many pixels a side of one chroma sample covers in
// the 4:2:0 frames an MP4 clip is written in (FFmpeg's yuv420p), so a frame's
// width and height are multiples of it. It holds while clips are written as
// yuv420p.
const chromaSubsampling = 2

// lumaBytes are the bytes of a pixel's luma, which a changed pixel of a YUV frame is counted on.
const lumaBytes = 1

// chromaPlanes are the planes a 4:2:0 frame holds beside its luma, U and V.
const chromaPlanes = 2

// yuv420Bytes is a frame's size in 8-bit YUV 4:2:0: its luma plane and its chroma planes of a chroma sample a
// chromaSubsampling square.
func yuv420Bytes(height, width int) int {
	return height*width + chromaPlanes*(height/chromaSubsampling)*(width/chromaSubsampling)
}

// x264Codec is a clip's encoder unless it is finished: x264's slow preset at a constant rate factor of 14, one thread.
// On two VidGen clips cut to 81 frames at 832 x 480 it read back at 40.1 and 40.4 dB in 2.6 and 2.4 MB, where ultrafast
// at 18 read 38.4 and 38.6 in 3.1 and 2.7 MB (ultrafast turns off the deblocking filter and adaptive quantization),
// against a ceiling of 42.4 and 43.8 dB that 4:2:0 itself sets. One encoder thread, so the same frames are the same bytes
// on any machine: -threads binds the input or output it precedes, so it follows the input and sits with the encoder's
// own options; before -i it set the rawvideo reader's threads and x264 ran 15 frame threads and 2 lookahead threads
// (x264's own record in the clip).
var x264Codec = []string{"-c:v", "libx264", "-threads", "1", "-preset", "slow", "-crf", "14"}

// nvencCodec encodes a finished clip, up to 3328 x 1920, on the card's NVENC as HEVC at a constant quality, as the
// owner's upscaler does (upscale_video.py open_encoder: VBR, b:v 0, an 80 Mb/s ceiling, its 4x example's quality 18),
// at the slowest preset, and tagged hvc1 so players that require the tag open it. On this RTX 4090 D two encodes of one
// 80-frame 3328 x 1920 clip were the same bytes (2026-11-09), so a finished clip stays one clip.
var nvencCodec = []string{"-c:v", "hevc_nvenc", "-preset", "p7", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-maxrate", "80M",
	"-bufsize", "160M", "-tag:v", "hvc1"}

// FFmpeg can replace output options with the raw RGB input's unknown
// primaries and transfer. Mark the converted frames before encoding.
const bt709FrameTags = ",setparams=color_primaries=bt709:color_trc=bt709"

// bt709Conversion converts a clip's RGB to 4:2:0 YUV by BT.709's limited-range coefficients and tags the stream with
// BT.709's primaries, transfer, matrix and range, so a player shows the colours drawn: with no colour options FFmpeg's
// scaler converts by BT.601 and writes no tags, and a player shows untagged HD as BT.709 (clip-encode/colour-709).
var bt709Conversion = append([]string{"-vf", "scale=out_color_matrix=bt709:out_range=tv" + bt709FrameTags}, bt709Tags...)

// bt709Tags write 4:2:0 YUV tagged with BT.709's primaries, transfer, matrix and range: a frame handed to FFmpeg
// already in BT.709 limited-range yuv420p, as a finished frame is (clip-encode/device-bytes), is encoded as it is.
var bt709Tags = []string{"-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"}

// centredChroma tags a YUV 4:2:0 frame whose chroma is its 2 x 2 block's mean, sited at the block's centre, as the
// effects runtime converts it (nvvfx.Upscaler.FrameYUV).
var centredChroma = []string{"-chroma_sample_location", "center"}

// nvencEncoder is the name FFmpeg lists NVENC's HEVC encoder by.
const nvencEncoder = "hevc_nvenc"

// mp4Encoder streams planar frames through one FFmpeg process, which starts
// at the first frame.
type mp4Encoder struct {
	ffmpeg                              string
	encoding                            media.Encoding
	supervised                          *processcontrol.Supervised
	wait                                context.Context
	input                               io.WriteCloser
	output                              bytes.Buffer
	errors                              processcontrol.TailWriter
	raw, prior                          []byte
	pixels                              PixelRange
	fps, height, width, frames, changed int
	// codec is the encoder's options, x264Codec where none is set.
	codec []string
	// yuv says the clip's frames come as 8-bit BT.709 limited-range YUV 4:2:0 (addYUV), set by its first frame.
	yuv  bool
	webm bool
	// muxDir holds the second input and a seekable MP4 for AAC edit lists.
	muxDir       string
	storedSource bool
	copyTracks   bool
	preview      image.Point
	audio        media.DecodedAudio
	audioReady   sync.WaitGroup
	audioErr     error
}

// muxClip feeds the same raw frame pipe for silent and paired clips. The
// private working directory keeps random paths out of the encoding record.
func (tracks fl2vaTracks) muxClip(ctx context.Context, fps int, generate func(VideoFrameSink) error) (video EncodedVideo, err error) {
	webm, decodeAudio := tracks.clip.Format == webmClip, tracks.audio
	if !webm && decodeAudio == nil && tracks.preview == (image.Point{}) {
		return WriteClip(ctx, mp4Clip, ClipFinish{}, fps, SignedUnitPixels, generate)
	}
	videoCodec, audioCodec := "libx264", "aac"
	if webm {
		videoCodec, audioCodec = "libvpx-vp9", "libopus"
	}
	requested := []string{videoCodec}
	if decodeAudio != nil {
		requested = append(requested, audioCodec)
	}
	ffmpeg, err := media.ResolveFFmpeg("", requested...)
	if err != nil {
		return video, err
	}
	encoder, err := NewMP4Encoder(ctx, ffmpeg, fps, SignedUnitPixels)
	if err != nil {
		return video, err
	}
	encoder.webm = webm
	encoder.preview = tracks.preview
	if webm {
		// Row threading lets eight workers share the two VP9 tile columns.
		// At 864x480 the faster search with CRF 22 raised source PSNR
		// from 48.74 to 49.57 dB and cut 56-frame encoding from 1.09 to 0.35 s.
		encoder.codec = []string{"-c:v", videoCodec, "-threads", "8", "-row-mt", "1", "-cpu-used", "4", "-crf", "22", "-fflags", "+bitexact"}
	}
	if decodeAudio != nil {
		encoder.muxDir, err = os.MkdirTemp("", "overgo-mux-*")
		if err != nil {
			return video, err
		}
		defer func() { err = errors.Join(err, os.RemoveAll(encoder.muxDir)) }()
		// Decode stereo on the host while the device produces the first
		// video window. The first borrowed frame starts FFmpeg, so wait
		// there, without queuing or copying frames.
		audioCtx, cancel := context.WithCancel(ctx)
		encoder.audioReady.Go(func() {
			encoder.audioErr = encoder.prepareAudio(audioCtx, decodeAudio)
		})
		defer func() { cancel(); encoder.audioReady.Wait() }()
		encoder.codec = append(slices.Clone(encoder.codec), "-c:a", audioCodec)
		if webm {
			// Opus uses a 48 kHz clock. At its automatic 24 kHz choice
			// FFmpeg drops source frequencies above 12 kHz and rounds the tail.
			encoder.codec = append(encoder.codec, "-ar", "48000")
		}
	}
	return writeClip(ctx, encoder, generate)
}

func (s *mp4Encoder) prepareAudio(ctx context.Context, decode func(context.Context) (media.DecodedAudio, error)) error {
	audio, err := decode(ctx)
	if err != nil {
		return err
	}
	f, err := os.Create(filepath.Join(s.muxDir, "audio.f32"))
	if err != nil {
		return err
	}
	s.audio.Format = audio.Format
	return errors.Join(binary.Write(f, binary.LittleEndian, audio.Samples), f.Close())
}

// newFinishedMP4Encoder writes a finished clip on NVENC where the FFmpeg at ffmpeg lists it, and with x264 otherwise,
// saying which and why.
func newFinishedMP4Encoder(ctx context.Context, ffmpeg string, fps int, pixels PixelRange) (*mp4Encoder, string, error) {
	encoder, err := NewMP4Encoder(ctx, ffmpeg, fps, pixels)
	if err != nil {
		return nil, "", err
	}
	listed, err := media.Encoders(ffmpeg)
	if err != nil {
		return nil, "", err
	}
	if !slices.Contains(listed, nvencEncoder) {
		return encoder, "libx264: the FFmpeg lists no " + nvencEncoder, nil
	}
	encoder.codec = nvencCodec
	return encoder, nvencEncoder, nil
}

// NewMP4Encoder writes a clip as H.264 in a fragmented MP4 through the FFmpeg
// at ffmpeg.
//   - FFmpeg starts at the first frame, whose size every later frame keeps, because a generator's frames are its decoder's size, which a request off the decoder's stride does not name
//   - a frame of an odd width or height is refused, because each 4:2:0 chroma sample covers two pixels a side.
func NewMP4Encoder(ctx context.Context, ffmpeg string, fps int, pixels PixelRange) (*mp4Encoder, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if !checked.Nonzero(ffmpeg) || !checked.PositiveInts(fps) || !pixels.valid() {
		return nil, errors.New("latent video: incomplete MP4 encoder config")
	}
	// The executable is named by its bytes, since a path names whatever is installed there later.
	tool, err := artifact.IdentifyFile(artifact.KindFile, ffmpeg)
	if err != nil {
		return nil, fmt.Errorf("latent video: FFmpeg: %w", err)
	}
	return &mp4Encoder{ffmpeg: ffmpeg, encoding: media.Encoding{Tool: tool}, fps: fps, pixels: pixels, wait: ctx}, nil
}

// start starts FFmpeg for frames of height by width.
//   - the frame pipe closes when FFmpeg exits, so a frame offered to an FFmpeg that failed is refused and not left waiting
func (s *mp4Encoder) start(height, width int) error {
	if err := media.ValidateSpatialGeometry(height, width); err != nil {
		return fmt.Errorf("latent video: MP4 geometry: %w", err)
	}
	if height%chromaSubsampling != 0 || width%chromaSubsampling != 0 {
		return fmt.Errorf("latent video: an MP4 frame is %dx%d, and its sides must be multiples of %d", width, height, chromaSubsampling)
	}
	codec := s.codec
	if len(codec) == 0 {
		codec = x264Codec
	}
	input, conversion, frameBytes := []string{"-pix_fmt", "rgb24"}, bt709Conversion, media.RGBChannels*height*width
	if s.yuv {
		// The frame is tagged as it comes, so FFmpeg converts nothing: untagged, it was read as BT.601 and converted.
		input = append(slices.Clone(bt709Tags), centredChroma...)
		conversion, frameBytes = input, yuv420Bytes(height, width)
	} else if s.preview != (image.Point{}) && s.preview != image.Pt(width, height) {
		// Resize in the existing RGB to BT.709 conversion, without a second pipe or a full-size frame copy.
		filter := fmt.Sprintf("scale=%d:%d:flags=bicubic:out_color_matrix=bt709:out_range=tv,setsar=1", s.preview.X, s.preview.Y)
		conversion = append([]string{"-vf", filter + bt709FrameTags}, bt709Tags...)
	}
	args := append([]string{"-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo"}, input...)
	args = append(args, "-s", fmt.Sprintf("%dx%d", width, height), "-r", strconv.Itoa(s.fps), "-i", "pipe:0")
	if s.copyTracks {
		// The original edit lists carry AAC priming and subtitle timing.
		args = append(args, "-protocol_whitelist", "file", "-f", "mov", "-i", "source.mp4", "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?", "-c:a", "copy", "-c:s", "copy", "-map_chapters", "1")
	} else if s.muxDir != "" && !s.storedSource {
		s.audioReady.Wait()
		if s.audioErr != nil {
			return s.audioErr
		}
		args = append(args, "-f", "f32le", "-ar", strconv.FormatUint(s.audio.Format.SampleRate, 10),
			"-ac", strconv.Itoa(int(s.audio.Format.Channels)), "-i", "audio.f32", "-map", "0:v:0", "-map", "1:a:0")
	} else {
		args = append(args, "-an")
	}
	args = append(append(args, codec...), conversion...)
	switch {
	case s.webm:
		s.encoding.Args = append(args, "-f", "webm", "pipe:1")
	case s.muxDir != "":
		// A fragmented empty moov loses the relative video reordering
		// and AAC encoder delays. Let FFmpeg write both edit lists.
		s.encoding.Args = append(args, "-movflags", "+faststart", "-f", "mp4", "clip.mp4")
	default:
		s.encoding.Args = append(args, "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1")
	}
	frameInput, frameSource := io.Pipe()
	supervised, err := processcontrol.Start(s.wait, processcontrol.Command{
		Path:   s.ffmpeg,
		Dir:    s.muxDir,
		Args:   s.encoding.Args,
		Stdin:  frameInput,
		Stdout: &s.output,
		Stderr: &s.errors,
	})
	if err != nil {
		return errors.Join(err, frameSource.Close())
	}
	go func() {
		<-supervised.Done()
		_ = frameInput.CloseWithError(errors.New("latent video: FFmpeg exited before the clip's last frame"))
	}()
	s.supervised, s.input = supervised, frameSource
	s.height, s.width, s.raw = height, width, make([]byte, frameBytes)
	return nil
}

// Add takes the next frame of the clip.
func (s *mp4Encoder) Add(index int, frame []float32, height, width int) error {
	return s.add(context.Background(), index, frame, height, width)
}

// add writes the frame to FFmpeg as rgb24 and counts the pixels whose bytes changed since the frame before; the first
// frame starts FFmpeg at its size.
func (s *mp4Encoder) add(_ context.Context, index int, frame []float32, height, width int) error {
	return s.write(index, height, width, false, func(raw []byte) error {
		return encodePlanarRGB8Fast(raw, frame, height, width, s.pixels)
	})
}

func encodePlanarRGB8Fast(dst []byte, pixels []float32, height, width int, rangeKind PixelRange) error {
	plane := height * width
	if height <= 0 || width <= 0 || len(pixels) != plane*media.RGBChannels || len(dst) != len(pixels) {
		return errors.New("media: invalid planar RGB byte conversion")
	}
	if !checked.AllFinite32(pixels) {
		return errors.New("media: planar RGB value is not finite")
	}
	corepool.Cores.Split(plane, min(height, corepool.Cores.Size()), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			dst[3*i] = encodeVideoByte(pixels[i], rangeKind)
			dst[3*i+1] = encodeVideoByte(pixels[plane+i], rangeKind)
			dst[3*i+2] = encodeVideoByte(pixels[2*plane+i], rangeKind)
		}
	})
	return nil
}

// addYUV writes a frame already in 8-bit BT.709 limited-range YUV 4:2:0 to FFmpeg, which encodes it as it is, and
// counts the pixels whose luma changed since the frame before: the bytes FFmpeg is handed, where an rgb24 frame's
// pixels are counted on their colour bytes.
func (s *mp4Encoder) addYUV(_ context.Context, index int, yuv []byte, height, width int) error {
	return s.write(index, height, width, true, func(raw []byte) error {
		if len(yuv) != len(raw) {
			return fmt.Errorf("latent video: a %dx%d YUV 4:2:0 frame of %d bytes, want %d", width, height, len(yuv), len(raw))
		}
		copy(raw, yuv)
		return nil
	})
}

// write fills the clip's frame buffer by fill, counts the pixels that changed since the frame before, and hands the
// frame to FFmpeg; the first frame starts FFmpeg at its size, its frames YUV 4:2:0 or rgb24 as yuv says.
func (s *mp4Encoder) write(index, height, width int, yuv bool, fill func(raw []byte) error) error {
	if s == nil {
		return errors.New("latent video: invalid MP4 frame")
	}
	if index != s.frames {
		return errors.New("latent video: frame index is out of order")
	}
	if s.frames == 0 && s.supervised == nil {
		s.yuv = yuv
		if err := s.start(height, width); err != nil {
			return err
		}
	}
	if s.input == nil || yuv != s.yuv {
		return errors.New("latent video: invalid MP4 frame")
	}
	if !checked.Equal(height, s.height) || !checked.Equal(width, s.width) {
		return errors.New("latent video: invalid MP4 frame geometry")
	}
	if err := fill(s.raw); err != nil {
		return err
	}
	if s.prior != nil {
		raw, prior := s.raw, s.prior
		pixels := height * width
		if yuv {
			for i := range pixels {
				if raw[i] != prior[i] {
					s.changed++
				}
			}
		} else {
			end := pixels * media.RGBChannels
			for base := 0; base < end; base += 3 {
				if raw[base] != prior[base] || raw[base+1] != prior[base+1] || raw[base+2] != prior[base+2] {
					s.changed++
				}
			}
		}
	}
	if _, err := s.input.Write(s.raw); err != nil {
		return fmt.Errorf("%w: %s", err, strings.TrimSpace(s.errors.Tail()))
	}
	if s.prior == nil {
		s.prior = make([]byte, len(s.raw))
	}
	s.raw, s.prior = s.prior, s.raw
	s.frames++
	return nil
}

func (s *mp4Encoder) Finish() (EncodedVideo, error) {
	if s == nil || s.input == nil || !checked.PositiveInts(s.frames) {
		return EncodedVideo{}, errors.New("latent video: no MP4 frames emitted")
	}
	if err := s.input.Close(); err != nil {
		return EncodedVideo{}, err
	}
	s.input = nil
	receipt, err := s.supervised.Wait(s.wait)
	s.supervised = nil
	if err != nil || receipt.ExitCode != 0 {
		return EncodedVideo{}, fmt.Errorf("latent video: FFmpeg exit %d: %v: %s", receipt.ExitCode, err, strings.TrimSpace(s.errors.Tail()))
	}
	data, mediaType := s.output.Bytes(), media.MP4MediaType
	if s.webm {
		mediaType = media.WebMMediaType
	} else if s.muxDir != "" {
		path := filepath.Join(s.muxDir, "clip.mp4")
		if s.storedSource {
			info, err := os.Stat(path)
			if err != nil {
				return EncodedVideo{}, err
			}
			if info.Size() > artifact.MaxContentBytes {
				return EncodedVideo{}, errors.New("finished clip exceeds the saved file size limit")
			}
		}
		data, err = os.ReadFile(path)
		if err != nil {
			return EncodedVideo{}, err
		}
	}
	width, height := s.width, s.height
	if s.preview != (image.Point{}) {
		width, height = s.preview.X, s.preview.Y
	}
	return EncodedVideo{
		Data: data, MediaType: mediaType, Frames: s.frames, Channels: media.RGBChannels,
		Height: height, Width: width, FPS: s.fps, ChangedPixels: s.changed, Encoding: s.encoding,
	}, nil
}

// Close stops an unfinished encoder.
func (s *mp4Encoder) Close() error {
	if s == nil {
		return nil
	}
	if s.input != nil {
		// The encoder is stopped unfinished, so what its input still held is thrown away.
		_ = s.input.Close()
		s.input = nil
	}
	if s.supervised == nil {
		return nil
	}
	// One that has ended cannot be ended again: the wait says how it went.
	_ = s.supervised.Terminate()
	_, err := s.supervised.Wait(s.wait)
	s.supervised = nil
	return err
}
