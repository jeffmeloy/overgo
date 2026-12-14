package bookstudio

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/fsatomic"
)

// EncodeProfile is the single source of truth for BookStudio master H.264/AAC encoding
// across segment normalization, title cards, global loudnorm, music ducking, and final mux.
type EncodeProfile struct {
	VideoPreset     string `json:"video_preset"`
	VideoCRF        int    `json:"video_crf"`
	VideoProfile    string `json:"video_profile"`
	AudioSampleRate int    `json:"audio_sample_rate"`
	AudioBitrate    string `json:"audio_bitrate"`
}

// DefaultMasterEncodeProfile returns the unified 48 kHz stereo high-profile cinema encode settings.
func DefaultMasterEncodeProfile() EncodeProfile {
	return EncodeProfile{
		VideoPreset:     "medium",
		VideoCRF:        18,
		VideoProfile:    "high",
		AudioSampleRate: 48000,
		AudioBitrate:    "256k",
	}
}

func normalizeEncodeProfile(p EncodeProfile) EncodeProfile {
	def := DefaultMasterEncodeProfile()
	if strings.TrimSpace(p.VideoPreset) == "" {
		p.VideoPreset = def.VideoPreset
	}
	if p.VideoCRF <= 0 {
		p.VideoCRF = def.VideoCRF
	}
	if strings.TrimSpace(p.VideoProfile) == "" {
		p.VideoProfile = def.VideoProfile
	}
	if p.AudioSampleRate <= 0 {
		p.AudioSampleRate = def.AudioSampleRate
	}
	if strings.TrimSpace(p.AudioBitrate) == "" {
		p.AudioBitrate = def.AudioBitrate
	}
	return p
}

// ComputeSegmentFingerprint produces a dependency-aware SHA-256 cache key for one normalized
// compositor segment, folding input media identity (path + size + mtime), trims, duration,
// transition/overlap boundary with the next shot, target WxH@FPS, and EncodeProfile.
func ComputeSegmentFingerprint(width, height, fps int, it ShotTimelineItem, next *ShotTimelineItem, prof EncodeProfile) string {
	fileStamp := func(p string) string {
		if strings.TrimSpace(p) == "" {
			return ""
		}
		st, err := os.Stat(p)
		if err != nil {
			return p + "|missing"
		}
		return fmt.Sprintf("%s|%d|%d", p, st.Size(), st.ModTime().UnixNano())
	}
	nextTrans := ""
	nextFade := 0.0
	if next != nil {
		nextTrans = next.TransitionIn
		nextFade = round2(next.OverlapFadeSec)
	}
	payload := struct {
		W         int           `json:"w"`
		H         int           `json:"h"`
		FPS       int           `json:"fps"`
		ShotID    string        `json:"shot_id"`
		Video     string        `json:"video"`
		Audio     string        `json:"audio"`
		Dur       float64       `json:"dur"`
		TrimIn    float64       `json:"trim_in"`
		TrimOut   float64       `json:"trim_out"`
		TransIn   string        `json:"trans_in"`
		NextTrans string        `json:"next_trans"`
		Overlap   float64       `json:"overlap"`
		NextFade  float64       `json:"next_fade"`
		KeepAV    bool          `json:"keep_av"`
		Profile   EncodeProfile `json:"profile"`
	}{
		W:         width,
		H:         height,
		FPS:       fps,
		ShotID:    it.ShotID,
		Video:     fileStamp(it.VideoAbs),
		Audio:     fileStamp(it.AudioAbs),
		Dur:       round2(it.DurationSec),
		TrimIn:    round2(it.TrimStartSec),
		TrimOut:   round2(it.TrimEndSec),
		TransIn:   it.TransitionIn,
		NextTrans: nextTrans,
		Overlap:   round2(it.OverlapFadeSec),
		NextFade:  nextFade,
		KeepAV:    it.PreserveVideoAudio,
		Profile:   normalizeEncodeProfile(prof),
	}
	b, _ := json.Marshal(payload)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:12])
}

// MuxParityReport summarizes post-mux ffprobe stream verification across both video and audio.
type MuxParityReport struct {
	OK             bool    `json:"ok"`
	Width          int     `json:"width"`
	Height         int     `json:"height"`
	VideoCodec     string  `json:"video_codec"`
	AudioCodec     string  `json:"audio_codec"`
	AudioSampleHz  int     `json:"audio_sample_hz"`
	VideoFrames    int     `json:"video_frames"`
	VideoDuration  float64 `json:"video_duration_sec"`
	AudioDuration  float64 `json:"audio_duration_sec"`
	AVDriftSec     float64 `json:"av_drift_sec"`
	ExpectedWidth  int     `json:"expected_width,omitempty"`
	ExpectedHeight int     `json:"expected_height,omitempty"`
}

// VerifyMuxedMedia probes BOTH video and audio streams via ffprobe JSON output and fails loud
// if either stream is missing, geometry mismatches expectedW x expectedH, or A/V duration drift
// exceeds maxDriftSec (default 0.35s).
func VerifyMuxedMedia(ctx context.Context, mediaPath string, expectedW, expectedH int, maxDriftSec float64) (MuxParityReport, error) {
	rep := MuxParityReport{ExpectedWidth: expectedW, ExpectedHeight: expectedH}
	if maxDriftSec <= 0 {
		maxDriftSec = 0.35
	}
	ffprobePath, err := LookTool("ffprobe")
	if err != nil {
		return rep, fmt.Errorf("ffprobe not found: %w", err)
	}
	raw, err := runToolStdout(ctx, ffprobePath,
		"-v", "error",
		"-show_streams",
		"-show_format",
		"-of", "json",
		mediaPath,
	)
	if err != nil {
		return rep, fmt.Errorf("ffprobe %s: %w", filepath.Base(mediaPath), err)
	}
	var parsed struct {
		Streams []struct {
			CodecType  string `json:"codec_type"`
			CodecName  string `json:"codec_name"`
			Width      int    `json:"width"`
			Height     int    `json:"height"`
			SampleRate string `json:"sample_rate"`
			Duration   string `json:"duration"`
			NbFrames   string `json:"nb_frames"`
		} `json:"streams"`
		Format struct {
			Duration string `json:"duration"`
		} `json:"format"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return rep, fmt.Errorf("decode ffprobe json: %w", err)
	}
	fmtDur, _ := strconv.ParseFloat(strings.TrimSpace(parsed.Format.Duration), 64)
	hasVideo, hasAudio := false, false
	for _, st := range parsed.Streams {
		switch st.CodecType {
		case "video":
			hasVideo = true
			rep.VideoCodec = st.CodecName
			rep.Width = st.Width
			rep.Height = st.Height
			if n, err := strconv.Atoi(strings.TrimSpace(st.NbFrames)); err == nil {
				rep.VideoFrames = n
			}
			if d, err := strconv.ParseFloat(strings.TrimSpace(st.Duration), 64); err == nil && d > 0 {
				rep.VideoDuration = d
			} else if fmtDur > 0 {
				rep.VideoDuration = fmtDur
			}
		case "audio":
			hasAudio = true
			rep.AudioCodec = st.CodecName
			if sr, err := strconv.Atoi(strings.TrimSpace(st.SampleRate)); err == nil {
				rep.AudioSampleHz = sr
			}
			if d, err := strconv.ParseFloat(strings.TrimSpace(st.Duration), 64); err == nil && d > 0 {
				rep.AudioDuration = d
			} else if fmtDur > 0 {
				rep.AudioDuration = fmtDur
			}
		}
	}
	if !hasVideo {
		return rep, fmt.Errorf("mux parity failed on %s: missing video stream", filepath.Base(mediaPath))
	}
	if !hasAudio {
		return rep, fmt.Errorf("mux parity failed on %s: missing audio stream", filepath.Base(mediaPath))
	}
	if expectedW > 0 && rep.Width != expectedW {
		return rep, fmt.Errorf("mux parity failed on %s: width=%d want %d", filepath.Base(mediaPath), rep.Width, expectedW)
	}
	if expectedH > 0 && rep.Height != expectedH {
		return rep, fmt.Errorf("mux parity failed on %s: height=%d want %d", filepath.Base(mediaPath), rep.Height, expectedH)
	}
	rep.AVDriftSec = round2(math.Abs(rep.VideoDuration - rep.AudioDuration))
	if rep.VideoDuration <= 0 || rep.AudioDuration <= 0 {
		return rep, fmt.Errorf("mux parity failed on %s: zero duration (v=%.3fs a=%.3fs)", filepath.Base(mediaPath), rep.VideoDuration, rep.AudioDuration)
	}
	if rep.AVDriftSec > maxDriftSec {
		return rep, fmt.Errorf("mux parity failed on %s: A/V drift %.3fs exceeds %.3fs (v=%.3fs a=%.3fs)", filepath.Base(mediaPath), rep.AVDriftSec, maxDriftSec, rep.VideoDuration, rep.AudioDuration)
	}
	rep.OK = true
	return rep, nil
}

// ShareCaps bounds GIF and animated WebP teaser exports so share artifacts stay compact
// and deterministic in resolution, frame rate, and duration.
type ShareCaps struct {
	MaxWidth       int     `json:"max_width"`
	MaxFPS         int     `json:"max_fps"`
	MaxDurationSec float64 `json:"max_duration_sec"`
}

// DefaultGIFCaps returns hard caps for palette-split Lanczos GIF teasers.
func DefaultGIFCaps() ShareCaps {
	return ShareCaps{MaxWidth: 640, MaxFPS: 12, MaxDurationSec: 8.0}
}

// DefaultWebPCaps returns hard caps for animated WebP teasers and NLE shot previews.
func DefaultWebPCaps() ShareCaps {
	return ShareCaps{MaxWidth: 512, MaxFPS: 12, MaxDurationSec: 6.0}
}

// ExportShareTeaserGIF produces a capped, palette-split Lanczos GIF teaser from inMP4 using
// exact frame-index decimation (select + setpts) so timing never drifts from source cadence.
func ExportShareTeaserGIF(ctx context.Context, ffmpegPath, inMP4, outGIF string, srcFPS int, caps ShareCaps) error {
	if caps.MaxWidth <= 0 {
		caps = DefaultGIFCaps()
	}
	if srcFPS <= 0 {
		srcFPS = 24
	}
	if err := os.MkdirAll(filepath.Dir(outGIF), 0o755); err != nil {
		return err
	}
	step := (srcFPS + caps.MaxFPS - 1) / caps.MaxFPS
	if step < 1 {
		step = 1
	}
	outFPS := float64(srcFPS) / float64(step)
	tmpOut := outGIF + ".tmp.gif"
	filter := fmt.Sprintf(
		"[0:v]select='not(mod(n,%d))',setpts=N/%.4f/TB,scale='min(%d,iw)':-2:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a",
		step, outFPS, caps.MaxWidth,
	)
	if out, err := runToolCombined(ctx, ffmpegPath,
		"-y",
		"-t", fmt.Sprintf("%.3f", caps.MaxDurationSec),
		"-i", inMP4,
		"-filter_complex", filter,
		"-loop", "0",
		tmpOut,
	); err != nil {
		_ = os.Remove(tmpOut)
		return fmt.Errorf("ffmpeg share gif export: %v (%s)", err, truncateText(string(out), 280))
	}
	return fsatomic.Replace(tmpOut, outGIF)
}

// ExportShareTeaserWebP produces a capped animated WebP teaser or fast NLE shot loop preview
// using exact frame-index decimation and Lanczos scaling.
func ExportShareTeaserWebP(ctx context.Context, ffmpegPath, inMP4, outWebP string, srcFPS int, caps ShareCaps) error {
	if caps.MaxWidth <= 0 {
		caps = DefaultWebPCaps()
	}
	if srcFPS <= 0 {
		srcFPS = 24
	}
	if err := os.MkdirAll(filepath.Dir(outWebP), 0o755); err != nil {
		return err
	}
	step := (srcFPS + caps.MaxFPS - 1) / caps.MaxFPS
	if step < 1 {
		step = 1
	}
	outFPS := float64(srcFPS) / float64(step)
	tmpOut := outWebP + ".tmp.webp"
	vf := fmt.Sprintf("select='not(mod(n,%d))',setpts=N/%.4f/TB,scale='min(%d,iw)':-2:flags=lanczos", step, outFPS, caps.MaxWidth)
	if out, err := runToolCombined(ctx, ffmpegPath,
		"-y",
		"-t", fmt.Sprintf("%.3f", caps.MaxDurationSec),
		"-i", inMP4,
		"-vf", vf,
		"-an",
		"-c:v", "libwebp", "-lossless", "0", "-q:v", "72", "-loop", "0",
		tmpOut,
	); err != nil {
		_ = os.Remove(tmpOut)
		return fmt.Errorf("ffmpeg share webp export: %v (%s)", err, truncateText(string(out), 280))
	}
	return fsatomic.Replace(tmpOut, outWebP)
}

// ExportScrubProxyMP4 builds an all-keyframe (-g 1) lightweight MP4 proxy so the NLE timeline
// editor scrubs frame-accurately while leaving the master clip untouched.
func ExportScrubProxyMP4(ctx context.Context, ffmpegPath, inMP4, outProxyMP4 string, maxWidth int) error {
	if maxWidth <= 0 {
		maxWidth = 640
	}
	if err := os.MkdirAll(filepath.Dir(outProxyMP4), 0o755); err != nil {
		return err
	}
	tmpOut := outProxyMP4 + ".tmp.mp4"
	vf := fmt.Sprintf("scale='min(%d,iw)':-2:flags=lanczos,format=yuv420p", maxWidth)
	if out, err := runToolCombined(ctx, ffmpegPath,
		"-y",
		"-i", inMP4,
		"-vf", vf,
		"-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-g", "1", "-keyint_min", "1",
		"-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
		"-movflags", "+faststart",
		tmpOut,
	); err != nil {
		_ = os.Remove(tmpOut)
		return fmt.Errorf("ffmpeg scrub proxy: %v (%s)", err, truncateText(string(out), 280))
	}
	return fsatomic.Replace(tmpOut, outProxyMP4)
}

// SpliceRangePreservingUntouched splices patchMP4 into [inSec, outSec] of origMP4 while keeping
// the approved decoded frames outside [inSec, outSec] intact and verifying boundary integrity
// via ffprobe stream parity.
func SpliceRangePreservingUntouched(ctx context.Context, origMP4, patchMP4 string, inSec, outSec float64, outMP4 string) (MuxParityReport, error) {
	if err := SpliceRangeWithFFmpeg(ctx, origMP4, patchMP4, inSec, outSec, outMP4); err != nil {
		return MuxParityReport{}, err
	}
	return VerifyMuxedMedia(ctx, outMP4, 0, 0, 0.45)
}
