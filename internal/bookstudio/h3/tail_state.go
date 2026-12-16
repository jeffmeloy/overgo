package h3

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"overgo/internal/fsatomic"
)

// DefaultTailFrames matches minimax-h3-studio's bounded 39-frame AV latent tail contract.
const (
	DefaultTailFrames    = 39
	DefaultOverlapFrames = 22
)

// AVTailState binds one bounded video+audio latent tail to the exact geometry & VAE
// that produced it, ensuring continuations never silently mix incompatible states.
type AVTailState struct {
	ShotID           string    `json:"shot_id"`
	AttemptID        string    `json:"attempt_id"`
	Engine           string    `json:"engine"`
	Width            int       `json:"width"`
	Height           int       `json:"height"`
	FPS              int       `json:"fps"`
	VAEDigest        string    `json:"vae_digest"`
	TailFrames       int       `json:"tail_frames"`
	OverlapFrames    int       `json:"overlap_frames"`
	HasAudioLatent   bool      `json:"has_audio_latent"`
	TensorFile       string    `json:"tensor_file,omitempty"`
	TensorSHA256     string    `json:"tensor_sha256,omitempty"`
	LastFramePNGPath        string    `json:"last_frame_png_path,omitempty"`
	MotionContextLatentPath string    `json:"motion_context_latent_path,omitempty"` // portable .safetensors AV latent saved by MiniMaxH3MotionContextSaveLatent for zero-VAE masked continuation
	TailClipPath            string    `json:"tail_clip_path,omitempty"`             // multi-second last-half MP4 (17*k+5 frames + stereo audio) fallback for LoadVideo -> MiniMaxH3AddGuide(frame_idx=0)
	TailFramePaths   []string  `json:"tail_frame_paths,omitempty"`    // legacy 5 closing PNG frames (17*0+5) fallback
	TailAudioWAVPath string    `json:"tail_audio_wav_path,omitempty"` // legacy closing ~0.21s 32kHz audio tail fallback
	CreatedAt        time.Time `json:"created_at"`
}

// ContinuationResolution reports whether native AV-tail continuation is valid or
// must explicitly fall back to last_frame_handoff.
type ContinuationResolution struct {
	Mode   string       `json:"mode"` // "native_latent_tail" or "last_frame_handoff"
	State  *AVTailState `json:"state,omitempty"`
	Reason string       `json:"reason"`
}

// SaveTailState atomically writes an AVTailState JSON manifest alongside optional raw latent bytes.
func SaveTailState(manifestPath string, st AVTailState, latentBytes []byte) error {
	if st.TailFrames <= 0 {
		st.TailFrames = DefaultTailFrames
	}
	if st.OverlapFrames <= 0 {
		st.OverlapFrames = DefaultOverlapFrames
	}
	if st.CreatedAt.IsZero() {
		st.CreatedAt = time.Now().UTC()
	}
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o755); err != nil {
		return err
	}
	if len(latentBytes) > 0 {
		tensorPath := manifestPath + ".bin"
		tmpBin := tensorPath + ".tmp"
		if err := os.WriteFile(tmpBin, latentBytes, 0o644); err != nil {
			return err
		}
		if err := fsatomic.Replace(tmpBin, tensorPath); err != nil {
			return err
		}
		sum := sha256.Sum256(latentBytes)
		st.TensorFile = filepath.Base(tensorPath)
		st.TensorSHA256 = hex.EncodeToString(sum[:])
	}
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp := manifestPath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return fsatomic.Replace(tmp, manifestPath)
}

// ResolveContinuation validates a parent's saved AVTailState against target geometry & VAE.
// Missing or incompatible states always downgrade explicitly to last_frame_handoff with a reason.
func ResolveContinuation(manifestPath string, width, height, fps int, vaeDigest string) ContinuationResolution {
	if manifestPath == "" {
		return ContinuationResolution{Mode: "last_frame_handoff", Reason: "no parent latent tail recorded"}
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return ContinuationResolution{Mode: "last_frame_handoff", Reason: fmt.Sprintf("parent tail unreadable: %v", err)}
	}
	var st AVTailState
	if err := json.Unmarshal(raw, &st); err != nil {
		return ContinuationResolution{Mode: "last_frame_handoff", Reason: fmt.Sprintf("invalid tail JSON: %v", err)}
	}
	if st.Width != width || st.Height != height || st.FPS != fps {
		return ContinuationResolution{
			Mode:   "last_frame_handoff",
			State:  &st,
			Reason: fmt.Sprintf("geometry mismatch: parent %dx%d@%d vs target %dx%d@%d", st.Width, st.Height, st.FPS, width, height, fps),
		}
	}
	if vaeDigest != "" && st.VAEDigest != "" && st.VAEDigest != vaeDigest {
		return ContinuationResolution{
			Mode:   "last_frame_handoff",
			State:  &st,
			Reason: "VAE digest changed; refusing incompatible latent tail",
		}
	}
	if st.TensorFile != "" && st.TensorSHA256 != "" {
		tensorPath := filepath.Join(filepath.Dir(manifestPath), st.TensorFile)
		data, err := os.ReadFile(tensorPath)
		if err != nil {
			return ContinuationResolution{Mode: "last_frame_handoff", State: &st, Reason: "latent tensor file missing"}
		}
		sum := sha256.Sum256(data)
		if hex.EncodeToString(sum[:]) != st.TensorSHA256 {
			return ContinuationResolution{Mode: "last_frame_handoff", State: &st, Reason: "latent tensor checksum mismatch"}
		}
	}
	return ContinuationResolution{
		Mode:   "native_latent_tail",
		State:  &st,
		Reason: fmt.Sprintf("verified %d-frame AV tail (%d-frame overlap)", st.TailFrames, st.OverlapFrames),
	}
}
