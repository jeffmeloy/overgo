// Package action3d implements a clean-room 3D Action Director and multi-pass spatial
// blocking renderer (OpenPose skeleton, Z-Depth, Clay Shaded, and End-Keyframe passes)
// serializable directly inside BookStudio project JSON and editable from the HTML GUI.
package action3d

import (
	"fmt"
	"math"
	"strings"
)

// Vec3 is a right-handed 3D coordinate in meters (X right, Y up, Z toward camera).
type Vec3 struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	Z float64 `json:"z"`
}

// ActorKeyframe captures one resolved pose/position keyframe on the unified shot frame clock.
type ActorKeyframe struct {
	Frame      int     `json:"frame"`
	Pos        Vec3    `json:"pos"`
	YawDeg     float64 `json:"yaw_deg"`
	Action     string  `json:"action"`
	Expression string  `json:"expression,omitempty"`
}

// ActorTrack defines one Mixamo/OpenPose/Yedp-compatible character rig in the 3D blocking stage.
type ActorTrack struct {
	ID           string          `json:"id"`
	CharacterID  string          `json:"character_id"`
	Name         string          `json:"name"`
	Gender       string          `json:"gender"` // "M" or "F"
	StartPos     Vec3            `json:"start_pos"`
	EndPos       Vec3            `json:"end_pos"`
	YawDeg       float64         `json:"yaw_deg"` // 0 = facing +Z (toward camera)
	Action       string          `json:"action"`  // "seated", "standing_talk", "walking", "gesturing", "reaching", "startled", "knitting", "holding_prop"
	Speaking     bool            `json:"speaking"`
	GazeTargetID string          `json:"gaze_target_id,omitempty"`
	GazeTarget   Vec3            `json:"gaze_target,omitempty"`
	Expression   string          `json:"expression,omitempty"`
	HandContact  string          `json:"hand_contact,omitempty"`
	PropID       string          `json:"prop_id,omitempty"`
	AttachBone   string          `json:"attach_bone,omitempty"` // e.g. "right_hand", "left_hand", "coat_pocket"
	RigID        string          `json:"rig_id,omitempty"`
	MotionClipID string          `json:"motion_clip_id,omitempty"`
	TrimStartSec float64         `json:"trim_start_sec,omitempty"`
	Loop         bool            `json:"loop,omitempty"`
	Speed        float64         `json:"speed,omitempty"`
	CrossfadeSec float64         `json:"crossfade_sec,omitempty"`
	Keyframes    []ActorKeyframe `json:"keyframes,omitempty"`
}

// PropTrack tracks one hero prop's world position and character bone ownership across a shot.
type PropTrack struct {
	PropID           string `json:"prop_id"`
	Label            string `json:"label"`
	OwnerCharacterID string `json:"owner_character_id,omitempty"`
	AttachBone       string `json:"attach_bone,omitempty"`
	StartPos         Vec3   `json:"start_pos"`
	EndPos           Vec3   `json:"end_pos"`
}

// CameraKeyframe captures one timed camera pose on the unified shot frame clock.
type CameraKeyframe struct {
	Frame  int     `json:"frame"`
	Pos    Vec3    `json:"pos"`
	Target Vec3    `json:"target"`
	FOVDeg float64 `json:"fov_deg"`
	Easing string  `json:"easing,omitempty"`
}

// EnvProxy represents a simplified 3D architectural or prop volume for depth & shading passes.
type EnvProxy struct {
	Name   string `json:"name"`
	Kind   string `json:"kind"` // "table", "fireplace", "window", "door", "lamp"
	Center Vec3   `json:"center"`
	Size   Vec3   `json:"size"`
}

// CameraTrack animates the 3D camera from Start to End across the shot duration.
type CameraTrack struct {
	StartPos    Vec3    `json:"start_pos"`
	StartTarget Vec3    `json:"start_target"`
	EndPos      Vec3    `json:"end_pos"`
	EndTarget   Vec3    `json:"end_target"`
	FOVDeg      float64 `json:"fov_deg"`
	Easing      string  `json:"easing"` // "linear", "easeOut", "easeInOut"
}

// LightRig configures primary directional/practical lighting for the shaded blocking pass.
type LightRig struct {
	KeyPos        Vec3    `json:"key_pos"`
	Warmth        float64 `json:"warmth"` // 0.0 (cool moonlight) .. 1.0 (warm firelight)
	FillIntensity float64 `json:"fill_intensity"`
}

// StageScene is the complete, serializable 3D spatial blocking state for one shot.
type StageScene struct {
	ShotID          string           `json:"shot_id"`
	Width           int              `json:"width"`
	Height          int              `json:"height"`
	FPS             int              `json:"fps"`
	Frames          int              `json:"frames"`
	DepthNear       float64          `json:"depth_near"`
	DepthFar        float64          `json:"depth_far"`
	Actors          []ActorTrack     `json:"actors"`
	Props           []EnvProxy       `json:"props"`
	HeroProps       []PropTrack      `json:"hero_props,omitempty"`
	Camera          CameraTrack      `json:"camera"`
	CameraKeyframes []CameraKeyframe `json:"camera_keyframes,omitempty"`
	Lighting        LightRig         `json:"lighting"`
	Warnings        []string         `json:"warnings,omitempty"`
}

// BakedPasses holds the relative artifact paths of the rendered multi-pass spatial guides.
type BakedPasses struct {
	PosePath        string `json:"pose_path,omitempty"`
	DepthPath       string `json:"depth_path,omitempty"`
	ShadedPath      string `json:"shaded_path,omitempty"`
	EndKeyframePath string `json:"end_keyframe_path,omitempty"`
}

// BuildDefaultScene initializes a realistic 3D spatial blocking stage directly from
// a screenplay shot's cast, camera direction, and action prompt.
func BuildDefaultScene(shotID, visualPrompt, cameraHint string, charIDs, charNames []string, speakerID string, width, height, fps, frames int) *StageScene {
	if width <= 0 {
		width = 640
	}
	if height <= 0 {
		height = 360
	}
	if fps <= 0 {
		fps = 24
	}
	if frames <= 0 {
		frames = 49
	}

	lower := strings.ToLower(visualPrompt + " " + cameraHint)
	action := inferAction(lower)

	n := len(charIDs)
	if n == 0 {
		charIDs = []string{"char-1"}
		charNames = []string{"Lead Character"}
		n = 1
	}
	if n > 16 {
		n = 16
	}
	actors := make([]ActorTrack, 0, n)
	for i := 0; i < n; i++ {
		name := fmt.Sprintf("Actor %d", i+1)
		if i < len(charNames) && strings.TrimSpace(charNames[i]) != "" {
			name = charNames[i]
		}
		// Spread actors naturally across screen left/right with conversational yaw.
		x := 0.0
		yaw := 0.0
		if n > 1 {
			frac := float64(i)/float64(n-1) - 0.5
			x = frac * float64(minInt(n, 4)) * 0.85
			if x < 0 {
				yaw = 22.0
			} else if x > 0 {
				yaw = -22.0
			}
		}
		startPos := Vec3{X: round2(x), Y: 0, Z: 0}
		endPos := startPos
		if action == "walking" {
			endPos.Z += 0.65
		} else if action == "reaching" {
			endPos.X *= 0.8
		}
		gender := "M"
		ln := strings.ToLower(name)
		if strings.Contains(ln, "mrs") || strings.Contains(ln, "miss") || strings.Contains(ln, "mother") || strings.Contains(ln, "mara") || strings.Contains(ln, "elena") || strings.Contains(ln, "woman") {
			gender = "F"
		}
		actors = append(actors, ActorTrack{
			ID:          fmt.Sprintf("actor-%d", i+1),
			CharacterID: charIDs[i],
			Name:        name,
			Gender:      gender,
			StartPos:    startPos,
			EndPos:      endPos,
			YawDeg:      yaw,
			Action:      action,
			Speaking:    charIDs[i] == speakerID || (speakerID == "" && i == 0),
		})
	}

	// Build contextual props (table/fireplace/door/window) so depth maps have clear foreground/midground layers.
	props := []EnvProxy{
		{Name: "Scene Table", Kind: "table", Center: Vec3{X: 0, Y: 0.38, Z: 0.55}, Size: Vec3{X: 1.1, Y: 0.76, Z: 0.65}},
		{Name: "Back Wall Hearth", Kind: "fireplace", Center: Vec3{X: -1.8, Y: 1.0, Z: -1.8}, Size: Vec3{X: 1.2, Y: 2.0, Z: 0.5}},
	}
	if strings.Contains(lower, "street") || strings.Contains(lower, "gate") || strings.Contains(lower, "pier") || strings.Contains(lower, "cemetery") {
		props = []EnvProxy{
			{Name: "Street Lamp", Kind: "lamp", Center: Vec3{X: -1.4, Y: 1.6, Z: -1.2}, Size: Vec3{X: 0.18, Y: 3.2, Z: 0.18}},
			{Name: "Iron Gate", Kind: "door", Center: Vec3{X: 1.3, Y: 1.0, Z: -1.6}, Size: Vec3{X: 1.4, Y: 2.0, Z: 0.12}},
		}
	}

	cam := deriveCameraTrack(lower)
	warmth := 0.8
	if strings.Contains(lower, "night") || strings.Contains(lower, "rain") || strings.Contains(lower, "cemetery") || strings.Contains(lower, "fog") {
		warmth = 0.35
	}
	if strings.Contains(lower, "fire") || strings.Contains(lower, "parlor") || strings.Contains(lower, "hearth") || strings.Contains(lower, "lantern") {
		warmth = 0.85
	}

	return &StageScene{
		ShotID:    shotID,
		Width:     width,
		Height:    height,
		FPS:       fps,
		Frames:    frames,
		DepthNear: 1.0,
		DepthFar:  8.5,
		Actors:    actors,
		Props:     props,
		Camera:    cam,
		Lighting: LightRig{
			KeyPos:        Vec3{X: -2.2, Y: 2.4, Z: 1.5},
			Warmth:        warmth,
			FillIntensity: 0.28,
		},
	}
}

// DescribeBlocking produces a concise natural-language spatial blocking specification
// that Qwen4's Two-Pass Director injects into Pass 1 & Pass 2 for spatial continuity.
func (s *StageScene) DescribeBlocking() string {
	if s == nil {
		return ""
	}
	var parts []string
	for i, a := range s.Actors {
		side := "center"
		if a.StartPos.X < -0.25 {
			side = "frame-left"
		} else if a.StartPos.X > 0.25 {
			side = "frame-right"
		}
		speak := ""
		if a.Speaking {
			speak = ", speaking directly with unobstructed mouth visibility"
		}
		extra := ""
		if a.GazeTargetID != "" {
			extra += fmt.Sprintf(", gaze=%s", a.GazeTargetID)
		}
		if a.PropID != "" {
			extra += fmt.Sprintf(", prop=%s(%s)", a.PropID, a.AttachBone)
		}
		if a.HandContact != "" {
			extra += fmt.Sprintf(", hand=%s", a.HandContact)
		}
		parts = append(parts, fmt.Sprintf("Actor %d (%s) at %s (x=%.1fm, z=%.1fm->%.1fm, yaw=%.0f°, action=%s%s%s)",
			i+1, a.Name, side, a.StartPos.X, a.StartPos.Z, a.EndPos.Z, a.YawDeg, a.Action, extra, speak))
	}
	dz := s.Camera.EndPos.Z - s.Camera.StartPos.Z
	dx := s.Camera.EndPos.X - s.Camera.StartPos.X
	camMove := "locked tripod"
	switch {
	case dz < -0.25:
		camMove = fmt.Sprintf("dolly push-in %.1fm (%s)", -dz, s.Camera.Easing)
	case dz > 0.25:
		camMove = fmt.Sprintf("dolly pull-back %.1fm (%s)", dz, s.Camera.Easing)
	case math.Abs(dx) > 0.25:
		camMove = fmt.Sprintf("lateral tracking %.1fm (%s)", dx, s.Camera.Easing)
	}
	return fmt.Sprintf("3D Stage Blocking (%dx%d, %d frames @ %dfps, FOV %.0f°, camera %s): %s.",
		s.Width, s.Height, s.Frames, s.FPS, s.Camera.FOVDeg, camMove, strings.Join(parts, "; "))
}

// DescribeBlockingCinematic returns a clean, natural-language staging summary suitable for
// video diffusion models (MiniMax H3) without raw pixel/meter/degree telemetry noise.
func (s *StageScene) DescribeBlockingCinematic() string {
	if s == nil || len(s.Actors) == 0 {
		return ""
	}
	var parts []string
	for _, a := range s.Actors {
		side := "center frame"
		if a.StartPos.X < -0.25 {
			side = "frame-left"
		} else if a.StartPos.X > 0.25 {
			side = "frame-right"
		}
		act := strings.TrimSpace(a.Action)
		if act == "" {
			act = "positioned"
		}
		desc := fmt.Sprintf("%s %s at %s", a.Name, act, side)
		if a.Speaking {
			desc += " facing clearly toward camera"
		}
		parts = append(parts, desc)
	}
	dz := s.Camera.EndPos.Z - s.Camera.StartPos.Z
	dx := s.Camera.EndPos.X - s.Camera.StartPos.X
	camMove := "steady locked camera"
	switch {
	case dz < -0.25:
		camMove = "gentle slow dolly push-in"
	case dz > 0.25:
		camMove = "gentle slow dolly pull-back"
	case math.Abs(dx) > 0.25:
		camMove = "smooth lateral tracking move"
	}
	return fmt.Sprintf("%s; %s", strings.Join(parts, ", "), camMove)
}

// YedpExportPayload is a clean-room renderer-agnostic export matching Yedp Action Director
// rig/camera/keyframe capabilities without tying the screenplay to any browser plugin.
type YedpExportPayload struct {
	Format          string           `json:"format"`
	ShotID          string           `json:"shot_id"`
	Width           int              `json:"width"`
	Height          int              `json:"height"`
	FPS             int              `json:"fps"`
	Frames          int              `json:"frames"`
	Actors          []ActorTrack     `json:"actors"`
	HeroProps       []PropTrack      `json:"hero_props,omitempty"`
	CameraKeyframes []CameraKeyframe `json:"camera_keyframes"`
	Lighting        LightRig         `json:"lighting"`
	Warnings        []string         `json:"warnings,omitempty"`
}

// ExportYedpPayload builds a structured 3D action-director export payload from StageScene
// and validates any requested rig/motion clip IDs against knownClips (optional).
func ExportYedpPayload(s *StageScene, knownClips map[string]bool) YedpExportPayload {
	if s == nil {
		return YedpExportPayload{Format: "bookstudio-yedp-v1"}
	}
	warnings := append([]string(nil), s.Warnings...)
	for _, a := range s.Actors {
		if a.MotionClipID != "" && len(knownClips) > 0 && !knownClips[a.MotionClipID] {
			warnings = append(warnings, fmt.Sprintf("actor %s (%s): motion clip %q not in local catalog; falling back to scripted pose %q", a.CharacterID, a.Name, a.MotionClipID, a.Action))
		}
	}
	camKeys := append([]CameraKeyframe(nil), s.CameraKeyframes...)
	if len(camKeys) == 0 {
		camKeys = []CameraKeyframe{
			{Frame: 0, Pos: s.Camera.StartPos, Target: s.Camera.StartTarget, FOVDeg: s.Camera.FOVDeg, Easing: s.Camera.Easing},
			{Frame: maxInt(1, s.Frames-1), Pos: s.Camera.EndPos, Target: s.Camera.EndTarget, FOVDeg: s.Camera.FOVDeg, Easing: s.Camera.Easing},
		}
	}
	return YedpExportPayload{
		Format:          "bookstudio-yedp-v1",
		ShotID:          s.ShotID,
		Width:           s.Width,
		Height:          s.Height,
		FPS:             s.FPS,
		Frames:          s.Frames,
		Actors:          append([]ActorTrack(nil), s.Actors...),
		HeroProps:       append([]PropTrack(nil), s.HeroProps...),
		CameraKeyframes: camKeys,
		Lighting:        s.Lighting,
		Warnings:        warnings,
	}
}

// SampleCamera evaluates interpolated camera position and look-at target at t in [0,1].
func (c CameraTrack) SampleCamera(t float64) (pos, target Vec3) {
	u := applyEasing(clamp01(t), c.Easing)
	return lerpVec3(c.StartPos, c.EndPos, u), lerpVec3(c.StartTarget, c.EndTarget, u)
}

func inferAction(lower string) string {
	switch {
	case strings.Contains(lower, "chess") || strings.Contains(lower, "seated") || strings.Contains(lower, "chair") || strings.Contains(lower, "breakfast"):
		return "seated"
	case strings.Contains(lower, "walk") || strings.Contains(lower, "enter") || strings.Contains(lower, "step") || strings.Contains(lower, "ran"):
		return "walking"
	case strings.Contains(lower, "paw") || strings.Contains(lower, "reach") || strings.Contains(lower, "bolt") || strings.Contains(lower, "door"):
		return "reaching"
	case strings.Contains(lower, "scream") || strings.Contains(lower, "horr") || strings.Contains(lower, "trembl") || strings.Contains(lower, "knock"):
		return "startled"
	default:
		return "standing_talk"
	}
}

func deriveCameraTrack(lower string) CameraTrack {
	switch {
	case strings.Contains(lower, "close-up") || strings.Contains(lower, "close up"):
		return CameraTrack{
			StartPos:    Vec3{X: 0.0, Y: 1.48, Z: 2.4},
			StartTarget: Vec3{X: 0.0, Y: 1.45, Z: 0.0},
			EndPos:      Vec3{X: 0.0, Y: 1.48, Z: 1.8},
			EndTarget:   Vec3{X: 0.0, Y: 1.45, Z: 0.0},
			FOVDeg:      42,
			Easing:      "easeOut",
		}
	case strings.Contains(lower, "crane") || strings.Contains(lower, "low-angle"):
		return CameraTrack{
			StartPos:    Vec3{X: -0.6, Y: 0.9, Z: 4.2},
			StartTarget: Vec3{X: 0.0, Y: 1.25, Z: 0.0},
			EndPos:      Vec3{X: 0.2, Y: 1.8, Z: 3.4},
			EndTarget:   Vec3{X: 0.0, Y: 1.25, Z: 0.0},
			FOVDeg:      50,
			Easing:      "easeInOut",
		}
	case strings.Contains(lower, "tracking") || strings.Contains(lower, "over-the-shoulder"):
		return CameraTrack{
			StartPos:    Vec3{X: -0.9, Y: 1.45, Z: 3.2},
			StartTarget: Vec3{X: 0.0, Y: 1.32, Z: 0.0},
			EndPos:      Vec3{X: 0.6, Y: 1.45, Z: 2.9},
			EndTarget:   Vec3{X: 0.0, Y: 1.32, Z: 0.0},
			FOVDeg:      45,
			Easing:      "easeInOut",
		}
	default: // wide establishing push-in
		return CameraTrack{
			StartPos:    Vec3{X: 0.0, Y: 1.55, Z: 4.5},
			StartTarget: Vec3{X: 0.0, Y: 1.20, Z: 0.0},
			EndPos:      Vec3{X: 0.0, Y: 1.50, Z: 3.3},
			EndTarget:   Vec3{X: 0.0, Y: 1.28, Z: 0.0},
			FOVDeg:      52,
			Easing:      "easeOut",
		}
	}
}

func applyEasing(t float64, easing string) float64 {
	switch strings.ToLower(strings.TrimSpace(easing)) {
	case "easeout", "ease-out":
		return 1.0 - (1.0-t)*(1.0-t)
	case "easeinout", "ease-in-out":
		if t < 0.5 {
			return 2 * t * t
		}
		return 1.0 - math.Pow(-2*t+2, 2)/2.0
	default:
		return t
	}
}

func lerpVec3(a, b Vec3, t float64) Vec3 {
	return Vec3{
		X: a.X + (b.X-a.X)*t,
		Y: a.Y + (b.Y-a.Y)*t,
		Z: a.Z + (b.Z-a.Z)*t,
	}
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func round2(v float64) float64 { return math.Round(v*100) / 100 }

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
