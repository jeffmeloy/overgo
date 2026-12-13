package bookstudio

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"overgo/internal/bookstudio/action3d"
)

// SetMark defines one reusable named spatial anchor inside a scene set layout
// (e.g. "chair_west", "chair_east", "hearth", "parlour_door", "chess_table").
type SetMark struct {
	ID           string        `json:"id"`
	Label        string        `json:"label"`
	Kind         string        `json:"kind"` // "seat", "table", "door", "fireplace", "window", "standing_mark"
	Pos          action3d.Vec3 `json:"pos"`
	Size         action3d.Vec3 `json:"size,omitempty"`
	FacingYawDeg float64       `json:"facing_yaw_deg,omitempty"`
}

// PracticalLight describes one motivated on-set light source in world coordinates.
type PracticalLight struct {
	ID         string        `json:"id"`
	Label      string        `json:"label"`
	Pos        action3d.Vec3 `json:"pos"`
	Warmth     float64       `json:"warmth"` // 0.0 cool moonlight .. 1.0 warm hearth fire
	Intensity  float64       `json:"intensity"`
	ColorTempK int           `json:"color_temp_k,omitempty"`
}

// CastPlacement fixes a character's initial mark and posture at scene entry so
// reordering Shot.CharacterIDs never swaps seats or screen positions.
type CastPlacement struct {
	CharacterID  string `json:"character_id"`
	Mark         string `json:"mark"`
	Posture      string `json:"posture"` // "seated", "standing", "offscreen"
	FacingTarget string `json:"facing_target,omitempty"`
}

// PropState tracks one hero prop's canonical location or character-bone ownership.
type PropState struct {
	PropID           string `json:"prop_id"`
	Label            string `json:"label"`
	OwnerCharacterID string `json:"owner_character_id,omitempty"` // empty if resting on a SetMark
	AttachBone       string `json:"attach_bone,omitempty"`        // e.g. "coat_pocket", "right_hand", "left_hand"
	Mark             string `json:"mark,omitempty"`               // set mark when unowned (e.g. "chess_table")
}

// SetLayout defines a reusable, renderer-agnostic 3D stage layout for a Scene.
type SetLayout struct {
	Marks           []SetMark        `json:"marks"`
	PracticalLights []PracticalLight `json:"practical_lights,omitempty"`
	InitialCast     []CastPlacement  `json:"initial_cast"`
	Props           []PropState      `json:"props,omitempty"`
}

// ActorCue directs one performer on an independent timed channel inside a Shot.
type ActorCue struct {
	CharacterID  string  `json:"character_id"`
	StartSec     float64 `json:"start_sec"`
	EndSec       float64 `json:"end_sec"`
	StartFrame   int     `json:"start_frame,omitempty"` // resolved half-open [StartFrame, EndFrame)
	EndFrame     int     `json:"end_frame,omitempty"`
	Action       string  `json:"action"` // "seated", "standing_talk", "walking", "reaching", "knitting", "holding_prop", "reacting"
	Posture      string  `json:"posture,omitempty"`
	FromMark     string  `json:"from_mark,omitempty"`
	ToMark       string  `json:"to_mark,omitempty"`
	GazeTarget   string  `json:"gaze_target,omitempty"` // SetMark ID, CharacterID, or PropID
	HandContact  string  `json:"hand_contact,omitempty"`
	PropID       string  `json:"prop_id,omitempty"`
	AttachBone   string  `json:"attach_bone,omitempty"`
	Expression   string  `json:"expression,omitempty"`
	DialogueID   string  `json:"dialogue_id,omitempty"`
	RigID        string  `json:"rig_id,omitempty"`
	MotionClipID string  `json:"motion_clip_id,omitempty"`
	TrimStartSec float64 `json:"trim_start_sec,omitempty"`
	Loop         bool    `json:"loop,omitempty"`
	Speed        float64 `json:"speed,omitempty"`
	CrossfadeSec float64 `json:"crossfade_sec,omitempty"`
}

// CameraCue directs one timed camera movement & focus target inside a Shot.
type CameraCue struct {
	StartSec    float64       `json:"start_sec"`
	EndSec      float64       `json:"end_sec"`
	StartFrame  int           `json:"start_frame,omitempty"`
	EndFrame    int           `json:"end_frame,omitempty"`
	Framing     string        `json:"framing"` // "wide", "medium_two_shot", "medium_close_up", "close_up", "reverse_angle"
	FromPos     action3d.Vec3 `json:"from_pos"`
	ToPos       action3d.Vec3 `json:"to_pos"`
	FocusTarget string        `json:"focus_target"` // SetMark ID, CharacterID, or PropID
	FOVDeg      float64       `json:"fov_deg,omitempty"`
	Easing      string        `json:"easing,omitempty"` // "linear", "easeOut", "easeInOut"
}

// SoundCue places diegetic foley or a sound bridge onto the exact shot timeline.
type SoundCue struct {
	StartSec      float64 `json:"start_sec"`
	StartFrame    int     `json:"start_frame,omitempty"`
	Event         string  `json:"event"`
	SourceMark    string  `json:"source_mark,omitempty"`
	IsSoundBridge bool    `json:"is_sound_bridge,omitempty"`
}

// ShotDirection holds structured per-actor, camera, and sound cues for a Shot.
type ShotDirection struct {
	ActorCues          []ActorCue  `json:"actor_cues"`
	CameraCues         []CameraCue `json:"camera_cues,omitempty"`
	SoundCues          []SoundCue  `json:"sound_cues,omitempty"`
	StoryFrames        int         `json:"story_frames,omitempty"`
	GuideOverlapFrames int         `json:"guide_overlap_frames,omitempty"`
	H3GridFrames       int         `json:"h3_grid_frames,omitempty"`
}

// DirectionIssue records one deterministic validation error in a scene's structured direction.
type DirectionIssue struct {
	ShotID      string `json:"shot_id,omitempty"`
	CharacterID string `json:"character_id,omitempty"`
	Code        string `json:"code"`
	Message     string `json:"message"`
}

func (d DirectionIssue) String() string {
	return fmt.Sprintf("[%s] shot=%s char=%s: %s", d.Code, d.ShotID, d.CharacterID, d.Message)
}

// CompileSceneDirection validates a Scene's SetLayout + per-shot Direction cues,
// resolves all local seconds onto a unified 24fps (or project FPS) frame clock without
// capping long shots at 120 frames, carries complete physical state (actor positions,
// yaw, prop ownership, camera) across shots, and compiles renderer-agnostic StageScene
// objects keyed strictly by stable CharacterID (order-independent of Shot.CharacterIDs).
func CompileSceneDirection(p *Project, sc *Scene) (map[string]*action3d.StageScene, []DirectionIssue) {
	if sc == nil || sc.SetLayout == nil {
		return nil, nil
	}
	fps := 24
	stageW, stageH := 640, 360
	if p != nil {
		if p.Config.FPS > 0 {
			fps = p.Config.FPS
		}
		if p.Config.Width > 0 && p.Config.Height > 0 {
			stageW = maxInt(320, minInt(640, p.Config.Width/2))
			stageH = maxInt(180, minInt(360, p.Config.Height/2))
		}
	}

	// Build lookup maps for canonical characters, set marks, and props.
	charNames := map[string]string{}
	if p != nil {
		for _, c := range p.Characters {
			charNames[c.ID] = c.Name
		}
	}
	marks := map[string]SetMark{}
	for _, m := range sc.SetLayout.Marks {
		marks[m.ID] = m
	}

	var issues []DirectionIssue
	actorPos := map[string]action3d.Vec3{}
	actorYaw := map[string]float64{}
	actorPosture := map[string]string{}
	for _, cp := range sc.SetLayout.InitialCast {
		if p != nil && len(charNames) > 0 {
			if _, ok := charNames[cp.CharacterID]; !ok {
				issues = append(issues, DirectionIssue{Code: "unknown_character", CharacterID: cp.CharacterID, Message: "initial_cast references unknown character_id"})
			}
		}
		mk, ok := marks[cp.Mark]
		if !ok {
			issues = append(issues, DirectionIssue{Code: "unknown_mark", CharacterID: cp.CharacterID, Message: fmt.Sprintf("initial_cast references unknown mark %q", cp.Mark)})
			continue
		}
		actorPos[cp.CharacterID] = mk.Pos
		actorYaw[cp.CharacterID] = mk.FacingYawDeg
		actorPosture[cp.CharacterID] = nonEmpty(cp.Posture, "standing")
		if _, ok := charNames[cp.CharacterID]; !ok {
			charNames[cp.CharacterID] = cp.CharacterID
		}
	}

	props := map[string]PropState{}
	for _, pr := range sc.SetLayout.Props {
		if pr.Mark != "" {
			if _, ok := marks[pr.Mark]; !ok {
				issues = append(issues, DirectionIssue{Code: "unknown_mark", Message: fmt.Sprintf("prop %q references unknown mark %q", pr.PropID, pr.Mark)})
			}
		}
		props[pr.PropID] = pr
	}

	resolveTargetPos := func(targetID string) (action3d.Vec3, bool) {
		if targetID == "" {
			return action3d.Vec3{}, false
		}
		if mk, ok := marks[targetID]; ok {
			return mk.Pos, true
		}
		if pos, ok := actorPos[targetID]; ok {
			return pos, true
		}
		if pr, ok := props[targetID]; ok {
			if pr.OwnerCharacterID != "" {
				if pos, ok2 := actorPos[pr.OwnerCharacterID]; ok2 {
					return action3d.Vec3{X: pos.X, Y: 1.2, Z: pos.Z}, true
				}
			}
			if pr.Mark != "" {
				if mk, ok2 := marks[pr.Mark]; ok2 {
					return mk.Pos, true
				}
			}
		}
		return action3d.Vec3{}, false
	}

	// Build shared architectural EnvProxy volumes from SetMarks.
	var envProxies []action3d.EnvProxy
	for _, m := range sc.SetLayout.Marks {
		if m.Kind == "table" || m.Kind == "fireplace" || m.Kind == "window" || m.Kind == "door" || m.Kind == "lamp" {
			sz := m.Size
			if sz.X == 0 && sz.Y == 0 && sz.Z == 0 {
				sz = action3d.Vec3{X: 1.0, Y: 1.0, Z: 0.5}
			}
			envProxies = append(envProxies, action3d.EnvProxy{
				Name:   nonEmpty(m.Label, m.ID),
				Kind:   m.Kind,
				Center: m.Pos,
				Size:   sz,
			})
		}
	}

	light := action3d.LightRig{KeyPos: action3d.Vec3{X: -2.0, Y: 2.2, Z: 1.2}, Warmth: 0.85, FillIntensity: 0.28}
	if len(sc.SetLayout.PracticalLights) > 0 {
		pl := sc.SetLayout.PracticalLights[0]
		light = action3d.LightRig{KeyPos: pl.Pos, Warmth: pl.Warmth, FillIntensity: math.Max(0.15, pl.Intensity*0.35)}
	}

	compiled := make(map[string]*action3d.StageScene, len(sc.Shots))
	var prevCam *action3d.CameraTrack

	for si := range sc.Shots {
		sh := &sc.Shots[si]
		if sh.Direction == nil {
			continue
		}
		dur := sh.MeasuredAudioSec
		if dur <= 0 {
			dur = sh.TargetSeconds
		}
		if dur <= 0 {
			dur = 4.5
		}
		storyFrames := int(math.Round(dur * float64(fps)))
		if storyFrames < 5 {
			storyFrames = 5
		}
		overlapFrames := 0
		if sh.Mode == "continue" && sh.TransitionIn == "continuous_latent" {
			overlapFrames = 5
		}
		totalFrames := storyFrames + overlapFrames
		h3Frames := totalFrames + (5-(totalFrames%17)+17)%17
		sh.Direction.StoryFrames = storyFrames
		sh.Direction.GuideOverlapFrames = overlapFrames
		sh.Direction.H3GridFrames = h3Frames

		// Group and validate actor cues per stable CharacterID (sorted canonically for order invariance).
		byActor := map[string][]*ActorCue{}
		for ci := range sh.Direction.ActorCues {
			cue := &sh.Direction.ActorCues[ci]
			if _, ok := charNames[cue.CharacterID]; !ok {
				issues = append(issues, DirectionIssue{ShotID: sh.ID, CharacterID: cue.CharacterID, Code: "unknown_character", Message: "actor_cue references unknown character_id"})
				continue
			}
			if cue.StartSec < -0.001 || cue.EndSec <= cue.StartSec || cue.EndSec > dur+0.08 {
				issues = append(issues, DirectionIssue{
					ShotID: sh.ID, CharacterID: cue.CharacterID, Code: "cue_out_of_bounds",
					Message: fmt.Sprintf("cue [%.2fs, %.2fs) outside shot duration %.2fs", cue.StartSec, cue.EndSec, dur),
				})
			}
			if cue.FromMark != "" {
				if _, ok := marks[cue.FromMark]; !ok {
					issues = append(issues, DirectionIssue{ShotID: sh.ID, CharacterID: cue.CharacterID, Code: "unknown_mark", Message: fmt.Sprintf("unknown from_mark %q", cue.FromMark)})
				}
			}
			if cue.ToMark != "" {
				if _, ok := marks[cue.ToMark]; !ok {
					issues = append(issues, DirectionIssue{ShotID: sh.ID, CharacterID: cue.CharacterID, Code: "unknown_mark", Message: fmt.Sprintf("unknown to_mark %q", cue.ToMark)})
				}
			}
			if cue.GazeTarget != "" {
				if _, ok := resolveTargetPos(cue.GazeTarget); !ok {
					issues = append(issues, DirectionIssue{ShotID: sh.ID, CharacterID: cue.CharacterID, Code: "unknown_target", Message: fmt.Sprintf("unknown gaze_target %q", cue.GazeTarget)})
				}
			}
			if cue.PropID != "" {
				if _, ok := props[cue.PropID]; !ok {
					issues = append(issues, DirectionIssue{ShotID: sh.ID, CharacterID: cue.CharacterID, Code: "unknown_prop", Message: fmt.Sprintf("unknown prop_id %q", cue.PropID)})
				}
			}
			cue.StartFrame = int(math.Round(math.Max(0, cue.StartSec) * float64(fps)))
			cue.EndFrame = int(math.Round(math.Min(dur, cue.EndSec) * float64(fps)))
			if cue.EndFrame <= cue.StartFrame {
				cue.EndFrame = cue.StartFrame + 1
			}
			byActor[cue.CharacterID] = append(byActor[cue.CharacterID], cue)
		}

		// Validate prop ownership transitions chronologically within the shot so a release
		// (prop_id set, attach_bone empty) cleanly precedes a pickup by another actor, while
		// unhanded prop theft still fails validation.
		var propCues []*ActorCue
		for ci := range sh.Direction.ActorCues {
			cue := &sh.Direction.ActorCues[ci]
			if cue.PropID != "" {
				if _, ok := props[cue.PropID]; ok {
					propCues = append(propCues, cue)
				}
			}
		}
		sort.SliceStable(propCues, func(i, j int) bool {
			if math.Abs(propCues[i].StartSec-propCues[j].StartSec) > 1e-4 {
				return propCues[i].StartSec < propCues[j].StartSec
			}
			// Releases (empty attach_bone) take effect before same-timestamp pickups.
			return propCues[i].AttachBone == "" && propCues[j].AttachBone != ""
		})
		valProps := make(map[string]PropState, len(props))
		for k, v := range props {
			valProps[k] = v
		}
		for _, cue := range propCues {
			pr := valProps[cue.PropID]
			if cue.AttachBone != "" {
				if pr.OwnerCharacterID != "" && pr.OwnerCharacterID != cue.CharacterID {
					issues = append(issues, DirectionIssue{
						ShotID: sh.ID, CharacterID: cue.CharacterID, Code: "prop_ownership_conflict",
						Message: fmt.Sprintf("prop %q is currently owned by %q; cannot attach to %q without handoff", cue.PropID, pr.OwnerCharacterID, cue.CharacterID),
					})
					continue
				}
				pr.OwnerCharacterID = cue.CharacterID
				pr.AttachBone = cue.AttachBone
				pr.Mark = ""
				valProps[cue.PropID] = pr
			} else if cue.ToMark != "" {
				if pr.OwnerCharacterID == "" || pr.OwnerCharacterID == cue.CharacterID {
					pr.OwnerCharacterID = ""
					pr.AttachBone = ""
					pr.Mark = cue.ToMark
					valProps[cue.PropID] = pr
				}
			}
		}
		// Commit chronologically ordered prop ownership transitions for this shot.
		props = valProps

		// Detect overlapping conflicting movement cues on the same actor channel.
		for cid, cues := range byActor {
			sort.Slice(cues, func(i, j int) bool { return cues[i].StartSec < cues[j].StartSec })
			for i := 1; i < len(cues); i++ {
				if cues[i].StartSec < cues[i-1].EndSec-0.01 {
					issues = append(issues, DirectionIssue{
						ShotID: sh.ID, CharacterID: cid, Code: "overlapping_actor_cues",
						Message: fmt.Sprintf("overlapping actions %q [%.2f-%.2f] and %q [%.2f-%.2f]",
							cues[i-1].Action, cues[i-1].StartSec, cues[i-1].EndSec,
							cues[i].Action, cues[i].StartSec, cues[i].EndSec),
					})
				}
			}
		}

		// Collect canonical sorted participating CharacterIDs so cast order in Shot.CharacterIDs never shifts positions.
		castSet := map[string]bool{}
		for _, cid := range sh.CharacterIDs {
			if _, ok := charNames[cid]; ok {
				castSet[cid] = true
			}
		}
		for cid := range byActor {
			castSet[cid] = true
		}
		sortedCast := make([]string, 0, len(castSet))
		for cid := range castSet {
			sortedCast = append(sortedCast, cid)
		}
		sort.Strings(sortedCast)

		actors := make([]action3d.ActorTrack, 0, len(sortedCast))
		for idx, cid := range sortedCast {
			startPos := actorPos[cid]
			endPos := startPos
			yaw := actorYaw[cid]
			action := nonEmpty(actorPosture[cid], "seated")
			gazeID := ""
			var gazeVec action3d.Vec3
			expr := ""
			handContact := ""
			propID := ""
			attachBone := ""
			rigID, clipID := "", ""
			trimSec, speed, xfade := 0.0, 1.0, 0.0
			loop := false
			var keyframes []action3d.ActorKeyframe

			cues := byActor[cid]
			for ci, cue := range cues {
				if cue.FromMark != "" {
					if mk, ok := marks[cue.FromMark]; ok {
						if ci == 0 {
							startPos = mk.Pos
						}
						endPos = mk.Pos
					}
				}
				if cue.ToMark != "" {
					if mk, ok := marks[cue.ToMark]; ok {
						endPos = mk.Pos
					}
				}
				if cue.Action != "" {
					action = cue.Action
				}
				if cue.Posture != "" {
					actorPosture[cid] = cue.Posture
				}
				if cue.GazeTarget != "" {
					gazeID = cue.GazeTarget
					if gpos, ok := resolveTargetPos(cue.GazeTarget); ok {
						gazeVec = gpos
						yaw = yawToward(endPos, gpos)
					}
				}
				if cue.Expression != "" {
					expr = cue.Expression
				}
				if cue.HandContact != "" {
					handContact = cue.HandContact
				}
				if cue.PropID != "" {
					propID = cue.PropID
					attachBone = cue.AttachBone
				}
				if cue.RigID != "" {
					rigID = cue.RigID
				}
				if cue.MotionClipID != "" {
					clipID = cue.MotionClipID
					trimSec = cue.TrimStartSec
					loop = cue.Loop
					if cue.Speed > 0 {
						speed = cue.Speed
					}
					xfade = cue.CrossfadeSec
				}
				keyframes = append(keyframes, action3d.ActorKeyframe{
					Frame:      cue.StartFrame,
					Pos:        startPos,
					YawDeg:     yaw,
					Action:     cue.Action,
					Expression: cue.Expression,
				})
				if cue.EndFrame > cue.StartFrame {
					keyframes = append(keyframes, action3d.ActorKeyframe{
						Frame:      cue.EndFrame,
						Pos:        endPos,
						YawDeg:     yaw,
						Action:     cue.Action,
						Expression: cue.Expression,
					})
				}
			}

			// Carry forward any prop already owned by this character even if no new prop cue ran this shot.
			if propID == "" {
				for _, pr := range props {
					if pr.OwnerCharacterID == cid {
						propID = pr.PropID
						attachBone = pr.AttachBone
						break
					}
				}
			}

			// Persist closing physical state for the next shot in the scene.
			actorPos[cid] = endPos
			actorYaw[cid] = yaw

			name := nonEmpty(charNames[cid], cid)
			gender := "M"
			ln := strings.ToLower(name)
			if strings.Contains(ln, "mrs") || strings.Contains(ln, "miss") || strings.Contains(ln, "mother") || strings.Contains(ln, "woman") {
				gender = "F"
			}
			actors = append(actors, action3d.ActorTrack{
				ID:           fmt.Sprintf("actor-%d", idx+1),
				CharacterID:  cid,
				Name:         name,
				Gender:       gender,
				StartPos:     startPos,
				EndPos:       endPos,
				YawDeg:       yaw,
				Action:       action,
				Speaking:     cid == sh.SpeakerID,
				GazeTargetID: gazeID,
				GazeTarget:   gazeVec,
				Expression:   expr,
				HandContact:  handContact,
				PropID:       propID,
				AttachBone:   attachBone,
				RigID:        rigID,
				MotionClipID: clipID,
				TrimStartSec: trimSec,
				Loop:         loop,
				Speed:        speed,
				CrossfadeSec: xfade,
				Keyframes:    keyframes,
			})
		}

		// Build hero prop tracks (sorted by PropID for deterministic output).
		propIDs := make([]string, 0, len(props))
		for pid := range props {
			propIDs = append(propIDs, pid)
		}
		sort.Strings(propIDs)
		heroProps := make([]action3d.PropTrack, 0, len(propIDs))
		for _, pid := range propIDs {
			pr := props[pid]
			pos, _ := resolveTargetPos(pid)
			heroProps = append(heroProps, action3d.PropTrack{
				PropID:           pr.PropID,
				Label:            pr.Label,
				OwnerCharacterID: pr.OwnerCharacterID,
				AttachBone:       pr.AttachBone,
				StartPos:         pos,
				EndPos:           pos,
			})
		}

		// Resolve camera cues onto frame clock and carry camera seamlessly on continuous_latent joins.
		cam := action3d.CameraTrack{
			StartPos:    action3d.Vec3{X: 0, Y: 1.45, Z: 3.2},
			StartTarget: action3d.Vec3{X: 0, Y: 1.15, Z: 0},
			EndPos:      action3d.Vec3{X: 0, Y: 1.45, Z: 2.8},
			EndTarget:   action3d.Vec3{X: 0, Y: 1.15, Z: 0},
			FOVDeg:      42,
			Easing:      "easeInOut",
		}
		var camKeys []action3d.CameraKeyframe
		if len(sh.Direction.CameraCues) > 0 {
			for ci := range sh.Direction.CameraCues {
				cc := &sh.Direction.CameraCues[ci]
				if cc.StartSec < -0.001 || cc.EndSec <= cc.StartSec || cc.EndSec > dur+0.08 {
					issues = append(issues, DirectionIssue{
						ShotID: sh.ID, Code: "camera_cue_out_of_bounds",
						Message: fmt.Sprintf("camera_cue [%.2fs, %.2fs) outside shot duration %.2fs", cc.StartSec, cc.EndSec, dur),
					})
				}
				targetPos, ok := resolveTargetPos(cc.FocusTarget)
				if cc.FocusTarget != "" && !ok {
					issues = append(issues, DirectionIssue{ShotID: sh.ID, Code: "unknown_target", Message: fmt.Sprintf("camera_cue references unknown focus_target %q", cc.FocusTarget)})
				}
				if targetPos.Y == 0 {
					targetPos.Y = 1.25
				}
				cc.StartFrame = int(math.Round(math.Max(0, cc.StartSec) * float64(fps)))
				cc.EndFrame = int(math.Round(math.Min(dur, cc.EndSec) * float64(fps)))
				if cc.EndFrame <= cc.StartFrame {
					cc.EndFrame = cc.StartFrame + 1
				}
				fov := cc.FOVDeg
				if fov <= 0 {
					fov = 42
				}
				easing := nonEmpty(cc.Easing, "easeInOut")
				if ci == 0 {
					cam.StartPos = cc.FromPos
					cam.StartTarget = targetPos
					cam.FOVDeg = fov
					cam.Easing = easing
				}
				cam.EndPos = cc.ToPos
				cam.EndTarget = targetPos
				camKeys = append(camKeys,
					action3d.CameraKeyframe{Frame: cc.StartFrame, Pos: cc.FromPos, Target: targetPos, FOVDeg: fov, Easing: easing},
					action3d.CameraKeyframe{Frame: cc.EndFrame, Pos: cc.ToPos, Target: targetPos, FOVDeg: fov, Easing: easing},
				)
			}
		} else if prevCam != nil && sh.Mode == "continue" && sh.TransitionIn == "continuous_latent" {
			cam = *prevCam
			cam.StartPos = prevCam.EndPos
			cam.StartTarget = prevCam.EndTarget
		}
		if prevCam != nil && sh.Mode == "continue" && sh.TransitionIn == "continuous_latent" {
			// Enforce continuous camera handoff from previous shot's closing pose.
			cam.StartPos = prevCam.EndPos
			cam.StartTarget = prevCam.EndTarget
			if len(camKeys) > 0 {
				camKeys[0].Pos = prevCam.EndPos
				camKeys[0].Target = prevCam.EndTarget
			}
		}
		cpCam := cam
		prevCam = &cpCam

		// Resolve sound cues onto unified frame clock.
		for sdi := range sh.Direction.SoundCues {
			scue := &sh.Direction.SoundCues[sdi]
			if scue.SourceMark != "" {
				if _, ok := marks[scue.SourceMark]; !ok {
					issues = append(issues, DirectionIssue{ShotID: sh.ID, Code: "unknown_mark", Message: fmt.Sprintf("sound_cue references unknown source_mark %q", scue.SourceMark)})
				}
			}
			scue.StartFrame = int(math.Round(math.Max(0, scue.StartSec) * float64(fps)))
		}

		stage := &action3d.StageScene{
			ShotID:          sh.ID,
			Width:           stageW,
			Height:          stageH,
			FPS:             fps,
			Frames:          storyFrames,
			DepthNear:       0.8,
			DepthFar:        9.0,
			Actors:          actors,
			Props:           envProxies,
			HeroProps:       heroProps,
			Camera:          cam,
			CameraKeyframes: camKeys,
			Lighting:        light,
		}
		sh.StageBlocking = stage
		compiled[sh.ID] = stage
	}
	return compiled, issues
}

func yawToward(from, to action3d.Vec3) float64 {
	dx := to.X - from.X
	dz := to.Z - from.Z
	if math.Abs(dx) < 1e-6 && math.Abs(dz) < 1e-6 {
		return 0
	}
	deg := math.Atan2(dx, dz) * 180.0 / math.Pi
	return math.Round(deg*10) / 10
}
