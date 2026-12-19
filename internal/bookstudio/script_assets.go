package bookstudio

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

// ResolvedAssetBinding maps one screenplay @handle to its concrete character, location, or prop card.
type ResolvedAssetBinding struct {
	Handle         string   `json:"handle"`
	Kind           string   `json:"kind"` // "character", "location", "prop", "chunk"
	EntityID       string   `json:"entity_id"`
	Name           string   `json:"name"`
	SheetLayout    string   `json:"sheet_layout,omitempty"`
	ReferencePaths []string `json:"reference_paths,omitempty"`
}

// ResolvedShotAssets is the deterministic set of assets and continuity anchors bound to a single shot
// from the screenplay's @handles, active SceneState, and VideoContinuity setting.
type ResolvedShotAssets struct {
	ShotID            string                 `json:"shot_id"`
	Bindings          []ResolvedAssetBinding `json:"bindings"`
	UnresolvedHandles []string               `json:"unresolved_handles,omitempty"`
	VideoContinuity   bool                   `json:"video_continuity"`
	ContinuitySource  string                 `json:"continuity_source"` // "continue", "scene_tail", "none"
	InheritedFromShot string                 `json:"inherited_from_shot,omitempty"`
	InputDigest       string                 `json:"input_digest"`
}

// StaleShotInfo reports a shot whose compiled InputDigest diverged from its RenderedDigest.
type StaleShotInfo struct {
	ShotID         string `json:"shot_id"`
	InputDigest    string `json:"input_digest"`
	RenderedDigest string `json:"rendered_digest"`
	Reason         string `json:"reason"`
}

// TableReadFinding pins a pre-render screenplay defect directly to a stable LineID and ShotID.
type TableReadFinding struct {
	Code        string `json:"code"`
	Severity    string `json:"severity"`     // "error", "warn"
	DefectClass string `json:"defect_class"` // "script_defect"
	SceneID     string `json:"scene_id"`
	ShotID      string `json:"shot_id"`
	LineID      string `json:"line_id,omitempty"`
	Message     string `json:"message"`
	Suggestion  string `json:"suggestion,omitempty"`
}

// TableReadReport is the text-only pre-render audit of screenplay + assets + scene state.
type TableReadReport struct {
	Pass           bool               `json:"pass"`
	ErrorCount     int                `json:"error_count"`
	WarningCount   int                `json:"warning_count"`
	TotalLines     int                `json:"total_lines"`
	TotalAssets    int                `json:"total_assets"`
	OversizedShots []string           `json:"oversized_shots,omitempty"`
	Findings       []TableReadFinding `json:"findings"`
}

// CanonicalAssetHandle derives a clean screenplay @handle (e.g. "@mr_white", "@parlour_night", "@paw")
// from an existing handle, ID, or name.
func CanonicalAssetHandle(existing, id, name string) string {
	raw := strings.TrimSpace(existing)
	if raw == "" {
		raw = strings.TrimSpace(id)
		for _, pfx := range []string{"char-", "loc-", "prop-"} {
			raw = strings.TrimPrefix(raw, pfx)
		}
		if raw == "" {
			raw = strings.TrimSpace(name)
		}
	}
	raw = strings.TrimPrefix(raw, "@")
	raw = strings.ToLower(raw)
	var b strings.Builder
	prevUnderscore := false
	for _, r := range raw {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
			prevUnderscore = false
		} else if !prevUnderscore && b.Len() > 0 {
			b.WriteByte('_')
			prevUnderscore = true
		}
	}
	slug := strings.Trim(b.String(), "_")
	if slug == "" {
		slug = "asset"
	}
	return "@" + slug
}

// ExtractAssetHandles finds unique canonical @handles mentioned in free text (prompts, lines, instructions)
// using a direct byte scanner (zero regex over structured screenplay data).
func ExtractAssetHandles(texts ...string) []string {
	seen := map[string]bool{}
	var out []string
	isStart := func(b byte) bool {
		return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
	}
	isCont := func(b byte) bool {
		return isStart(b) || b == '_' || b == '-'
	}
	for _, txt := range texts {
		for i := 0; i < len(txt); i++ {
			if txt[i] != '@' || i+1 >= len(txt) || !isStart(txt[i+1]) {
				continue
			}
			j := i + 2
			for j < len(txt) && isCont(txt[j]) {
				j++
			}
			h := strings.ToLower(txt[i:j])
			if !seen[h] {
				seen[h] = true
				out = append(out, h)
			}
			i = j - 1
		}
	}
	sort.Strings(out)
	return out
}

// NormalizeScreenplayAssetsAndLines ensures every character, location, and prop has a canonical
// @handle and multi-view sheet spec, populates stable ScriptLine IDs and SceneState records,
// binds AssetRefs onto every shot, and computes deterministic InputDigests.
func NormalizeScreenplayAssetsAndLines(p *Project) {
	if p == nil {
		return
	}
	if p.Revision <= 0 {
		p.Revision = 1
	}

	charHandleByID := map[string]string{}
	for i := range p.Characters {
		c := &p.Characters[i]
		c.Handle = CanonicalAssetHandle(c.Handle, c.ID, c.Name)
		if c.SheetLayout == "" {
			c.SheetLayout = "turnaround_16x9"
		}
		charHandleByID[c.ID] = c.Handle
	}

	locHandleByID := map[string]string{}
	propHandleByID := map[string]string{}
	for i := range p.Locations {
		l := &p.Locations[i]
		l.Handle = CanonicalAssetHandle(l.Handle, l.ID, l.Name)
		if l.Kind == "" {
			if strings.HasPrefix(l.ID, "prop-") {
				l.Kind = "prop"
			} else {
				l.Kind = "location"
			}
		}
		if l.SheetLayout == "" {
			if l.Kind == "prop" {
				l.SheetLayout = "macro_prop"
			} else {
				l.SheetLayout = "grid_2x2"
			}
		}
		if l.Kind == "prop" {
			propHandleByID[l.ID] = l.Handle
		} else {
			locHandleByID[l.ID] = l.Handle
		}
	}

	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			if sc.SceneState == nil {
				sc.SceneState = &SceneState{
					PropOwners:     map[string]string{},
					LightingState:  sc.LightingKey,
					WeatherState:   inferSceneWeatherState(sc),
					WardrobeStates: map[string]string{},
				}
			}
			if sc.SceneState.PropOwners == nil {
				sc.SceneState.PropOwners = map[string]string{}
			}
			if sc.SceneState.WardrobeStates == nil {
				sc.SceneState.WardrobeStates = map[string]string{}
			}

			// Index existing scene lines by ID so hand-authored stable IDs are preserved.
			existingLines := map[string]int{}
			for li := range sc.Lines {
				existingLines[sc.Lines[li].ID] = li
			}

			presentSet := map[string]bool{}
			for _, cid := range sc.SceneState.PresentCharacterIDs {
				presentSet[cid] = true
			}

			for hi := range sc.Shots {
				sh := &sc.Shots[hi]
				// Default VideoContinuity to true on continuation shots unless explicitly opted out.
				if sh.VideoContinuity == nil {
					vc := sh.Mode == "continue" || sh.TransitionIn == "continuous_latent" || sh.TransitionIn == "match_cut"
					sh.VideoContinuity = &vc
				}

				// Collect all canonical @handles referenced by this shot's cast, location, props, and text.
				refSet := map[string]bool{}
				addRef := func(h string) {
					h = strings.ToLower(strings.TrimSpace(h))
					if h != "" && strings.HasPrefix(h, "@") {
						refSet[h] = true
					}
				}
				for _, r := range sh.AssetRefs {
					addRef(r)
				}
				if lh, ok := locHandleByID[sc.LocationID]; ok {
					addRef(lh)
				}
				for _, cid := range sh.CharacterIDs {
					presentSet[cid] = true
					if ch, ok := charHandleByID[cid]; ok {
						addRef(ch)
					}
				}
				for _, cid := range sh.BackgroundCharacterIDs {
					presentSet[cid] = true
					if ch, ok := charHandleByID[cid]; ok {
						addRef(ch)
					}
				}
				if sh.Direction != nil {
					for _, cue := range sh.Direction.ActorCues {
						if cue.PropID != "" {
							if ph, ok := propHandleByID[cue.PropID]; ok {
								addRef(ph)
							}
							if cue.AttachBone != "" {
								sc.SceneState.PropOwners[cue.PropID] = cue.CharacterID
							}
						}
					}
				}
				for _, h := range ExtractAssetHandles(sh.VisualPrompt, sh.DialogText, sh.Camera, sh.EditInstruction) {
					addRef(h)
				}
				refs := make([]string, 0, len(refSet))
				for h := range refSet {
					refs = append(refs, h)
				}
				sort.Strings(refs)
				sh.AssetRefs = refs

				// Ensure stable ScriptLines exist for this shot's action and dialogue.
				actLineID := sh.ID + "-act"
				dlgLineID := sh.ID + "-dlg"
				ensureLine := func(id, kind, charID, text string) {
					if strings.TrimSpace(text) == "" {
						return
					}
					line := ScriptLine{
						ID:          id,
						Kind:        kind,
						ShotID:      sh.ID,
						CharacterID: charID,
						Text:        strings.TrimSpace(text),
						AssetRefs:   append([]string(nil), sh.AssetRefs...),
						ContentHash: shortSHA256(kind + "|" + charID + "|" + strings.TrimSpace(text)),
					}
					if idx, ok := existingLines[id]; ok {
						line.StateChanges = sc.Lines[idx].StateChanges
						sc.Lines[idx] = line
					} else {
						existingLines[id] = len(sc.Lines)
						sc.Lines = append(sc.Lines, line)
					}
				}
				ensureLine(actLineID, "action", "", sh.VisualPrompt)
				ensureLine(dlgLineID, "dialogue", sh.SpeakerID, sh.DialogText)

				lineIDs := []string{}
				if strings.TrimSpace(sh.VisualPrompt) != "" {
					lineIDs = append(lineIDs, actLineID)
				}
				if strings.TrimSpace(sh.DialogText) != "" {
					lineIDs = append(lineIDs, dlgLineID)
				}
				// Preserve any extra state_cue lines referencing this shot.
				for _, ln := range sc.Lines {
					if ln.ShotID == sh.ID && ln.Kind == "state_cue" {
						lineIDs = append(lineIDs, ln.ID)
					}
				}
				sh.LineIDs = lineIDs
			}

			present := make([]string, 0, len(presentSet))
			for cid := range presentSet {
				present = append(present, cid)
			}
			sort.Strings(present)
			sc.SceneState.PresentCharacterIDs = present
		}
	}

	RecomputeStaleness(p)
}

func inferSceneWeatherState(sc *Scene) string {
	if sc == nil {
		return "dry_indoors"
	}
	low := strings.ToLower(sc.LocationID + " " + sc.Title + " " + sc.WeatherAmbience)
	if strings.Contains(low, "exterior") || strings.Contains(low, "street") || strings.Contains(low, "garden") || strings.Contains(low, "graveyard") {
		return "outdoors"
	}
	return "dry_indoors"
}

// ResolveShotAssets binds all screenplay @handles on a shot to concrete character/location/prop
// reference paths plus inherited video continuity frames (respecting sh.VideoContinuity).
func ResolveShotAssets(p *Project, sc *Scene, sh *Shot) ResolvedShotAssets {
	res := ResolvedShotAssets{
		ShotID:           sh.ID,
		ContinuitySource: "none",
	}
	byHandle := map[string]ResolvedAssetBinding{}
	for _, c := range p.Characters {
		h := CanonicalAssetHandle(c.Handle, c.ID, c.Name)
		var paths []string
		if c.TurnaroundSheetPath != "" {
			paths = append(paths, c.TurnaroundSheetPath)
		}
		if c.FaceImagePath != "" {
			paths = append(paths, c.FaceImagePath)
		}
		if c.BodyImagePath != "" {
			paths = append(paths, c.BodyImagePath)
		}
		byHandle[h] = ResolvedAssetBinding{
			Handle:         h,
			Kind:           "character",
			EntityID:       c.ID,
			Name:           c.Name,
			SheetLayout:    nonEmpty(c.SheetLayout, "turnaround_16x9"),
			ReferencePaths: paths,
		}
		for vKey, sv := range c.StateVariants {
			vHandle := strings.ToLower(h + ":" + strings.TrimSpace(vKey))
			var vPaths []string
			for _, vp := range []string{sv.TurnaroundSheetPath, sv.ImagePath, sv.FaceImagePath, sv.BodyImagePath} {
				if strings.TrimSpace(vp) != "" {
					vPaths = append(vPaths, vp)
				}
			}
			if len(vPaths) == 0 {
				vPaths = paths
			}
			byHandle[vHandle] = ResolvedAssetBinding{
				Handle:         vHandle,
				Kind:           "character",
				EntityID:       c.ID,
				Name:           c.Name + " (" + nonEmpty(sv.Name, vKey) + ")",
				SheetLayout:    nonEmpty(c.SheetLayout, "turnaround_16x9"),
				ReferencePaths: vPaths,
			}
		}
	}
	for _, l := range p.Locations {
		h := CanonicalAssetHandle(l.Handle, l.ID, l.Name)
		var paths []string
		if l.GridSheetPath != "" {
			paths = append(paths, l.GridSheetPath)
		}
		if l.ImagePath != "" {
			paths = append(paths, l.ImagePath)
		}
		if l.ReverseImagePath != "" {
			paths = append(paths, l.ReverseImagePath)
		}
		kind := nonEmpty(l.Kind, "location")
		byHandle[h] = ResolvedAssetBinding{
			Handle:         h,
			Kind:           kind,
			EntityID:       l.ID,
			Name:           l.Name,
			SheetLayout:    l.SheetLayout,
			ReferencePaths: paths,
		}
		for vKey, sv := range l.StateVariants {
			vHandle := strings.ToLower(h + ":" + strings.TrimSpace(vKey))
			var vPaths []string
			for _, vp := range []string{sv.ImagePath, sv.TurnaroundSheetPath} {
				if strings.TrimSpace(vp) != "" {
					vPaths = append(vPaths, vp)
				}
			}
			if len(vPaths) == 0 {
				vPaths = paths
			}
			byHandle[vHandle] = ResolvedAssetBinding{
				Handle:         vHandle,
				Kind:           kind,
				EntityID:       l.ID,
				Name:           l.Name + " (" + nonEmpty(sv.Name, vKey) + ")",
				SheetLayout:    l.SheetLayout,
				ReferencePaths: vPaths,
			}
		}
	}

	seen := map[string]bool{}
	for _, h := range sh.AssetRefs {
		lh := strings.ToLower(strings.TrimSpace(h))
		if lh == "" || seen[lh] {
			continue
		}
		seen[lh] = true
		if lh == "@chunk" {
			var chunkPaths []string
			if att := selectedAttempt(*sh); att != nil && att.VideoPath != "" {
				chunkPaths = append(chunkPaths, att.VideoPath)
			}
			res.Bindings = append(res.Bindings, ResolvedAssetBinding{
				Handle:         "@chunk",
				Kind:           "chunk",
				EntityID:       sh.ID,
				Name:           "Existing Shot Video Chunk",
				ReferencePaths: chunkPaths,
			})
			continue
		}
		if b, ok := byHandle[lh]; ok {
			res.Bindings = append(res.Bindings, b)
		} else {
			res.UnresolvedHandles = append(res.UnresolvedHandles, lh)
		}
	}

	vc := sh.Mode == "continue" || sh.TransitionIn == "continuous_latent" || sh.TransitionIn == "match_cut"
	if sh.VideoContinuity != nil {
		vc = *sh.VideoContinuity
	}
	res.VideoContinuity = vc
	if vc && sh.ParentShotID != "" {
		res.InheritedFromShot = sh.ParentShotID
		if sh.TransitionIn == "continuous_latent" || sh.Mode == "continue" {
			res.ContinuitySource = "continue"
		} else {
			res.ContinuitySource = "scene_tail"
		}
	}
	res.InputDigest = ComputeShotInputDigest(p, sc, sh)
	return res
}

// ComputeShotInputDigest returns a deterministic SHA-256 hex digest of every upstream input
// that determines a shot's render: screenplay lines, scene state, bound @assets, anchors,
// timing, camera, direction, enabled edit patches, and (for mode=continue / continuous_latent
// shots) the upstream parent shot's digest and selected take media hash.
func ComputeShotInputDigest(p *Project, sc *Scene, sh *Shot) string {
	return computeShotInputDigestVisited(p, sc, sh, map[string]bool{})
}

func shotUsesVideoContinuity(sh *Shot) bool {
	if sh == nil {
		return false
	}
	if sh.VideoContinuity != nil {
		return *sh.VideoContinuity
	}
	return sh.Mode == "continue" || sh.TransitionIn == "continuous_latent" || sh.TransitionIn == "match_cut"
}

func findContinuityParentShot(sc *Scene, sh *Shot) *Shot {
	if sc == nil || sh == nil || !shotUsesVideoContinuity(sh) {
		return nil
	}
	if pid := strings.TrimSpace(sh.ParentShotID); pid != "" {
		for i := range sc.Shots {
			if sc.Shots[i].ID == pid {
				return &sc.Shots[i]
			}
		}
		return nil
	}
	for i := range sc.Shots {
		if sc.Shots[i].ID == sh.ID && i > 0 {
			return &sc.Shots[i-1]
		}
	}
	return nil
}

func computeShotInputDigestVisited(p *Project, sc *Scene, sh *Shot, visited map[string]bool) string {
	if sh == nil {
		return ""
	}
	if visited[sh.ID] {
		return sh.InputDigest
	}
	visited[sh.ID] = true

	type assetDigest struct {
		Handle string `json:"h"`
		Prompt string `json:"p"`
		Path   string `json:"f"`
	}
	assetIndex := map[string]assetDigest{}
	for _, c := range p.Characters {
		h := CanonicalAssetHandle(c.Handle, c.ID, c.Name)
		assetIndex[h] = assetDigest{
			Handle: h,
			Prompt: c.VisualPrompt + "|" + c.VoiceProfile + "|" + c.SheetLayout,
			Path:   assetPathsDigest(c.TurnaroundSheetPath, c.FaceImagePath, c.BodyImagePath),
		}
	}
	for _, l := range p.Locations {
		h := CanonicalAssetHandle(l.Handle, l.ID, l.Name)
		assetIndex[h] = assetDigest{
			Handle: h,
			Prompt: l.VisualPrompt + "|" + l.ReverseVisualPrompt + "|" + l.SheetLayout,
			Path:   assetPathsDigest(l.GridSheetPath, l.ImagePath, l.ReverseImagePath),
		}
	}
	var bound []assetDigest
	for _, h := range sh.AssetRefs {
		if a, ok := assetIndex[strings.ToLower(h)]; ok {
			bound = append(bound, a)
		}
	}
	sort.Slice(bound, func(i, j int) bool { return bound[i].Handle < bound[j].Handle })

	var enabledPatches []string
	for _, ep := range sh.EditStack {
		if ep.Enabled {
			enabledPatches = append(enabledPatches, fmt.Sprintf("%s:%s:%.3f-%.3f:%s:%.1f", ep.ID, ep.Kind, ep.InSec, ep.OutSec, ep.Instruction, ep.GainDB))
		}
	}

	parentContinuity := ""
	if parent := findContinuityParentShot(sc, sh); parent != nil {
		// Fold the parent shot's actual rendered/selected take identity & media hash
		// (not its unrendered prompt text) so editing sh01's script marks only sh01 stale
		// until sh01's selected take/tail media actually changes.
		parentTakeID := strings.TrimSpace(parent.SelectedAttemptID)
		parentMedia := ""
		if att := selectedAttempt(*parent); att != nil {
			if parentTakeID == "" {
				parentTakeID = att.ID
			}
			parentMedia = assetPathsDigest(att.VideoPath, att.PreviewPath, att.LatentTailPath)
		}
		if parentTakeID != "" || parentMedia != "" {
			parentContinuity = fmt.Sprintf("%s|%s|%s", parent.ID, parentTakeID, parentMedia)
		}
	}

	payload := struct {
		ShotID           string        `json:"shot_id"`
		Mode             string        `json:"mode"`
		ParentShotID     string        `json:"parent_shot_id"`
		ParentContinuity string        `json:"parent_continuity,omitempty"`
		TransitionIn     string        `json:"transition_in"`
		VisualPrompt     string        `json:"visual_prompt"`
		DialogText       string        `json:"dialog_text"`
		SpeakerID        string        `json:"speaker_id"`
		Camera           string        `json:"camera"`
		Vocal            string        `json:"vocal"`
		Soundscape       string        `json:"soundscape"`
		Chars            []string      `json:"chars"`
		BGChars          []string      `json:"bg_chars"`
		TargetSec        float64       `json:"target_sec"`
		Seed             int64         `json:"seed"`
		Width            int           `json:"width"`
		Height           int           `json:"height"`
		FPS              int           `json:"fps"`
		RefineWidth      int           `json:"refine_width,omitempty"`
		RefineHeight     int           `json:"refine_height,omitempty"`
		NLE              *ShotNLE      `json:"nle,omitempty"`
		SceneState       *SceneState   `json:"scene_state"`
		BoundAssets      []assetDigest `json:"bound_assets"`
		Anchors          int           `json:"anchors"`
		Patches          []string      `json:"patches"`
	}{
		ShotID:           sh.ID,
		Mode:             sh.Mode,
		ParentShotID:     sh.ParentShotID,
		ParentContinuity: parentContinuity,
		TransitionIn:     sh.TransitionIn,
		VisualPrompt:     strings.TrimSpace(sh.VisualPrompt),
		DialogText:       strings.TrimSpace(sh.DialogText),
		SpeakerID:        sh.SpeakerID,
		Camera:           strings.TrimSpace(sh.Camera),
		Vocal:            strings.TrimSpace(sh.VocalDirection),
		Soundscape:       strings.TrimSpace(sh.Soundscape),
		Chars:            sh.CharacterIDs,
		BGChars:          sh.BackgroundCharacterIDs,
		TargetSec:        round2(sh.TargetSeconds),
		Seed:             sh.Seed,
		Width:            p.Config.Width,
		Height:           p.Config.Height,
		FPS:              p.Config.FPS,
		RefineWidth:      p.Config.RefineWidth,
		RefineHeight:     p.Config.RefineHeight,
		NLE:              sh.NLE,
		SceneState:       sc.SceneState,
		BoundAssets:      bound,
		Anchors:          len(sh.FrameAnchors),
		Patches:          enabledPatches,
	}
	b, _ := json.Marshal(payload)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:16])
}

// assetPathsDigest hashes each path string plus its on-disk content SHA-256 when readable,
// so regenerating a character card or location plate on disk automatically invalidates
// every shot referencing that asset even when the filename stays unchanged.
func assetPathsDigest(paths ...string) string {
	var parts []string
	for _, path := range paths {
		p := strings.TrimSpace(path)
		if p == "" {
			continue
		}
		if raw, err := os.ReadFile(p); err == nil && len(raw) > 0 {
			h := sha256.Sum256(raw)
			parts = append(parts, p+"@"+hex.EncodeToString(h[:8]))
		} else {
			parts = append(parts, p)
		}
	}
	return strings.Join(parts, "|")
}

// RecomputeStaleness updates InputDigest on every shot and marks Stale=true ONLY on shots
// whose upstream screenplay lines, scene state, or bound @assets changed since RenderedDigest.
func RecomputeStaleness(p *Project) []StaleShotInfo {
	var stale []StaleShotInfo
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			for hi := range sc.Shots {
				sh := &sc.Shots[hi]
				dig := ComputeShotInputDigest(p, sc, sh)
				sh.InputDigest = dig
				if sh.RenderedDigest != "" && sh.RenderedDigest != dig {
					sh.Stale = true
					if sh.StaleReason == "" {
						if parent := findContinuityParentShot(sc, sh); parent != nil && parent.SelectedAttemptID != "" {
							sh.StaleReason = fmt.Sprintf("upstream continuation shot %s changed selected take/media", parent.ID)
						} else {
							sh.StaleReason = "upstream screenplay line, scene state, or @asset reference changed"
						}
					}
					stale = append(stale, StaleShotInfo{
						ShotID:         sh.ID,
						InputDigest:    dig,
						RenderedDigest: sh.RenderedDigest,
						Reason:         sh.StaleReason,
					})
				} else if sh.RenderedDigest != "" && sh.RenderedDigest == dig {
					sh.Stale = false
					sh.StaleReason = ""
				}
			}
		}
	}
	return stale
}

// RunTableRead runs a pre-render text-only audit over the screenplay, asset bindings,
// scene state (including wet/dry indoor consistency), and derived spoken beat durations.
func RunTableRead(p *Project) TableReadReport {
	NormalizeScreenplayAssetsAndLines(p)
	rep := TableReadReport{
		Pass:        true,
		TotalAssets: len(p.Characters) + len(p.Locations),
	}

	cont := ValidateScreenplayContinuity(p)
	for _, iss := range cont.Issues {
		lineID := iss.ShotID + "-act"
		if iss.Code == "speaker_not_in_shot" || iss.Code == "rushed_pacing" {
			lineID = iss.ShotID + "-dlg"
		}
		rep.Findings = append(rep.Findings, TableReadFinding{
			Code:        iss.Code,
			Severity:    iss.Severity,
			DefectClass: "script_defect",
			SceneID:     iss.SceneID,
			ShotID:      iss.ShotID,
			LineID:      lineID,
			Message:     iss.Detail,
			Suggestion:  iss.Suggestion,
		})
	}

	// Check every shot against the exact same DeriveShotPacing / DeriveSegmentLimitSeconds rule.
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			rep.TotalLines += len(sc.Lines)
			indoor := sc.SceneState == nil || sc.SceneState.WeatherState == "" || sc.SceneState.WeatherState == "dry_indoors"
			for hi := range sc.Shots {
				sh := &sc.Shots[hi]
				// 1. Verify every @handle in the shot resolves cleanly to an asset card.
				resolved := ResolveShotAssets(p, sc, sh)
				for _, bad := range resolved.UnresolvedHandles {
					rep.Findings = append(rep.Findings, TableReadFinding{
						Code:        "unresolved_asset_handle",
						Severity:    "error",
						DefectClass: "script_defect",
						SceneID:     sc.ID,
						ShotID:      sh.ID,
						LineID:      sh.ID + "-act",
						Message:     fmt.Sprintf("screenplay references unknown asset handle %s", bad),
						Suggestion:  "Define the asset in Characters/Locations or fix the @handle spelling.",
					})
				}

				// 2. Check derived beat duration vs derived H3 segment limit (split, never compress!).
				pacing := DeriveShotPacing(*sh, p.Config, p.VRAMPlan)
				if pacing.ExceedsRenderLimit {
					rep.OversizedShots = append(rep.OversizedShots, sh.ID)
					rep.Findings = append(rep.Findings, TableReadFinding{
						Code:        "beat_exceeds_render_limit",
						Severity:    "warn",
						DefectClass: "script_defect",
						SceneID:     sc.ID,
						ShotID:      sh.ID,
						LineID:      sh.ID + "-dlg",
						Message:     fmt.Sprintf("spoken dialogue (%d words -> %.2fs derived) exceeds derived H3 segment limit %.2fs (%d frames)", pacing.WordCount, pacing.MinComfortableSec, pacing.MaxSegmentSec, pacing.MaxSegmentFrames),
						Suggestion:  "Split this beat into two continuous_latent shots rather than compressing dialogue.",
					})
				}

				// 3. Flag indoor wet-wardrobe carry-over when a later indoor shot still depicts active rain/soaked clothes without a state cue.
				if indoor && hi >= 2 {
					low := strings.ToLower(sh.VisualPrompt)
					if strings.Contains(low, "pouring rain") || strings.Contains(low, "drenched in rain") || strings.Contains(low, "rain pouring") {
						rep.Findings = append(rep.Findings, TableReadFinding{
							Code:        "indoor_weather_bleed",
							Severity:    "warn",
							DefectClass: "script_defect",
							SceneID:     sc.ID,
							ShotID:      sh.ID,
							LineID:      sh.ID + "-act",
							Message:     fmt.Sprintf("indoor shot %s describes outdoor rain inside %s", sh.ID, sc.LocationID),
							Suggestion:  "Add an explicit state_cue transitioning wardrobe to dry/warm indoors or keep rain strictly outside the window.",
						})
					}
				}
			}
		}
	}

	for _, f := range rep.Findings {
		if f.Severity == "error" {
			rep.ErrorCount++
			rep.Pass = false
		} else {
			rep.WarningCount++
		}
	}
	return rep
}

// SplitOversizedShot splits a shot whose spoken dialogue exceeds maxSec (default derived
// from VRAMPlan via DeriveSegmentLimitSeconds) into two continuous_latent shots at a
// sentence/clause boundary instead of compressing speech.
func SplitOversizedShot(p *Project, shotID string, maxSec float64) (bool, error) {
	if maxSec <= 0 {
		_, maxSec = DeriveSegmentLimitSeconds(p.Config, p.VRAMPlan)
	}
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			for hi := range sc.Shots {
				if sc.Shots[hi].ID != shotID {
					continue
				}
				sh := sc.Shots[hi]
				words := strings.Fields(sh.DialogText)
				if len(words) < 10 {
					return false, nil
				}
				partA, partB := splitDialogueNaturally(sh.DialogText)
				if partB == "" {
					return false, nil
				}

				first := sh
				first.DialogText = partA
				first.MeasuredAudioSec = 0
				first.TargetSeconds = 0
				pA := DeriveShotPacing(first, p.Config, p.VRAMPlan)
				first.TargetSeconds = round2(math.Min(maxSec, pA.MinComfortableSec))
				first.TransitionOut = "continuous_latent"

				second := sh
				second.ID = sh.ID + "b"
				second.Mode = "continue"
				second.ParentShotID = first.ID
				second.TransitionIn = "continuous_latent"
				second.DialogText = partB
				second.MeasuredAudioSec = 0
				second.TargetSeconds = 0
				pB := DeriveShotPacing(second, p.Config, p.VRAMPlan)
				second.TargetSeconds = round2(math.Min(maxSec, pB.MinComfortableSec))
				second.Seed = sh.Seed + 101
				second.Attempts = nil
				second.SelectedAttemptID = ""
				second.RenderedDigest = ""
				second.Locked = false
				second.NeedsEdit = true

				updated := make([]Shot, 0, len(sc.Shots)+1)
				updated = append(updated, sc.Shots[:hi]...)
				updated = append(updated, first, second)
				if hi+1 < len(sc.Shots) {
					rest := append([]Shot(nil), sc.Shots[hi+1:]...)
					if rest[0].ParentShotID == sh.ID {
						rest[0].ParentShotID = second.ID
					}
					updated = append(updated, rest...)
				}
				sc.Shots = updated
				p.Revision++
				NormalizeScreenplayAssetsAndLines(p)
				return true, nil
			}
		}
	}
	return false, fmt.Errorf("shot %q not found", shotID)
}

func splitDialogueNaturally(text string) (string, string) {
	trimmed := strings.TrimSpace(text)
	mid := len(trimmed) / 2
	bestIdx := -1
	bestDist := len(trimmed)
	for i := 0; i < len(trimmed)-1; i++ {
		ch := trimmed[i]
		if (ch == '.' || ch == '!' || ch == '?' || ch == ';' || ch == ',') && trimmed[i+1] == ' ' {
			d := i - mid
			if d < 0 {
				d = -d
			}
			if d < bestDist && i >= len(trimmed)/4 && i <= (len(trimmed)*3)/4 {
				bestDist = d
				bestIdx = i + 1
			}
		}
	}
	if bestIdx > 0 {
		return strings.TrimSpace(trimmed[:bestIdx]), strings.TrimSpace(trimmed[bestIdx:])
	}
	words := strings.Fields(trimmed)
	half := len(words) / 2
	return strings.Join(words[:half], " "), strings.Join(words[half:], " ")
}

// ClassifyFinding routes a multimodal review finding to either "script_defect"
// (returning to screenplay/line edit before spending a render) or "render_defect"
// (routing to a surgical range patch or new take).
func ClassifyFinding(f ConsistencyFinding, sh *Shot) ConsistencyFinding {
	cat := strings.ToLower(strings.TrimSpace(f.Category))
	det := strings.ToLower(f.Detail)
	isScript := cat == "dialog" || cat == "script" || cat == "blocking" || cat == "state" ||
		strings.Contains(det, "vanish") || strings.Contains(det, "missing character") ||
		strings.Contains(det, "wrong speaker") || strings.Contains(det, "180") ||
		strings.Contains(det, "axis flip") || strings.Contains(det, "wet coat") ||
		(cat == "action" && strings.EqualFold(f.Severity, "major"))
	if isScript {
		f.DefectClass = "script_defect"
		if f.LineID == "" && sh != nil {
			if cat == "dialog" || strings.Contains(det, "speaker") {
				f.LineID = sh.ID + "-dlg"
			} else {
				f.LineID = sh.ID + "-act"
			}
		}
	} else {
		f.DefectClass = "render_defect"
	}
	return f
}

func shortSHA256(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:8])
}
