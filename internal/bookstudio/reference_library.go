package bookstudio

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"overgo/internal/fsatomic"
)

// ParseVariantHandle splits "@handle:variant" into normalized ("@handle", "variant").
// Handles without a variant suffix return ("@handle", "").
func ParseVariantHandle(raw string) (baseHandle string, variant string) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", ""
	}
	if !strings.HasPrefix(s, "@") {
		s = "@" + s
	}
	if idx := strings.IndexByte(s, ':'); idx > 1 {
		return strings.ToLower(strings.TrimSpace(s[:idx])), strings.ToLower(strings.TrimSpace(s[idx+1:]))
	}
	return strings.ToLower(s), ""
}

// ComputeCharacterCardDigest hashes a CharacterCard's immutable visual/voice spec,
// active state variant (when specified), and on-disk media bytes so any card edit
// produces a deterministic new SHA-256 digest.
func ComputeCharacterCardDigest(projectDir string, c CharacterCard, variant string) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "kind=%s|id=%s|handle=%s|name=%s|visual=%s|voice=%s|wpm=%.2f|variant=%s|",
		EntityCardCharacter, c.ID, c.Handle, c.Name, strings.TrimSpace(c.VisualPrompt), strings.TrimSpace(c.VoiceProfile), c.MeasuredWPM, strings.ToLower(strings.TrimSpace(variant)))
	imgPath := strings.TrimSpace(c.TurnaroundSheetPath)
	if imgPath == "" {
		imgPath = strings.TrimSpace(c.FaceImagePath)
	}
	if vName := strings.ToLower(strings.TrimSpace(variant)); vName != "" && len(c.StateVariants) > 0 {
		if sv, ok := lookupStateVariant(c.StateVariants, vName); ok {
			_, _ = fmt.Fprintf(h, "vprompt=%s|vnotes=%s|", strings.TrimSpace(sv.VisualPrompt), strings.TrimSpace(sv.Notes))
			if s := nonEmpty(sv.TurnaroundSheetPath, nonEmpty(sv.ImagePath, sv.FaceImagePath)); s != "" {
				imgPath = s
			}
		}
	}
	hashOptionalProjectFile(h, projectDir, imgPath)
	hashOptionalProjectFile(h, projectDir, c.VoiceAudioPath)
	return hex.EncodeToString(h.Sum(nil))
}

// ComputeAssetCardDigest hashes a Location or Prop AssetCard's immutable visual spec,
// location/prop constraints, active variant, and on-disk media bytes.
func ComputeAssetCardDigest(projectDir string, a AssetCard, variant string) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "kind=%s|id=%s|handle=%s|name=%s|visual=%s|rev=%s|variant=%s|",
		nonEmpty(a.Kind, string(EntityCardLocation)), a.ID, a.Handle, a.Name,
		strings.TrimSpace(a.VisualPrompt), strings.TrimSpace(a.ReverseVisualPrompt), strings.ToLower(strings.TrimSpace(variant)))
	if a.Constraints != nil {
		raw, _ := json.Marshal(a.Constraints)
		h.Write(raw)
	}
	if a.DefaultPropState != nil {
		raw, _ := json.Marshal(a.DefaultPropState)
		h.Write(raw)
	}
	imgPath := nonEmpty(a.ImagePath, a.GridSheetPath)
	if vName := strings.ToLower(strings.TrimSpace(variant)); vName != "" && len(a.StateVariants) > 0 {
		if sv, ok := lookupStateVariant(a.StateVariants, vName); ok {
			_, _ = fmt.Fprintf(h, "vprompt=%s|vnotes=%s|", strings.TrimSpace(sv.VisualPrompt), strings.TrimSpace(sv.Notes))
			if s := nonEmpty(sv.ImagePath, sv.TurnaroundSheetPath); s != "" {
				imgPath = s
			}
		}
	}
	hashOptionalProjectFile(h, projectDir, imgPath)
	hashOptionalProjectFile(h, projectDir, a.ReverseImagePath)
	return hex.EncodeToString(h.Sum(nil))
}

// ComputeVoiceCardDigest hashes a VoiceCard's profile, WPM, and reference audio bytes.
func ComputeVoiceCardDigest(projectDir string, v VoiceCard) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "kind=%s|id=%s|handle=%s|char=%s|profile=%s|wpm=%.2f|",
		EntityCardVoice, v.ID, v.Handle, v.CharacterID, strings.TrimSpace(v.VoiceProfile), v.MeasuredWPM)
	hashOptionalProjectFile(h, projectDir, v.ReferenceAudioPath)
	return hex.EncodeToString(h.Sum(nil))
}

func hashOptionalProjectFile(h interface{ Write([]byte) (int, error) }, projectDir, rel string) {
	rel = strings.TrimSpace(rel)
	if rel == "" {
		return
	}
	_, _ = h.Write([]byte("rel=" + filepath.ToSlash(rel) + "|"))
	if strings.TrimSpace(projectDir) == "" {
		return
	}
	abs := rel
	if !filepath.IsAbs(abs) {
		abs = filepath.Join(projectDir, filepath.FromSlash(rel))
	}
	if raw, err := os.ReadFile(abs); err == nil {
		sum := sha256.Sum256(raw)
		_, _ = h.Write(sum[:])
	}
}

func lookupStateVariant(m map[string]CardStateVariant, name string) (CardStateVariant, bool) {
	needle := strings.ToLower(strings.TrimSpace(name))
	if needle == "" || len(m) == 0 {
		return CardStateVariant{}, false
	}
	if v, ok := m[needle]; ok {
		return v, true
	}
	for k, v := range m {
		if strings.ToLower(strings.TrimSpace(k)) == needle {
			return v, true
		}
	}
	return CardStateVariant{}, false
}

// ResolveCharacterVariantForShot resolves the active card image path and visual description for
// CharacterCard c on (sc, sh), honoring shot @handle:variant refs and SceneState.CharacterVariants.
func ResolveCharacterVariantForShot(sc *Scene, sh *Shot, c CharacterCard) (imageRel string, visualPrompt string) {
	imageRel = characterCardImagePath(c)
	visualPrompt = strings.TrimSpace(c.VisualPrompt)
	variant := ""
	if sc != nil && sc.SceneState != nil {
		variant = strings.ToLower(strings.TrimSpace(sc.SceneState.CharacterVariants[c.ID]))
	}
	baseHandle, _ := ParseVariantHandle(nonEmpty(c.Handle, CanonicalAssetHandle(c.Handle, c.ID, c.Name)))
	if sh != nil {
		for _, ref := range sh.AssetRefs {
			h, v := ParseVariantHandle(ref)
			if h == baseHandle && v != "" {
				variant = v
				break
			}
		}
	}
	if sv, ok := lookupStateVariant(c.StateVariants, variant); ok {
		if s := nonEmpty(sv.TurnaroundSheetPath, nonEmpty(sv.ImagePath, nonEmpty(sv.FaceImagePath, sv.BodyImagePath))); s != "" {
			imageRel = s
		}
		if strings.TrimSpace(sv.VisualPrompt) != "" {
			visualPrompt = strings.TrimSpace(sv.VisualPrompt)
		}
	}
	return imageRel, visualPrompt
}

// RefreshCanonicalCardDigests recomputes and stamps CardDigest across all 4 card kinds on Project.
func RefreshCanonicalCardDigests(p *Project, projectDir string) {
	if p == nil {
		return
	}
	for i := range p.Characters {
		p.Characters[i].CardDigest = ComputeCharacterCardDigest(projectDir, p.Characters[i], "")
	}
	for i := range p.Voices {
		p.Voices[i].CardDigest = ComputeVoiceCardDigest(projectDir, p.Voices[i])
	}
	for i := range p.Locations {
		p.Locations[i].CardDigest = ComputeAssetCardDigest(projectDir, p.Locations[i], "")
	}
}

// AssembledRefSlot is one deterministic slot produced by AssembleShotReferences for a backend
// (such as MiniMax H3's <Picture 1..9> / <Subject 1..9> conditioning budget).
type AssembledRefSlot struct {
	SlotIndex    int                 `json:"slot_index"`
	CardKind     EntityCardKind      `json:"card_kind"`
	CardID       string              `json:"card_id"`
	Handle       string              `json:"handle,omitempty"`
	Variant      string              `json:"variant,omitempty"`
	Name         string              `json:"name"`
	ImageRelPath string              `json:"image_rel_path,omitempty"`
	AudioRelPath string              `json:"audio_rel_path,omitempty"`
	CardDigest   string              `json:"card_digest"`
	Role         string              `json:"role"` // "character", "environment", "prop"
	Description  string              `json:"description"`
	PropState    *PropPlacementState `json:"prop_state,omitempty"`
}

// AssembledShotRefs is the complete, slot-budgeted conditioning manifest resolved automatically
// from canonical cards, SceneState, shot @handles, and optional previous-shot tail anchor.
type AssembledShotRefs struct {
	ShotID            string               `json:"shot_id"`
	SceneID           string               `json:"scene_id"`
	MaxSlots          int                  `json:"max_slots"`
	Slots             []AssembledRefSlot   `json:"slots"`
	VoiceBindings     []VoiceCard          `json:"voice_bindings,omitempty"`
	PrevShotTailFrame string               `json:"prev_shot_tail_frame,omitempty"`
	DoorState         string               `json:"door_state,omitempty"`
	ConstraintNotes   []string             `json:"constraint_notes,omitempty"`
	InputCardDigests  map[string]string    `json:"input_card_digests"`
	AssemblyDigest    string               `json:"assembly_digest"`
	DroppedHandles    []string             `json:"dropped_handles,omitempty"`
}

// AssembleShotReferences resolves a shot's active @handles (including @handle:variant),
// locked scene canonical cast order, location constraints, prop ownership/placement states,
// voice cards, and optional previous-shot tail anchor into a deterministic conditioning slot
// budget (default 9 slots for MiniMax H3 Ref2VA).
func AssembleShotReferences(p *Project, sc *Scene, sh *Shot, projectDir, prevTailFrame string, maxSlots int) (AssembledShotRefs, error) {
	if p == nil || sc == nil || sh == nil {
		return AssembledShotRefs{}, fmt.Errorf("project, scene, and shot are required")
	}
	if maxSlots <= 0 {
		maxSlots = 9
	}
	out := AssembledShotRefs{
		ShotID:            sh.ID,
		SceneID:           sc.ID,
		MaxSlots:          maxSlots,
		PrevShotTailFrame: strings.TrimSpace(prevTailFrame),
		InputCardDigests:  map[string]string{},
	}

	charByID := make(map[string]CharacterCard, len(p.Characters))
	charByHandle := make(map[string]CharacterCard, len(p.Characters))
	for _, c := range p.Characters {
		charByID[c.ID] = c
		if h, _ := ParseVariantHandle(c.Handle); h != "" {
			charByHandle[h] = c
		}
	}
	assetByID := make(map[string]AssetCard, len(p.Locations))
	assetByHandle := make(map[string]AssetCard, len(p.Locations))
	for _, a := range p.Locations {
		assetByID[a.ID] = a
		if h, _ := ParseVariantHandle(a.Handle); h != "" {
			assetByHandle[h] = a
		}
	}
	voiceByChar := make(map[string]VoiceCard, len(p.Voices))
	for _, v := range p.Voices {
		if strings.TrimSpace(v.CharacterID) != "" {
			voiceByChar[v.CharacterID] = v
		}
	}

	// Collect requested @handle:variant overrides from shot AssetRefs and SceneState.
	variantByID := map[string]string{}
	if sc.SceneState != nil {
		for cid, v := range sc.SceneState.CharacterVariants {
			if strings.TrimSpace(v) != "" {
				variantByID[cid] = strings.ToLower(strings.TrimSpace(v))
			}
		}
	}
	extraPropIDs := []string{}
	for _, rawRef := range sh.AssetRefs {
		base, variant := ParseVariantHandle(rawRef)
		if base == "" {
			continue
		}
		if c, ok := charByHandle[base]; ok && variant != "" {
			variantByID[c.ID] = variant
		}
		if a, ok := assetByHandle[base]; ok {
			if variant != "" {
				variantByID[a.ID] = variant
			}
			if strings.EqualFold(a.Kind, "prop") {
				extraPropIDs = append(extraPropIDs, a.ID)
			}
		}
	}

	// 1. Characters in locked canonical scene cast order (generalizes 409fcc82c).
	canonChars := sceneCanonicalCharacterIDs(p, sc, *sh)
	for _, cid := range canonChars {
		c, ok := charByID[cid]
		if !ok {
			continue
		}
		variant := variantByID[cid]
		img := nonEmpty(c.TurnaroundSheetPath, nonEmpty(c.FaceImagePath, c.BodyImagePath))
		desc := strings.TrimSpace(c.VisualPrompt)
		if sv, hasVar := lookupStateVariant(c.StateVariants, variant); hasVar {
			if s := nonEmpty(sv.TurnaroundSheetPath, nonEmpty(sv.ImagePath, sv.FaceImagePath)); s != "" {
				img = s
			}
			if strings.TrimSpace(sv.VisualPrompt) != "" {
				desc = strings.TrimSpace(sv.VisualPrompt)
			}
		}
		digest := ComputeCharacterCardDigest(projectDir, c, variant)
		if len(out.Slots) >= maxSlots {
			out.DroppedHandles = append(out.DroppedHandles, nonEmpty(c.Handle, c.ID))
			continue
		}
		slot := AssembledRefSlot{
			SlotIndex:    len(out.Slots) + 1,
			CardKind:     EntityCardCharacter,
			CardID:       c.ID,
			Handle:       c.Handle,
			Variant:      variant,
			Name:         c.Name,
			ImageRelPath: img,
			AudioRelPath: c.VoiceAudioPath,
			CardDigest:   digest,
			Role:         "character",
			Description:  desc,
		}
		out.Slots = append(out.Slots, slot)
		out.InputCardDigests[c.ID] = digest
		if v, hasV := voiceByChar[c.ID]; hasV {
			v.CardDigest = ComputeVoiceCardDigest(projectDir, v)
			out.VoiceBindings = append(out.VoiceBindings, v)
			out.InputCardDigests[v.ID] = v.CardDigest
		}
	}

	// 2. Active scene location + structured door/exterior constraints (generalizes a0a25647e).
	if loc, ok := assetByID[sc.LocationID]; ok {
		variant := variantByID[loc.ID]
		img := nonEmpty(loc.ImagePath, loc.GridSheetPath)
		desc := strings.TrimSpace(loc.VisualPrompt)
		if sv, hasVar := lookupStateVariant(loc.StateVariants, variant); hasVar {
			if s := nonEmpty(sv.ImagePath, sv.TurnaroundSheetPath); s != "" {
				img = s
			}
			if strings.TrimSpace(sv.VisualPrompt) != "" {
				desc = strings.TrimSpace(sv.VisualPrompt)
			}
		}
		digest := ComputeAssetCardDigest(projectDir, loc, variant)
		doorState := resolveShotDoorState(loc, sc, sh)
		out.DoorState = doorState
		if doorState == "closed" {
			out.ConstraintNotes = append(out.ConstraintNotes,
				"From the very first frame, the doorway/threshold in this interior remains completely closed and shut.")
		}
		if len(out.Slots) < maxSlots {
			out.Slots = append(out.Slots, AssembledRefSlot{
				SlotIndex:    len(out.Slots) + 1,
				CardKind:     EntityCardLocation,
				CardID:       loc.ID,
				Handle:       loc.Handle,
				Variant:      variant,
				Name:         loc.Name,
				ImageRelPath: img,
				CardDigest:   digest,
				Role:         "environment",
				Description:  desc,
			})
			out.InputCardDigests[loc.ID] = digest
		} else {
			out.DroppedHandles = append(out.DroppedHandles, nonEmpty(loc.Handle, loc.ID))
		}
	}

	// 3. Active props with explicit ownership/placement state (generalizes b9f91ea62).
	seenProp := map[string]bool{}
	propIDs := append(append([]string(nil), sh.PropIDs...), extraPropIDs...)
	for _, pid := range propIDs {
		pid = strings.TrimSpace(pid)
		if pid == "" || seenProp[pid] {
			continue
		}
		seenProp[pid] = true
		prop, ok := assetByID[pid]
		if !ok {
			continue
		}
		variant := variantByID[prop.ID]
		img := nonEmpty(prop.ImagePath, prop.GridSheetPath)
		desc := strings.TrimSpace(prop.VisualPrompt)
		if sv, hasVar := lookupStateVariant(prop.StateVariants, variant); hasVar {
			if s := nonEmpty(sv.ImagePath, sv.TurnaroundSheetPath); s != "" {
				img = s
			}
			if strings.TrimSpace(sv.VisualPrompt) != "" {
				desc = strings.TrimSpace(sv.VisualPrompt)
			}
		}
		ps := resolveShotPropState(prop, sc, sh)
		digest := ComputeAssetCardDigest(projectDir, prop, variant)
		if len(out.Slots) >= maxSlots {
			out.DroppedHandles = append(out.DroppedHandles, nonEmpty(prop.Handle, prop.ID))
			continue
		}
		slotIdx := len(out.Slots) + 1
		if ps != nil {
			switch strings.ToLower(strings.TrimSpace(ps.Placement)) {
			case "held_by", "worn_by":
				holderName := ps.HolderID
				if hc, ok := charByID[ps.HolderID]; ok {
					holderName = hc.Name
				}
				out.ConstraintNotes = append(out.ConstraintNotes,
					fmt.Sprintf("The single %s appearing in this shot is <Subject %d>, held/worn exclusively by %s.", prop.Name, slotIdx, holderName))
			case "resting_on":
				surf := nonEmpty(ps.Surface, "its designated surface")
				out.ConstraintNotes = append(out.ConstraintNotes,
					fmt.Sprintf("The single %s appearing in this shot is <Subject %d>, resting on %s.", prop.Name, slotIdx, surf))
			}
		}
		out.Slots = append(out.Slots, AssembledRefSlot{
			SlotIndex:    slotIdx,
			CardKind:     EntityCardProp,
			CardID:       prop.ID,
			Handle:       prop.Handle,
			Variant:      variant,
			Name:         prop.Name,
			ImageRelPath: img,
			CardDigest:   digest,
			Role:         "prop",
			Description:  desc,
			PropState:    ps,
		})
		out.InputCardDigests[prop.ID] = digest
	}

	// Deterministic overall assembly digest across all bound card digests + tail frame + door state.
	h := sha256.New()
	keys := make([]string, 0, len(out.InputCardDigests))
	for k := range out.InputCardDigests {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		_, _ = fmt.Fprintf(h, "%s=%s|", k, out.InputCardDigests[k])
	}
	_, _ = fmt.Fprintf(h, "door=%s|tail=%s", out.DoorState, out.PrevShotTailFrame)
	out.AssemblyDigest = hex.EncodeToString(h.Sum(nil))
	return out, nil
}

func resolveShotDoorState(loc AssetCard, sc *Scene, sh *Shot) string {
	if s := strings.ToLower(strings.TrimSpace(sh.DoorState)); s != "" {
		return s
	}
	if sc.SceneState != nil {
		if s := strings.ToLower(strings.TrimSpace(sc.SceneState.DoorState)); s != "" {
			return s
		}
	}
	if loc.Constraints != nil {
		return strings.ToLower(strings.TrimSpace(loc.Constraints.DefaultDoorState))
	}
	return ""
}

func resolveShotPropState(prop AssetCard, sc *Scene, sh *Shot) *PropPlacementState {
	if len(sh.PropStates) > 0 {
		if ps, ok := sh.PropStates[prop.ID]; ok {
			cp := ps
			return &cp
		}
	}
	if sc.SceneState != nil {
		if len(sc.SceneState.PropStates) > 0 {
			if ps, ok := sc.SceneState.PropStates[prop.ID]; ok {
				cp := ps
				return &cp
			}
		}
		if owner := strings.TrimSpace(sc.SceneState.PropOwners[prop.ID]); owner != "" {
			return &PropPlacementState{
				Placement:               "held_by",
				HolderID:                owner,
				ExclusiveSingleInstance: true,
			}
		}
	}
	if prop.DefaultPropState != nil {
		cp := *prop.DefaultPropState
		return &cp
	}
	return nil
}

// StampShotCardDigests records the current canonical card digests on a shot after assembly/render.
func StampShotCardDigests(p *Project, projectDir string) error {
	if p == nil {
		return nil
	}
	RefreshCanonicalCardDigests(p, projectDir)
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			for shi := range sc.Shots {
				sh := &sc.Shots[shi]
				asm, err := AssembleShotReferences(p, sc, sh, projectDir, "", 9)
				if err != nil {
					return err
				}
				sh.InputCardDigests = asm.InputCardDigests
				sh.InputDigest = asm.AssemblyDigest
				sh.RenderedDigest = asm.AssemblyDigest
				sh.Stale = false
				sh.StaleReason = ""
			}
		}
	}
	return nil
}

// InvalidateShotsForChangedCards compares every shot's recorded InputCardDigests against the
// project's live canonical cards and marks ONLY shots referencing a changed card as stale.
// Unrelated shots remain untouched (C2 surgical invalidation contract).
func InvalidateShotsForChangedCards(p *Project, projectDir string) []string {
	if p == nil {
		return nil
	}
	RefreshCanonicalCardDigests(p, projectDir)
	var invalidated []string
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			for shi := range sc.Shots {
				sh := &sc.Shots[shi]
				asm, err := AssembleShotReferences(p, sc, sh, projectDir, "", 9)
				if err != nil {
					continue
				}
				if len(sh.InputCardDigests) == 0 {
					continue
				}
				var changed []string
				for cardID, newDig := range asm.InputCardDigests {
					if oldDig, ok := sh.InputCardDigests[cardID]; !ok || oldDig != newDig {
						changed = append(changed, cardID)
					}
				}
				for cardID := range sh.InputCardDigests {
					if _, ok := asm.InputCardDigests[cardID]; !ok {
						changed = append(changed, cardID+"(removed)")
					}
				}
				if len(changed) > 0 {
					sort.Strings(changed)
					sh.Stale = true
					sh.StaleReason = "card_digest_changed:" + strings.Join(changed, ",")
					sh.InputDigest = asm.AssemblyDigest
					invalidated = append(invalidated, sh.ID)
				}
			}
		}
	}
	return invalidated
}

// ConditioningCacheEntry describes one derived native conditioning tensor/blob cached
// under (asset_digest, backend_model_digest, modality) so recurring assets encode once.
type ConditioningCacheEntry struct {
	CacheKey           string    `json:"cache_key"`
	CardID             string    `json:"card_id"`
	AssetDigest        string    `json:"asset_digest"`
	BackendModelDigest string    `json:"backend_model_digest"`
	Modality           string    `json:"modality"` // "image_vae", "vision_embed", "voice_embed"
	PayloadRelPath     string    `json:"payload_rel_path"`
	SizeBytes          int64     `json:"size_bytes"`
	CreatedAt          time.Time `json:"created_at"`
}

// ConditioningCache is Layer 2 of the Two-Layer Native Reference Library: an atomic,
// disk-backed (local or Colab/Drive) cache keyed by (asset_digest + backend_model_digest + modality).
type ConditioningCache struct {
	root string
}

// OpenConditioningCache opens or creates a derived conditioning cache at root.
func OpenConditioningCache(root string) (*ConditioningCache, error) {
	if strings.TrimSpace(root) == "" {
		return nil, fmt.Errorf("conditioning cache root is required")
	}
	if err := os.MkdirAll(filepath.Join(root, "blobs"), 0o755); err != nil {
		return nil, err
	}
	return &ConditioningCache{root: root}, nil
}

// ConditioningCacheKey computes the deterministic SHA-256 key for (asset_digest, backend_model_digest, modality).
func ConditioningCacheKey(assetDigest, backendModelDigest, modality string) string {
	sum := sha256.Sum256([]byte(strings.TrimSpace(assetDigest) + "|" + strings.TrimSpace(backendModelDigest) + "|" + strings.ToLower(strings.TrimSpace(modality))))
	return hex.EncodeToString(sum[:])
}

// Put atomically stores a derived conditioning payload and its metadata index entry.
func (c *ConditioningCache) Put(cardID, assetDigest, backendModelDigest, modality string, payload []byte) (ConditioningCacheEntry, error) {
	key := ConditioningCacheKey(assetDigest, backendModelDigest, modality)
	relBlob := filepath.ToSlash(filepath.Join("blobs", key+".bin"))
	absBlob := filepath.Join(c.root, filepath.FromSlash(relBlob))
	tmpBlob := absBlob + ".tmp"
	if err := os.WriteFile(tmpBlob, payload, 0o644); err != nil {
		return ConditioningCacheEntry{}, err
	}
	if err := fsatomic.Replace(tmpBlob, absBlob); err != nil {
		return ConditioningCacheEntry{}, err
	}
	entry := ConditioningCacheEntry{
		CacheKey:           key,
		CardID:             cardID,
		AssetDigest:        assetDigest,
		BackendModelDigest: backendModelDigest,
		Modality:           strings.ToLower(strings.TrimSpace(modality)),
		PayloadRelPath:     relBlob,
		SizeBytes:          int64(len(payload)),
		CreatedAt:          time.Now().UTC(),
	}
	metaPath := filepath.Join(c.root, "blobs", key+".json")
	raw, _ := json.MarshalIndent(entry, "", "  ")
	tmpMeta := metaPath + ".tmp"
	if err := os.WriteFile(tmpMeta, append(raw, '\n'), 0o644); err != nil {
		return ConditioningCacheEntry{}, err
	}
	if err := fsatomic.Replace(tmpMeta, metaPath); err != nil {
		return ConditioningCacheEntry{}, err
	}
	return entry, nil
}

// Get retrieves a cached conditioning tensor payload if (asset_digest, backend_model_digest, modality) matches.
func (c *ConditioningCache) Get(assetDigest, backendModelDigest, modality string) (ConditioningCacheEntry, []byte, bool) {
	key := ConditioningCacheKey(assetDigest, backendModelDigest, modality)
	metaPath := filepath.Join(c.root, "blobs", key+".json")
	rawMeta, err := os.ReadFile(metaPath)
	if err != nil {
		return ConditioningCacheEntry{}, nil, false
	}
	var entry ConditioningCacheEntry
	if err := json.Unmarshal(rawMeta, &entry); err != nil {
		return ConditioningCacheEntry{}, nil, false
	}
	payload, err := os.ReadFile(filepath.Join(c.root, filepath.FromSlash(entry.PayloadRelPath)))
	if err != nil {
		return ConditioningCacheEntry{}, nil, false
	}
	return entry, payload, true
}

// LintSchemaContinuityRules runs story-agnostic, schema-driven pre-render lints generalizing
// BookStudio's earned production fixes:
//  1. exterior_leak_on_closed_interior (a0a25647e): blocks exterior street phrasing in shared
//     world/period_rules or shot prompts when a location is an interior with door_state=="closed".
//  2. held_prop_resting_conflict (b9f91ea62): blocks table/surface "rests clearly in frame" wording
//     when a prop's structured PropState is held_by/worn_by.
//  3. speaking_continue_unsafe_overlap (5981df35c): flags speaking continue shots configured with
//     multi-second overlap (>=0.25) instead of the 5-frame closed-lip tail anchor.
//  4. canonical_slot_drift (409fcc82c): ensures canonical <Subject 1..N> character order never
//     permutes between consecutive shots in a scene.
func LintSchemaContinuityRules(p *Project) []ContinuityIssue {
	if p == nil {
		return nil
	}
	var issues []ContinuityIssue
	assetByID := make(map[string]AssetCard, len(p.Locations))
	for _, a := range p.Locations {
		assetByID[a.ID] = a
	}

	defaultExteriorLeakTerms := []string{
		"street beyond",
		"cobblestone street beyond",
		"road beyond",
		"empty street outside",
		"open street outside",
	}

	for _, ch := range p.Chapters {
		for si := range ch.Scenes {
			sc := &ch.Scenes[si]
			loc, hasLoc := assetByID[sc.LocationID]
			worldPeriod := ""
			if sc.World != nil {
				worldPeriod = strings.ToLower(strings.TrimSpace(sc.World.PeriodRules))
			}

			var prevOrder []string
			for _, sh := range sc.Shots {
				// Rule 1: exterior_leak_on_closed_interior (a0a25647e)
				if hasLoc && loc.Constraints != nil &&
					strings.EqualFold(loc.Constraints.SettingKind, "interior") &&
					resolveShotDoorState(loc, sc, &sh) == "closed" &&
					!strings.EqualFold(loc.Constraints.ExteriorVisibility, "open_threshold") &&
					!strings.EqualFold(loc.Constraints.ExteriorVisibility, "full") {
					terms := append([]string(nil), defaultExteriorLeakTerms...)
					terms = append(terms, loc.Constraints.ForbiddenExteriorTerms...)
					combined := strings.ToLower(worldPeriod + "\n" + sh.VisualPrompt + "\n" + sh.DirectorPrompt)
					for _, term := range terms {
						t := strings.ToLower(strings.TrimSpace(term))
						if t != "" && strings.Contains(combined, t) {
							issues = append(issues, ContinuityIssue{
								Code:       "exterior_leak_on_closed_interior",
								Severity:   "error",
								SceneID:    sc.ID,
								ShotID:     sh.ID,
								Detail:     fmt.Sprintf("closed interior location %q (door_state=closed) leaks exterior term %q into world/shot prompt", loc.ID, term),
								Suggestion: "Remove exterior street terms from shared world.period_rules or set door_state=\"open\" only on the shot where the door opens.",
							})
							break
						}
					}
				}

				// Rule 2: held_prop_resting_conflict (b9f91ea62) & worn_prop_card_redundancy (C4)
				promptLow := strings.ToLower(sh.VisualPrompt + "\n" + sh.DirectorPrompt)
				for _, pid := range sh.PropIDs {
					prop, ok := assetByID[pid]
					if !ok {
						continue
					}
					ps := resolveShotPropState(prop, sc, &sh)
					if ps != nil && (strings.EqualFold(ps.Placement, "held_by") || strings.EqualFold(ps.Placement, "worn_by")) {
						if strings.Contains(promptLow, "rests clearly in frame") {
							issues = append(issues, ContinuityIssue{
								Code:       "held_prop_resting_conflict",
								Severity:   "error",
								SceneID:    sc.ID,
								ShotID:     sh.ID,
								Detail:     fmt.Sprintf("prop %q has placement=%q (holder=%q) but prompt contains 'rests clearly in frame', risking duplicate prop spawn", prop.ID, ps.Placement, ps.HolderID),
								Suggestion: "Replace with 'The single <prop> appearing in this shot is <Subject K>.'",
							})
						}
						// Graduated from C4: when a worn_by prop is already depicted on its holder's active
						// character card, double-binding a standalone prop card slot risks spawning a 3rd stray copy.
						if strings.EqualFold(ps.Placement, "worn_by") && strings.TrimSpace(ps.HolderID) != "" {
							for _, c := range p.Characters {
								if c.ID != ps.HolderID {
									continue
								}
								_, activePrompt := ResolveCharacterVariantForShot(sc, &sh, c)
								propWord := strings.ToLower(strings.TrimSpace(prop.Name))
								// Check significant token overlap between worn prop name and active character card description.
								activeLow := strings.ToLower(activePrompt)
								matched := false
								for _, tok := range strings.Fields(propWord) {
									if len(tok) >= 5 && strings.Contains(activeLow, tok) {
										matched = true
										break
									}
								}
								if matched {
									issues = append(issues, ContinuityIssue{
										Code:        "worn_prop_card_redundancy",
										Severity:    "warn",
										SceneID:     sc.ID,
										ShotID:      sh.ID,
										CharacterID: c.ID,
										Detail:      fmt.Sprintf("worn_by prop %q is bound as a standalone card slot even though %s's active card already depicts it (risks spawning a duplicate stray copy)", prop.ID, c.Name),
										Suggestion:  "Omit the redundant standalone prop card slot when the worn item is already baked into the character's variant card.",
									})
								}
								break
							}
						}
					}
				}

				// Rule 3: speaking_continue_unsafe_overlap (5981df35c) & silent_shot_voice_leak (C4)
				hasSpeech := strings.TrimSpace(sh.DialogText) != "" || len(sh.DialogueTurns) > 0
				if !hasSpeech {
					for _, pb := range sh.PerformanceBeats {
						if strings.TrimSpace(pb.Dialog) != "" {
							hasSpeech = true
							break
						}
					}
				}
				if !hasSpeech {
					sndLow := strings.ToLower(sh.Soundscape)
					for _, voiceLeak := range []string{"ai voice", "announcer voice", "robotic voice", "voice echoing", "speaking"} {
						if strings.Contains(sndLow, voiceLeak) {
							issues = append(issues, ContinuityIssue{
								Code:       "silent_shot_voice_leak",
								Severity:   "error",
								SceneID:    sc.ID,
								ShotID:     sh.ID,
								Detail:     fmt.Sprintf("silent shot inherits voice phrase %q in soundscape (causes AudioVAE hallucinated speech)", voiceLeak),
								Suggestion: "Strip voice/announcer cues from shared world.ambient_soundscape or override soundscape cleanly on silent shots.",
							})
							break
						}
					}
				}
				if strings.EqualFold(sh.Mode, "continue") && hasSpeech && p.Config.ContinuationOverlapRatio >= 0.25 {
					issues = append(issues, ContinuityIssue{
						Code:       "speaking_continue_unsafe_overlap",
						Severity:   "warn",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("speaking continue shot uses legacy overlap ratio %.2f; risks prior-speaker voice hijacking", p.Config.ContinuationOverlapRatio),
						Suggestion: "Set continuation_overlap_ratio=0 to use the 5-frame closed-lip tail anchor.",
					})
				}

				// Rule 3b: offscreen_voice_bound_to_onscreen_subject (C4): block disembodied/AI/narrator
				// vocal tones assigned to an on-screen character without Offscreen=true (which causes H3
				// to animate the on-screen character's lips speaking the AI/narrator's line!).
				for _, pb := range sh.PerformanceBeats {
					if strings.TrimSpace(pb.Dialog) == "" || pb.Offscreen || IsOffscreenSpeakerID(pb.ActorID) {
						continue
					}
					toneLow := strings.ToLower(strings.TrimSpace(pb.VocalTone))
					for _, cue := range []string{"disembodied", "robotic announcer", "synthetic robotic", "off-screen", "offscreen", "voiceover", "narrator", "intercom", "echoing overhead"} {
						if strings.Contains(toneLow, cue) {
							issues = append(issues, ContinuityIssue{
								Code:        "offscreen_voice_bound_to_onscreen_subject",
								Severity:    "error",
								SceneID:     sc.ID,
								ShotID:      sh.ID,
								CharacterID: pb.ActorID,
								Detail:      fmt.Sprintf("disembodied/off-screen vocal cue %q is bound to on-screen actor %q without offscreen=true (causes on-screen character lips to move during voiceover)", cue, pb.ActorID),
								Suggestion:  "Set offscreen=true and offscreen_speaker on this PerformanceBeat so (SN) is detached from <Subject K> and on-screen actors keep their lips closed.",
							})
							break
						}
					}
				}

				// Rule 4: canonical_slot_drift (409fcc82c)
				curOrder := sceneCanonicalCharacterIDs(p, sc, sh)
				if len(prevOrder) > 0 && len(curOrder) > 0 {
					// Relative order of any shared characters must stay strictly monotonic.
					prevPos := make(map[string]int, len(prevOrder))
					for idx, cid := range prevOrder {
						prevPos[cid] = idx
					}
					lastPrev := -1
					for _, cid := range curOrder {
						if pos, ok := prevPos[cid]; ok {
							if pos < lastPrev {
								issues = append(issues, ContinuityIssue{
									Code:       "canonical_slot_drift",
									Severity:   "error",
									SceneID:    sc.ID,
									ShotID:     sh.ID,
									Detail:     fmt.Sprintf("canonical character slot order inverted from %v to %v", prevOrder, curOrder),
									Suggestion: "Keep sceneCanonicalCharacterIDs locked across all shots in the scene.",
								})
								break
							}
							lastPrev = pos
						}
					}
				}
				prevOrder = curOrder
			}
		}
	}
	return issues
}
