package evaluation

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
)

//go:embed bookstudio_pacing.json
var bookPacingProfile []byte

type bookPacing struct {
	WordsPerSecond float64 `json:"words_per_second"`
	Beat           float64 `json:"beat_seconds"`
	Floor          float64 `json:"floor_seconds"`
	Padding        float64 `json:"maximum_padding_seconds"`
	Short          int     `json:"short_dialog_words"`
	Long           float64 `json:"long_shot_seconds"`
}

type BookStudioIssue struct {
	Code        string `json:"code"`
	Severity    string `json:"severity"`
	SceneID     string `json:"scene_id,omitempty"`
	ShotID      string `json:"shot_id,omitempty"`
	CharacterID string `json:"character_id,omitempty"`
	Detail      string `json:"detail"`
}

type bookStyle struct {
	Medium      string `json:"medium_preset"`
	Materiality string
	Lighting    string `json:"lighting_physics"`
	Lens        string `json:"lens_grammar"`
	Motifs      string `json:"detail_motifs"`
}

type bookPlacement struct {
	Placement string
	Holder    string `json:"holder_id"`
}

type bookCard struct {
	ID, Name, Kind, Handle string
	Prompt                 string `json:"visual_prompt"`
	Constraints            struct {
		Setting string `json:"setting_kind"`
	}
	Default  bookPlacement `json:"default_prop_state"`
	Variants map[string]struct {
		Prompt string `json:"visual_prompt"`
	} `json:"state_variants"`
}

type bookShot struct {
	ID, Soundscape string
	Lighting       string                   `json:"lighting_state"`
	Prompt         string                   `json:"visual_prompt"`
	Director       string                   `json:"director_prompt"`
	Exit           string                   `json:"exit_state"`
	Props          []string                 `json:"prop_ids"`
	States         map[string]bookPlacement `json:"prop_states"`
	Refs           []string                 `json:"asset_refs"`
	Target         float64                  `json:"target_seconds"`
	Measured       float64                  `json:"measured_audio_sec"`
	Dialog         string                   `json:"dialog_text"`
	Turns          []struct{}               `json:"dialogue_turns"`
	Beats          []struct {
		Dialog    string
		Actor     string `json:"actor_id"`
		Tone      string `json:"vocal_tone"`
		Voice     string `json:"voice_id"`
		Offscreen bool
	} `json:"performance_beats"`
}

type bookScene struct {
	ID       string
	Location string `json:"location_id"`
	World    struct {
		Lighting string `json:"lighting_physics"`
	}
	State struct {
		Props    map[string]bookPlacement `json:"prop_states"`
		Owners   map[string]string        `json:"prop_owners"`
		Variants map[string]string        `json:"character_variants"`
	} `json:"scene_state"`
	Shots []bookShot
}

func bookTerm(text string, terms ...string) string {
	text = strings.ToLower(text)
	for _, term := range terms {
		if strings.Contains(text, term) {
			return term
		}
	}
	return ""
}

func bookKey(s string) string { return strings.ToLower(strings.TrimSpace(s)) }

func bookOffscreen(id string) bool {
	id = bookKey(id)
	switch id {
	case "offscreen", "narrator", "voiceover", "ai_voice", "system_ai":
		return true
	}
	return strings.HasPrefix(id, "offscreen:")
}

func (c bookCard) activePrompt(scene bookScene, shot bookShot) string {
	handle := bookKey(c.Handle)
	if handle == "" {
		handle = strings.ReplaceAll(strings.TrimPrefix(bookKey(c.ID), "char-"), "-", "_")
	}
	variant := bookKey(scene.State.Variants[c.ID])
	for _, ref := range shot.Refs {
		base, v, _ := strings.Cut(strings.TrimPrefix(bookKey(ref), "@"), ":")
		if strings.TrimSpace(base) == strings.TrimPrefix(handle, "@") && strings.TrimSpace(v) != "" {
			variant = strings.TrimSpace(v)
			break
		}
	}
	if variant != "" {
		v, ok := c.Variants[variant]
		if !ok {
			for _, k := range slices.Sorted(maps.Keys(c.Variants)) {
				if bookKey(k) == variant {
					v = c.Variants[k]
					break
				}
			}
		}
		if strings.TrimSpace(v.Prompt) != "" {
			return v.Prompt
		}
	}
	return c.Prompt
}

// CheckBookStudioScreenplay checks compiled shots from a master or project.
// Warnings alone leave err nil, as in RunPreRenderGate. Alongside the v2 lints,
// reject leaking lighting overrides and broken explicit voice bindings here
// so they surface before the compiler or renderer can fall back silently.
func CheckBookStudioScreenplay(raw []byte) ([]BookStudioIssue, error) {
	var p struct {
		Style  *bookStyle `json:"style_bible"`
		Config struct {
			Style *bookStyle `json:"style_bible"`
		}
		Characters, Locations []bookCard
		Voices                []struct {
			ID, Handle string
			Actor      string `json:"character_id"`
			Path       string `json:"reference_audio_path"`
		}
		Chapters []struct{ Scenes []bookScene }
	}
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, fmt.Errorf("BookStudio screenplay: %w", err)
	}
	if len(p.Chapters) == 0 {
		return nil, errors.New("missing BookStudio chapters")
	}
	var pacing bookPacing
	if err := json.Unmarshal(bookPacingProfile, &pacing); err != nil {
		return nil, err
	}
	issues := []BookStudioIssue{}
	var failures int
	add := func(severity, code, scene, shot, actor, detail string) {
		issues = append(issues, BookStudioIssue{code, severity, scene, shot, actor, detail})
		if severity == "error" {
			failures++
		}
	}
	// The first audio-bearing card matching an explicit VoiceID wins.
	voices := map[string]string{}
	for _, v := range p.Voices {
		if strings.TrimSpace(v.Path) == "" {
			continue
		}
		for _, s := range []string{v.ID, v.Handle, v.Actor} {
			k := bookKey(s)
			if _, ok := voices[k]; !ok && k != "" {
				voices[k] = v.Actor
			}
		}
	}
	characters, assets := map[string]bookCard{}, map[string]bookCard{}
	for _, c := range p.Characters {
		characters[c.ID] = c
	}
	for _, a := range p.Locations {
		assets[a.ID] = a
	}
	for _, ch := range p.Chapters {
		if len(ch.Scenes) == 0 {
			return nil, errors.New("missing BookStudio scenes")
		}
		for _, sc := range ch.Scenes {
			if len(sc.Shots) == 0 {
				return nil, fmt.Errorf("BookStudio scene %q lacks compiled shots", sc.ID)
			}
			for _, sh := range sc.Shots {
				if strings.TrimSpace(sh.ID) == "" {
					return nil, fmt.Errorf("missing BookStudio shot ID in scene %q", sc.ID)
				}
				report := func(sev, code, actor, detail string) { add(sev, code, sc.ID, sh.ID, actor, detail) }
				sh.check(sc, pacing, voices, characters, assets, report)
			}
		}
	}
	checkAsset := func(id, prompt string) {
		if term := bookTerm(prompt, "zero buildings", "no buildings", "zero cars", "no cars", "zero vehicles", "no vehicles",
			"zero people", "no people", "zero animals", "no animals",
			"without buildings", "without cars", "without people"); term != "" {
			add("warn", "cfg1_negative_asset_terms", "", "", "", id+": "+term)
		}
	}
	for _, c := range p.Characters {
		checkAsset(c.ID, c.Prompt)
		var with, without []string
		for _, k := range slices.Sorted(maps.Keys(c.Variants)) {
			prompt := c.Variants[k].Prompt
			checkAsset(c.ID+":"+k, prompt)
			if bookTerm(prompt, "t-shirt", "tee shirt", "sleep shirt", "undershirt", "tank top", "sweater", "hoodie", "sweatshirt") != "" {
				with = append(with, k)
			} else {
				without = append(without, k)
			}
		}
		if len(with) > 0 && len(without) > 0 {
			add("warn", "wardrobe_variant_garment_delta", "", "", c.ID, fmt.Sprintf("base top present in %v, absent in %v", with, without))
		}
	}
	for _, a := range p.Locations {
		checkAsset(a.ID, a.Prompt)
	}
	if p.Style == nil {
		p.Style = p.Config.Style
	}
	if s := p.Style; s != nil {
		// StyleBible.FormatVisualStyle omits color_script and scene-local motifs.
		style := strings.Join([]string{s.Medium, s.Materiality, s.Lighting, s.Lens, s.Motifs}, "; ")
		if term := bookTerm(style, "breath plumes", "cold breath", "freezing air", "falling snow",
			"snowflakes", "pouring rain", "raindrops", "icy mist"); term != "" {
			add("error", "style_bible_scene_specific_weather", "", "", "", term)
		}
	}
	if failures > 0 {
		return issues, fmt.Errorf("BookStudio pre-render: %d errors, %d warnings", failures, len(issues)-failures)
	}
	return issues, nil
}

func (sh bookShot) check(sc bookScene, pacing bookPacing, voices map[string]string, characters, assets map[string]bookCard,
	report func(severity, code, actor, detail string)) {
	// Check the clip compiler's lighting override on the persisted prompt.
	if light := bookKey(sh.Lighting); light != "" {
		world := bookKey(sc.World.Lighting)
		leak := world != "" && !strings.Contains(light, world) && bookTerm(sh.Prompt+"\n"+sh.Director, world) != ""
		if !strings.Contains(bookKey(sh.Prompt), light) || leak {
			report("error", "per_shot_lighting_isolation", "", "expected shot lighting "+light+" in place of scene lighting "+world)
		}
	}
	speech := strings.TrimSpace(sh.Dialog) != "" || len(sh.Turns) > 0
	for _, b := range sh.Beats {
		if strings.TrimSpace(b.Dialog) == "" {
			continue
		}
		speech = true
		key := bookKey(b.Voice)
		actor, ok := voices[key]
		if key != "" && !ok {
			report("error", "unresolved_voice_id", b.Actor, b.Voice)
		}
		if b.Offscreen || bookOffscreen(b.Actor) {
			continue
		}
		cue := bookTerm(b.Tone, "disembodied", "robotic announcer", "synthetic robotic", "off-screen",
			"offscreen", "voiceover", "narrator", "intercom", "echoing overhead")
		if cue == "" && bookOffscreen(actor) {
			cue = b.Voice
		}
		if cue != "" {
			report("error", "offscreen_voice_bound_to_onscreen_subject", b.Actor, cue)
		}
	}
	if !speech {
		if term := bookTerm(sh.Soundscape, "ai voice", "announcer voice", "robotic voice", "voice echoing", "speaking"); term != "" {
			report("error", "silent_shot_voice_leak", "", term)
		}
	} else if len(sh.Beats) <= 1 {
		// DeriveShotPacing counts dialog_text alone. Measured audio replaces both estimates.
		words := len(strings.Fields(sh.Dialog))
		dur, spoken := sh.Target, float64(words)/pacing.WordsPerSecond
		if sh.Measured > 0 {
			dur, spoken = sh.Measured, sh.Measured
		}
		floor := max(pacing.Floor, math.Round((spoken+pacing.Beat)*100)/100)
		if dur-floor > pacing.Padding || (words <= pacing.Short && dur >= pacing.Long) {
			report("warn", "action_duration_padding_bloat", "", fmt.Sprintf("%.2fs duration, %.2fs floor, %d words", dur, floor, words))
		}
	}
	exterior := strings.EqualFold(assets[sc.Location].Constraints.Setting, "exterior")
	for _, id := range sh.Props {
		prop, ok := assets[id]
		if !ok {
			continue
		}
		if exterior && strings.EqualFold(prop.Kind, "prop") {
			if term := bookTerm(prop.Prompt, "sky", "horizon", "concrete pavement", "asphalt", "urban concrete",
				"spotlight beam skyward", "midnight sky", "subterranean entrance hole", "subterranean pit"); term != "" {
				report("error", "dual_exterior_plate_collision", "", id+": "+term)
			}
		}
		state, ok := sh.States[id]
		if !ok {
			state, ok = sc.State.Props[id]
			if !ok && strings.TrimSpace(sc.State.Owners[id]) == "" {
				state = prop.Default
			}
		}
		if strings.EqualFold(state.Placement, "worn_by") && strings.TrimSpace(state.Holder) != "" {
			active := strings.ToLower(characters[state.Holder].activePrompt(sc, sh))
			for tok := range strings.FieldsSeq(strings.ToLower(prop.Name)) {
				if len(tok) >= 5 && strings.Contains(active, tok) {
					report("warn", "worn_prop_card_redundancy", state.Holder, id+": "+tok)
					break
				}
			}
		}
	}
	if term := bookTerm(sh.Exit, "begin popping", "begins popping", "begin to appear", "begins to appear",
		"moments before", "about to erupt", "about to open", "about to appear"); term != "" {
		report("warn", "exit_state_future_spoiler", "", term)
	}
}
