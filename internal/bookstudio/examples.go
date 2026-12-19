package bookstudio

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

//go:embed examples/the_monkeys_paw.txt
var monkeysPawFull string

//go:embed examples/monkeys_paw_full_screenplay.json
var monkeysPawFullScreenplayJSON []byte

// BuiltinScreenplan returns a bundled cinema-ready structured screenplay by ID.
func BuiltinScreenplan(id string) (*ScreenPlanResult, error) {
	switch strings.TrimSpace(id) {
	case "monkeys-paw-full-3act", "monkeys-paw-full":
		var res ScreenPlanResult
		if err := json.Unmarshal(monkeysPawFullScreenplayJSON, &res); err != nil {
			return nil, fmt.Errorf("parse bundled screenplay %q: %w", id, err)
		}
		return &res, nil
	default:
		return nil, fmt.Errorf("unknown bundled screenplay %q", id)
	}
}

// BookExample is a built-in public-domain story ready to load in one click.
type BookExample struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Author      string `json:"author"`
	WordCount   int    `json:"word_count"`
	Description string `json:"description"`
	BookText    string `json:"book_text"`
}

// BuiltinExamples returns curated public-domain stories bundled with BookStudio.
func BuiltinExamples() []BookExample {
	full := strings.TrimSpace(monkeysPawFull)
	opening := extractOpeningBeats(full, 6)
	return []BookExample{
		{
			ID:          "monkeys-paw-opening",
			Title:       "The Monkey's Paw — Part I (Opening Test)",
			Author:      "W. W. Jacobs (1902, Public Domain)",
			WordCount:   len(strings.Fields(opening)),
			Description: "6-beat fast opening scene at Laburnam Villa (Mr. White, Mrs. White, Herbert) for quick L4 end-to-end tests.",
			BookText:    opening,
		},
		{
			ID:          "monkeys-paw-full",
			Title:       "The Monkey's Paw (Full 3-Part Story)",
			Author:      "W. W. Jacobs (1902, Public Domain)",
			WordCount:   len(strings.Fields(full)),
			Description: "Complete 3-part classic horror short story (~3,950 words, Part I / II / III) for full multi-chapter book-to-video runs.",
			BookText:    full,
		},
	}
}

func extractOpeningBeats(full string, count int) string {
	blocks := strings.Split(strings.ReplaceAll(full, "\r\n", "\n"), "\n\n")
	var kept []string
	beats := 0
	for _, b := range blocks {
		clean := strings.TrimSpace(b)
		if clean == "" {
			continue
		}
		kept = append(kept, clean)
		if !isChapterHeading(clean) {
			beats++
			if beats >= count {
				break
			}
		}
	}
	return strings.Join(kept, "\n\n")
}

// MasterScreenplayJSON represents an explicit-attribute JSON screenplay master
// (cast bible, single-room plates/props, scenes with World/SceneState, and Beats/Shots)
// that can be imported directly into BookStudio, compiled to clips, and reviewed in Markdown
// before spending any GPU render time.
type MasterScreenplayJSON struct {
	Title        string          `json:"title,omitempty"`
	Author       string          `json:"author,omitempty"`
	FlavourSkill string          `json:"flavour_skill,omitempty"`
	VisualStyle  string          `json:"visual_style,omitempty"`
	Characters   []CharacterCard `json:"characters"`
	Voices       []VoiceCard     `json:"voices,omitempty"`
	Locations    []AssetCard     `json:"locations"`
	Chapters     []Chapter       `json:"chapters"`
}

// ImportMasterScreenplay loads a curated MasterScreenplayJSON file into the BookStudio store,
// compiles scene beats into continuous clips sized to cfg/VRAMPlan (when shots aren't already
// explicit), runs screenplay normalization & continuity validation, and persists the project.
func ImportMasterScreenplay(store *Store, masterPath string, cfg ProjectConfig) (*Project, ClipCompileReport, ContinuityReport, error) {
	raw, err := os.ReadFile(masterPath)
	if err != nil {
		return nil, ClipCompileReport{}, ContinuityReport{}, fmt.Errorf("read master screenplay %s: %w", masterPath, err)
	}
	var m MasterScreenplayJSON
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, ClipCompileReport{}, ContinuityReport{}, fmt.Errorf("parse master screenplay %s: %w", masterPath, err)
	}
	title := nonEmpty(strings.TrimSpace(m.Title), strings.TrimSuffix(filepath.Base(masterPath), filepath.Ext(masterPath)))
	p, err := store.Create(title, "", cfg)
	if err != nil {
		return nil, ClipCompileReport{}, ContinuityReport{}, err
	}
	p.Characters = m.Characters
	p.Voices = m.Voices
	p.Locations = m.Locations
	p.Chapters = m.Chapters
	if s := strings.TrimSpace(m.FlavourSkill); s != "" {
		p.Config.FlavourSkill = s
	}
	if s := strings.TrimSpace(m.VisualStyle); s != "" {
		p.Config.VisualStyle = s
	}
	p.VRAMPlan = DeriveVRAMPlan(p.Config)
	RefreshCanonicalCardDigests(p, store.ProjectDir(p.ID))

	needsCompile := false
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			if len(sc.Beats) > 0 && len(sc.Shots) == 0 {
				needsCompile = true
				break
			}
		}
	}
	var compRep ClipCompileReport
	if needsCompile {
		compRep = CompileContinuousScenesToClips(p)
	} else {
		assignReferenceLines(p)
		NormalizeScreenplayAssetsAndLines(p)
	}
	now := time.Now().UTC()
	p.StageStatus[StageScreenPlan] = StageSummary{
		Status:    StatusCompleted,
		Completed: countShots(p),
		Total:     countShots(p),
		StartedAt: now,
		EndedAt:   now,
		Note:      fmt.Sprintf("Imported master screenplay %s (%d shots)", filepath.Base(masterPath), countShots(p)),
	}
	contRep := ValidateScreenplayContinuity(p)
	if err := store.Save(p); err != nil {
		return nil, compRep, contRep, err
	}
	return p, compRep, contRep, nil
}
