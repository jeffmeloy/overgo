package bookstudio

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"overgo/internal/fsatomic"
)

// Store manages atomic project JSON persistence and per-project artifact directories on disk.
type Store struct {
	mu   sync.Mutex
	root string
}

// NewStore opens or creates a bookstudio project store at root.
func NewStore(root string) (*Store, error) {
	if strings.TrimSpace(root) == "" {
		return nil, errors.New("bookstudio store root is required")
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, err
	}
	return &Store{root: root}, nil
}

// Root returns the base directory of the store.
func (s *Store) Root() string { return s.root }

// ProjectDir returns the directory holding one project's JSON and generated artifacts.
func (s *Store) ProjectDir(projectID string) string {
	return filepath.Join(s.root, sanitizeID(projectID))
}

// ArtifactPath builds a safe relative artifact path inside the project directory and creates its parent.
func (s *Store) ArtifactPath(projectID, rel string) (absPath, cleanRel string, err error) {
	cleanRel = filepath.ToSlash(filepath.Clean(rel))
	if strings.HasPrefix(cleanRel, "../") || strings.HasPrefix(cleanRel, "/") {
		return "", "", fmt.Errorf("invalid artifact path %q", rel)
	}
	absPath = filepath.Join(s.ProjectDir(projectID), filepath.FromSlash(cleanRel))
	if err := os.MkdirAll(filepath.Dir(absPath), 0o755); err != nil {
		return "", "", err
	}
	return absPath, cleanRel, nil
}

// Create initializes and persists a new Project with derived VRAM plan.
func (s *Store) Create(title, bookText string, cfg ProjectConfig) (*Project, error) {
	if strings.TrimSpace(title) == "" {
		title = "Untitled Book Production"
	}
	now := time.Now().UTC()
	id := fmt.Sprintf("proj-%s-%s", now.Format("20060102-150405"), randomHex(3))
	stageStatus := make(map[Stage]StageSummary, len(AllStages))
	for _, st := range AllStages {
		stageStatus[st] = StageSummary{Status: StatusIdle}
	}
	p := &Project{
		ID:          id,
		Title:       strings.TrimSpace(title),
		CreatedAt:   now,
		UpdatedAt:   now,
		BookText:    bookText,
		Config:      cfg,
		VRAMPlan:    DeriveVRAMPlan(cfg),
		Status:      StatusIdle,
		StageStatus: stageStatus,
		Characters:  []CharacterCard{},
		Locations:   []AssetCard{},
		Chapters:    []Chapter{},
		Events:      []TimelineEvent{},
	}
	if err := s.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}

// Save atomically persists a project JSON snapshot to disk.
func (s *Store) Save(p *Project) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.saveLocked(p)
}

func (s *Store) saveLocked(p *Project) error {
	if p == nil || p.ID == "" {
		return errors.New("project id is required")
	}
	p.UpdatedAt = time.Now().UTC()
	p.VRAMPlan = DeriveVRAMPlan(p.Config)
	dir := s.ProjectDir(p.ID)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	tmp := filepath.Join(dir, "project.json.tmp")
	dst := filepath.Join(dir, "project.json")
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return fsatomic.Replace(tmp, dst)
}

// Load reads one project from disk.
func (s *Store) Load(projectID string) (*Project, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	raw, err := os.ReadFile(filepath.Join(s.ProjectDir(projectID), "project.json"))
	if err != nil {
		return nil, err
	}
	var p Project
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, err
	}
	if p.StageStatus == nil {
		p.StageStatus = make(map[Stage]StageSummary, len(AllStages))
	}
	for _, st := range AllStages {
		if _, ok := p.StageStatus[st]; !ok {
			p.StageStatus[st] = StageSummary{Status: StatusIdle}
		}
	}
	p.VRAMPlan = DeriveVRAMPlan(p.Config)
	return &p, nil
}

// List returns all projects sorted newest-updated first.
func (s *Store) List() ([]*Project, error) {
	entries, err := os.ReadDir(s.root)
	if err != nil {
		return nil, err
	}
	var projects []*Project
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		p, err := s.Load(e.Name())
		if err != nil {
			continue
		}
		projects = append(projects, p)
	}
	sort.Slice(projects, func(i, j int) bool {
		return projects[i].UpdatedAt.After(projects[j].UpdatedAt)
	})
	return projects, nil
}

// BackupTo copies a project's entire directory into targetRoot (e.g. mounted Google Drive) safely.
func (s *Store) BackupTo(projectID, targetRoot string) (int, error) {
	if strings.TrimSpace(targetRoot) == "" {
		return 0, errors.New("backup target directory is required")
	}
	srcDir := s.ProjectDir(projectID)
	dstDir := filepath.Join(targetRoot, sanitizeID(projectID))
	copied := 0
	err := filepath.WalkDir(srcDir, func(path string, d os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		rel, err := filepath.Rel(srcDir, path)
		if err != nil {
			return err
		}
		target := filepath.Join(dstDir, rel)
		if d.IsDir() {
			return os.MkdirAll(target, 0o755)
		}
		if strings.HasSuffix(d.Name(), ".tmp") {
			return nil
		}
		if err := copyFileAtomic(path, target); err != nil {
			return err
		}
		copied++
		return nil
	})
	return copied, err
}

// ExportReport summarizes files mirrored from one project into a local workspace's
// /assets/{images,audio,clips} and /final_output/ folders.
type ExportReport struct {
	WorkspaceDir string   `json:"workspace_dir"`
	Images       int      `json:"images"`
	Audio        int      `json:"audio"`
	Clips        int      `json:"clips"`
	FinalOutputs []string `json:"final_outputs"`
}

// ExportToWorkspace copies a project's character/location images, audio WAVs, rendered video clips,
// and final composited/upscaled movies into workspaceDir/{assets/{images,audio,clips},final_output}.
func (s *Store) ExportToWorkspace(projectID, workspaceDir string) (ExportReport, error) {
	if strings.TrimSpace(workspaceDir) == "" {
		return ExportReport{}, errors.New("workspace directory is required")
	}
	p, err := s.Load(projectID)
	if err != nil {
		return ExportReport{}, err
	}
	projDir := s.ProjectDir(projectID)
	rep := ExportReport{WorkspaceDir: workspaceDir}

	copyRel := func(rel, dst string) bool {
		if strings.TrimSpace(rel) == "" {
			return false
		}
		src := filepath.Join(projDir, filepath.FromSlash(rel))
		if _, err := os.Stat(src); err != nil {
			return false
		}
		if err := copyFileAtomic(src, dst); err != nil {
			return false
		}
		return true
	}

	// 1. Character & location reference cards -> assets/images/
	for _, c := range p.Characters {
		if copyRel(c.FaceImagePath, filepath.Join(workspaceDir, "assets", "images", filepath.Base(c.FaceImagePath))) {
			rep.Images++
		}
		if copyRel(c.BodyImagePath, filepath.Join(workspaceDir, "assets", "images", filepath.Base(c.BodyImagePath))) {
			rep.Images++
		}
	}
	for _, l := range p.Locations {
		if copyRel(l.ImagePath, filepath.Join(workspaceDir, "assets", "images", filepath.Base(l.ImagePath))) {
			rep.Images++
		}
	}

	// 2. Dialog audio -> assets/audio/ & rendered clips -> assets/clips/
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				if copyRel(sh.AudioPath, filepath.Join(workspaceDir, "assets", "audio", filepath.Base(sh.AudioPath))) {
					rep.Audio++
				}
				for _, att := range sh.Attempts {
					if att.VideoPath != "" {
						dst := filepath.Join(workspaceDir, "assets", "clips", fmt.Sprintf("%s_%s", sh.ID, filepath.Base(att.VideoPath)))
						if copyRel(att.VideoPath, dst) {
							rep.Clips++
						}
					}
				}
			}
		}
	}

	// 3. Final composite, subtitles, and upscaled movie -> final_output/
	slug := sanitizeID(strings.ToLower(strings.ReplaceAll(p.Title, " ", "_")))
	for _, pair := range [][2]string{
		{p.CompositePath, fmt.Sprintf("%s_master_cut%s", slug, filepath.Ext(p.CompositePath))},
		{p.SubtitlesPath, fmt.Sprintf("%s_subtitles%s", slug, filepath.Ext(p.SubtitlesPath))},
		{p.UpscaledPath, fmt.Sprintf("%s_final_%dx%s", slug, maxInt(1, p.Config.UpscaleScale), filepath.Ext(p.UpscaledPath))},
	} {
		if pair[0] != "" {
			dst := filepath.Join(workspaceDir, "final_output", pair[1])
			if copyRel(pair[0], dst) {
				rep.FinalOutputs = append(rep.FinalOutputs, dst)
			}
		}
	}
	return rep, nil
}

func copyFileAtomic(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".tmp"
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return fsatomic.Replace(tmp, dst)
}

func sanitizeID(id string) string {
	var b strings.Builder
	for _, r := range id {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		}
	}
	if b.Len() == 0 {
		return "project"
	}
	return b.String()
}

func randomHex(n int) string {
	buf := make([]byte, n)
	_, _ = rand.Read(buf)
	return hex.EncodeToString(buf)
}
