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
	return os.Rename(tmp, dst)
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
	return os.Rename(tmp, dst)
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
