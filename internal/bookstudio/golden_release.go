package bookstudio

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"overgo/internal/fsatomic"
)

// GoldenStage identifies one BookStudio pipeline stage in a pinned golden fixture release.
type GoldenStage string

const (
	GoldenStageScreenplay GoldenStage = "screenplay"
	GoldenStageAssets     GoldenStage = "assets"
	GoldenStageSpeech     GoldenStage = "speech"
	GoldenStageVideo      GoldenStage = "video"
	GoldenStagePatches    GoldenStage = "patches"
	GoldenStageReview     GoldenStage = "review"
	GoldenStageComposite  GoldenStage = "composite"
)

// GoldenFixtureEntry pins one immutable reference artifact by SHA-256 and provenance.
type GoldenFixtureEntry struct {
	ID                    string      `json:"id"`
	Stage                 GoldenStage `json:"stage"`
	RelPath               string      `json:"rel_path"`
	SHA256                string      `json:"sha256"`
	SizeBytes             int64       `json:"size_bytes"`
	Engine                string      `json:"engine,omitempty"`
	EngineVersion         string      `json:"engine_version,omitempty"`
	Model                 string      `json:"model,omitempty"`
	License               string      `json:"license,omitempty"`
	Seed                  int64       `json:"seed,omitempty"`
	RecordingScriptDigest string      `json:"recording_script_digest,omitempty"`
	Deterministic         bool        `json:"deterministic"`
	ToleranceNote         string      `json:"tolerance_note,omitempty"`
}

// GoldenReleaseManifest records one pinned BookStudio reference release so Overgo native
// stages can verify parity strictly against data with zero external engines installed.
type GoldenReleaseManifest struct {
	Schema     string               `json:"schema"`
	ReleaseID  string               `json:"release_id"`
	ProjectID  string               `json:"project_id"`
	Provenance string               `json:"provenance,omitempty"`
	CreatedAt  time.Time            `json:"created_at"`
	Machine    string               `json:"machine"`
	Engines    map[string]string    `json:"engines,omitempty"`
	Fixtures   []GoldenFixtureEntry `json:"fixtures"`
}

// GoldenFixtureInput describes one file on disk to record into a GoldenReleaseManifest.
type GoldenFixtureInput struct {
	ID                    string
	Stage                 GoldenStage
	RelPath               string
	Engine                string
	EngineVersion         string
	Model                 string
	License               string
	Seed                  int64
	RecordingScriptDigest string
	Deterministic         bool
	ToleranceNote         string
}

// BuildGoldenManifest hashes every requested file under rootDir and returns a deterministic,
// sorted GoldenReleaseManifest ready to be written atomically.
func BuildGoldenManifest(releaseID, projectID, rootDir, machine string, engines map[string]string, inputs []GoldenFixtureInput) (GoldenReleaseManifest, error) {
	if strings.TrimSpace(releaseID) == "" {
		return GoldenReleaseManifest{}, errors.New("golden release_id is required")
	}
	m := GoldenReleaseManifest{
		Schema:    "bookstudio.golden_release.v1",
		ReleaseID: strings.TrimSpace(releaseID),
		ProjectID: strings.TrimSpace(projectID),
		CreatedAt: time.Now().UTC(),
		Machine:   strings.TrimSpace(machine),
		Engines:   engines,
		Fixtures:  make([]GoldenFixtureEntry, 0, len(inputs)),
	}
	for _, in := range inputs {
		cleanRel, err := cleanGoldenRelPath(in.RelPath)
		if err != nil {
			return GoldenReleaseManifest{}, err
		}
		abs := filepath.Join(rootDir, filepath.FromSlash(cleanRel))
		digest, size, err := hashFileSHA256(abs)
		if err != nil {
			return GoldenReleaseManifest{}, fmt.Errorf("hash golden fixture %s: %w", cleanRel, err)
		}
		id := strings.TrimSpace(in.ID)
		if id == "" {
			id = string(in.Stage) + ":" + cleanRel
		}
		m.Fixtures = append(m.Fixtures, GoldenFixtureEntry{
			ID:                    id,
			Stage:                 in.Stage,
			RelPath:               cleanRel,
			SHA256:                digest,
			SizeBytes:             size,
			Engine:                in.Engine,
			EngineVersion:         in.EngineVersion,
			Model:                 in.Model,
			License:               in.License,
			Seed:                  in.Seed,
			RecordingScriptDigest: in.RecordingScriptDigest,
			Deterministic:         in.Deterministic,
			ToleranceNote:         in.ToleranceNote,
		})
	}
	sort.Slice(m.Fixtures, func(i, j int) bool { return m.Fixtures[i].ID < m.Fixtures[j].ID })
	return m, nil
}

// SaveGoldenManifest atomically writes manifest JSON to outPath using fsatomic.Replace.
func SaveGoldenManifest(manifest GoldenReleaseManifest, outPath string) error {
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp := outPath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return fsatomic.Replace(tmp, outPath)
}

// GoldenReleaseReader loads pinned golden fixtures by ID and refuses any digest mismatch
// or path traversal. Host parity tests read reference data solely through this reader.
type GoldenReleaseReader struct {
	rootDir  string
	manifest GoldenReleaseManifest
	byID     map[string]GoldenFixtureEntry
}

// OpenGoldenRelease opens a pinned manifest.json whose fixture paths are relative to manifestPath's directory.
func OpenGoldenRelease(manifestPath string) (*GoldenReleaseReader, error) {
	return OpenGoldenReleaseWithRoot(manifestPath, filepath.Dir(manifestPath))
}

// OpenGoldenReleaseWithRoot opens a pinned manifest.json and resolves fixture relative paths under rootDir.
func OpenGoldenReleaseWithRoot(manifestPath, rootDir string) (*GoldenReleaseReader, error) {
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return nil, err
	}
	var m GoldenReleaseManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("decode golden manifest: %w", err)
	}
	if m.Schema != "bookstudio.golden_release.v1" || m.ReleaseID == "" {
		return nil, fmt.Errorf("invalid golden release manifest schema %q", m.Schema)
	}
	byID := make(map[string]GoldenFixtureEntry, len(m.Fixtures))
	for _, f := range m.Fixtures {
		if _, err := cleanGoldenRelPath(f.RelPath); err != nil {
			return nil, fmt.Errorf("invalid fixture path %q: %w", f.RelPath, err)
		}
		if len(f.SHA256) != 64 {
			return nil, fmt.Errorf("fixture %q has invalid sha256 %q", f.ID, f.SHA256)
		}
		byID[f.ID] = f
	}
	return &GoldenReleaseReader{
		rootDir:  rootDir,
		manifest: m,
		byID:     byID,
	}, nil
}

// Manifest returns the parsed release manifest.
func (r *GoldenReleaseReader) Manifest() GoldenReleaseManifest { return r.manifest }

// FixturesByStage lists all pinned fixture entries for a given pipeline stage.
func (r *GoldenReleaseReader) FixturesByStage(stage GoldenStage) []GoldenFixtureEntry {
	var out []GoldenFixtureEntry
	for _, f := range r.manifest.Fixtures {
		if f.Stage == stage {
			out = append(out, f)
		}
	}
	return out
}

// FixturePath resolves and returns the verified on-disk absolute path for a pinned fixture ID.
func (r *GoldenReleaseReader) FixturePath(id string) (string, error) {
	entry, ok := r.byID[id]
	if !ok {
		return "", fmt.Errorf("golden fixture %q not found in release %q", id, r.manifest.ReleaseID)
	}
	cleanRel, err := cleanGoldenRelPath(entry.RelPath)
	if err != nil {
		return "", err
	}
	return filepath.Join(r.rootDir, filepath.FromSlash(cleanRel)), nil
}

// ReadFixtureBytes reads one pinned fixture and fails loud if its SHA-256 digest differs
// from the manifest pin.
func (r *GoldenReleaseReader) ReadFixtureBytes(id string) ([]byte, GoldenFixtureEntry, error) {
	entry, ok := r.byID[id]
	if !ok {
		return nil, GoldenFixtureEntry{}, fmt.Errorf("golden fixture %q not found in release %q", id, r.manifest.ReleaseID)
	}
	cleanRel, err := cleanGoldenRelPath(entry.RelPath)
	if err != nil {
		return nil, entry, err
	}
	abs := filepath.Join(r.rootDir, filepath.FromSlash(cleanRel))
	raw, err := os.ReadFile(abs)
	if err != nil {
		return nil, entry, err
	}
	sum := sha256.Sum256(raw)
	got := hex.EncodeToString(sum[:])
	if got != entry.SHA256 {
		return nil, entry, fmt.Errorf("golden fixture %q digest mismatch: got %s want %s", id, got, entry.SHA256)
	}
	return raw, entry, nil
}

// ReadFixtureJSON reads and verifies a JSON fixture into dst.
func (r *GoldenReleaseReader) ReadFixtureJSON(id string, dst any) (GoldenFixtureEntry, error) {
	raw, entry, err := r.ReadFixtureBytes(id)
	if err != nil {
		return entry, err
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		return entry, fmt.Errorf("decode golden json %q: %w", id, err)
	}
	return entry, nil
}

// VerifyAll verifies every fixture file in the release manifest by streaming SHA-256.
func (r *GoldenReleaseReader) VerifyAll() error {
	for _, entry := range r.manifest.Fixtures {
		cleanRel, err := cleanGoldenRelPath(entry.RelPath)
		if err != nil {
			return err
		}
		abs := filepath.Join(r.rootDir, filepath.FromSlash(cleanRel))
		got, size, err := hashFileSHA256(abs)
		if err != nil {
			return fmt.Errorf("verify golden fixture %q: %w", entry.ID, err)
		}
		if got != entry.SHA256 {
			return fmt.Errorf("golden fixture %q digest mismatch: got %s want %s", entry.ID, got, entry.SHA256)
		}
		if entry.SizeBytes > 0 && size != entry.SizeBytes {
			return fmt.Errorf("golden fixture %q size mismatch: got %d want %d", entry.ID, size, entry.SizeBytes)
		}
	}
	return nil
}

func cleanGoldenRelPath(rel string) (string, error) {
	clean := filepath.ToSlash(filepath.Clean(strings.TrimSpace(rel)))
	if clean == "" || clean == "." || strings.HasPrefix(clean, "/") || strings.HasPrefix(clean, "../") || strings.Contains(clean, "/../") {
		return "", fmt.Errorf("unsafe golden relative path %q", rel)
	}
	return clean, nil
}

func hashFileSHA256(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

// GoldenFreezeOptions configures FreezeProjectGoldenBundle for exporting an audited project
// into a self-contained SHA-256 verified Golden Bundle directory.
type GoldenFreezeOptions struct {
	ReleaseID  string
	Provenance string // e.g. "colab-l4" or "local-rtx4090d"
	Machine    string // e.g. "colab-l4-sm89"
	MasterMP4  string
	MasterSRT  string
	AuditDir   string
	OutDir     string
}

// FreezeProjectGoldenBundle exports a project's screenplay, SceneState, canonical asset bible,
// per-clip inputs/seeds/bindings, rendered clips, muxed master MP4/SRT, and audit sheets into
// outDir with a verified SHA-256 GoldenReleaseManifest (manifest.json).
func FreezeProjectGoldenBundle(store *Store, projectID string, opts GoldenFreezeOptions) (GoldenReleaseManifest, string, error) {
	if store == nil {
		return GoldenReleaseManifest{}, "", errors.New("store is required")
	}
	p, err := store.Load(projectID)
	if err != nil {
		return GoldenReleaseManifest{}, "", fmt.Errorf("load project %s: %w", projectID, err)
	}
	outDir := strings.TrimSpace(opts.OutDir)
	if outDir == "" {
		return GoldenReleaseManifest{}, "", errors.New("out_dir is required")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return GoldenReleaseManifest{}, "", err
	}
	releaseID := strings.TrimSpace(opts.ReleaseID)
	if releaseID == "" {
		releaseID = p.ID + "-golden"
	}
	provenance := strings.TrimSpace(opts.Provenance)
	if provenance == "" {
		provenance = "colab-l4"
	}
	machine := strings.TrimSpace(opts.Machine)
	if machine == "" {
		if strings.TrimSpace(p.Config.GPUName) != "" {
			machine = p.Config.GPUName
		} else {
			machine = provenance
		}
	}

	var inputs []GoldenFixtureInput
	seenRel := map[string]bool{}
	addCopied := func(id string, stage GoldenStage, srcAbs, dstRel, engine, model string, seed int64, det bool, note string) error {
		cleanRel, err := cleanGoldenRelPath(dstRel)
		if err != nil {
			return err
		}
		if seenRel[cleanRel] {
			return nil
		}
		dstAbs := filepath.Join(outDir, filepath.FromSlash(cleanRel))
		if err := copyFileAtomic(srcAbs, dstAbs); err != nil {
			return err
		}
		seenRel[cleanRel] = true
		inputs = append(inputs, GoldenFixtureInput{
			ID:            id,
			Stage:         stage,
			RelPath:       cleanRel,
			Engine:        engine,
			Model:         model,
			Seed:          seed,
			Deterministic: det,
			ToleranceNote: note,
		})
		return nil
	}
	addBytes := func(id string, stage GoldenStage, data []byte, dstRel string, det bool) error {
		cleanRel, err := cleanGoldenRelPath(dstRel)
		if err != nil {
			return err
		}
		dstAbs := filepath.Join(outDir, filepath.FromSlash(cleanRel))
		if err := os.MkdirAll(filepath.Dir(dstAbs), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(dstAbs, data, 0o644); err != nil {
			return err
		}
		seenRel[cleanRel] = true
		inputs = append(inputs, GoldenFixtureInput{
			ID:            id,
			Stage:         stage,
			RelPath:       cleanRel,
			Deterministic: det,
		})
		return nil
	}

	// 1. Screenplay + SceneState + per-clip bindings/prompts/seeds
	pjRaw, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return GoldenReleaseManifest{}, "", err
	}
	if err := addBytes("screenplay:project", GoldenStageScreenplay, append(pjRaw, '\n'), "screenplay/project.json", true); err != nil {
		return GoldenReleaseManifest{}, "", err
	}
	contRep := ValidateScreenplayContinuity(p)
	md := FormatScreenplayReviewMarkdown(p, contRep)
	if err := addBytes("screenplay:markdown", GoldenStageScreenplay, []byte(md), "screenplay/screenplay.md", true); err != nil {
		return GoldenReleaseManifest{}, "", err
	}

	// 2. Canonical asset bible (character cards/portraits/fullbody, locations, props)
	for _, c := range p.Characters {
		for _, pair := range [][2]string{
			{"card", c.TurnaroundSheetPath},
			{"face", c.FaceImagePath},
			{"body", c.BodyImagePath},
			{"voice", c.VoiceAudioPath},
		} {
			rel := strings.TrimSpace(pair[1])
			if rel == "" {
				continue
			}
			src := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(rel))
			if st, statErr := os.Stat(src); statErr == nil && !st.IsDir() {
				dstRel := "assets/" + filepath.Base(src)
				if err := addCopied(fmt.Sprintf("assets:%s:%s", c.ID, pair[0]), GoldenStageAssets, src, dstRel, "studio-card", p.Config.ImageModel, 0, true, ""); err != nil {
					return GoldenReleaseManifest{}, "", err
				}
			}
		}
	}
	for _, l := range p.Locations {
		for _, pair := range [][2]string{
			{"image", l.ImagePath},
			{"grid", l.GridSheetPath},
		} {
			rel := strings.TrimSpace(pair[1])
			if rel == "" {
				continue
			}
			src := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(rel))
			if st, statErr := os.Stat(src); statErr == nil && !st.IsDir() {
				dstRel := "assets/" + filepath.Base(src)
				if err := addCopied(fmt.Sprintf("assets:%s:%s", l.ID, pair[0]), GoldenStageAssets, src, dstRel, "studio-card", p.Config.ImageModel, 0, true, ""); err != nil {
					return GoldenReleaseManifest{}, "", err
				}
			}
		}
	}

	// 3. Per-clip rendered MP4s + shot provenance metadata
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				att := latestSelectedAttempt(sh)
				if att == nil || strings.TrimSpace(att.VideoPath) == "" {
					continue
				}
				src := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(att.VideoPath))
				if st, statErr := os.Stat(src); statErr != nil || st.IsDir() {
					continue
				}
				dstRel := fmt.Sprintf("video/%s/%s", sh.ID, filepath.Base(src))
				note := fmt.Sprintf("mode=%s transition_in=%s overlap_frames=%d", sh.Mode, sh.TransitionIn, att.GuideOverlapFrames)
				if err := addCopied("video:"+sh.ID, GoldenStageVideo, src, dstRel, string(p.Config.VideoEngine), p.Config.VideoModel, att.Seed, false, note); err != nil {
					return GoldenReleaseManifest{}, "", err
				}
			}
		}
	}

	// 4. Composite master MP4 & SRT
	if mp4 := strings.TrimSpace(opts.MasterMP4); mp4 != "" {
		if err := addCopied("composite:master_mp4", GoldenStageComposite, mp4, "composite/"+filepath.Base(mp4), "ffmpeg", "libx264+aac48k", 0, true, "cinema master"); err != nil {
			return GoldenReleaseManifest{}, "", err
		}
	}
	if srt := strings.TrimSpace(opts.MasterSRT); srt != "" {
		if err := addCopied("composite:master_srt", GoldenStageComposite, srt, "composite/"+filepath.Base(srt), "bookstudio", "srt", 0, true, "synchronized subtitles"); err != nil {
			return GoldenReleaseManifest{}, "", err
		}
	}

	// 5. Audit report + seam sheets + per-clip grids (review stage)
	if auditDir := strings.TrimSpace(opts.AuditDir); auditDir != "" {
		entries, err := os.ReadDir(auditDir)
		if err != nil {
			return GoldenReleaseManifest{}, "", fmt.Errorf("read audit_dir %s: %w", auditDir, err)
		}
		for _, ent := range entries {
			if ent.IsDir() {
				continue
			}
			name := ent.Name()
			ext := strings.ToLower(filepath.Ext(name))
			if ext != ".json" && ext != ".png" && ext != ".md" {
				continue
			}
			src := filepath.Join(auditDir, name)
			if err := addCopied("review:"+name, GoldenStageReview, src, "review/"+name, "bookstudio-audit", "", 0, true, ""); err != nil {
				return GoldenReleaseManifest{}, "", err
			}
		}
	}

	engines := map[string]string{
		"provenance":  provenance,
		"llm_model":   p.Config.LLMModel,
		"image_model": p.Config.ImageModel,
		"tts_model":   p.Config.TTSModel,
		"video":       string(p.Config.VideoEngine) + ":" + p.Config.VideoModel,
	}
	manifest, err := BuildGoldenManifest(releaseID, p.ID, outDir, machine, engines, inputs)
	if err != nil {
		return GoldenReleaseManifest{}, "", err
	}
	manifest.Provenance = provenance
	manifestPath := filepath.Join(outDir, "manifest.json")
	if err := SaveGoldenManifest(manifest, manifestPath); err != nil {
		return GoldenReleaseManifest{}, "", err
	}
	reader, err := OpenGoldenRelease(manifestPath)
	if err != nil {
		return GoldenReleaseManifest{}, "", err
	}
	if err := reader.VerifyAll(); err != nil {
		return GoldenReleaseManifest{}, "", fmt.Errorf("self-verify frozen golden bundle: %w", err)
	}
	return manifest, manifestPath, nil
}

func latestSelectedAttempt(sh Shot) *ShotAttempt {
	if len(sh.Attempts) == 0 {
		return nil
	}
	if sel := strings.TrimSpace(sh.SelectedAttemptID); sel != "" {
		for i := range sh.Attempts {
			if sh.Attempts[i].ID == sel {
				return &sh.Attempts[i]
			}
		}
	}
	return &sh.Attempts[len(sh.Attempts)-1]
}
