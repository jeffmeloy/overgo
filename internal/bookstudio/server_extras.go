package bookstudio

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio/h3"
	"overgo/internal/fsatomic"
)

// sniffMediaKind verifies uploaded file magic bytes (PNG, JPEG, WebP, WAV, MP3, MP4)
// so untrusted browser uploads cannot smuggle arbitrary HTML/SVG/scripts under media extensions.
func sniffMediaKind(head []byte) (ext string, kind string, ok bool) {
	if len(head) >= 8 && bytes.Equal(head[:8], []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}) {
		return ".png", "image", true
	}
	if len(head) >= 3 && head[0] == 0xff && head[1] == 0xd8 && head[2] == 0xff {
		return ".jpg", "image", true
	}
	if len(head) >= 12 && string(head[:4]) == "RIFF" && string(head[8:12]) == "WEBP" {
		return ".webp", "image", true
	}
	if len(head) >= 12 && string(head[:4]) == "RIFF" && string(head[8:12]) == "WAVE" {
		return ".wav", "audio", true
	}
	if len(head) >= 3 && (string(head[:3]) == "ID3" || (head[0] == 0xff && (head[1]&0xe0) == 0xe0)) {
		return ".mp3", "audio", true
	}
	if len(head) >= 12 && string(head[4:8]) == "ftyp" {
		return ".mp4", "video", true
	}
	return "", "", false
}

// isLocalOriginAllowed validates optional Origin headers on mutating endpoints so cross-site
// pages cannot drive a locally running BookStudio daemon.
func isLocalOriginAllowed(origin string) bool {
	origin = strings.TrimSpace(origin)
	if origin == "" {
		return true
	}
	low := strings.ToLower(origin)
	for _, prefix := range []string{"http://127.0.0.1", "http://localhost", "http://[::1]", "https://127.0.0.1", "https://localhost"} {
		if strings.HasPrefix(low, prefix) {
			return true
		}
	}
	return false
}

func (s *Server) handlePreRenderGate(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	gate, _ := RunPreRenderGate(p)
	writeJSON(w, http.StatusOK, gate)
}

func (s *Server) handleShotPreview(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	shotID := r.PathValue("shotId")
	sh, _ := findShotAndScene(p, shotID)
	if sh == nil {
		writeErr(w, http.StatusNotFound, "shot not found")
		return
	}
	var body struct {
		Mode string `json:"mode"` // "webp" (default) or "proxy" (all-keyframe scrubbing MP4)
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	mode := strings.ToLower(strings.TrimSpace(body.Mode))
	if mode == "" {
		mode = "webp"
	}

	att := selectedAttempt(*sh)
	if att == nil || strings.TrimSpace(att.VideoPath) == "" {
		writeErr(w, http.StatusBadRequest, "shot has no rendered video attempt yet")
		return
	}
	srcAbs, _, err := s.store.ArtifactPath(p.ID, att.VideoPath)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if _, err := os.Stat(srcAbs); err != nil {
		writeErr(w, http.StatusNotFound, "rendered attempt video missing on disk")
		return
	}
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		writeErr(w, http.StatusServiceUnavailable, "ffmpeg not installed on host")
		return
	}

	fps := maxInt(1, p.Config.FPS)
	if mode == "proxy" {
		rel := filepath.ToSlash(filepath.Join("previews", sh.ID+"_"+att.ID+"_proxy.mp4"))
		dstAbs, dstRel, err := s.store.ArtifactPath(p.ID, rel)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		if _, err := os.Stat(dstAbs); err != nil {
			if err := ExportScrubProxyMP4(r.Context(), ffmpegPath, srcAbs, dstAbs, 640); err != nil {
				writeErr(w, http.StatusInternalServerError, err.Error())
				return
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"shot_id":      sh.ID,
			"attempt_id":   att.ID,
			"mode":         "proxy",
			"preview_path": dstRel,
			"url":          "/artifacts/" + p.ID + "/" + dstRel,
		})
		return
	}

	rel := filepath.ToSlash(filepath.Join("previews", sh.ID+"_"+att.ID+"_loop.webp"))
	dstAbs, dstRel, err := s.store.ArtifactPath(p.ID, rel)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if _, err := os.Stat(dstAbs); err != nil {
		if err := ExportShareTeaserWebP(r.Context(), ffmpegPath, srcAbs, dstAbs, fps, DefaultWebPCaps()); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"shot_id":      sh.ID,
		"attempt_id":   att.ID,
		"mode":         "webp",
		"preview_path": dstRel,
		"url":          "/artifacts/" + p.ID + "/" + dstRel,
	})
}

func (s *Server) handleExportShareTeaser(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var body struct {
		Format         string  `json:"format"` // "gif" or "webp"
		MaxWidth       int     `json:"max_width,omitempty"`
		MaxFPS         int     `json:"max_fps,omitempty"`
		MaxDurationSec float64 `json:"max_duration_sec,omitempty"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	format := strings.ToLower(strings.TrimSpace(body.Format))
	if format == "" {
		format = "gif"
	}
	if format != "gif" && format != "webp" {
		writeErr(w, http.StatusBadRequest, "format must be gif or webp")
		return
	}
	srcRel := nonEmpty(p.UpscaledPath, nonEmpty(p.CompositePath, p.DraftPath))
	if srcRel == "" {
		writeErr(w, http.StatusBadRequest, "project has no rendered composite or draft MP4 yet")
		return
	}
	srcAbs, _, err := s.store.ArtifactPath(p.ID, srcRel)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil {
		writeErr(w, http.StatusServiceUnavailable, "ffmpeg not installed on host")
		return
	}
	caps := DefaultGIFCaps()
	if format == "webp" {
		caps = DefaultWebPCaps()
	}
	if body.MaxWidth > 0 {
		caps.MaxWidth = body.MaxWidth
	}
	if body.MaxFPS > 0 {
		caps.MaxFPS = body.MaxFPS
	}
	if body.MaxDurationSec > 0 {
		caps.MaxDurationSec = body.MaxDurationSec
	}
	outRel := filepath.ToSlash(filepath.Join("output", "teaser."+format))
	outAbs, normRel, err := s.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	fps := maxInt(1, p.Config.FPS)
	if format == "gif" {
		err = ExportShareTeaserGIF(r.Context(), ffmpegPath, srcAbs, outAbs, fps, caps)
	} else {
		err = ExportShareTeaserWebP(r.Context(), ffmpegPath, srcAbs, outAbs, fps, caps)
	}
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"format":      format,
		"teaser_path": normRel,
		"url":         "/artifacts/" + p.ID + "/" + normRel,
		"caps":        caps,
	})
}

func (s *Server) handleUploadMediaAsset(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	const maxUploadBytes = 32 << 20 // 32 MiB hard upload guard
	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		writeErr(w, http.StatusBadRequest, "failed to read upload body: "+err.Error())
		return
	}
	ext, kind, ok := sniffMediaKind(raw)
	if !ok {
		writeErr(w, http.StatusUnsupportedMediaType, "unsupported file signature; expected PNG, JPEG, WebP, WAV, MP3, or MP4")
		return
	}
	sum := sha256.Sum256(raw)
	digest := hex.EncodeToString(sum[:12])
	rel := filepath.ToSlash(filepath.Join("uploads", kind+"_"+digest+ext))
	dstAbs, dstRel, err := s.store.ArtifactPath(p.ID, rel)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if err := os.MkdirAll(filepath.Dir(dstAbs), 0o755); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	tmpAbs := dstAbs + ".tmp"
	if err := os.WriteFile(tmpAbs, raw, 0o644); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if err := fsatomic.Replace(tmpAbs, dstAbs); err != nil {
		_ = os.Remove(tmpAbs)
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"kind":   kind,
		"sha256": hex.EncodeToString(sum[:]),
		"path":   dstRel,
		"url":    "/artifacts/" + p.ID + "/" + dstRel,
		"bytes":  len(raw),
	})
}

func (s *Server) openRecordStore() (*RecordStore, error) {
	return OpenRecordStore(filepath.Join(s.store.Root(), "overgodb"))
}

func (s *Server) handleCommitOvergoDBRecord(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	rs, err := s.openRecordStore()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rs.Close()
	receipt, err := rs.CommitProject(r.Context(), p)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, receipt)
}

func (s *Server) handleLoadOvergoDBRecord(w http.ResponseWriter, r *http.Request) {
	rs, err := s.openRecordStore()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rs.Close()
	p, snapID, err := rs.LoadProject(r.Context(), r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"snapshot_id": snapID.String(),
		"project":     p,
	})
}

func (s *Server) handleRestoreOvergoDBRecord(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	var body struct {
		SnapshotID string `json:"snapshot_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil || strings.TrimSpace(body.SnapshotID) == "" {
		writeErr(w, http.StatusBadRequest, "snapshot_id is required")
		return
	}
	targetID, err := artifact.ParseID(strings.TrimSpace(body.SnapshotID))
	if err != nil {
		writeErr(w, http.StatusBadRequest, "invalid snapshot_id: "+err.Error())
		return
	}
	rs, err := s.openRecordStore()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rs.Close()
	restored, err := rs.RestoreSnapshot(r.Context(), r.PathValue("id"), targetID)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if err := s.store.Save(restored); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"snapshot_id": targetID.String(),
		"project":     restored,
	})
}

func (s *Server) handleHCSCapabilities(w http.ResponseWriter, r *http.Request) {
	baseURL := strings.TrimSpace(r.URL.Query().Get("url"))
	if baseURL == "" {
		baseURL = s.defaultCfg.ComfyURL
	}
	if baseURL == "" {
		writeErr(w, http.StatusBadRequest, "HCS worker url is required")
		return
	}
	client := h3.NewHCSClient(baseURL)
	caps, err := client.Capabilities(r.Context())
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, caps)
}

func (s *Server) handleHCSAction(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	var body struct {
		URL            string         `json:"url"`
		Action         string         `json:"action"`
		ProjectID      string         `json:"project_id"`
		JobID          string         `json:"job_id"`
		ArtifactID     string         `json:"artifact_id"`
		Box            string         `json:"box"`
		LocalPath      string         `json:"local_path"`
		Kind           string         `json:"kind"`
		Reason         string         `json:"reason"`
		IdempotencyKey string         `json:"idempotency_key"`
		Payload        map[string]any `json:"payload"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	baseURL := nonEmpty(body.URL, s.defaultCfg.ComfyURL)
	if baseURL == "" {
		writeErr(w, http.StatusBadRequest, "HCS worker url is required")
		return
	}
	c := h3.NewHCSClient(baseURL)
	ctx := r.Context()
	var (
		res map[string]any
		err error
	)
	switch strings.ToLower(strings.TrimSpace(body.Action)) {
	case "upload_asset":
		res, err = c.UploadAsset(ctx, body.LocalPath, body.Kind)
	case "create_project":
		res, err = c.CreateProject(ctx, body.Payload, body.IdempotencyKey)
	case "get_project":
		res, err = c.GetProject(ctx, body.ProjectID)
	case "update_project":
		res, err = c.UpdateProject(ctx, body.ProjectID, body.Payload)
	case "plan_project":
		res, err = c.PlanProject(ctx, body.ProjectID, body.Payload)
	case "create_job":
		res, err = c.CreateJob(ctx, body.ProjectID, body.Payload, body.IdempotencyKey)
	case "get_job":
		res, err = c.GetJob(ctx, body.JobID)
	case "resume_job":
		res, err = c.ResumeJob(ctx, body.JobID)
	case "cancel_job":
		res, err = c.CancelJob(ctx, body.JobID)
	case "abandon_job":
		res, err = c.AbandonJob(ctx, body.JobID, body.Reason)
	case "list_takes":
		res, err = c.ListTakes(ctx, body.ProjectID, body.Box)
	case "use_take":
		res, err = c.UseTake(ctx, body.ProjectID, body.Payload)
	case "download_artifact":
		raw, dlErr := c.DownloadArtifact(ctx, body.ArtifactID)
		if dlErr != nil {
			writeErr(w, http.StatusBadGateway, dlErr.Error())
			return
		}
		sum := sha256.Sum256(raw)
		writeJSON(w, http.StatusOK, map[string]any{
			"artifact_id": body.ArtifactID,
			"bytes":       len(raw),
			"sha256":      hex.EncodeToString(sum[:]),
		})
		return
	default:
		writeErr(w, http.StatusBadRequest, "unsupported HCS action: "+body.Action)
		return
	}
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func discardShotTakeInStore(store *Store, projectID, shotID, attemptID string, expectedRev int) (*Project, error) {
	p, err := store.Load(projectID)
	if err != nil {
		return nil, err
	}
	if err := CheckExpectedRevision(p, expectedRev); err != nil {
		return nil, err
	}
	sh, _ := findShotAndScene(p, shotID)
	if sh == nil {
		return nil, fmt.Errorf("shot not found: %s", shotID)
	}
	targetID := strings.TrimSpace(attemptID)
	if targetID == "" {
		return nil, fmt.Errorf("attempt_id is required")
	}
	if len(sh.Attempts) <= 1 {
		return nil, fmt.Errorf("cannot discard the only remaining take on a shot")
	}
	filtered := make([]ShotAttempt, 0, len(sh.Attempts)-1)
	found := false
	for _, a := range sh.Attempts {
		if a.ID == targetID {
			found = true
			continue
		}
		filtered = append(filtered, a)
	}
	if !found {
		return nil, fmt.Errorf("attempt not found: %s", targetID)
	}
	sh.Attempts = filtered
	if sh.SelectedAttemptID == targetID {
		sh.SelectedAttemptID = sh.Attempts[len(sh.Attempts)-1].ID
	}
	p.Revision++
	RecomputeStaleness(p)
	if err := store.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}

// handleDiscardShotTake removes a non-approved candidate take from a shot's Attempts list
// (refusing to delete the sole remaining take) and recomputes downstream continue staleness.
func (s *Server) handleDiscardShotTake(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	var req struct {
		ExpectedRevision int    `json:"expected_revision,omitempty"`
		AttemptID        string `json:"attempt_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	p, err := discardShotTakeInStore(s.store, r.PathValue("id"), r.PathValue("shotId"), req.AttemptID, req.ExpectedRevision)
	if err != nil {
		switch {
		case strings.Contains(err.Error(), ErrRevisionConflict.Error()):
			writeErr(w, http.StatusConflict, err.Error())
		case strings.Contains(err.Error(), "not found"):
			writeErr(w, http.StatusNotFound, err.Error())
		default:
			writeErr(w, http.StatusBadRequest, err.Error())
		}
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func reorderSceneShotsInStore(store *Store, projectID, sceneID string, shotIDs []string, expectedRev int) (*Project, error) {
	p, err := store.Load(projectID)
	if err != nil {
		return nil, err
	}
	if err := CheckExpectedRevision(p, expectedRev); err != nil {
		return nil, err
	}
	var targetScene *Scene
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			if p.Chapters[ci].Scenes[si].ID == sceneID {
				targetScene = &p.Chapters[ci].Scenes[si]
				break
			}
		}
		if targetScene != nil {
			break
		}
	}
	if targetScene == nil {
		return nil, fmt.Errorf("scene not found: %s", sceneID)
	}
	if len(shotIDs) != len(targetScene.Shots) {
		return nil, fmt.Errorf("shot_ids must contain every shot in the scene exactly once")
	}
	byID := make(map[string]Shot, len(targetScene.Shots))
	for _, sh := range targetScene.Shots {
		byID[sh.ID] = sh
	}
	seen := make(map[string]bool, len(shotIDs))
	reordered := make([]Shot, 0, len(shotIDs))
	for _, id := range shotIDs {
		if seen[id] {
			return nil, fmt.Errorf("duplicate shot id in reorder: %s", id)
		}
		sh, ok := byID[id]
		if !ok {
			return nil, fmt.Errorf("unknown shot id for scene: %s", id)
		}
		seen[id] = true
		reordered = append(reordered, sh)
	}
	for i := range reordered {
		if i == 0 && reordered[i].Mode == "continue" {
			reordered[i].ParentShotID = ""
		} else if i > 0 && (reordered[i].Mode == "continue" || reordered[i].TransitionIn == "continuous_latent") {
			reordered[i].ParentShotID = reordered[i-1].ID
		}
	}
	targetScene.Shots = reordered
	p.Revision++
	RecomputeStaleness(p)
	if err := store.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}

// handleReorderSceneShots validates a strict permutation of shot IDs within one scene,
// reorders them in place, updates continue parent links, and recomputes downstream staleness.
func (s *Server) handleReorderSceneShots(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	var req struct {
		ExpectedRevision int      `json:"expected_revision,omitempty"`
		ShotIDs          []string `json:"shot_ids"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	p, err := reorderSceneShotsInStore(s.store, r.PathValue("id"), r.PathValue("sceneId"), req.ShotIDs, req.ExpectedRevision)
	if err != nil {
		switch {
		case strings.Contains(err.Error(), ErrRevisionConflict.Error()):
			writeErr(w, http.StatusConflict, err.Error())
		case strings.Contains(err.Error(), "not found"):
			writeErr(w, http.StatusNotFound, err.Error())
		default:
			writeErr(w, http.StatusBadRequest, err.Error())
		}
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleRankShotTakes(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	rep, err := RankShotTakes(r.Context(), s.store, r.PathValue("id"), r.PathValue("shotId"))
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

func (s *Server) handleExportProjectInterchange(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	var req struct {
		Format string `json:"format"`
		OutDir string `json:"out_dir,omitempty"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	rep, err := ExportProjectInterchange(s.store, r.PathValue("id"), req.OutDir, req.Format)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

func (s *Server) handleBuildDailies(w http.ResponseWriter, r *http.Request) {
	if !isLocalOriginAllowed(r.Header.Get("Origin")) {
		writeErr(w, http.StatusForbidden, "origin not allowed")
		return
	}
	var req struct {
		TitlePreset     string `json:"title_preset,omitempty"`
		MaxTakesPerShot int    `json:"max_takes_per_shot,omitempty"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	rep, err := BuildDailiesReel(r.Context(), s.store, r.PathValue("id"), DailiesOptions{
		TitlePreset:     req.TitlePreset,
		MaxTakesPerShot: req.MaxTakesPerShot,
	})
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, rep)
}
