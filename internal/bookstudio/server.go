package bookstudio

import (
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/bookstudio/action3d"
	"overgo/internal/bookstudio/director"
	"overgo/internal/bookstudio/drama3"
	"overgo/internal/bookstudio/h3"
	"overgo/internal/bookstudio/lowvram"
)

//go:embed ui/*
var uiFS embed.FS

// Server exposes the BookStudio REST API, SSE stream, artifact files, and embedded HTML GUI.
type Server struct {
	store      *Store
	runner     *Runner
	defaultCfg ProjectConfig
	gpu        GPUProbe
	mux        *http.ServeMux
}

// NewServer constructs an HTTP handler for BookStudio.
func NewServer(store *Store, runner *Runner, defaultCfg ProjectConfig) *Server {
	s := &Server{
		store:      store,
		runner:     runner,
		defaultCfg: defaultCfg,
		gpu:        ProbeLocalGPU(),
		mux:        http.NewServeMux(),
	}
	if s.gpu.Available && defaultCfg.VRAMBudgetGB <= 0 {
		s.defaultCfg.VRAMBudgetGB = s.gpu.TotalGB
		s.defaultCfg.GPUName = s.gpu.Name
		s.defaultCfg.ComputeCap = s.gpu.ComputeCap
	}
	s.routes()
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

func (s *Server) routes() {
	s.mux.HandleFunc("GET /api/health", s.handleHealth)
	s.mux.HandleFunc("GET /api/catalog", s.handleCatalog)
	s.mux.HandleFunc("GET /api/examples", s.handleExamples)
	s.mux.HandleFunc("GET /api/overgo/probe", s.handleOvergoProbe)
	s.mux.HandleFunc("GET /api/h3/inspect", s.handleH3Inspect)
	s.mux.HandleFunc("GET /api/h3/scan", s.handleH3Scan)
	s.mux.HandleFunc("GET /api/h3/worker-ping", s.handleH3WorkerPing)
	s.mux.HandleFunc("GET /api/hcs/capabilities", s.handleHCSCapabilities)
	s.mux.HandleFunc("POST /api/hcs/action", s.handleHCSAction)
	s.mux.HandleFunc("GET /api/drama3/profile", s.handleDrama3Profile)
	s.mux.HandleFunc("GET /api/drama3/inspect", s.handleDrama3Inspect)
	s.mux.HandleFunc("POST /api/drama3/speak", s.handleDrama3Speak)
	s.mux.HandleFunc("GET /api/lowvram/schedules", s.handleLowVRAMSchedules)
	s.mux.HandleFunc("POST /api/vram-plan", s.handleVRAMPlan)
	s.mux.HandleFunc("GET /api/projects", s.handleListProjects)
	s.mux.HandleFunc("POST /api/projects", s.handleCreateProject)
	s.mux.HandleFunc("GET /api/projects/{id}", s.handleGetProject)
	s.mux.HandleFunc("PATCH /api/projects/{id}/config", s.handleUpdateConfig)
	s.mux.HandleFunc("POST /api/projects/{id}/run", s.handleRunProject)
	s.mux.HandleFunc("POST /api/projects/{id}/pause", s.handlePauseProject)
	s.mux.HandleFunc("POST /api/projects/{id}/backup", s.handleBackupProject)
	s.mux.HandleFunc("POST /api/projects/{id}/export", s.handleExportProject)
	s.mux.HandleFunc("GET /api/projects/{id}/continuity", s.handleContinuityAudit)
	s.mux.HandleFunc("GET /api/projects/{id}/pre-render-gate", s.handlePreRenderGate)
	s.mux.HandleFunc("POST /api/projects/{id}/table-read", s.handleTableRead)
	s.mux.HandleFunc("POST /api/projects/{id}/compile-clips", s.handleCompileClips)
	s.mux.HandleFunc("POST /api/projects/{id}/import-screenplan", s.handleImportScreenplan)
	s.mux.HandleFunc("POST /api/projects/{id}/script-auto-repair", s.handleAutoRepairScript)
	s.mux.HandleFunc("POST /api/projects/{id}/checkpoints", s.handleCreateCheckpoint)
	s.mux.HandleFunc("POST /api/projects/{id}/checkpoints/{ckptId}/restore", s.handleRestoreCheckpoint)
	s.mux.HandleFunc("POST /api/projects/{id}/records/commit", s.handleCommitOvergoDBRecord)
	s.mux.HandleFunc("GET /api/projects/{id}/records", s.handleLoadOvergoDBRecord)
	s.mux.HandleFunc("POST /api/projects/{id}/records/restore", s.handleRestoreOvergoDBRecord)
	s.mux.HandleFunc("POST /api/projects/{id}/export-draft", s.handleExportDraft)
	s.mux.HandleFunc("POST /api/projects/{id}/export-nle", s.handleExportProjectInterchange)
	s.mux.HandleFunc("POST /api/projects/{id}/dailies", s.handleBuildDailies)
	s.mux.HandleFunc("POST /api/projects/{id}/share-teaser", s.handleExportShareTeaser)
	s.mux.HandleFunc("POST /api/projects/{id}/assets/upload", s.handleUploadMediaAsset)
	s.mux.HandleFunc("GET /api/projects/{id}/shots/{shotId}/assets", s.handleShotAssets)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/preview", s.handleShotPreview)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/rank-takes", s.handleRankShotTakes)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/split", s.handleSplitShot)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/prompt-assist", s.handlePromptAssist)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/audio-patch", s.handleAudioPatch)
	s.mux.HandleFunc("PUT /api/projects/{id}/shots/{shotId}/nle", s.handleUpdateShotNLE)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/script-edit", s.handleEditShotScript)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/fix-frame", s.handleFixShotFrame)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/repair-range", s.handleRepairShotRange)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/select-take", s.handleSelectShotTake)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/discard-take", s.handleDiscardShotTake)
	s.mux.HandleFunc("POST /api/projects/{id}/scenes/{sceneId}/reorder-shots", s.handleReorderSceneShots)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/review", s.handleReviewShot)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/direct", s.handleDirectShot)
	s.mux.HandleFunc("PUT /api/projects/{id}/shots/{shotId}/blocking", s.handleUpdateBlocking)
	s.mux.HandleFunc("GET /api/projects/{id}/shots/{shotId}/yedp", s.handleExportYedp)
	s.mux.HandleFunc("POST /api/projects/{id}/shots/{shotId}/regenerate", s.handleRegenerateShot)
	s.mux.HandleFunc("PATCH /api/projects/{id}/shots/{shotId}", s.handleUpdateShot)
	s.mux.HandleFunc("PATCH /api/projects/{id}/characters/{charId}", s.handleUpdateCharacter)
	s.mux.HandleFunc("GET /api/projects/{id}/events", s.handleEventsSSE)
	s.mux.HandleFunc("GET /artifacts/{id}/{path...}", s.handleArtifact)

	sub, _ := fs.Sub(uiFS, "ui")
	fileServer := http.FileServer(http.FS(sub))
	s.mux.Handle("/", fileServer)
}

func (s *Server) handleExportYedp(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	shotID := r.PathValue("shotId")
	sh, sc := findShotAndScene(p, shotID)
	if sh == nil {
		writeErr(w, http.StatusNotFound, "shot not found")
		return
	}
	var issues []DirectionIssue
	if sc != nil && sc.SetLayout != nil && sh.Direction != nil {
		_, issues = CompileSceneDirection(p, sc)
	}
	if sh.StageBlocking == nil {
		sh.StageBlocking = buildShotStageBlocking(p, sh, nil)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"yedp":   action3d.ExportYedpPayload(sh.StageBlocking, nil),
		"issues": issues,
	})
}

func (s *Server) handleContinuityAudit(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, ValidateScreenplayContinuity(p))
}

func (s *Server) handleAutoRepairScript(w http.ResponseWriter, r *http.Request) {
	p, res, err := s.runner.AutoRepairScriptContinuity(r.Context(), r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"project": p,
		"repair":  res,
	})
}

func (s *Server) handleEditShotScript(w http.ResponseWriter, r *http.Request) {
	var patch ScriptEditPatch
	if err := json.NewDecoder(r.Body).Decode(&patch); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid script edit JSON: "+err.Error())
		return
	}
	p, rep, err := s.runner.EditShotScript(r.Context(), r.PathValue("id"), r.PathValue("shotId"), patch)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"project":    p,
		"continuity": rep,
	})
}

func (s *Server) handleFixShotFrame(w http.ResponseWriter, r *http.Request) {
	var req struct {
		TimeSec     float64 `json:"time_sec"`
		Instruction string  `json:"instruction"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid fix-frame JSON: "+err.Error())
		return
	}
	p, ff, err := s.runner.FixShotFrame(r.Context(), r.PathValue("id"), r.PathValue("shotId"), req.TimeSec, req.Instruction)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"project":   p,
		"fix_frame": ff,
	})
}

func (s *Server) handleRepairShotRange(w http.ResponseWriter, r *http.Request) {
	var req RangeRepairRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid range-repair JSON: "+err.Error())
		return
	}
	p, att, plan, err := s.runner.RepairShotRange(r.Context(), r.PathValue("id"), r.PathValue("shotId"), req)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"project": p,
		"attempt": att,
		"plan":    plan,
	})
}

func (s *Server) handleSelectShotTake(w http.ResponseWriter, r *http.Request) {
	var req struct {
		AttemptID string `json:"attempt_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || strings.TrimSpace(req.AttemptID) == "" {
		writeErr(w, http.StatusBadRequest, "attempt_id is required")
		return
	}
	p, err := s.runner.SelectShotTake(r.PathValue("id"), r.PathValue("shotId"), req.AttemptID)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":          true,
		"store_root":  s.store.Root(),
		"gpu":         s.gpu,
		"default_cfg": s.defaultCfg,
	})
}

func (s *Server) handleCatalog(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"stages":         AllStages,
		"engines":        []VideoEngine{EngineMiniMaxH3Ref2VA, EngineMiniMaxH3FL2VA, EngineOvergoWan},
		"loras":          BuiltinH3LoRACatalog(),
		"flavour_skills": director.BuiltinFlavourSkills(),
		"gpu":            s.gpu,
	})
}

func (s *Server) handleExamples(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"examples": BuiltinExamples()})
}

func (s *Server) handleOvergoProbe(w http.ResponseWriter, r *http.Request) {
	targetURL := nonEmpty(r.URL.Query().Get("url"), s.defaultCfg.OvergoURL)
	apiKey := r.URL.Query().Get("key")
	client := NewOvergoClient()
	writeJSON(w, http.StatusOK, client.Probe(r.Context(), targetURL, apiKey))
}

func (s *Server) handleDrama3Profile(w http.ResponseWriter, r *http.Request) {
	vramGB := s.defaultCfg.VRAMBudgetGB
	if raw := strings.TrimSpace(r.URL.Query().Get("vram_gb")); raw != "" {
		if parsed, err := strconv.ParseFloat(raw, 64); err == nil && parsed > 0 {
			vramGB = parsed
		}
	}
	prof := drama3.SelectQuantProfile(vramGB)
	expertMiB := (prof.BackboneGB * 0.80 * 1024.0) / float64(40*prof.Experts)
	scaling := lowvram.DeriveMoEScalingPlan(vramGB, prof.MMProjGB+prof.BackboneGB*0.20, 40, prof.Experts, expertMiB, 11.48)
	writeJSON(w, http.StatusOK, map[string]any{
		"profile":     prof,
		"moe_scaling": scaling,
	})
}

func (s *Server) handleDrama3Inspect(w http.ResponseWriter, r *http.Request) {
	back := strings.TrimSpace(r.URL.Query().Get("backbone"))
	mm := strings.TrimSpace(r.URL.Query().Get("mmproj"))
	if back == "" && mm == "" {
		back, mm = drama3.DiscoverLocalDrama3()
	}
	if back == "" && mm == "" {
		writeErr(w, http.StatusBadRequest, "backbone or mmproj query parameter is required (and none found locally)")
		return
	}
	rep, err := drama3.InspectGGUF(back, mm)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

func (s *Server) handleDrama3Speak(w http.ResponseWriter, r *http.Request) {
	var req struct {
		MMProj    string               `json:"mmproj,omitempty"`
		Turns     []drama3.SpeakerTurn `json:"turns"`
		MaxFrames int                  `json:"max_frames,omitempty"`
		ReturnWAV bool                 `json:"return_wav,omitempty"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	mm := strings.TrimSpace(req.MMProj)
	if mm == "" {
		_, mm = drama3.DiscoverLocalDrama3()
	}
	if mm == "" {
		writeErr(w, http.StatusBadRequest, "no mmproj-drama3-*.gguf found locally; pass mmproj path or run colab/download_models.sh drama3-2bpw")
		return
	}
	synth := drama3.NewSynthesizer(mm, drama3.ProsodyBackboneDriver{})
	res, err := synth.SynthesizeTurns(r.Context(), req.Turns, req.MaxFrames)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if req.ReturnWAV {
		w.Header().Set("Content-Type", "audio/wav")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(res.WAVBytes)
		return
	}
	summary, _ := res.MarshalSummary()
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(summary)
}

func (s *Server) handleLowVRAMSchedules(w http.ResponseWriter, r *http.Request) {
	vramGB := s.defaultCfg.VRAMBudgetGB
	if raw := strings.TrimSpace(r.URL.Query().Get("vram_gb")); raw != "" {
		if parsed, err := strconv.ParseFloat(raw, 64); err == nil && parsed > 0 {
			vramGB = parsed
		}
	}
	var schedules []lowvram.DiTExecutionSchedule
	for _, prof := range lowvram.BuiltinDiTProfiles() {
		schedules = append(schedules, lowvram.ScheduleDiT(prof, vramGB, 81, 480, 832, 11.48))
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"vram_budget_gb": vramGB,
		"schedules":      schedules,
	})
}

func (s *Server) handleH3Inspect(w http.ResponseWriter, r *http.Request) {
	path := strings.TrimSpace(r.URL.Query().Get("path"))
	if path == "" {
		writeErr(w, http.StatusBadRequest, "path query parameter is required")
		return
	}
	rep, err := h3.InspectSafetensors(path)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	resp := map[string]any{"report": rep}
	if rep.TransformerBlocks > 0 && rep.AvgBlockBytes > 0 {
		vramGB := s.defaultCfg.VRAMBudgetGB
		if raw := r.URL.Query().Get("vram_gb"); raw != "" {
			if parsed, err := strconv.ParseFloat(raw, 64); err == nil && parsed > 0 {
				vramGB = parsed
			}
		}
		budgetBytes := int64(vramGB * 0.65 * (1 << 30))
		if sp, err := lowvram.DeriveStreamPlan(rep.TransformerBlocks, rep.AvgBlockBytes, budgetBytes); err == nil {
			resp["stream_plan"] = sp
		}
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleH3Scan(w http.ResponseWriter, r *http.Request) {
	var dirs []string
	if custom := strings.TrimSpace(r.URL.Query().Get("dir")); custom != "" {
		dirs = append(dirs, custom)
	}
	if root := os.Getenv("OVERGO_DATA_ROOT"); root != "" {
		dirs = append(dirs, filepath.Join(root, "models"), filepath.Join(root, "loras"))
	}
	inv := h3.ScanSafetensorsDirs(dirs...)
	writeJSON(w, http.StatusOK, inv)
}

func (s *Server) handleH3WorkerPing(w http.ResponseWriter, r *http.Request) {
	u := nonEmpty(r.URL.Query().Get("url"), s.defaultCfg.ComfyURL)
	ok := h3.NewComfyWorker(u).Ping(r.Context())
	writeJSON(w, http.StatusOK, map[string]any{"url": u, "reachable": ok})
}

func (s *Server) handleVRAMPlan(w http.ResponseWriter, r *http.Request) {
	cfg := s.defaultCfg
	if err := json.NewDecoder(r.Body).Decode(&cfg); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, DeriveVRAMPlan(cfg))
}

func (s *Server) handleListProjects(w http.ResponseWriter, r *http.Request) {
	projects, err := s.store.List()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if projects == nil {
		projects = []*Project{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"projects": projects})
}

func (s *Server) handleCreateProject(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Title    string         `json:"title"`
		BookText string         `json:"book_text"`
		Config   *ProjectConfig `json:"config"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	cfg := s.defaultCfg
	if req.Config != nil {
		cfg = *req.Config
	}
	p, err := s.store.Create(req.Title, req.BookText, cfg)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, p)
}

func (s *Server) handleGetProject(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleUpdateConfig(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var cfg ProjectConfig
	if err := json.NewDecoder(r.Body).Decode(&cfg); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	p.Config = cfg
	p.VRAMPlan = DeriveVRAMPlan(cfg)
	if err := s.store.Save(p); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleRunProject(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Stage Stage `json:"stage"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	id := r.PathValue("id")
	if err := s.runner.RunAsync(id, req.Stage); err != nil {
		writeErr(w, http.StatusConflict, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, map[string]any{"status": "started", "project_id": id, "start_stage": req.Stage})
}

func (s *Server) handlePauseProject(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	paused := s.runner.Pause(id)
	writeJSON(w, http.StatusOK, map[string]any{"paused": paused, "project_id": id})
}

func (s *Server) handleBackupProject(w http.ResponseWriter, r *http.Request) {
	var req struct {
		TargetDir string `json:"target_dir"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if strings.TrimSpace(req.TargetDir) == "" {
		req.TargetDir = os.Getenv("BOOKSTUDIO_BACKUP_DIR")
	}
	n, err := s.store.BackupTo(r.PathValue("id"), req.TargetDir)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"copied_files": n, "target_dir": req.TargetDir})
}

func (s *Server) handleExportProject(w http.ResponseWriter, r *http.Request) {
	var req struct {
		WorkspaceDir string `json:"workspace_dir"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	if strings.TrimSpace(req.WorkspaceDir) == "" {
		req.WorkspaceDir, _ = os.Getwd()
	}
	rep, err := s.store.ExportToWorkspace(r.PathValue("id"), req.WorkspaceDir)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

func (s *Server) handleReviewShot(w http.ResponseWriter, r *http.Request) {
	p, err := s.runner.ReviewShot(r.Context(), r.PathValue("id"), r.PathValue("shotId"))
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleDirectShot(w http.ResponseWriter, r *http.Request) {
	p, err := s.runner.DirectShot(r.Context(), r.PathValue("id"), r.PathValue("shotId"))
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleUpdateBlocking(w http.ResponseWriter, r *http.Request) {
	var scene action3d.StageScene
	if err := json.NewDecoder(r.Body).Decode(&scene); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid 3D blocking JSON: "+err.Error())
		return
	}
	p, err := s.runner.UpdateShotBlocking(r.Context(), r.PathValue("id"), r.PathValue("shotId"), &scene)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleRegenerateShot(w http.ResponseWriter, r *http.Request) {
	var req struct {
		EditInstruction string `json:"edit_instruction"`
		Seed            int64  `json:"seed"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	p, err := s.runner.RegenerateShot(r.Context(), r.PathValue("id"), r.PathValue("shotId"), req.EditInstruction, req.Seed)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleUpdateShot(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var req struct {
		Locked            *bool   `json:"locked"`
		VisualPrompt      *string `json:"visual_prompt"`
		DialogText        *string `json:"dialog_text"`
		Camera            *string `json:"camera"`
		SelectedAttemptID *string `json:"selected_attempt_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	sh, _ := findShotAndParentTail(p, r.PathValue("shotId"))
	if sh == nil {
		writeErr(w, http.StatusNotFound, "shot not found")
		return
	}
	if req.Locked != nil {
		sh.Locked = *req.Locked
	}
	if req.VisualPrompt != nil {
		sh.VisualPrompt = *req.VisualPrompt
	}
	if req.DialogText != nil {
		sh.DialogText = *req.DialogText
	}
	if req.Camera != nil {
		sh.Camera = *req.Camera
	}
	if req.SelectedAttemptID != nil {
		sh.SelectedAttemptID = *req.SelectedAttemptID
	}
	RecomputeStaleness(p)
	if err := s.store.Save(p); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleUpdateCharacter(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var req struct {
		Name         *string `json:"name"`
		VisualPrompt *string `json:"visual_prompt"`
		VoiceProfile *string `json:"voice_profile"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	found := false
	for i := range p.Characters {
		if p.Characters[i].ID == r.PathValue("charId") {
			if req.Name != nil && strings.TrimSpace(*req.Name) != "" {
				p.Characters[i].Name = strings.TrimSpace(*req.Name)
			}
			if req.VisualPrompt != nil {
				p.Characters[i].VisualPrompt = *req.VisualPrompt
			}
			if req.VoiceProfile != nil {
				p.Characters[i].VoiceProfile = *req.VoiceProfile
			}
			found = true
			break
		}
	}
	if !found {
		writeErr(w, http.StatusNotFound, "character not found")
		return
	}
	assignReferenceLines(p)
	if err := s.store.Save(p); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleImportScreenplan(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var req struct {
		ExampleID  string            `json:"example_id"`
		Screenplan *ScreenPlanResult `json:"screenplan"`
		AutoRepair bool              `json:"auto_repair"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	res := req.Screenplan
	if res == nil && strings.TrimSpace(req.ExampleID) != "" {
		res, err = BuiltinScreenplan(req.ExampleID)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	if res == nil || len(res.Chapters) == 0 {
		writeErr(w, http.StatusBadRequest, "provide example_id or screenplan with chapters")
		return
	}
	p.Characters = res.Characters
	p.Locations = res.Locations
	p.Chapters = res.Chapters
	assignReferenceLines(p)
	linkContinuousFlow(r.Context(), p)
	NormalizeScreenplayAssetsAndLines(p)
	if err := s.store.Save(p); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if req.AutoRepair {
		if repaired, _, rErr := s.runner.AutoRepairScriptContinuity(r.Context(), p.ID); rErr == nil {
			p = repaired
		}
	}
	report := ValidateScreenplayContinuity(p)
	if p.StageStatus == nil {
		p.StageStatus = map[Stage]StageSummary{}
	}
	ss := p.StageStatus[StageScreenPlan]
	ss.Status = StatusCompleted
	ss.Total = 1
	ss.Completed = 1
	ss.Note = fmt.Sprintf("imported %d chapters, %d shots, %d characters (continuity issues: %d)",
		len(p.Chapters), countShots(p), len(p.Characters), len(report.Issues))
	p.StageStatus[StageScreenPlan] = ss
	if err := s.store.Save(p); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"project":    p,
		"continuity": report,
	})
}

func (s *Server) handleTableRead(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	rep := RunTableRead(p)
	_ = s.store.Save(p)
	writeJSON(w, http.StatusOK, rep)
}

func (s *Server) handleCompileClips(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var req struct {
		VRAMBudgetGB             float64 `json:"vram_budget_gb,omitempty"`
		ContinuationOverlapRatio float64 `json:"continuation_overlap_ratio,omitempty"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	if req.VRAMBudgetGB > 0 {
		p.Config.VRAMBudgetGB = req.VRAMBudgetGB
	}
	if req.ContinuationOverlapRatio > 0 {
		p.Config.ContinuationOverlapRatio = req.ContinuationOverlapRatio
	}
	compileRep := CompileContinuousScenesToClips(p)
	tableRead := RunTableRead(p)
	if err := s.store.Save(p); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"project":    p,
		"compile":    compileRep,
		"table_read": tableRead,
	})
}

func (s *Server) handleShotAssets(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	NormalizeScreenplayAssetsAndLines(p)
	sh, sc := findShotAndScene(p, r.PathValue("shotId"))
	if sh == nil || sc == nil {
		writeErr(w, http.StatusNotFound, "shot not found")
		return
	}
	writeJSON(w, http.StatusOK, ResolveShotAssets(p, sc, sh))
}

func (s *Server) handleSplitShot(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var req struct {
		ExpectedRevision int     `json:"expected_revision,omitempty"`
		MaxSeconds       float64 `json:"max_seconds,omitempty"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	NormalizeScreenplayAssetsAndLines(p)
	if err := CheckExpectedRevision(p, req.ExpectedRevision); err != nil {
		writeErr(w, http.StatusConflict, err.Error())
		return
	}
	split, err := SplitOversizedShot(p, r.PathValue("shotId"), req.MaxSeconds)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := s.store.Save(p); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"split": split, "project": p})
}

func (s *Server) handlePromptAssist(w http.ResponseWriter, r *http.Request) {
	var req PromptAssistRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	p, res, err := s.runner.AssistShotPrompt(r.Context(), r.PathValue("id"), r.PathValue("shotId"), req)
	if err != nil {
		if strings.Contains(err.Error(), ErrRevisionConflict.Error()) {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"project": p, "assist": res})
}

func (s *Server) handleAudioPatch(w http.ResponseWriter, r *http.Request) {
	var req AudioPatchRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	p, patch, err := s.runner.PatchShotAudioCPU(r.Context(), r.PathValue("id"), r.PathValue("shotId"), req)
	if err != nil {
		if strings.Contains(err.Error(), ErrRevisionConflict.Error()) {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"project": p, "patch": patch})
}

func (s *Server) handleUpdateShotNLE(w http.ResponseWriter, r *http.Request) {
	var req struct {
		ExpectedRevision int     `json:"expected_revision,omitempty"`
		NLE              ShotNLE `json:"nle"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	p, err := s.runner.UpdateShotNLE(r.PathValue("id"), r.PathValue("shotId"), req.NLE, req.ExpectedRevision)
	if err != nil {
		if strings.Contains(err.Error(), ErrRevisionConflict.Error()) {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, p)
}

func (s *Server) handleCreateCheckpoint(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Label string `json:"label"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	p, ckpt, err := s.runner.CreateCheckpoint(r.PathValue("id"), req.Label)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"checkpoint": ckpt, "project": p})
}

func (s *Server) handleRestoreCheckpoint(w http.ResponseWriter, r *http.Request) {
	p, stale, err := s.runner.RestoreCheckpoint(r.PathValue("id"), r.PathValue("ckptId"))
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"project": p, "stale_shots": stale})
}

func (s *Server) handleExportDraft(w http.ResponseWriter, r *http.Request) {
	p, err := s.store.Load(r.PathValue("id"))
	if err != nil {
		writeErr(w, http.StatusNotFound, err.Error())
		return
	}
	var items []ShotTimelineItem
	fpsF := float64(maxInt(1, p.Config.FPS))
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				att := selectedAttempt(sh)
				if att == nil || att.VideoPath == "" {
					continue
				}
				trimStart, trimEnd := 0.0, 0.0
				if sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent") && att.GuideOverlapFrames > 0 {
					trimStart += float64(att.GuideOverlapFrames) / fpsF
				}
				if sh.NLE != nil {
					trimStart += float64(sh.NLE.TrimInFrames) / fpsF
					trimEnd = float64(sh.NLE.TrimOutFrames) / fpsF
				}
				items = append(items, ShotTimelineItem{
					ShotID:       sh.ID,
					VideoAbs:     filepath.Join(s.store.ProjectDir(p.ID), filepath.FromSlash(att.VideoPath)),
					DialogText:   sh.DialogText,
					DurationSec:  sh.TargetSeconds,
					TrimStartSec: trimStart,
					TrimEndSec:   trimEnd,
				})
			}
		}
	}
	draftRel := "composite/draft_cut.mp4"
	srtRel := "composite/draft_subtitles.srt"
	draftAbs := filepath.Join(s.store.ProjectDir(p.ID), filepath.FromSlash(draftRel))
	srtAbs := filepath.Join(s.store.ProjectDir(p.ID), filepath.FromSlash(srtRel))
	ffmpegPath, lookErr := LookTool("ffmpeg")
	if lookErr != nil {
		writeErr(w, http.StatusServiceUnavailable, "ffmpeg not found")
		return
	}
	if err := CompositeDraftPacketCopy(r.Context(), ffmpegPath, filepath.Join(s.store.ProjectDir(p.ID), "composite", "draft_work"), items, draftAbs, srtAbs); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	p.DraftPath = draftRel
	_ = s.store.Save(p)
	writeJSON(w, http.StatusOK, map[string]any{"draft_path": draftRel, "subtitles_path": srtRel, "clips": len(items)})
}

func (s *Server) handleEventsSSE(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeErr(w, http.StatusInternalServerError, "streaming unsupported")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	ch, unsub := s.runner.Subscribe(r.PathValue("id"))
	defer unsub()

	fmt.Fprintf(w, "event: ready\ndata: {\"ok\":true}\n\n")
	flusher.Flush()

	for {
		select {
		case <-r.Context().Done():
			return
		case ev, ok := <-ch:
			if !ok {
				return
			}
			b, _ := json.Marshal(ev)
			fmt.Fprintf(w, "event: progress\ndata: %s\n\n", b)
			flusher.Flush()
		}
	}
}

func (s *Server) handleArtifact(w http.ResponseWriter, r *http.Request) {
	id := sanitizeID(r.PathValue("id"))
	rel := filepath.ToSlash(filepath.Clean(r.PathValue("path")))
	if strings.HasPrefix(rel, "../") || strings.HasPrefix(rel, "/") {
		writeErr(w, http.StatusBadRequest, "invalid artifact path")
		return
	}
	full := filepath.Join(s.store.ProjectDir(id), filepath.FromSlash(rel))
	http.ServeFile(w, r, full)
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
