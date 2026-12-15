package bookstudio

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// MCPServer exposes BookStudio's core production, gating, take-ranking, NLE interchange,
// dailies, and cinema-compositing operations over standard MCP JSON-RPC 2.0 stdio so
// coding agents (Claude Code, Codex, T3, Hermes) can drive BookStudio natively.
type MCPServer struct {
	store  *Store
	runner *Runner
}

// NewMCPServer constructs a lightweight zero-dependency MCP server backed by store and runner.
func NewMCPServer(store *Store, runner *Runner) *MCPServer {
	return &MCPServer{store: store, runner: runner}
}

type mcpRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type mcpResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  any             `json:"result,omitempty"`
	Error   *mcpRPCError    `json:"error,omitempty"`
}

type mcpRPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type mcpToolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

// ServeStdio reads newline-delimited JSON-RPC 2.0 MCP requests from r and writes responses to w.
func (m *MCPServer) ServeStdio(ctx context.Context, r io.Reader, w io.Writer) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	enc := json.NewEncoder(w)
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var req mcpRequest
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			_ = enc.Encode(mcpResponse{
				JSONRPC: "2.0",
				Error:   &mcpRPCError{Code: -32700, Message: "parse error: " + err.Error()},
			})
			continue
		}
		resp, hasResp := m.HandleRequest(ctx, req)
		if hasResp {
			if err := enc.Encode(resp); err != nil {
				return err
			}
		}
	}
	return scanner.Err()
}

// HandleRequest processes a single MCP JSON-RPC 2.0 request and returns (response, shouldReply).
func (m *MCPServer) HandleRequest(ctx context.Context, req mcpRequest) (mcpResponse, bool) {
	isNotification := len(req.ID) == 0 || string(req.ID) == "null"
	switch req.Method {
	case "initialize":
		return mcpResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"protocolVersion": "2024-11-05",
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": "overgo-bookstudio", "version": "1.0.0"},
			},
		}, true
	case "notifications/initialized":
		return mcpResponse{}, false
	case "ping":
		return mcpResponse{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{}}, !isNotification
	case "tools/list":
		return mcpResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result:  map[string]any{"tools": m.ToolDefinitions()},
		}, true
	case "tools/call":
		var params struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return mcpResponse{
				JSONRPC: "2.0",
				ID:      req.ID,
				Error:   &mcpRPCError{Code: -32602, Message: "invalid tools/call params: " + err.Error()},
			}, true
		}
		res, err := m.callTool(ctx, params.Name, params.Arguments)
		if err != nil {
			return mcpResponse{
				JSONRPC: "2.0",
				ID:      req.ID,
				Result: map[string]any{
					"content": []map[string]any{{"type": "text", "text": err.Error()}},
					"isError": true,
				},
			}, true
		}
		b, _ := json.MarshalIndent(res, "", "  ")
		return mcpResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"content": []map[string]any{{"type": "text", "text": string(b)}},
				"isError": false,
			},
		}, true
	default:
		if isNotification {
			return mcpResponse{}, false
		}
		return mcpResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Error:   &mcpRPCError{Code: -32601, Message: "method not found: " + req.Method},
		}, true
	}
}

// ToolDefinitions returns the MCP tool catalog exposed by BookStudio.
func (m *MCPServer) ToolDefinitions() []mcpToolDef {
	return []mcpToolDef{
		{
			Name:        "list_projects",
			Description: "List all Overgo BookStudio projects in the data store.",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			Name:        "get_project",
			Description: "Load a BookStudio project JSON including chapters, scenes, shots, assets, and staleness state.",
			InputSchema: map[string]any{
				"type":       "object",
				"required":   []string{"project_id"},
				"properties": map[string]any{"project_id": map[string]any{"type": "string"}},
			},
		},
		{
			Name:        "pre_render_gate",
			Description: "Run the deterministic pre-GPU screenplay continuity, H3 prompt lint, subtitle safe-zone, and table-read gate.",
			InputSchema: map[string]any{
				"type":       "object",
				"required":   []string{"project_id"},
				"properties": map[string]any{"project_id": map[string]any{"type": "string"}},
			},
		},
		{
			Name:        "rank_takes",
			Description: "Score and rank all rendered takes for a shot on CPU using FFmpeg cutaway, freeze, blur, and ASR word-match telemetry.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id", "shot_id"},
				"properties": map[string]any{
					"project_id": map[string]any{"type": "string"},
					"shot_id":    map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "select_take",
			Description: "Approve a candidate take as the active selected take for a shot and propagate downstream continue staleness.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id", "shot_id", "attempt_id"},
				"properties": map[string]any{
					"project_id": map[string]any{"type": "string"},
					"shot_id":    map[string]any{"type": "string"},
					"attempt_id": map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "discard_take",
			Description: "Discard a non-approved candidate take from a shot (refuses to delete the sole remaining take).",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id", "shot_id", "attempt_id"},
				"properties": map[string]any{
					"project_id": map[string]any{"type": "string"},
					"shot_id":    map[string]any{"type": "string"},
					"attempt_id": map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "reorder_shots",
			Description: "Reorder shots within one scene using an exact permutation of shot IDs, updating continue parent links and staleness.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id", "scene_id", "shot_ids"},
				"properties": map[string]any{
					"project_id": map[string]any{"type": "string"},
					"scene_id":   map[string]any{"type": "string"},
					"shot_ids":   map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				},
			},
		},
		{
			Name:        "export_nle",
			Description: "Export the project timeline to FCPXML 1.10 (Resolve/FCP), FCP 7 XML (Premiere/Resolve), and/or CMX3600 EDL.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id"},
				"properties": map[string]any{
					"project_id": map[string]any{"type": "string"},
					"format":     map[string]any{"type": "string", "description": "all, fcpxml, fcp7xml, or edl"},
					"out_dir":    map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "build_dailies",
			Description: "Build a batch dailies review reel MP4 with slate cards and prioritized notes.md ranking flagged takes first.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id"},
				"properties": map[string]any{
					"project_id":         map[string]any{"type": "string"},
					"out_mp4":            map[string]any{"type": "string"},
					"out_notes_md":       map[string]any{"type": "string"},
					"max_takes_per_shot": map[string]any{"type": "integer"},
				},
			},
		},
		{
			Name:        "composite_cinema",
			Description: "Composite a full cinema master MP4/SRT with Opening/Act/Credits cards, 48 kHz loudnorm, ffprobe A/V parity gate, and optional GIF/WebP teasers.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id"},
				"properties": map[string]any{
					"project_id":      map[string]any{"type": "string"},
					"out_mp4":         map[string]any{"type": "string"},
					"out_srt":         map[string]any{"type": "string"},
					"display_title":   map[string]any{"type": "string"},
					"title_preset":    map[string]any{"type": "string"},
					"include_cards":   map[string]any{"type": "boolean"},
					"normalize_audio": map[string]any{"type": "boolean"},
					"teaser_gif":      map[string]any{"type": "string"},
					"teaser_webp":     map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "verify_parity",
			Description: "Verify stage-by-stage Overgo-native parity of a BookStudio project against a pinned GoldenReleaseManifest JSON.",
			InputSchema: map[string]any{
				"type":     "object",
				"required": []string{"project_id", "manifest_path"},
				"properties": map[string]any{
					"project_id":           map[string]any{"type": "string"},
					"manifest_path":        map[string]any{"type": "string"},
					"golden_root":          map[string]any{"type": "string"},
					"candidate_master_mp4": map[string]any{"type": "string"},
				},
			},
		},
	}
}

func (m *MCPServer) callTool(ctx context.Context, name string, rawArgs json.RawMessage) (any, error) {
	if len(rawArgs) == 0 {
		rawArgs = []byte("{}")
	}
	switch name {
	case "list_projects":
		return m.store.List()
	case "get_project":
		var a struct {
			ProjectID string `json:"project_id"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" {
			return nil, fmt.Errorf("project_id is required")
		}
		return m.store.Load(a.ProjectID)
	case "pre_render_gate":
		var a struct {
			ProjectID string `json:"project_id"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" {
			return nil, fmt.Errorf("project_id is required")
		}
		p, err := m.store.Load(a.ProjectID)
		if err != nil {
			return nil, err
		}
		gate, _ := RunPreRenderGate(p)
		return gate, nil
	case "rank_takes":
		var a struct {
			ProjectID string `json:"project_id"`
			ShotID    string `json:"shot_id"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" || a.ShotID == "" {
			return nil, fmt.Errorf("project_id and shot_id are required")
		}
		return RankShotTakes(ctx, m.store, a.ProjectID, a.ShotID)
	case "select_take":
		var a struct {
			ProjectID string `json:"project_id"`
			ShotID    string `json:"shot_id"`
			AttemptID string `json:"attempt_id"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" || a.ShotID == "" || a.AttemptID == "" {
			return nil, fmt.Errorf("project_id, shot_id, and attempt_id are required")
		}
		return m.runner.SelectShotTake(a.ProjectID, a.ShotID, a.AttemptID)
	case "discard_take":
		var a struct {
			ProjectID string `json:"project_id"`
			ShotID    string `json:"shot_id"`
			AttemptID string `json:"attempt_id"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" || a.ShotID == "" || a.AttemptID == "" {
			return nil, fmt.Errorf("project_id, shot_id, and attempt_id are required")
		}
		return discardShotTakeInStore(m.store, a.ProjectID, a.ShotID, a.AttemptID, 0)
	case "reorder_shots":
		var a struct {
			ProjectID string   `json:"project_id"`
			SceneID   string   `json:"scene_id"`
			ShotIDs   []string `json:"shot_ids"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" || a.SceneID == "" || len(a.ShotIDs) == 0 {
			return nil, fmt.Errorf("project_id, scene_id, and shot_ids are required")
		}
		return reorderSceneShotsInStore(m.store, a.ProjectID, a.SceneID, a.ShotIDs, 0)
	case "export_nle":
		var a struct {
			ProjectID string `json:"project_id"`
			Format    string `json:"format"`
			OutDir    string `json:"out_dir"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" {
			return nil, fmt.Errorf("project_id is required")
		}
		return ExportProjectInterchange(m.store, a.ProjectID, a.OutDir, a.Format)
	case "build_dailies":
		var a struct {
			ProjectID       string `json:"project_id"`
			OutMP4          string `json:"out_mp4"`
			OutNotesMD      string `json:"out_notes_md"`
			MaxTakesPerShot int    `json:"max_takes_per_shot"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" {
			return nil, fmt.Errorf("project_id is required")
		}
		return BuildDailiesReel(ctx, m.store, a.ProjectID, DailiesOptions{
			OutMP4:          a.OutMP4,
			OutNotesMD:      a.OutNotesMD,
			MaxTakesPerShot: a.MaxTakesPerShot,
		})
	case "composite_cinema":
		var a struct {
			ProjectID      string `json:"project_id"`
			OutMP4         string `json:"out_mp4"`
			OutSRT         string `json:"out_srt"`
			DisplayTitle   string `json:"display_title"`
			TitlePreset    string `json:"title_preset"`
			IncludeCards   *bool  `json:"include_cards"`
			NormalizeAudio *bool  `json:"normalize_audio"`
			TeaserGIF      string `json:"teaser_gif"`
			TeaserWebP     string `json:"teaser_webp"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" {
			return nil, fmt.Errorf("project_id is required")
		}
		incCards := true
		if a.IncludeCards != nil {
			incCards = *a.IncludeCards
		}
		normAudio := true
		if a.NormalizeAudio != nil {
			normAudio = *a.NormalizeAudio
		}
		return CompositeCinemaProject(ctx, m.store, a.ProjectID, CinemaCompositeOptions{
			OutMP4:         a.OutMP4,
			OutSRT:         a.OutSRT,
			DisplayTitle:   a.DisplayTitle,
			TitlePreset:    a.TitlePreset,
			IncludeCards:   incCards,
			NormalizeAudio: normAudio,
			TeaserGIFPath:  a.TeaserGIF,
			TeaserWebPPath: a.TeaserWebP,
		})
	case "verify_parity":
		var a struct {
			ProjectID          string `json:"project_id"`
			ManifestPath       string `json:"manifest_path"`
			GoldenRoot         string `json:"golden_root"`
			CandidateMasterMP4 string `json:"candidate_master_mp4"`
		}
		if err := json.Unmarshal(rawArgs, &a); err != nil || a.ProjectID == "" || a.ManifestPath == "" {
			return nil, fmt.Errorf("project_id and manifest_path are required")
		}
		var (
			reader *GoldenReleaseReader
			err    error
		)
		if a.GoldenRoot != "" {
			reader, err = OpenGoldenReleaseWithRoot(a.ManifestPath, a.GoldenRoot)
		} else {
			reader, err = OpenGoldenRelease(a.ManifestPath)
		}
		if err != nil {
			return nil, err
		}
		cand, err := m.store.Load(a.ProjectID)
		if err != nil {
			return nil, err
		}
		return VerifyOvergoStageParity(ctx, reader, m.store, cand, ParityOptions{
			CandidateMasterMP4: a.CandidateMasterMP4,
		})
	default:
		return nil, fmt.Errorf("unknown tool: %s", name)
	}
}
